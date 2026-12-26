#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/mps/MPSDevice.h>
#include <ATen/mps/MPSProfiler.h>
#include <ATen/native/RNN.h>
#include <ATen/native/mps/OperationUtils.h>
#include <ATen/native/mps/kernels/Rnn.h>
#include <ATen/native/mps/operations/MatmulUtils.h>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#include <ATen/NativeFunctions.h>
#else
#include <ATen/ops/_gru_mps_native.h>
#include <ATen/ops/_lstm_mps_native.h>
#include <ATen/ops/addmm.h>
#include <ATen/ops/cat.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <ATen/ops/gru_mps_backward_native.h>
#include <ATen/ops/lstm_mps_backward_native.h>
#include <ATen/ops/mm.h>
#include <ATen/ops/zeros.h>
#include <ATen/ops/zeros_like.h>
#endif

#include <c10/util/TypeCast.h>

namespace at::native {
namespace {
using namespace mps;
#ifndef PYTORCH_JIT_COMPILE_SHADERS
static auto& lib = MetalShaderLibrary::getBundledLibrary();
#else
#include <ATen/native/mps/Rnn_metallib.h>
#endif

// MPSGraph rejects views whose storage past the offset exceeds INT32_MAX elements, such as one step of the states,
// so those batches take the Metal kernels at any reduction size.
void rnn_mm(Tensor& out, const Tensor& a, const Tensor& b, bool prefer_metal) {
  const bool batched = a.size(0) > 1;
  const auto too_large = [&] {
    return isTooLargeForMPSGraph(out) || isTooLargeForMPSGraph(a) || isTooLargeForMPSGraph(b);
  };
  if (batched && ((prefer_metal && a.size(1) <= kMetalMmMaxReduction) || too_large())) {
    metal_mm_out(a, b, out);
  } else {
    at::mm_out(out, a, b);
  }
}

void lstm_mm(Tensor& out, const Tensor& a, const Tensor& b) {
  rnn_mm(out, a, b, /*prefer_metal=*/true);
}

// Without MPP, the Metal kernels are slower for the GRU than at::mm_out.
void gru_mm(Tensor& out, const Tensor& a, const Tensor& b) {
  rnn_mm(out, a, b, /*prefer_metal=*/at::mps::has_mpp());
}

// Rows (steps * batch) per block of the backward pass, to limit memory.
constexpr int64_t kGruBackwardRows = 2048;

void add_to(Tensor& sum, const Tensor& part) {
  sum = sum.defined() ? sum.add_(part) : part;
}

void gru_add_weight_grad(Tensor& grad, const Tensor& grad_gates, const Tensor& x) {
  int64_t start = 0;
  do {
    // A single step can have more rows than a block.
    const auto count = std::min(kGruBackwardRows, x.size(0) - start);
    auto part = at::empty({grad_gates.size(1), x.size(1)}, x.options());
    gru_mm(part, grad_gates.narrow(0, start, count).t(), x.narrow(0, start, count));
    add_to(grad, part);
    start += count;
  } while (start < x.size(0));
}

template <typename... Args>
void rnn_cell(const std::string& name, MTLComputePipelineState_t pso, const Tensor& cell, const Args&... args) {
  if (cell.numel() == 0) {
    return;
  }
  auto stream = getCurrentMPSStream();
  dispatch_sync_with_rethrow(stream->queue(), ^() {
    @autoreleasepool {
      auto encoder = stream->commandEncoder();
      getMPSProfiler().beginProfileKernel(pso, name, {cell}, stream);
      [encoder setComputePipelineState:pso];
      mtl_setArgs(encoder, args..., c10::checked_convert<uint32_t>(cell.size(-1), "hidden size"));
      mtl_dispatch2DJob(encoder, pso, cell.size(-1), cell.size(0));
      getMPSProfiler().endProfileKernel(pso, stream);
    }
  });
}

} // namespace

std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor, Tensor> _lstm_mps(const Tensor& input,
                                                                     TensorList hx,
                                                                     TensorList params,
                                                                     bool has_biases,
                                                                     int64_t num_layers,
                                                                     double dropout_p,
                                                                     bool train,
                                                                     bool bidirectional,
                                                                     bool batch_first) {
  check_attributes(input, params, hx, true);
  TORCH_CHECK_TYPE(
      supportedFloatingType(input), "LSTM on MPS supports float32, float16 and bfloat16, got ", input.scalar_type());
  TORCH_CHECK(hx[0].size(2) == hx[1].size(2), "LSTM with projections is not currently supported with MPS.");
  auto layer_input = (batch_first ? input.transpose(0, 1) : input).contiguous();
  const auto seq_len = layer_input.size(0), batch = layer_input.size(1), hidden = hx[0].size(2);
  const int64_t directions = bidirectional ? 2 : 1;
  const int64_t stride = has_biases ? 4 : 2;
  const int64_t gate_size = kLstmGates * hidden;
  TORCH_CHECK(seq_len > 0, "Expected sequence length to be larger than 0 in RNN");
  const bool dropout = train && dropout_p > 0 && num_layers > 1;
  auto gates = at::empty({num_layers * directions, seq_len, batch, gate_size}, input.options());
  // Keep the initial states followed by each recurrent step for backward.
  auto states = at::empty({num_layers * directions, 2, seq_len + 1, batch, hidden}, input.options());
  auto layers = at::empty({(num_layers - 1) * (dropout ? 2 : 1), seq_len, batch, directions * hidden}, input.options());
  auto hy = at::empty(hx[0].sizes(), input.options()), cy = at::empty(hx[1].sizes(), input.options());
  // A cell step indexes batch rows of gate_size gates, shaped like recurrent_gates.
  auto recurrent_gates = at::empty({batch, gate_size}, input.options());
  auto pso = lib.getPipelineStateForFunc(fmt::format(
      "lstm_cell_forward_{}{}", scalarToMetalTypeString(input), mtlIdxSuffix(offsetsFitIn<uint32_t>(recurrent_gates))));
  for (const auto layer : c10::irange(num_layers)) {
    std::vector<Tensor> outputs;
    outputs.reserve(directions);
    for (const auto direction : c10::irange(directions)) {
      const auto index = layer * directions + direction, param = index * stride;
      TORCH_CHECK_VALUE(params[param].size(0) == gate_size && params[param + 1].size(0) == gate_size,
                        "LSTM weights must have ",
                        gate_size,
                        " rows, got ",
                        params[param].sizes(),
                        " and ",
                        params[param + 1].sizes());
      auto x = direction ? layer_input.flip({0}) : layer_input;
      auto z = gates[index], h = states[index][0], c = states[index][1];
      auto z_flat = z.view({seq_len * batch, gate_size});
      lstm_mm(z_flat, x.reshape({seq_len * batch, x.size(2)}), params[param].t());
      h[0].copy_(hx[0][index]);
      c[0].copy_(hx[1][index]);
      auto bias = has_biases ? params[param + 2].add(params[param + 3]).expand({gate_size}).contiguous()
                             : at::zeros({gate_size}, input.options());
      const auto recurrent_weight = params[param + 1].contiguous().t();
      for (const auto step : c10::irange(seq_len)) {
        lstm_mm(recurrent_gates, h[step], recurrent_weight);
        rnn_cell("lstm_cell", pso, c[step], z[step], recurrent_gates, c[step], c[step + 1], h[step + 1], bias);
      }
      hy[index].copy_(h[seq_len]);
      cy[index].copy_(c[seq_len]);
      auto output = h.narrow(0, 1, seq_len);
      outputs.push_back(direction ? output.flip({0}) : output);
    }
    layer_input = directions == 1 ? outputs[0] : at::cat(outputs, -1);
    if (layer + 1 < num_layers) {
      if (dropout) {
        auto mask = layers[num_layers - 1 + layer];
        mask.bernoulli_(1.0 - dropout_p).div_(dropout_p == 1.0 ? 1.0 : 1.0 - dropout_p);
        layer_input = layer_input.mul(mask);
      }
      layers[layer].copy_(layer_input);
    }
  }
  auto output = directions == 1 ? layer_input.clone() : std::move(layer_input);
  if (batch_first) {
    output = output.transpose(0, 1).contiguous();
  }
  return {std::move(output), std::move(hy), std::move(cy), std::move(gates), std::move(states), std::move(layers)};
}

std::tuple<Tensor, std::vector<Tensor>, std::vector<Tensor>> lstm_mps_backward(const std::optional<Tensor>& grad_y_opt,
                                                                               const std::optional<Tensor>& grad_hy_opt,
                                                                               const std::optional<Tensor>& grad_cy_opt,
                                                                               const Tensor& z_state,
                                                                               const Tensor& cell_state_fwd,
                                                                               const Tensor& input,
                                                                               const Tensor& layersOutputs,
                                                                               TensorList hx,
                                                                               TensorList params,
                                                                               bool has_biases,
                                                                               int64_t num_layers,
                                                                               double dropout_p,
                                                                               bool train,
                                                                               bool bidirectional,
                                                                               bool batch_first) {
  // z_state: activated input, forget, cell and output gates, [layers * directions, seq_len, batch, gate_size].
  // cell_state_fwd: hidden (0) and cell (1) with initial states, [layers * directions, 2, seq_len + 1, batch, hidden].
  auto x = (batch_first ? input.transpose(0, 1) : input).contiguous();
  const auto seq_len = x.size(0), batch = x.size(1), hidden = hx[0].size(2);
  const int64_t directions = bidirectional ? 2 : 1;
  const int64_t stride = has_biases ? 4 : 2;
  const int64_t gate_size = kLstmGates * hidden;
  const bool dropout = train && dropout_p > 0 && num_layers > 1;
  auto grad_y = grad_y_opt.value_or(Tensor());
  grad_y = grad_y.defined() ? (batch_first ? grad_y.transpose(0, 1) : grad_y)
                            : at::zeros({seq_len, batch, directions * hidden}, input.options());
  auto grad_h = grad_hy_opt.value_or(Tensor()), grad_c = grad_cy_opt.value_or(Tensor());
  grad_h = grad_h.defined() ? grad_h.clone(MemoryFormat::Contiguous) : at::zeros(hx[0].sizes(), input.options());
  grad_c = grad_c.defined() ? grad_c.clone(MemoryFormat::Contiguous) : at::zeros(hx[1].sizes(), input.options());
  std::vector<Tensor> grad_params(params.size());
  // A cell step indexes batch rows of gate_size gates.
  auto pso = lib.getPipelineStateForFunc(fmt::format(
      "lstm_cell_backward_{}{}", scalarToMetalTypeString(input), mtlIdxSuffix(offsetsFitIn<uint32_t>(z_state[0][0]))));
  for (int64_t layer = num_layers - 1; layer >= 0; --layer) {
    const auto layer_input = layer == 0 ? x : layersOutputs[layer - 1];
    auto grad_input = at::zeros_like(layer_input);
    for (const auto direction : c10::irange(directions)) {
      const auto index = layer * directions + direction, param = index * stride;
      auto dy = grad_y.narrow(-1, direction * hidden, hidden);
      dy = direction ? dy.flip({0}).contiguous() : dy.contiguous();
      const auto h = cell_state_fwd[index][0], c = cell_state_fwd[index][1], gates = z_state[index];
      auto dh = grad_h[index], dc = grad_c[index];
      auto dg = at::empty(gates.sizes(), input.options());
      const auto recurrent_weight = params[param + 1].contiguous();
      for (int64_t step = seq_len - 1; step >= 0; --step) {
        rnn_cell("lstm_cell", pso, dc, gates[step], c[step], c[step + 1], dy[step], dh, dc, dg[step]);
        lstm_mm(dh, dg[step], recurrent_weight);
      }
      auto dg_flat = dg.view({seq_len * batch, gate_size});
      const auto input_size = layer_input.size(2);
      grad_params[param + 1] = at::empty({gate_size, hidden}, input.options());
      lstm_mm(grad_params[param + 1], dg_flat.t(), h.narrow(0, 0, seq_len).reshape({seq_len * batch, hidden}));
      if (direction) {
        dg_flat = dg.flip({0}).view({seq_len * batch, gate_size});
      }
      grad_params[param] = at::empty({gate_size, input_size}, input.options());
      lstm_mm(grad_params[param], dg_flat.t(), layer_input.reshape({seq_len * batch, input_size}));
      auto grad_input_flat = grad_input.view({seq_len * batch, input_size});
      // grad_input starts at zero, so the first direction doesn't need to read it.
      const auto beta = direction ? 1 : 0;
      at::addmm_out(grad_input_flat, grad_input_flat, dg_flat, params[param], beta);
      if (has_biases) {
        grad_params[param + 2] = dg_flat.sum(0);
        grad_params[param + 3] = grad_params[param + 2];
      }
    }
    if (dropout && layer > 0) {
      grad_input.mul_(layersOutputs[num_layers - 1 + layer - 1]);
    }
    grad_y = std::move(grad_input);
  }
  return {batch_first ? grad_y.transpose(0, 1).contiguous() : std::move(grad_y),
          {std::move(grad_h), std::move(grad_c)},
          std::move(grad_params)};
}

std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor, Tensor> _gru_mps(const Tensor& input,
                                                                    const Tensor& hx,
                                                                    TensorList params,
                                                                    bool has_biases,
                                                                    int64_t num_layers,
                                                                    double dropout_p,
                                                                    bool train,
                                                                    bool bidirectional,
                                                                    bool batch_first,
                                                                    bool save_for_backward) {
  check_attributes(input, params, hx, true);
  TORCH_CHECK_TYPE(
      supportedFloatingType(input), "GRU on MPS supports float32, float16 and bfloat16, got ", input.scalar_type());
  auto layer_input = (batch_first ? input.transpose(0, 1) : input).contiguous();
  const auto seq_len = layer_input.size(0), batch = layer_input.size(1), hidden = hx.size(2);
  const int64_t directions = bidirectional ? 2 : 1;
  const int64_t stride = has_biases ? 4 : 2;
  const int64_t gate_size = kGruGates * hidden;
  TORCH_CHECK(seq_len > 0, "Expected sequence length to be larger than 0 in RNN");
  TORCH_CHECK_VALUE(num_layers > 0 && hx.size(0) == num_layers * directions && hx.size(1) == batch,
                    "Unexpected hidden state shape for GRU: ",
                    hx.sizes());
  TORCH_CHECK_VALUE(
      std::ssize(params) == num_layers * directions * stride, "Unexpected number of GRU parameters: ", params.size());
  const bool dropout = train && dropout_p > 0 && num_layers > 1;
  // Without backward, the buffers of a few steps are reused for the whole sequence.
  constexpr int64_t kInferenceSteps = 16;
  const auto chunk = save_for_backward ? seq_len : std::min(seq_len, kInferenceSteps);
  const auto saved = save_for_backward ? num_layers * directions : 0;
  auto gates = at::empty({std::max<int64_t>(saved, 1), chunk, batch, gate_size}, input.options());
  auto new_recurrent = at::empty({std::max<int64_t>(saved, 1), chunk, batch, hidden}, input.options());
  // Keep the initial state followed by each recurrent step for backward.
  auto states = at::empty({saved, seq_len + 1, batch, hidden}, input.options());
  auto layers =
      at::empty({save_for_backward ? (num_layers - 1) * (dropout ? 2 : 1) : 0, seq_len, batch, directions * hidden},
                input.options());
  auto hy = at::empty(hx.sizes(), input.options());
  // A cell step indexes batch rows of gate_size gates, shaped like recurrent_gates.
  auto recurrent_gates = at::empty({batch, gate_size}, input.options());
  auto pso = lib.getPipelineStateForFunc(fmt::format(
      "gru_cell_forward_{}{}", scalarToMetalTypeString(input), mtlIdxSuffix(offsetsFitIn<uint32_t>(recurrent_gates))));
  for (const auto layer : c10::irange(num_layers)) {
    std::vector<Tensor> outputs;
    outputs.reserve(directions);
    for (const auto direction : c10::irange(directions)) {
      const auto index = layer * directions + direction, param = index * stride;
      TORCH_CHECK_VALUE(params[param].size(0) == gate_size && params[param + 1].size(0) == gate_size,
                        "GRU weights must have ",
                        gate_size,
                        " rows, got ",
                        params[param].sizes(),
                        " and ",
                        params[param + 1].sizes());
      const auto buffer = save_for_backward ? index : 0;
      const auto z = gates[buffer], n = new_recurrent[buffer];
      const auto h = save_for_backward ? states[index] : at::empty({seq_len + 1, batch, hidden}, input.options());
      h[0].copy_(hx[index]);
      // Unlike in the LSTM, the reset gate scales only the recurrent bias of the new gate.
      const auto input_bias =
          has_biases ? params[param + 2].expand({gate_size}).contiguous() : at::zeros({gate_size}, input.options());
      const auto recurrent_bias = has_biases ? params[param + 3].expand({gate_size}).contiguous() : input_bias;
      const auto recurrent_weight = params[param + 1].contiguous().t();
      for (int64_t start = 0; start < seq_len; start += chunk) {
        const auto steps = std::min(chunk, seq_len - start);
        // The second direction reads the input backwards.
        auto x = layer_input.narrow(0, direction ? seq_len - start - steps : start, steps);
        x = direction ? x.flip({0}) : x;
        auto z_flat = z.narrow(0, 0, steps).view({steps * batch, gate_size});
        gru_mm(z_flat, x.reshape({steps * batch, x.size(2)}), params[param].t());
        for (const auto step : c10::irange(steps)) {
          const auto prev = h[start + step], next = h[start + step + 1];
          gru_mm(recurrent_gates, prev, recurrent_weight);
          rnn_cell("gru_cell", pso, prev, z[step], n[step], recurrent_gates, prev, next, input_bias, recurrent_bias);
        }
      }
      hy[index].copy_(h[seq_len]);
      auto output = h.narrow(0, 1, seq_len);
      outputs.push_back(direction ? output.flip({0}) : output);
    }
    layer_input = directions == 1 ? outputs[0] : at::cat(outputs, -1);
    if (layer + 1 < num_layers) {
      if (dropout) {
        auto mask = save_for_backward ? layers[num_layers - 1 + layer] : at::empty_like(layer_input);
        mask.bernoulli_(1.0 - dropout_p).div_(dropout_p == 1.0 ? 1.0 : 1.0 - dropout_p);
        layer_input = layer_input.mul(mask);
      }
      if (save_for_backward) {
        layers[layer].copy_(layer_input);
      }
    }
  }
  auto output = directions == 1 && save_for_backward ? layer_input.clone() : std::move(layer_input);
  if (batch_first) {
    output = output.transpose(0, 1).contiguous();
  }
  if (!save_for_backward) {
    gates = at::empty({0}, input.options());
    new_recurrent = at::empty({0}, input.options());
  }
  return {std::move(output),
          std::move(hy),
          std::move(gates),
          std::move(new_recurrent),
          std::move(states),
          std::move(layers)};
}

std::tuple<Tensor, Tensor, std::vector<Tensor>> gru_mps_backward(const std::optional<Tensor>& grad_y_opt,
                                                                 const std::optional<Tensor>& grad_hy_opt,
                                                                 const Tensor& gates,
                                                                 const Tensor& new_recurrent,
                                                                 const Tensor& states,
                                                                 const Tensor& layer_outputs,
                                                                 const Tensor& input,
                                                                 const Tensor& hx,
                                                                 TensorList params,
                                                                 bool has_biases,
                                                                 int64_t num_layers,
                                                                 double dropout_p,
                                                                 bool train,
                                                                 bool bidirectional,
                                                                 bool batch_first,
                                                                 std::array<bool, 3> output_mask) {
  // gates: activated reset, update and new gates, [layers * directions, seq_len, batch, gate_size].
  // states: hidden with the initial state, [layers * directions, seq_len + 1, batch, hidden].
  TORCH_CHECK(states.size(0) > 0, "GRU backward on MPS needs a forward pass with save_for_backward=True");
  auto x = (batch_first ? input.transpose(0, 1) : input).contiguous();
  const auto seq_len = x.size(0), batch = x.size(1), hidden = hx.size(2);
  const int64_t directions = bidirectional ? 2 : 1;
  const int64_t stride = has_biases ? 4 : 2;
  const int64_t gate_size = kGruGates * hidden;
  const bool dropout = train && dropout_p > 0 && num_layers > 1;
  auto grad_y = grad_y_opt.value_or(Tensor());
  grad_y = grad_y.defined() ? (batch_first ? grad_y.transpose(0, 1) : grad_y)
                            : at::zeros({seq_len, batch, directions * hidden}, input.options());
  auto grad_h = grad_hy_opt.value_or(Tensor());
  grad_h = grad_h.defined() ? grad_h.clone(MemoryFormat::Contiguous) : at::zeros(hx.sizes(), input.options());
  const bool needs_input = output_mask[0], needs_params = output_mask[2];
  std::vector<Tensor> grad_params(needs_params ? params.size() : 0);
  // A cell step indexes batch rows of gate_size gates.
  auto pso = lib.getPipelineStateForFunc(fmt::format(
      "gru_cell_backward_{}{}", scalarToMetalTypeString(input), mtlIdxSuffix(offsetsFitIn<uint32_t>(gates[0][0]))));
  const auto block_steps = std::clamp<int64_t>(kGruBackwardRows / std::max<int64_t>(batch, 1), 1, seq_len);
  const auto dg_block = at::empty({block_steps, batch, gate_size}, input.options());
  const auto dg_new_block = at::empty({block_steps, batch, hidden}, input.options());
  for (int64_t layer = num_layers - 1; layer >= 0; --layer) {
    const auto layer_input = layer == 0 ? x : layer_outputs[layer - 1];
    const auto input_size = layer_input.size(2);
    auto grad_input = layer > 0 || needs_input ? at::zeros_like(layer_input) : Tensor();
    for (const auto direction : c10::irange(directions)) {
      const auto index = layer * directions + direction, param = index * stride;
      const auto h = states[index], z = gates[index], n = new_recurrent[index];
      auto dh = grad_h[index];
      auto dh_recurrent = at::zeros_like(dh);
      const auto recurrent_weight = params[param + 1].contiguous();
      for (int64_t end = seq_len; end > 0; end -= block_steps) {
        const auto start = std::max<int64_t>(end - block_steps, 0), steps = end - start, rows = steps * batch;
        // The second direction reads the input backwards.
        const auto input_start = direction ? seq_len - end : start;
        auto dy = grad_y.narrow(0, input_start, steps).narrow(-1, direction * hidden, hidden);
        dy = direction ? dy.flip({0}).contiguous() : dy.contiguous();
        const auto dg = dg_block.narrow(0, 0, steps), dg_new = dg_new_block.narrow(0, 0, steps);
        for (int64_t i = steps - 1; i >= 0; --i) {
          const auto step = start + i;
          rnn_cell("gru_cell", pso, dh, z[step], n[step], h[step], dy[i], dh_recurrent, dh, dg[i], dg_new[i]);
          gru_mm(dh_recurrent, dg[i], recurrent_weight);
        }
        auto dg_flat = dg.view({rows, gate_size});
        if (needs_params) {
          gru_add_weight_grad(grad_params[param + 1], dg_flat, h.narrow(0, start, steps).reshape({rows, hidden}));
          if (has_biases) {
            add_to(grad_params[param + 3], dg_flat.sum(0));
          }
        }
        // From here on dg holds the gradients of the input gates.
        dg.narrow(-1, 2 * hidden, hidden).copy_(dg_new);
        if (direction) {
          dg_flat = dg.flip({0}).view({rows, gate_size});
        }
        if (needs_params) {
          const auto x_flat = layer_input.narrow(0, input_start, steps).reshape({rows, input_size});
          gru_add_weight_grad(grad_params[param], dg_flat, x_flat);
          if (has_biases) {
            add_to(grad_params[param + 2], dg_flat.sum(0));
          }
        }
        if (grad_input.defined()) {
          auto grad_input_flat = grad_input.narrow(0, input_start, steps).view({rows, input_size});
          if (isTooLargeForMPSGraph(grad_input_flat) || isTooLargeForMPSGraph(params[param])) {
            // at::addmm_out can use MPSGraph, which rejects blocks of such large tensors.
            auto part = at::empty({rows, input_size}, input.options());
            gru_mm(part, dg_flat, params[param]);
            grad_input_flat.add_(part);
          } else {
            // grad_input starts at zero, so the first direction doesn't need to read it.
            at::addmm_out(grad_input_flat, grad_input_flat, dg_flat, params[param], direction ? 1 : 0);
          }
        }
      }
      dh.add_(dh_recurrent);
    }
    if (dropout && layer > 0) {
      grad_input.mul_(layer_outputs[num_layers - 1 + layer - 1]);
    }
    grad_y = std::move(grad_input);
  }
  if (batch_first && needs_input) {
    grad_y = grad_y.transpose(0, 1).contiguous();
  }
  return {std::move(grad_y), std::move(grad_h), std::move(grad_params)};
}
} // namespace at::native
