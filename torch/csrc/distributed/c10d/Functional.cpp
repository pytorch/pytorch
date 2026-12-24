#include <c10/core/DispatchKey.h>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/csrc/distributed/c10d/Functional.hpp>
#include <torch/csrc/distributed/c10d/GroupRegistry.hpp>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <torch/csrc/distributed/c10d/Types.hpp>
#include <utility>

namespace {

const std::unordered_map<std::string, c10d::ReduceOp::RedOpType>
    str_to_reduce_op = {
        {"sum", c10d::ReduceOp::RedOpType::SUM},
        {"avg", c10d::ReduceOp::RedOpType::AVG},
        {"product", c10d::ReduceOp::RedOpType::PRODUCT},
        {"min", c10d::ReduceOp::RedOpType::MIN},
        {"max", c10d::ReduceOp::RedOpType::MAX},
        {"band", c10d::ReduceOp::RedOpType::BAND},
        {"bor", c10d::ReduceOp::RedOpType::BOR},
        {"bxor", c10d::ReduceOp::RedOpType::BXOR},
        {"premul_sum", c10d::ReduceOp::RedOpType::PREMUL_SUM},
        {"unused", c10d::ReduceOp::RedOpType::UNUSED}};

c10::intrusive_ptr<c10d::ReduceOp> to_reduce_op(const std::string& reduce_op) {
  auto it = str_to_reduce_op.find(reduce_op);
  TORCH_CHECK(
      it != str_to_reduce_op.end(), "Unrecognized reduce_op: ", reduce_op);
  return c10::make_intrusive<c10d::ReduceOp>(it->second);
}

at::Tensor allocate_all_gather_output(
    const at::Tensor& input,
    int64_t group_size) {
  auto output_size = input.sizes().vec();
  if (output_size.empty()) {
    output_size.push_back(group_size);
  } else {
    output_size[0] *= group_size;
  }
  return at::empty(
      output_size,
      at::TensorOptions().dtype(input.dtype()).device(input.device()));
}

at::Tensor allocate_reduce_scatter_output(
    const at::Tensor& input,
    const int64_t group_size) {
  auto output_size = input.sizes().vec();
  if (output_size[0] % group_size != 0) {
    LOG(WARNING) << "The first dimension of the reduce_scatter input ("
                 << output_size[0] << ") is not divisible by the group size ("
                 << group_size << ").";
  }
  output_size[0] /= group_size;
  return at::empty(
      output_size,
      at::TensorOptions().dtype(input.dtype()).device(input.device()));
}

} // namespace

namespace c10d {

at::Tensor& all_reduce_(
    at::Tensor& input,
    // NOLINTNEXTLINE(performance-unnecessary-value-param)
    c10::intrusive_ptr<c10d::ReduceOp> reduce_op,
    c10::intrusive_ptr<c10d::ProcessGroup> group,
    const OptionalCollectiveConfig& config) {
  c10d::AllreduceOptions opts;
  opts.reduceOp = *reduce_op;
  opts.config = config;

  std::vector<at::Tensor> inputs{input};
  auto work = group->allreduce(inputs, opts);
  c10d::register_work(input, work);
  return input;
}

at::Tensor all_reduce(
    const at::Tensor& input,
    c10::intrusive_ptr<c10d::ReduceOp> reduce_op,
    c10::intrusive_ptr<c10d::ProcessGroup> group,
    const OptionalCollectiveConfig& config) {
  if (input.is_complex()) {
    TORCH_CHECK(
        *reduce_op == c10d::ReduceOp::SUM ||
            *reduce_op == c10d::ReduceOp::AVG ||
            *reduce_op == c10d::ReduceOp::PREMUL_SUM ||
            *reduce_op == c10d::ReduceOp::UNUSED,
        "all_reduce: reduce_op does not support complex tensors");
  }
  auto input_real = input.is_complex() ? at::view_as_real(input) : input;
  auto output = input_real.clone(at::MemoryFormat::Contiguous);
  auto output_ret =
      all_reduce_(output, std::move(reduce_op), std::move(group), config);
  return input.is_complex() ? at::view_as_complex(output_ret) : output_ret;
}

at::Tensor& all_reduce_(
    at::Tensor& input,
    std::string reduce_op,
    std::string group_name) {
  auto group = c10d::resolve_process_group(std::move(group_name));
  return all_reduce_(input, to_reduce_op(reduce_op), std::move(group));
}

at::Tensor all_reduce(
    const at::Tensor& input,
    std::string reduce_op,
    std::string group_name) {
  auto group = c10d::resolve_process_group(std::move(group_name));
  return all_reduce(input, to_reduce_op(reduce_op), std::move(group));
}

std::vector<at::Tensor> all_reduce_coalesced_(
    std::vector<at::Tensor> inputs,
    // NOLINTNEXTLINE(performance-unnecessary-value-param)
    std::string reduce_op,
    // NOLINTNEXTLINE(performance-unnecessary-value-param)
    std::string group_name) {
  auto group = c10d::resolve_process_group(std::move(group_name));
  return all_reduce_coalesced_(
      inputs, to_reduce_op(reduce_op), std::move(group));
}

std::vector<at::Tensor> all_reduce_coalesced_(
    std::vector<at::Tensor> inputs,
    // NOLINTNEXTLINE(performance-unnecessary-value-param)
    c10::intrusive_ptr<c10d::ReduceOp> reduce_op,
    c10::intrusive_ptr<c10d::ProcessGroup> group,
    const OptionalCollectiveConfig& config) {
  c10d::AllreduceCoalescedOptions opts;
  opts.reduceOp = *reduce_op;
  opts.config = config;

  auto work = group->allreduce_coalesced(inputs, opts);
  for (const auto& tensor : inputs) {
    c10d::register_work(tensor, work);
  }
  return inputs;
}

std::vector<at::Tensor> all_reduce_coalesced(
    // NOLINTNEXTLINE(performance-unnecessary-value-param)
    std::vector<at::Tensor> inputs,
    std::string reduce_op,
    std::string group_name) {
  auto group = c10d::resolve_process_group(std::move(group_name));
  return all_reduce_coalesced(
      inputs, to_reduce_op(reduce_op), std::move(group));
}

std::vector<at::Tensor> all_reduce_coalesced(
    std::vector<at::Tensor> inputs,
    c10::intrusive_ptr<c10d::ReduceOp> reduce_op,
    c10::intrusive_ptr<c10d::ProcessGroup> group,
    const OptionalCollectiveConfig& config) {
  std::vector<at::Tensor> outputs;
  outputs.reserve(inputs.size());
  for (const auto& tensor : inputs) {
    outputs.push_back(tensor.clone(at::MemoryFormat::Contiguous));
  }
  return all_reduce_coalesced_(
      outputs, std::move(reduce_op), std::move(group), config);
}

std::vector<at::Tensor> all_gather_into_tensor_coalesced(
    std::vector<at::Tensor> inputs,
    int64_t group_size,
    c10::intrusive_ptr<c10d::ProcessGroup> group,
    const OptionalCollectiveConfig& config) {
  std::vector<at::Tensor> outputs;
  outputs.reserve(inputs.size());
  for (auto& tensor : inputs) {
    tensor = tensor.contiguous();
    outputs.push_back(allocate_all_gather_output(tensor, group_size));
  }

  c10d::AllgatherOptions opts;
  opts.config = config;
  auto work = group->all_gather_single_coalesced(outputs, inputs, opts);
  for (const auto& tensor : outputs) {
    c10d::register_work(tensor, work);
  }
  return outputs;
}

at::Tensor all_gather_into_tensor(
    const at::Tensor& input,
    int64_t group_size,
    c10::intrusive_ptr<c10d::ProcessGroup> group,
    const OptionalCollectiveConfig& config) {
  auto real_input = input.is_complex() ? at::view_as_real(input) : input;
  std::vector<at::Tensor> inputs{real_input};
  auto output = all_gather_into_tensor_coalesced(
      inputs, group_size, std::move(group), config)[0];
  return input.is_complex() ? at::view_as_complex(output) : output;
}

at::Tensor& all_gather_into_tensor_out(
    at::Tensor& input,
    int64_t group_size,
    c10::intrusive_ptr<c10d::ProcessGroup> group,
    at::Tensor& output,
    const OptionalCollectiveConfig& config) {
  auto contig_input = input.contiguous();
  c10d::AllgatherOptions opts;
  opts.config = config;

  auto work = group->all_gather_single(output, contig_input, opts);
  c10d::register_work(output, work);
  return output;
}

std::vector<at::Tensor> all_gather_into_tensor_coalesced(
    std::vector<at::Tensor> inputs,
    int64_t group_size,
    std::string group_name) {
  auto group = c10d::resolve_process_group(std::move(group_name));
  return all_gather_into_tensor_coalesced(inputs, group_size, std::move(group));
}

at::Tensor all_gather_into_tensor(
    const at::Tensor& input,
    int64_t group_size,
    std::string group_name) {
  auto group = c10d::resolve_process_group(std::move(group_name));
  return all_gather_into_tensor(input, group_size, std::move(group));
}

at::Tensor& all_gather_into_tensor_out(
    at::Tensor& input,
    int64_t group_size,
    const std::string& group_name,
    at::Tensor& output) {
  auto group = c10d::resolve_process_group(std::move(group_name));
  return all_gather_into_tensor_out(
      input, group_size, std::move(group), output);
}

std::vector<at::Tensor> reduce_scatter_tensor_coalesced(
    std::vector<at::Tensor> inputs,
    // NOLINTNEXTLINE(performance-unnecessary-value-param)
    std::string reduce_op,
    int64_t group_size,
    // NOLINTNEXTLINE(performance-unnecessary-value-param)
    std::string group_name) {
  auto group = c10d::resolve_process_group(std::move(group_name));
  return reduce_scatter_tensor_coalesced(
      inputs, std::move(reduce_op), group_size, std::move(group));
}

std::vector<at::Tensor> reduce_scatter_tensor_coalesced(
    std::vector<at::Tensor> inputs,
    // NOLINTNEXTLINE(performance-unnecessary-value-param)
    std::string reduce_op,
    int64_t group_size,
    c10::intrusive_ptr<c10d::ProcessGroup> group,
    const OptionalCollectiveConfig& config) {
  c10d::ReduceScatterOptions opts;
  opts.reduceOp = *to_reduce_op(reduce_op);
  opts.config = config;
  std::vector<at::Tensor> outputs;
  outputs.reserve(inputs.size());
  for (auto& tensor : inputs) {
    tensor = tensor.contiguous();
    outputs.push_back(allocate_reduce_scatter_output(tensor, group_size));
  }

  auto work = group->reduce_scatter_single_coalesced(outputs, inputs, opts);
  for (const auto& tensor : outputs) {
    c10d::register_work(tensor, work);
  }
  return outputs;
}

static std::vector<at::Tensor> reduce_scatter_tensor_coalesced_out(
    std::vector<at::Tensor> inputs,
    // NOLINTNEXTLINE(performance-unnecessary-value-param)
    std::string reduce_op,
    int64_t group_size,
    c10::intrusive_ptr<c10d::ProcessGroup> group,
    std::vector<at::Tensor>& outputs) {
  c10d::ReduceScatterOptions opts;
  opts.reduceOp = *to_reduce_op(reduce_op);

  auto work = group->reduce_scatter_single_coalesced(outputs, inputs, opts);
  for (const auto& tensor : outputs) {
    c10d::register_work(tensor, work);
  }
  return outputs;
}

at::Tensor reduce_scatter_tensor(
    const at::Tensor& input,
    std::string reduce_op,
    int64_t group_size,
    std::string group_name) {
  auto group = c10d::resolve_process_group(std::move(group_name));
  return reduce_scatter_tensor(
      input, std::move(reduce_op), group_size, std::move(group));
}

at::Tensor reduce_scatter_tensor(
    const at::Tensor& input,
    std::string reduce_op,
    int64_t group_size,
    c10::intrusive_ptr<c10d::ProcessGroup> group,
    const OptionalCollectiveConfig& config) {
  if (input.is_complex()) {
    auto real_input = at::view_as_real(input);
    std::vector<at::Tensor> inputs{std::move(real_input)};
    return at::view_as_complex(reduce_scatter_tensor_coalesced(
        inputs, std::move(reduce_op), group_size, std::move(group), config)[0]);
  }
  std::vector<at::Tensor> inputs{input};
  return reduce_scatter_tensor_coalesced(
      inputs, std::move(reduce_op), group_size, std::move(group), config)[0];
}

at::Tensor reduce_scatter_tensor_out(
    const at::Tensor& input,
    std::string reduce_op,
    int64_t group_size,
    std::string group_name,
    at::Tensor& output) {
  auto group = c10d::resolve_process_group(std::move(group_name));
  return reduce_scatter_tensor_out(
      input, std::move(reduce_op), group_size, std::move(group), output);
}

at::Tensor reduce_scatter_tensor_out(
    const at::Tensor& input,
    std::string reduce_op,
    int64_t group_size,
    c10::intrusive_ptr<c10d::ProcessGroup> group,
    at::Tensor& output) {
  auto contig_input = input.contiguous();
  if (contig_input.is_complex()) {
    TORCH_CHECK(output.is_complex())
    auto real_input = at::view_as_real(contig_input);
    std::vector<at::Tensor> inputs{std::move(real_input)};
    auto real_output = at::view_as_real(output);
    std::vector<at::Tensor> outputs{std::move(real_output)};
    return at::view_as_complex(reduce_scatter_tensor_coalesced_out(
        inputs,
        std::move(reduce_op),
        group_size,
        std::move(group),
        outputs)[0]);
  }
  std::vector<at::Tensor> inputs{std::move(contig_input)};
  std::vector<at::Tensor> outputs{std::move(output)};
  return reduce_scatter_tensor_coalesced_out(
      inputs, std::move(reduce_op), group_size, std::move(group), outputs)[0];
}

at::Tensor all_to_all_single(
    const at::Tensor& input,
    c10::SymIntArrayRef _output_split_sizes,
    c10::SymIntArrayRef _input_split_sizes,
    // NOLINTNEXTLINE(performance-unnecessary-value-param)
    std::string group_name) {
  auto group = c10d::resolve_process_group(std::move(group_name));
  return all_to_all_single(
      input, _output_split_sizes, _input_split_sizes, std::move(group));
}

at::Tensor all_to_all_single(
    const at::Tensor& input,
    c10::SymIntArrayRef _output_split_sizes,
    c10::SymIntArrayRef _input_split_sizes,
    const c10::intrusive_ptr<ProcessGroup>& group,
    const OptionalCollectiveConfig& config) {
  std::vector<int64_t> output_split_sizes;
  std::vector<int64_t> input_split_sizes;
  output_split_sizes.reserve(_output_split_sizes.size());
  input_split_sizes.reserve(_input_split_sizes.size());
  for (const auto& size : _output_split_sizes) {
    output_split_sizes.emplace_back(size.expect_int());
  }
  for (const auto& size : _input_split_sizes) {
    input_split_sizes.emplace_back(size.expect_int());
  }

  auto contig_input = input.contiguous();
  std::vector<int64_t> output_sizes = contig_input.sizes().vec();
  output_sizes[0] = std::accumulate(
      output_split_sizes.begin(), output_split_sizes.end(), int64_t(0));
  auto output = contig_input.new_empty(output_sizes);

  AllToAllOptions opts;
  opts.config = config;
  auto work = group->all_to_all_single(
      output,
      // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
      const_cast<at::Tensor&>(contig_input),
      output_split_sizes,
      input_split_sizes,
      opts);
  c10d::register_work(output, work);
  return output;
}

// NOLINTNEXTLINE(performance-unnecessary-value-param)
at::Tensor& broadcast_(at::Tensor& input, int64_t src, std::string group_name) {
  auto group = c10d::resolve_process_group(std::move(group_name));
  return broadcast_(input, src, std::move(group));
}

at::Tensor& broadcast_(
    at::Tensor& input,
    int64_t src,
    c10::intrusive_ptr<c10d::ProcessGroup> group) {
  c10d::BroadcastOptions opts;
  opts.rootRank = src;
  auto input_real = input.is_complex() ? at::view_as_real(input) : input;
  std::vector<at::Tensor> inputs{input_real};

  auto work = group->broadcast(inputs, opts);
  c10d::register_work(input, work);
  return input;
}

at::Tensor broadcast(
    const at::Tensor& input,
    int64_t src,
    std::string group_name) {
  auto group = c10d::resolve_process_group(std::move(group_name));
  return broadcast(input, src, std::move(group));
}

at::Tensor broadcast(
    const at::Tensor& input,
    int64_t src,
    c10::intrusive_ptr<c10d::ProcessGroup> group) {
  auto output = input.clone(at::MemoryFormat::Contiguous);
  return broadcast_(output, src, std::move(group));
}

at::Tensor reduce(
    const at::Tensor& input,
    int64_t dst,
    // NOLINTNEXTLINE(performance-unnecessary-value-param)
    c10::intrusive_ptr<c10d::ReduceOp> reduce_op,
    c10::intrusive_ptr<c10d::ProcessGroup> group) {
  c10d::ReduceOptions opts;
  opts.reduceOp = *reduce_op;
  opts.rootRank = dst;
  std::vector<at::Tensor> inputs{input.clone(at::MemoryFormat::Contiguous)};
  auto work = group->reduce(inputs, opts);
  // Non-dst ranks return zeros so that autograd is rank agnostic. The work
  // keeps the reduce buffer alive.
  auto output = group->getRank() == dst ? inputs[0] : at::zeros_like(inputs[0]);
  c10d::register_work(output, work);
  return output;
}

at::Tensor gather(
    const at::Tensor& input,
    int64_t dst,
    c10::intrusive_ptr<c10d::ProcessGroup> group) {
  auto group_size = group->getSize();
  std::vector<at::Tensor> inputs{input.contiguous()};
  std::vector<std::vector<at::Tensor>> outputs;
  auto output = allocate_all_gather_output(input, group_size);
  if (group->getRank() == dst) {
    outputs.push_back(output.chunk(group_size));
  } else {
    output.zero_();
  }
  c10d::GatherOptions opts;
  opts.rootRank = dst;
  auto work = group->gather(outputs, inputs, opts);
  c10d::register_work(output, work);
  return output;
}

at::Tensor scatter(
    const at::Tensor& input,
    int64_t src,
    c10::intrusive_ptr<c10d::ProcessGroup> group) {
  auto group_size = group->getSize();
  TORCH_CHECK(
      input.dim() > 0 && input.size(0) % group_size == 0,
      "scatter: the first dimension of the input must be divisible by the group size (",
      group_size,
      ")");
  std::vector<std::vector<at::Tensor>> inputs;
  if (group->getRank() == src) {
    inputs.push_back(input.contiguous().chunk(group_size));
  }
  std::vector<at::Tensor> outputs{
      allocate_reduce_scatter_output(input, group_size)};
  c10d::ScatterOptions opts;
  opts.rootRank = src;
  auto work = group->scatter(outputs, inputs, opts);
  c10d::register_work(outputs[0], work);
  return outputs[0];
}

at::Tensor isend(
    at::Tensor& input,
    int64_t dst,
    int64_t tag,
    std::string group_name) {
  auto group = c10d::resolve_process_group(group_name);
  std::vector<at::Tensor> input_wrap = {input};
  auto work = group->send(input_wrap, dst, tag);
  c10d::register_work(input, work);
  auto placeholder = at::empty({0}, input.options());
  c10d::register_work(placeholder, work);
  return placeholder;
}

at::Tensor irecv(
    at::Tensor& output,
    int64_t src,
    int64_t tag,
    std::string group_name) {
  auto group = c10d::resolve_process_group(group_name);
  std::vector<at::Tensor> output_wrap = {output};
  auto work = group->recv(output_wrap, src, tag);
  c10d::register_work(output, work);
  return output;
}

std::vector<at::Tensor> batch_p2p_ops(
    std::vector<std::string> op_list,
    std::vector<int64_t> peer_list,
    std::vector<int64_t> tag_list,
    std::vector<at::Tensor> tensors,
    std::string group_name) {
  const uint64_t N = op_list.size();
  TORCH_CHECK(tensors.size() == N, "");
  TORCH_CHECK(peer_list.size() == N, "");
  TORCH_CHECK(tag_list.size() == N, "");
  if (N == 0)
    return {at::Tensor()};
  auto group = c10d::resolve_process_group(group_name);
  auto device = tensors[0].device().type();
  auto backend = group->getBackend(device);
  bool should_coalesce = backend->supportsCoalescing();
  if (should_coalesce) {
    group->startCoalescing(device);
  }
  std::vector<at::Tensor> result_tensors;
  result_tensors.reserve(N);
  for (uint32_t i = 0; i < N; ++i) {
    c10::intrusive_ptr<c10d::Work> work;
    at::Tensor t = tensors[i];
    std::vector<at::Tensor> tt{t};
    if (op_list[i] == "isend") {
      work = group->send(
          tt,
          static_cast<int64_t>(peer_list[i]),
          static_cast<int64_t>(tag_list[i]));
      auto placeholder = at::empty({0}, t.options());
      if (!should_coalesce && work) {
        c10d::register_work(placeholder, work);
      }
      result_tensors.push_back(std::move(placeholder));
    } else if (op_list[i] == "irecv") {
      work = group->recv(
          tt,
          static_cast<int64_t>(peer_list[i]),
          static_cast<int64_t>(tag_list[i]));
      if (!should_coalesce && work) {
        c10d::register_work(t, work);
      }
      result_tensors.push_back(std::move(t));
    } else {
      TORCH_CHECK(false, "Unsupported async op " + op_list[i]);
    }
  }
  if (should_coalesce) {
    auto work = group->endCoalescing(device);
    if (!work)
      TORCH_CHECK(
          false,
          "The coalesced work object returned from group->endCoalescing() is empty");
    for (auto tensor : result_tensors) {
      c10d::register_work(tensor, work);
    }
  }
  return result_tensors;
}

} // namespace c10d

namespace {

c10::intrusive_ptr<c10d::ProcessGroup> get_process_group(
    const c10::IValue& group_name,
    const char* func_name) {
  if (group_name.isString()) {
    return c10d::resolve_process_group(group_name.toStringRef());
  } else if (group_name.isCapsule()) {
    return c10::static_intrusive_pointer_cast<c10d::ProcessGroup>(
        group_name.toCapsule());
  } else if (group_name.isPyObject()) {
    // A FakeScriptObject of a ProcessGroup, which pybind hands over as is.
    return c10::static_intrusive_pointer_cast<c10d::ProcessGroup>(
        group_name.toPyObjectHolder()
            ->toIValue(c10::CapsuleType::get())
            .toCapsule());
  } else {
    TORCH_CHECK(
        false,
        func_name,
        "(): argument 'group_name' must be either a string (group name) "
        "or a ProcessGroup object, but got ",
        group_name.type()->str());
  }
}

c10::intrusive_ptr<c10d::ReduceOp> get_reduce_op(
    const c10::IValue& op_name,
    const char* func_name) {
  if (op_name.isString()) {
    return to_reduce_op(op_name.toStringRef());
  } else if (op_name.isCapsule()) {
    return c10::static_intrusive_pointer_cast<c10d::ReduceOp>(
        op_name.toCapsule());
  } else {
    TORCH_CHECK(
        false,
        func_name,
        "(): argument 'reduce_op' must be either a string (op name) "
        "or a ReduceOp object, but got ",
        op_name.type()->str());
  }
}

// all_to_all_single_dispatch is kept as a named function because it is
// referenced via decltype inside the AllToAllSingle autograd class.
at::Tensor all_to_all_single_dispatch(
    const at::Tensor& input,
    c10::SymIntArrayRef output_split_sizes,
    c10::SymIntArrayRef input_split_sizes,
    const c10::IValue& group_name,
    const c10d::OptionalCollectiveConfig& config) {
  return c10d::all_to_all_single(
      input,
      output_split_sizes,
      input_split_sizes,
      get_process_group(group_name, "all_to_all_single"),
      config);
}

} // namespace

TORCH_LIBRARY(_c10d_functional, m) {
  m.def(
      "all_reduce(Tensor input, Any reduce_op, Any group_name, Dict(str, Any)? config=None) -> Tensor",
      torch::dispatch(
          c10::DispatchKey::CompositeExplicitAutograd,
          [](const at::Tensor& input,
             const c10::IValue& reduce_op,
             const c10::IValue& group,
             const c10d::OptionalCollectiveConfig& config) {
            return c10d::all_reduce(
                input,
                get_reduce_op(reduce_op, "all_reduce"),
                get_process_group(group, "all_reduce"),
                config);
          }),
      {at::Tag::pt2_compliant_tag});

  m.def(
      "all_reduce_(Tensor(a!) input, Any reduce_op, Any group_name, Dict(str, Any)? config=None) -> Tensor(a!)",
      torch::dispatch(
          c10::DispatchKey::CompositeExplicitAutograd,
          [](at::Tensor& input,
             const c10::IValue& reduce_op,
             const c10::IValue& group,
             const c10d::OptionalCollectiveConfig& config) -> at::Tensor& {
            return c10d::all_reduce_(
                input,
                get_reduce_op(reduce_op, "all_reduce_"),
                get_process_group(group, "all_reduce_"),
                config);
          }),
      {at::Tag::pt2_compliant_tag});

  m.def(
      "all_reduce_coalesced(Tensor[] inputs, Any reduce_op, Any group_name, Dict(str, Any)? config=None) -> Tensor[]",
      torch::dispatch(
          c10::DispatchKey::CompositeExplicitAutograd,
          [](std::vector<at::Tensor> inputs,
             const c10::IValue& reduce_op,
             const c10::IValue& group,
             const c10d::OptionalCollectiveConfig& config) {
            return c10d::all_reduce_coalesced(
                inputs,
                get_reduce_op(reduce_op, "all_reduce_coalesced"),
                get_process_group(group, "all_reduce_coalesced"),
                config);
          }),
      {at::Tag::pt2_compliant_tag});

  m.def(
      "all_reduce_coalesced_(Tensor[](a!) inputs, Any reduce_op, Any group_name, Dict(str, Any)? config=None) -> Tensor[](a!)",
      torch::dispatch(
          c10::DispatchKey::CompositeExplicitAutograd,
          [](std::vector<at::Tensor> inputs,
             const c10::IValue& reduce_op,
             const c10::IValue& group,
             const c10d::OptionalCollectiveConfig& config) {
            return c10d::all_reduce_coalesced_(
                inputs,
                get_reduce_op(reduce_op, "all_reduce_coalesced_"),
                get_process_group(group, "all_reduce_coalesced_"),
                config);
          }),
      {at::Tag::pt2_compliant_tag});

  m.def(
      "all_gather_into_tensor_out(Tensor input, int group_size, Any group_name, Dict(str, Any)? config=None, *, Tensor(a!) out) -> Tensor(a!)",
      torch::dispatch(
          c10::DispatchKey::CompositeExplicitAutograd,
          [](at::Tensor& input,
             int64_t group_size,
             const c10::IValue& group,
             const c10d::OptionalCollectiveConfig& config,
             at::Tensor& output) -> at::Tensor& {
            return c10d::all_gather_into_tensor_out(
                input,
                group_size,
                get_process_group(group, "all_gather_into_tensor_out"),
                output,
                config);
          }),
      {at::Tag::pt2_compliant_tag,
       at::Tag::needs_contiguous_strides,
       at::Tag::out});

  m.def(
      "all_gather_into_tensor(Tensor input, int group_size, Any group_name, Dict(str, Any)? config=None) -> Tensor",
      torch::dispatch(
          c10::DispatchKey::CompositeExplicitAutograd,
          [](const at::Tensor& input,
             int64_t group_size,
             const c10::IValue& group,
             const c10d::OptionalCollectiveConfig& config) {
            return c10d::all_gather_into_tensor(
                input,
                group_size,
                get_process_group(group, "all_gather_into_tensor"),
                config);
          }),
      {at::Tag::pt2_compliant_tag, at::Tag::needs_contiguous_strides});

  m.def(
      "all_gather_into_tensor_coalesced(Tensor[] inputs, int group_size, Any group_name, Dict(str, Any)? config=None) -> Tensor[]",
      torch::dispatch(
          c10::DispatchKey::CompositeExplicitAutograd,
          [](std::vector<at::Tensor> inputs,
             int64_t group_size,
             const c10::IValue& group,
             const c10d::OptionalCollectiveConfig& config) {
            return c10d::all_gather_into_tensor_coalesced(
                inputs,
                group_size,
                get_process_group(group, "all_gather_into_tensor_coalesced"),
                config);
          }),
      {at::Tag::pt2_compliant_tag, at::Tag::needs_contiguous_strides});

  m.def(
      "reduce_scatter_tensor(Tensor input, str reduce_op, int group_size, Any group_name, Dict(str, Any)? config=None) -> Tensor",
      torch::dispatch(
          c10::DispatchKey::CompositeExplicitAutograd,
          [](const at::Tensor& input,
             std::string reduce_op,
             int64_t group_size,
             const c10::IValue& group,
             const c10d::OptionalCollectiveConfig& config) {
            return c10d::reduce_scatter_tensor(
                input,
                std::move(reduce_op),
                group_size,
                get_process_group(group, "reduce_scatter_tensor"),
                config);
          }),
      {at::Tag::pt2_compliant_tag, at::Tag::needs_contiguous_strides});

  m.def(
      "reduce_scatter_tensor_out(Tensor input, str reduce_op, int group_size, Any group_name, *, Tensor(a!) out) -> Tensor(a!)",
      torch::dispatch(
          c10::DispatchKey::CompositeExplicitAutograd,
          [](const at::Tensor& input,
             std::string reduce_op,
             int64_t group_size,
             const c10::IValue& group,
             at::Tensor& output) {
            return c10d::reduce_scatter_tensor_out(
                input,
                std::move(reduce_op),
                group_size,
                get_process_group(group, "reduce_scatter_tensor_out"),
                output);
          }),
      {at::Tag::pt2_compliant_tag,
       at::Tag::needs_contiguous_strides,
       at::Tag::out});

  m.def(
      "reduce_scatter_tensor_coalesced(Tensor[] inputs, str reduce_op, int group_size, Any group_name, Dict(str, Any)? config=None) -> Tensor[]",
      torch::dispatch(
          c10::DispatchKey::CompositeExplicitAutograd,
          [](std::vector<at::Tensor> inputs,
             std::string reduce_op,
             int64_t group_size,
             const c10::IValue& group,
             const c10d::OptionalCollectiveConfig& config) {
            return c10d::reduce_scatter_tensor_coalesced(
                inputs,
                std::move(reduce_op),
                group_size,
                get_process_group(group, "reduce_scatter_tensor_coalesced"),
                config);
          }),
      {at::Tag::pt2_compliant_tag, at::Tag::needs_contiguous_strides});

  m.def(
      "all_to_all_single("
      "Tensor input, "
      "SymInt[] output_split_sizes, "
      "SymInt[] input_split_sizes, "
      "Any group_name, Dict(str, Any)? config=None) -> Tensor",
      torch::dispatch(
          c10::DispatchKey::CompositeExplicitAutograd,
          all_to_all_single_dispatch),
      {at::Tag::pt2_compliant_tag, at::Tag::needs_contiguous_strides});

  m.def(
      "broadcast(Tensor input, int src, Any group_name) -> Tensor",
      torch::dispatch(
          c10::DispatchKey::CompositeExplicitAutograd,
          [](const at::Tensor& input, int64_t src, const c10::IValue& group) {
            return c10d::broadcast(
                input, src, get_process_group(group, "broadcast"));
          }),
      {at::Tag::pt2_compliant_tag});

  m.def(
      "broadcast_(Tensor(a!) input, int src, Any group_name) -> Tensor(a!)",
      torch::dispatch(
          c10::DispatchKey::CompositeExplicitAutograd,
          [](at::Tensor& input, int64_t src, const c10::IValue& group)
              -> at::Tensor& {
            return c10d::broadcast_(
                input, src, get_process_group(group, "broadcast_"));
          }),
      {at::Tag::pt2_compliant_tag});

  m.def(
      "reduce(Tensor input, int dst, Any reduce_op, Any group_name) -> Tensor",
      torch::dispatch(
          c10::DispatchKey::CompositeExplicitAutograd,
          [](const at::Tensor& input,
             int64_t dst,
             const c10::IValue& reduce_op,
             const c10::IValue& group) {
            return c10d::reduce(
                input,
                dst,
                get_reduce_op(reduce_op, "reduce"),
                get_process_group(group, "reduce"));
          }),
      {at::Tag::pt2_compliant_tag});

  m.def(
      "gather(Tensor input, int dst, Any group_name) -> Tensor",
      torch::dispatch(
          c10::DispatchKey::CompositeExplicitAutograd,
          [](const at::Tensor& input, int64_t dst, const c10::IValue& group) {
            return c10d::gather(input, dst, get_process_group(group, "gather"));
          }),
      {at::Tag::pt2_compliant_tag});

  m.def(
      "scatter(Tensor input, int src, Any group_name) -> Tensor",
      torch::dispatch(
          c10::DispatchKey::CompositeExplicitAutograd,
          [](const at::Tensor& input, int64_t src, const c10::IValue& group) {
            return c10d::scatter(
                input, src, get_process_group(group, "scatter"));
          }),
      {at::Tag::pt2_compliant_tag});

  m.def(
      "wait_tensor(Tensor tensor) -> Tensor",
      torch::dispatch(
          c10::DispatchKey::CompositeExplicitAutograd, c10d::wait_tensor),
      {at::Tag::pt2_compliant_tag});

  m.def(
      "wait_tensors(Tensor[] tensors) -> Tensor[]",
      torch::dispatch(
          c10::DispatchKey::CompositeExplicitAutograd, c10d::wait_tensors),
      {at::Tag::pt2_compliant_tag});

  m.def(
      "isend(Tensor tensor, int dst, int tag, str group_name) -> Tensor",
      torch::dispatch(c10::DispatchKey::CompositeExplicitAutograd, c10d::isend),
      {at::Tag::pt2_compliant_tag});

  m.def(
      "irecv(Tensor tensor, int src, int tag, str group_name) -> Tensor",
      torch::dispatch(c10::DispatchKey::CompositeExplicitAutograd, c10d::irecv),
      {at::Tag::pt2_compliant_tag});

  m.def(
      "batch_p2p_ops(str[] op_list, int[] peer_list,"
      "int[] tag_list, Tensor[] tensors, str group_name)"
      "-> Tensor[]",
      torch::dispatch(
          c10::DispatchKey::CompositeExplicitAutograd, c10d::batch_p2p_ops),
      {at::Tag::pt2_compliant_tag});
}

namespace {
class BatchP2P : public torch::autograd::Function<BatchP2P> {
 public:
  static torch::autograd::Variable forward(
      torch::autograd::AutogradContext* ctx,
      std::vector<std::string> op_list,
      std::vector<int64_t> peer_list,
      std::vector<int64_t> tag_list,
      std::vector<at::Tensor> tensors,
      std::string group_name) {
    auto work = c10::Dispatcher::singleton()
                    .findSchemaOrThrow("_c10d_functional::batch_p2p_ops", "")
                    .typed<decltype(c10d::batch_p2p_ops)>()
                    .call(op_list, peer_list, tag_list, tensors, group_name);
    return {at::Tensor()};
  }

  static torch::autograd::variable_list backward(
      torch::autograd::AutogradContext* ctx,
      torch::autograd::variable_list& grad_out_list) {
    return {at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
  }
};
} // namespace

namespace {
class Isend : public torch::autograd::Function<Isend> {
 public:
  static torch::autograd::Variable forward(
      torch::autograd::AutogradContext* ctx,
      at::Tensor& input,
      int64_t dst,
      int64_t tag,
      std::string group_name) {
    ctx->saved_data["dst"] = dst;
    ctx->saved_data["tag"] = tag;
    ctx->saved_data["group_name"] = group_name;

    auto group = c10d::resolve_process_group(group_name);
    ctx->saved_data["src"] = group->getRank();
    auto work = c10::Dispatcher::singleton()
                    .findSchemaOrThrow("_c10d_functional::isend", "")
                    .typed<decltype(c10d::isend)>()
                    .call(input, dst, tag, group_name);
    return at::Tensor();
  }

  static torch::autograd::variable_list backward(
      torch::autograd::AutogradContext* ctx,
      torch::autograd::variable_list& grad_out_list) {
    const std::string& group_name = ctx->saved_data["group_name"].toStringRef();
    const int64_t src = ctx->saved_data["dst"].toInt();
    const int64_t tag = ctx->saved_data["tag"].toInt();

    DCHECK(grad_out_list.size() == 1);
    auto& grad_out = grad_out_list[0];
    auto out = c10::Dispatcher::singleton()
                   .findSchemaOrThrow("_c10d_functional::irecv", "")
                   .typed<decltype(c10d::irecv)>()
                   .call(grad_out, src, tag, group_name);
    return {out, at::Tensor(), at::Tensor(), at::Tensor()};
  }
};
} // namespace

namespace {
class Irecv : public torch::autograd::Function<Irecv> {
 public:
  static torch::autograd::Variable forward(
      torch::autograd::AutogradContext* ctx,
      at::Tensor& input,
      int64_t src,
      int64_t tag,
      std::string group_name) {
    ctx->saved_data["src"] = src;
    ctx->saved_data["tag"] = tag;
    ctx->saved_data["group_name"] = group_name;

    auto group = c10d::resolve_process_group(group_name);
    ctx->saved_data["my_rank"] = group->getRank();
    auto work = c10::Dispatcher::singleton()
                    .findSchemaOrThrow("_c10d_functional::irecv", "")
                    .typed<decltype(c10d::irecv)>()
                    .call(input, src, tag, group_name);
    return at::Tensor();
  }

  static torch::autograd::variable_list backward(
      torch::autograd::AutogradContext* ctx,
      torch::autograd::variable_list& grad_out_list) {
    const std::string& group_name = ctx->saved_data["group_name"].toStringRef();
    const int64_t dst = ctx->saved_data["my_rank"].toInt();
    const int64_t tag = ctx->saved_data["tag"].toInt();

    DCHECK(grad_out_list.size() == 1);
    auto& grad_out = grad_out_list[0];
    auto out = c10::Dispatcher::singleton()
                   .findSchemaOrThrow("_c10d_functional::isend", "")
                   .typed<decltype(c10d::isend)>()
                   .call(grad_out, dst, tag, group_name);
    return {out, at::Tensor(), at::Tensor(), at::Tensor()};
  }
};
} // namespace

namespace {
// DTensor related comm operations, sharing code with functional collective for
// now
at::Tensor shard_dim_alltoall(
    const at::Tensor& input,
    int64_t gather_dim,
    int64_t shard_dim,
    c10::intrusive_ptr<c10d::ProcessGroup> group) {
  auto group_size = group->getSize();
  std::vector<int64_t> input_sizes = input.sizes().vec();
  std::vector<int64_t> output_sizes = input.sizes().vec();
  if (input_sizes[shard_dim] % group_size != 0) {
    LOG(WARNING) << "The shard dimension of the shard_dim_alltoall input ("
                 << input_sizes[shard_dim]
                 << ") is not divisible by the group size (" << group_size
                 << ").";
  }
  input_sizes[shard_dim] /= group_size;
  input_sizes.insert(input_sizes.begin() + shard_dim, group_size);

  auto tensor_reshaped = input.view(input_sizes);
  auto tensor_shard_contig = tensor_reshaped.movedim(shard_dim, 0).contiguous();
  auto tensor_for_comm = input.is_complex()
      ? at::view_as_real(tensor_shard_contig)
      : tensor_shard_contig;

  auto recv_tensor = at::empty_like(tensor_for_comm);
  std::vector<int64_t> out_split_sizes;
  std::vector<int64_t> in_split_sizes;
  c10d::AllToAllOptions opts;

  auto work = group->all_to_all_single(
      recv_tensor, tensor_for_comm, out_split_sizes, in_split_sizes, opts);

  // TODO: it's tricky to get the current async behavior work for shard dim
  // alltoall so for now we just keep this comm op to be synchronous. We might
  // need to have sth similar to future callback to do the permute, contiguous
  // and view calls. We can revisit later how to support the async case with the
  // Work registry.
  work->wait();

  auto output = recv_tensor.movedim(0, gather_dim).contiguous();

  // view/reshape it back to the expected output shape
  output_sizes[shard_dim] /= group_size;
  output_sizes[gather_dim] *= group_size;
  return input.is_complex() ? at::view_as_complex(output).view(output_sizes)
                            : output.view(output_sizes);
}

} // namespace

// Backward compatibility: _c10d_functional_autograd namespace
// These ops are identical to _c10d_functional ops. Autograd is registered
// separately in Python via torch.library.register_autograd.
TORCH_LIBRARY(_c10d_functional_autograd, m) {
  m.def(
      "all_to_all_single("
      "Tensor input, "
      "SymInt[] output_split_sizes, "
      "SymInt[] input_split_sizes, "
      "Any group_name) -> Tensor",
      torch::dispatch(
          c10::DispatchKey::CompositeExplicitAutograd,
          [](const at::Tensor& input,
             c10::SymIntArrayRef output_split_sizes,
             c10::SymIntArrayRef input_split_sizes,
             const c10::IValue& group) {
            return all_to_all_single_dispatch(
                input,
                output_split_sizes,
                input_split_sizes,
                group,
                std::nullopt);
          }),
      {at::Tag::pt2_compliant_tag, at::Tag::needs_contiguous_strides});
  m.def(
      "reduce_scatter_tensor("
      "Tensor input, "
      "str reduce_op, "
      "int group_size, "
      "Any group_name) -> Tensor",
      torch::dispatch(
          c10::DispatchKey::CompositeExplicitAutograd,
          [](const at::Tensor& input,
             std::string reduce_op,
             int64_t group_size,
             const c10::IValue& group) {
            return c10d::reduce_scatter_tensor(
                input,
                std::move(reduce_op),
                group_size,
                get_process_group(group, "reduce_scatter_tensor"));
          }),
      {at::Tag::pt2_compliant_tag, at::Tag::needs_contiguous_strides});
  m.def(
      "all_gather_into_tensor("
      "Tensor input, "
      "int group_size, "
      "Any group_name) -> Tensor",
      torch::dispatch(
          c10::DispatchKey::CompositeExplicitAutograd,
          [](const at::Tensor& input,
             int64_t group_size,
             const c10::IValue& group) {
            return c10d::all_gather_into_tensor(
                input,
                group_size,
                get_process_group(group, "all_gather_into_tensor"));
          }),
      {at::Tag::pt2_compliant_tag, at::Tag::needs_contiguous_strides});
}

// DTensor comm op registry
TORCH_LIBRARY(_dtensor, m) {
  m.def(
      "shard_dim_alltoall(Tensor input, int gather_dim, int shard_dim, Any group_name) -> Tensor",
      torch::dispatch(
          c10::DispatchKey::CompositeExplicitAutograd,
          [](const at::Tensor& input,
             int64_t gather_dim,
             int64_t shard_dim,
             const c10::IValue& group) {
            return shard_dim_alltoall(
                input,
                gather_dim,
                shard_dim,
                get_process_group(group, "shard_dim_alltoall"));
          }),
      {at::Tag::pt2_compliant_tag});
}
