/******************************************************************************
 * Copyright (c) 2024, Tri Dao.
 ******************************************************************************/

#include <ATen/native/transformers/hip/flash_attn/flash_common_hip.hpp>
#include <c10/hip/HIPException.h>
#include <fmha_fwd.hpp>
#include <mask.hpp>

#if defined(FBCODE_CAFFE2)
#include <c10/core/InferenceMode.h>
#include <c10/util/env.h>
#endif

namespace pytorch_flash {

// SFINAE trait to detect block-scale quantization fields in fmha_fwd_args.
// Newer versions of composable_kernel add these fields; older versions don't.
// This lets the PyTorch integration layer work with either version.
template <typename T, typename = void>
struct has_fmha_block_scale_fields : std::false_type {};

template <typename T>
struct has_fmha_block_scale_fields<T,
    std::void_t<decltype(std::declval<T&>().block_scale_size_q)>> : std::true_type {};

template <typename Args>
void set_fmha_fwd_block_scale_fields([[maybe_unused]] Args& args) {
    if constexpr (has_fmha_block_scale_fields<Args>::value) {
        args.block_scale_seqstart_q_ptr = nullptr;
        args.block_scale_seqstart_k_ptr = nullptr;
        args.nhead_stride_q_descale = 0;
        args.nhead_stride_k_descale = 0;
        args.nhead_stride_v_descale = 0;
        args.batch_stride_q_descale = 0;
        args.batch_stride_k_descale = 0;
        args.batch_stride_v_descale = 0;
        args.block_scale_size_q = 0;
        args.block_scale_size_kv = 0;
    }
}

fmha_fwd_traits get_ck_fmha_varlen_fwd_traits(const mask_info &mask,
                                              std::string dtype,
                                              int head_size,
                                              bool has_dropout,
                                              bool has_lse,
                                              bool enable_bias)
{
    return fmha_fwd_traits{head_size,
                           head_size,
                           dtype,
                           true, // is_group_mode
                           true, // is_v_rowmajor
                           false, // has_logits_soft_cap
                           mask.type,
                           enable_bias ? bias_enum::elementwise_bias : bias_enum::no_bias,
                           has_lse,
                           has_dropout,
                           quant_scale_enum::no_scale};
}

fmha_fwd_args get_ck_fmha_varlen_fwd_args(bool has_lse,
                                          bool has_dropout_randval,
                                          const mask_info &mask,
                                          // sizes
                                          const int b,
                                          const int max_seqlen_q,
                                          const int h,
                                          const int h_k,
                                          const int d,
                                          // device pointers
                                          const at::Tensor q,
                                          const at::Tensor k,
                                          const at::Tensor v,
                                          const at::Tensor seqlens_q,
                                          const at::Tensor seqlens_k,
                                          const std::optional<at::Tensor> &seqused_k,
                                          std::optional<at::Tensor> &attn_bias_,
                                          at::Tensor out,
                                          at::Tensor softmax_lse,
                                          at::Tensor dropout_randval,
                                          float softmax_scale,
                                          float p_dropout,
                                          std::pair<uint64_t*, uint64_t*> drop_seed_offset)
{
    // q: (total_q, nheads, d)
    // k: (total_k, nheads_k, d)
    // v: (total_k, nheads_k, d)
    // o: (total_q, nheads, d)

    // attn_bias :(batch, nheads, max_seqlen_q, max_seqlen_k)
    // lse: (batch, nheads, max_seqlen_q)
    // randval: (nheads, total_q, max_seqlen_k), unpacked to 4-D before it is returned

    ck_tile::index_t total_q = q.size(0);
    ck_tile::index_t total_k = k.size(0);

    ck_tile::index_t stride_q = q.stride(0);
    ck_tile::index_t stride_k = k.stride(0);
    ck_tile::index_t stride_v = v.stride(0);
    ck_tile::index_t stride_o = out.stride(0);
    ck_tile::index_t stride_randval = has_dropout_randval ? dropout_randval.stride(1) : 0;

    ck_tile::index_t nhead_stride_q = q.stride(1);
    ck_tile::index_t nhead_stride_k = k.stride(1);
    ck_tile::index_t nhead_stride_v = v.stride(1);
    ck_tile::index_t nhead_stride_o = out.stride(1);
    ck_tile::index_t nhead_stride_lse = has_lse ? softmax_lse.stride(0) : 0;
    ck_tile::index_t nhead_stride_randval = has_dropout_randval ? dropout_randval.stride(0) : 0;

    ck_tile::index_t batch_stride_q = 0;
    ck_tile::index_t batch_stride_k = 0;
    ck_tile::index_t batch_stride_v = 0;
    ck_tile::index_t batch_stride_o = 0;

    ck_tile::index_t batch_stride_lse = 0;
    ck_tile::index_t batch_stride_randval = 0;

    void *attn_bias_ptr = nullptr;
    ck_tile::index_t stride_attn_bias = 0;

    if (attn_bias_.has_value()) {
        auto a_b = attn_bias_.value();
        CHECK_DEVICE(a_b);
        TORCH_CHECK(a_b.stride(-1) == 1, "ALiBi slopes tensor must have contiguous last dimension");
        //TORCH_CHECK(alibi_slopes.sizes() == at::IntArrayRef({h}) || alibi_slopes.sizes() == at::IntArrayRef({b, h}));
        attn_bias_ptr = a_b.data_ptr();
        //stride_attn_bias = alibi_slopes.dim() == 2 ? alibi_slopes.stride(0) : 0;
        stride_attn_bias = a_b.stride(0);
    }

    fmha_fwd_args args{};
    args.q_ptr = q.data_ptr();
    args.k_ptr = k.data_ptr();
    args.v_ptr = v.data_ptr();
    args.bias_ptr = attn_bias_ptr;
    args.q_descale_ptr = nullptr;
    args.k_descale_ptr = nullptr;
    args.v_descale_ptr = nullptr;
    args.rand_val_ptr = has_dropout_randval ? dropout_randval.data_ptr() : nullptr;
    args.lse_ptr = has_lse ? softmax_lse.data_ptr() : nullptr;
    args.o_ptr = out.data_ptr();
    args.seqstart_q_ptr = seqlens_q.data_ptr();
    args.seqstart_k_ptr = seqlens_k.data_ptr();
    args.seqlen_k_ptr = seqused_k.has_value() ? seqused_k->data_ptr() : nullptr;
    args.sink_ptr = nullptr;
    args.seqlen_q = total_q;
    args.seqlen_k = total_k;
    args.batch = b;
    args.max_seqlen_q = max_seqlen_q;
    args.hdim_q = d;
    args.hdim_v = d;
    args.nhead_q = h;
    args.nhead_k = h_k;
    args.scale_s = softmax_scale;
    args.logits_soft_cap = 0.0f;
    args.stride_q = stride_q;
    args.stride_k = stride_k;
    args.stride_v = stride_v;
    args.stride_bias = stride_attn_bias;
    args.stride_randval = stride_randval;
    args.stride_o = stride_o;
    args.nhead_stride_q = nhead_stride_q;
    args.nhead_stride_k = nhead_stride_k;
    args.nhead_stride_v = nhead_stride_v;
    args.nhead_stride_bias = 0;
    args.nhead_stride_randval = nhead_stride_randval;
    args.nhead_stride_lse = nhead_stride_lse;
    args.nhead_stride_o = nhead_stride_o;
    args.batch_stride_q = batch_stride_q;
    args.batch_stride_k = batch_stride_k;
    args.batch_stride_v = batch_stride_v;
    args.batch_stride_bias = 0;
    args.batch_stride_randval = batch_stride_randval;
    args.batch_stride_lse = batch_stride_lse;
    args.batch_stride_o = batch_stride_o;
    args.window_size_left = mask.left;
    args.window_size_right = mask.right;
    args.sink_size = 0;
    args.mask_type = static_cast<ck_tile::index_t>(mask.type);
    args.min_seqlen_q = -1;
    args.p_drop = p_dropout;
    args.s_randval = has_dropout_randval;
    args.drop_seed_offset = drop_seed_offset;
    set_fmha_fwd_block_scale_fields(args);
    return args;
}

// The CK group-mode kernel writes the dropout randval of sequence i, head h at
// rows cu_seqlens_q[i] .. cu_seqlens_q[i+1] of the packed
// {num_heads, total_q, max_seqlen_k} buffer, columns 0 .. len_k_i (seqused_k[i]
// if given, else the cu_seqlens_k difference); the rest of each row is not
// written. Return it the way the dense CK path and the other varlen backends do,
// {batch_size, num_heads, max_seqlen_q, max_seqlen_k}, zero outside each
// sequence. The gather is indexed by output position, so the result only takes
// rows inside a sequence; rows of q past cu_seqlens_q[-1] belong to none and are
// never indexed (padding positions read row 0 and are zeroed). Device-side with
// no host sync, so it also works under CUDA graph capture; debug path only.
static at::Tensor unpack_varlen_dropout_randval(const at::Tensor& packed,
                                                const at::Tensor& cu_seqlens_q,
                                                const at::Tensor& cu_seqlens_k,
                                                const std::optional<at::Tensor>& seqused_k,
                                                int64_t batch_size,
                                                int64_t max_seqlen_q) {
    const int64_t num_heads = packed.size(0);
    const int64_t max_seqlen_k = packed.size(2);
    if (batch_size == 0 || max_seqlen_q == 0 || packed.size(1) == 0 || max_seqlen_k == 0) {
        return at::zeros({batch_size, num_heads, max_seqlen_q, max_seqlen_k}, packed.options());
    }
    const auto cu_q = cu_seqlens_q.to(at::kLong);
    const auto cu_k = cu_seqlens_k.to(at::kLong);
    const auto start_q = cu_q.slice(0, 0, -1);
    const auto len_q = cu_q.slice(0, 1).sub(start_q);
    const auto len_k = seqused_k.has_value() ? seqused_k->to(at::kLong)
                                             : cu_k.slice(0, 1).sub(cu_k.slice(0, 0, -1));
    const auto i = at::arange(max_seqlen_q, cu_q.options());
    const auto j = at::arange(max_seqlen_k, cu_q.options());
    const auto row_valid = i.unsqueeze(0).lt(len_q.unsqueeze(1));  // {batch_size, max_seqlen_q}
    const auto col_valid = j.unsqueeze(0).lt(len_k.unsqueeze(1));  // {batch_size, max_seqlen_k}
    // Packed row of (sequence b, query i); padding positions use row 0 and are zeroed below.
    const auto src_row = start_q.unsqueeze(1).add(i.unsqueeze(0)).masked_fill(row_valid.logical_not(), 0);
    const auto valid = row_valid.unsqueeze(2).logical_and(col_valid.unsqueeze(1)).unsqueeze(1);
    return packed.index_select(1, src_row.flatten())
        .view({num_heads, batch_size, max_seqlen_q, max_seqlen_k})
        .permute({1, 0, 2, 3})
        .masked_fill(valid.logical_not(), 0)
        .contiguous();
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
mha_varlen_fwd_ck(const at::Tensor &q,                   // total_q x num_heads x head_size, total_q := \sum_{i=0}^{b} s_i
                  const at::Tensor &k,             // total_k x num_heads_k x head_size, total_k := \sum_{i=0}^{b} s_i or num_blocks x page_block_size x num_heads_k x head_size if there's a block_table.
                  const at::Tensor &v,             // total_k x num_heads_k x head_size, total_k := \sum_{i=0}^{b} s_i or num_blocks x page_block_size x num_heads_k x head_size if there's a block_table.
                  std::optional<at::Tensor> &out_, // total_q x num_heads x head_size, total_k := \sum_{i=0}^{b} s_i
                  const at::Tensor &cu_seqlens_q,  // b+1
                  const at::Tensor &cu_seqlens_k,  // b+1
                  std::optional<at::Tensor> &seqused_k,
                  int max_seqlen_q,
                  const int max_seqlen_k,
                  const float p_dropout,
                  const float softmax_scale,
                  const bool zero_tensors,
                  bool is_causal,
                  int window_size_left,
                  int window_size_right,
                  const bool return_dropout_randval,
                  std::optional<at::Generator> gen_,
                  const std::optional<at::Tensor>& attn_bias_)
{
    auto q_dtype = q.dtype();
    TORCH_CHECK(q_dtype == at::kHalf || q_dtype == at::kBFloat16,
                "FlashAttention only support fp16 and bf16 data type");

    TORCH_CHECK(k.dtype() == q_dtype, "query and key must have the same dtype");
    TORCH_CHECK(v.dtype() == q_dtype, "query and value must have the same dtype");
    TORCH_CHECK(cu_seqlens_q.dtype() == at::kInt, "cu_seqlens_q must have dtype int32");
    TORCH_CHECK(cu_seqlens_k.dtype() == at::kInt, "cu_seqlens_k must have dtype int32");

    std::string q_dtype_str = q_dtype == at::kHalf ? "fp16" : "bf16";

    CHECK_DEVICE(q); CHECK_DEVICE(k); CHECK_DEVICE(v);
    CHECK_DEVICE(cu_seqlens_q);
    CHECK_DEVICE(cu_seqlens_k);

    // TODO - Support paged_KV
    // const bool paged_KV = block_table_.has_value();
    // TORCH_CHECK(!paged_KV, "CK does not support paged_KV yet");

    TORCH_CHECK(q.stride(-1) == 1, "Input tensor must have contiguous last dimension");
    TORCH_CHECK(k.stride(-1) == 1, "Input tensor must have contiguous last dimension");
    TORCH_CHECK(v.stride(-1) == 1, "Input tensor must have contiguous last dimension");
    CHECK_CONTIGUOUS(cu_seqlens_q);
    CHECK_CONTIGUOUS(cu_seqlens_k);

    const auto sizes = q.sizes();

    const int batch_size = cu_seqlens_q.numel() - 1;
    int num_heads = sizes[1];
    const int head_size_og = sizes[2];
    const int num_heads_k = k.size(1);

    const int max_num_blocks_per_seq = 0;
    const int num_blocks = 0;

    if (max_seqlen_q == 1 && !attn_bias_.has_value()) { is_causal = false; }  // causal=true is the same as causal=false in this case

    // TODO
    // Faster to transpose q from (b, 1, (nheads_kv ngroups), d) to (b, ngroups, nheads_kv, d) in this case
    // H/t Daniel Haziza

    const int total_q = q.size(0);
    const int total_k = k.size(0);

    // batch_size is cu_seqlens_q.numel() - 1, so an empty cu_seqlens makes it negative.
    TORCH_CHECK(batch_size >= 0, "cu_seqlens_q must have at least one element");
    TORCH_CHECK(head_size_og <= 256, "CK only supports head dimension at most 256");
    TORCH_CHECK(num_heads % num_heads_k == 0, "Number of heads in key/value must divide number of heads in query");

    if (window_size_left >= max_seqlen_k) { window_size_left = -1; }
    if (window_size_right >= max_seqlen_k) { window_size_right = -1; }

    mask_info mask;

    if (is_causal) {
        // Causal is the special case where window_size_right == 0 and window_size_left < 0.
        window_size_right = 0;
        std::string mask_identify = "b:" + std::to_string(window_size_left) + "," + "0";
        mask = mask_info::decode(mask_identify, max_seqlen_q, max_seqlen_k); // casual
    }
    else if (window_size_left == -1 && window_size_right == -1) {
        mask = mask_info::decode("0", max_seqlen_q, max_seqlen_k); // no mask
    }
    else {
        // Local is the more general case where window_size_right >= 0 or window_size_left >= 0.
        std::string mask_identify = "b:" + std::to_string(window_size_left) + "," + std::to_string(window_size_right);
        mask = mask_info::decode(mask_identify, max_seqlen_q, max_seqlen_k); // local
    }

    CHECK_SHAPE(q, total_q, num_heads, head_size_og);
    CHECK_SHAPE(k, total_k, num_heads_k, head_size_og);
    CHECK_SHAPE(v, total_k, num_heads_k, head_size_og);
    CHECK_SHAPE(cu_seqlens_q, batch_size + 1);
    CHECK_SHAPE(cu_seqlens_k, batch_size + 1);
    if (seqused_k.has_value()) {
        const auto& seqused = seqused_k.value();
        TORCH_CHECK(seqused.dtype() == at::kInt, "seqused_k must have dtype int32");
        CHECK_DEVICE(seqused);
        CHECK_CONTIGUOUS(seqused);
        CHECK_SHAPE(seqused, batch_size);
    }

    at::Tensor q_padded, k_padded, v_padded;
    if (head_size_og % 8 != 0) {
        q_padded = at::pad(q, {0, 8 - head_size_og % 8});
        k_padded = at::pad(k, {0, 8 - head_size_og % 8});
        v_padded = at::pad(v, {0, 8 - head_size_og % 8});
    }
    else {
        q_padded = q;
        k_padded = k;
        v_padded = v;
    }

    at::Tensor out;
    if (out_.has_value()) {
        out = out_.value();
        TORCH_CHECK(out.dtype() == q_dtype, "Output must have the same dtype as inputs");
        CHECK_DEVICE(out);
        TORCH_CHECK(out.stride(-1) == 1, "Output tensor must have contiguous last dimension");
        CHECK_SHAPE(out, total_q, num_heads, head_size_og);

        if (head_size_og % 8 != 0) { out = at::empty_like(q_padded); }
    }
    else {
        out = at::empty_like(q_padded);
    }

    auto round_multiple = [](int x, int m) { return (x + m - 1) / m * m; };
    const int head_size_8x = round_multiple(head_size_og, 8);

    // Otherwise the kernel will be launched from cuda:0 device
    at::cuda::CUDAGuard device_guard{q.get_device()};

    auto opts = q.options();
    bool has_lse = true;
#if defined(FBCODE_CAFFE2)
    // Only fbcode builds generate CK forward instances without LSE. There,
    // TORCH_ROCM_FA_COMPUTE_LSE=0 skips the softmax LSE in this varlen forward under
    // InferenceMode, where no backward pass can need it, and returns it as
    // {num_heads, 0} rather than the meta shape. It applies to the whole process, so
    // only set it when nothing in the process reads the LSE.
    static const bool lse_opt_out =
        c10::utils::check_env("TORCH_ROCM_FA_COMPUTE_LSE") == false;
    if (lse_opt_out && c10::InferenceMode::is_enabled()) {
        has_lse = false;
        TORCH_WARN_ONCE(
            "TORCH_ROCM_FA_COMPUTE_LSE=0: CK varlen flash attention skips the softmax LSE "
            "under InferenceMode and returns it with shape (num_heads, 0).");
    }
#endif
    bool has_dropout = p_dropout > 0.0f;

    at::Tensor softmax_lse;
    softmax_lse = at::empty({num_heads, has_lse ? total_q : 0}, opts.dtype(at::kFloat));

    at::Tensor p;
    if (return_dropout_randval) {
        TORCH_CHECK(has_dropout, "return_dropout_randval require p_dropout > 0");
        p = at::empty({num_heads, total_q, max_seqlen_k}, opts.dtype(at::kByte));
    }

    if (zero_tensors)
    {
        out.zero_();
        softmax_lse.fill_(-std::numeric_limits<float>::infinity());
        if (return_dropout_randval) {p.zero_();}
    }

    int64_t counter_offset = batch_size * num_heads * ck_tile::get_warp_size();
    // seed_t/offset_t are the philox seed/offset CK reads on the device, filled on the
    // stream from the generator's PhiloxCudaState (device pointers during CUDA graph
    // capture). They are returned so that mha_varlen_bwd_ck regenerates the same
    // dropout mask, as separate int64 allocations (like the other backends' seed/offset)
    // because each output of this op must own its storage; CK reads the bits as uint64.
    at::Tensor seed_t, offset_t;
    std::pair<uint64_t*, uint64_t*> drop_seed_offset = {nullptr, nullptr};
    if (has_dropout) {
        seed_t = at::empty({}, opts.dtype(at::kLong));
        offset_t = at::empty({}, opts.dtype(at::kLong));
        drop_seed_offset = {reinterpret_cast<uint64_t*>(seed_t.data_ptr<int64_t>()),
                            reinterpret_cast<uint64_t*>(offset_t.data_ptr<int64_t>())};
    } else {
        seed_t = at::empty({}, at::dtype(at::kLong).device(at::kCUDA));
        offset_t = at::empty({}, at::dtype(at::kLong).device(at::kCUDA));
    }

    if (p_dropout > 0.0)  {
        auto gen = at::get_generator_or_default<at::CUDAGeneratorImpl>(
            gen_, at::cuda::detail::getDefaultCUDAGenerator());
        // See Note [Acquire lock when using random generators]
        std::lock_guard<std::mutex> lock(gen->mutex_);
        auto philox_args = gen->philox_cuda_state(counter_offset);
        hipLaunchKernelGGL(
            flash::ParsePhiloxCudaState, dim3(1), dim3(1), 0, at::cuda::getCurrentCUDAStream(),
            philox_args, drop_seed_offset.first, drop_seed_offset.second);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // remove const from attn_bias_
    std::optional<at::Tensor> attn_bias;
    if( attn_bias_.has_value())
    {
      attn_bias = attn_bias_;
    }


    // An empty batch or key sequence has no work: the tensors allocated above are
    // already the correct empty result, so skip the launch rather than reject it.
    if (batch_size > 0 && max_seqlen_k > 0) {
        auto stream = at::cuda::getCurrentCUDAStream().stream();
        ck_tile::stream_config stream_config{stream};

        auto traits =
            get_ck_fmha_varlen_fwd_traits(mask, q_dtype_str, head_size_8x, has_dropout, has_lse, attn_bias_.has_value());

        auto args =
            get_ck_fmha_varlen_fwd_args(
                has_lse,
                return_dropout_randval,
                mask,
                batch_size,
                max_seqlen_q,
                num_heads,
                num_heads_k,
                head_size_8x,
                q_padded,
                k_padded,
                v_padded,
                cu_seqlens_q,
                cu_seqlens_k,
                seqused_k,
                attn_bias,
                out,
                softmax_lse,
                p,
                softmax_scale,
                p_dropout,
                drop_seed_offset);
        float t = fmha_fwd(traits, args, stream_config);
        TORCH_CHECK(t >= 0, "invalid argument for fmha_fwd");
    }
    else {
        // No kernel ran. Both are empty when batch_size == 0; when only max_seqlen_k is 0
        // they are not, and attention over no keys is defined as zeros with an lse of inf.
        out.zero_();
        softmax_lse.fill_(std::numeric_limits<float>::infinity());
    }

    at::Tensor out_padded = out;
    if (head_size_og % 8 != 0) {
        out = out.index({"...", at::indexing::Slice(at::indexing::None, head_size_og)});
        if (out_.has_value()) { out_.value().copy_(out); }
    }

    if (return_dropout_randval) {
        p = unpack_varlen_dropout_randval(p, cu_seqlens_q, cu_seqlens_k, seqused_k, batch_size, max_seqlen_q);
    }

    return {out, q_padded, k_padded, v_padded, softmax_lse, seed_t, offset_t, p};
}
}
