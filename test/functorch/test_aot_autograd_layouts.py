# Owner(s): ["oncall: pt2"]

from types import SimpleNamespace

import torch
import torch.fx as fx
from torch._dynamo.backends.common import aot_autograd
from torch._functorch import config as functorch_config
from torch._functorch._aot_autograd.descriptors import (
    DummyAOTOutput,
    ForwardTokenAOTOutput,
    InputMutationAOTOutput,
    IntermediateBaseAOTOutput,
    MetadataMutationAOTOutput,
    PhiloxUpdatedForwardOffsetAOTOutput,
    PlainAOTInput,
    PlainAOTOutput,
    SavedForBackwardsAOTOutput,
    SavedForBackwardsNoVcCheckAOTOutput,
    SubclassGetAttrAOTOutput,
)
from torch._functorch._aot_autograd.graph_compile import (
    _debug_validate_fw_output_descriptors,
)
from torch._functorch._aot_autograd.layouts import (
    BackwardInputLayout,
    BackwardOutputLayout,
    bw_out_trailing_counts,
    BwIn,
    BwOut,
    compiled_bw_in_layout,
    compiled_bw_out_layout,
    compiled_fw_in_layout,
    compiled_fw_out_layout,
    ForwardInputLayout,
    ForwardOutputLayout,
    FwIn,
    FwOut,
    raw_returns_layout,
    runtime_fw_out_layout,
    SegmentLayout,
    SegmentSlice,
)
from torch._functorch._aot_autograd.schemas import (
    InputAliasInfo,
    MutationType,
    OutputAliasInfo,
    OutputType,
    PlainTensorMeta,
    SubclassCreationMeta,
    SubclassMeta,
    ViewAndMutationMeta,
)
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    skipIfTorchDynamo,
    TestCase,
)
from torch.testing._internal.two_tensor import TwoTensor


def _make_input_info(
    mutation_type: MutationType = MutationType.NOT_MUTATED,
    requires_grad: bool = False,
) -> InputAliasInfo:
    return InputAliasInfo(
        is_leaf=True,
        mutates_data=mutation_type != MutationType.NOT_MUTATED,
        mutates_metadata=False,
        mutations_hidden_from_autograd=False,
        mutations_under_no_grad_or_inference_mode=False,
        mutation_inductor_storage_resize=False,
        mutates_storage_metadata=False,
        mutation_is_shallow_copy_data=False,
        requires_grad=requires_grad,
        keep_input_mutations=False,
    )


def _make_output_info() -> OutputAliasInfo:
    return OutputAliasInfo(
        output_type=OutputType.non_alias,
        raw_type=torch.Tensor,
        base_idx=None,
        dynamic_dims=set(),
        requires_grad=True,
        requires_grad_for_backward=True,
    )


def _make_meta(
    *,
    num_inputs: int = 2,
    num_mutated: int = 1,
    num_outputs: int = 2,
    num_intermediate_bases: int = 1,
    num_tangents: int = 2,
    num_tokens: int = 0,
    num_backward_tokens: int = 0,
    num_graphsafe_rng_states: int = 0,
    is_rng_op_functionalized: bool = False,
    saved_counts: tuple[int, int, int, int] | None = (2, 1, 1, 3),
    subclass_inp_meta: list | None = None,
    subclass_fw_graph_out_meta: list | None = None,
    subclass_tangent_meta: list | None = None,
) -> ViewAndMutationMeta:
    input_info = [
        _make_input_info(
            MutationType.MUTATED_OUT_GRAPH
            if i < num_mutated
            else MutationType.NOT_MUTATED,
            requires_grad=True,
        )
        for i in range(num_inputs)
    ]
    output_info = [_make_output_info() for _ in range(num_outputs)]
    traced_tangents = [torch.empty(2) for _ in range(num_tangents)]
    meta = ViewAndMutationMeta(
        input_info=input_info,
        output_info=output_info,
        num_intermediate_bases=num_intermediate_bases,
        keep_input_mutations=False,
        traced_tangents=traced_tangents,
        traced_tangents_descs=[],
        subclass_inp_meta=subclass_inp_meta if subclass_inp_meta is not None else [],
        subclass_fw_graph_out_meta=(
            subclass_fw_graph_out_meta if subclass_fw_graph_out_meta is not None else []
        ),
        subclass_tangent_meta=(
            subclass_tangent_meta if subclass_tangent_meta is not None else []
        ),
        tokens={object(): torch.empty(0) for _ in range(num_tokens)},
        num_backward_tokens=num_backward_tokens,
        num_graphsafe_rng_states=num_graphsafe_rng_states,
    )
    meta.is_rng_op_functionalized = is_rng_op_functionalized
    meta.num_outputs_rng_offset = 1 if is_rng_op_functionalized else 0
    meta.num_forward = meta.num_forward_returns + meta.num_outputs_rng_offset
    if saved_counts is not None:
        vc, no_vc, opaque, symints = saved_counts
        meta.saved_tensor_is_graph_input = [False] * (vc + no_vc)
        meta.num_tensors_saved_with_no_vc_check = no_vc
        meta.num_opaque_objects_saved_for_bw = opaque
        meta.num_symints_saved_for_bw = symints
    return meta


def _make_subclass_creation_meta(
    flat_tensor_start_idx: int,
    arg_count: int,
    original_subclass: torch.Tensor | None = None,
) -> SubclassCreationMeta:
    return SubclassCreationMeta(
        flat_tensor_start_idx=flat_tensor_start_idx,
        arg_count=arg_count,
        included_subclass_symints=False,
        attrs={},
        outer_size=(2, 2),
        outer_stride=(2, 1),
        meta=None,
        original_subclass=original_subclass,
    )


class TestAOTAutogradLayouts(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_boundary_enums_do_not_collide(self):
        self.assertNotEqual(FwIn.FW_TOKENS, FwOut.FW_TOKENS)
        self.assertNotEqual(FwIn.GRAPHSAFE_RNG, BwIn.GRAPHSAFE_RNG)
        self.assertNotEqual(FwIn.RNG_SEED_OFFSET, BwIn.RNG_SEED_OFFSET)
        self.assertNotEqual(FwIn.PRIMALS, "primals")
        self.assertNotEqual(FwOut.RNG_OFFSET, BwOut.RNG_OFFSET)
        self.assertNotEqual(FwOut.SAVED_SYMINTS, BwIn.SAVED_SYMINTS)
        self.assertNotEqual(FwOut.SAVED_TENSORS_VC, BwIn.SAVED_TENSORS_VC)
        self.assertNotEqual(BwIn.BW_TOKENS, BwOut.BW_TOKENS)
        self.assertNotEqual(FwOut.RNG_OFFSET, "rng_offset")

    def test_segment_slice_value_semantics_and_indexing(self):
        s = SegmentSlice((FwOut.USER_OUTPUTS,), start=4, stop=6)
        self.assertEqual(
            (s.name, s.slice, s.slice_src, len(s), bool(s), list(s.indices())),
            ("user_outputs", slice(4, 6), "4:6", 2, True, [4, 5]),
        )
        self.assertEqual((s.index(0), s.index(1)), (4, 5))
        for bad_idx in (-1, 2):
            self.assertRaises(IndexError, s.index, bad_idx)

        empty = SegmentSlice((FwOut.INTERMEDIATE_BASES,), start=6, stop=6)
        self.assertEqual(
            (len(empty), bool(empty), list(empty.indices())), (0, False, [])
        )
        self.assertRaises(IndexError, empty.index, 0)

        self.assertEqual(s, SegmentSlice((FwOut.USER_OUTPUTS,), 4, 6))
        self.assertEqual(hash(s), hash(SegmentSlice((FwOut.USER_OUTPUTS,), 4, 6)))
        self.assertNotEqual(s, SegmentSlice((BwIn.TANGENTS,), 4, 6))

        for bad_args in (
            ((), 0, 0),
            ((FwOut.USER_OUTPUTS,), -1, 1),
            ((FwOut.USER_OUTPUTS,), 3, 2),
        ):
            self.assertRaises(ValueError, SegmentSlice, *bad_args)

    def test_layout_construction_validation(self):
        self.assertRaises(TypeError, SegmentLayout, [(FwOut.USER_OUTPUTS, 1)])
        for bad_segs in (
            [(FwOut.USER_OUTPUTS, 1), (FwOut.MUTATED_INPUTS, 1)],  # out of order
            [(FwOut.USER_OUTPUTS, 1), (FwOut.USER_OUTPUTS, 0)],  # duplicate
            [(FwOut.USER_OUTPUTS, -1)],  # negative
            [(FwOut.USER_OUTPUTS, True)],  # bool
        ):
            self.assertRaises(ValueError, ForwardOutputLayout, bad_segs)
        self.assertRaises(TypeError, ForwardOutputLayout, [(BwIn.TANGENTS, 1)])

    def test_membership_lookup_and_error_types(self):
        layout = ForwardOutputLayout(
            [
                (FwOut.MUTATED_INPUTS, 0),
                (FwOut.USER_OUTPUTS, 2),
                (FwOut.INTERMEDIATE_BASES, 1),
            ]
        )
        self.assertIn(FwOut.MUTATED_INPUTS, layout)
        self.assertFalse(bool(layout.mutated_inputs()))
        self.assertIn(FwOut.USER_OUTPUTS, layout)
        self.assertTrue(bool(layout.user_outputs()))
        for absent in (FwOut.SAVED_SYMINTS, BwIn.SAVED_SYMINTS, "user_outputs"):
            self.assertNotIn(absent, layout)

        self.assertRaises(KeyError, lambda: layout[FwOut.SAVED_SYMINTS])
        self.assertRaises(KeyError, layout.saved_symints)
        self.assertRaises(TypeError, lambda: layout[BwIn.TANGENTS])  # type: ignore[index]

    def test_contiguous_span_strict_adjacency(self):
        layout = ForwardOutputLayout(
            [
                (FwOut.MUTATED_INPUTS, 1),
                (FwOut.USER_OUTPUTS, 0),
                (FwOut.INTERMEDIATE_BASES, 2),
                (FwOut.RNG_OFFSET, 0),
                (FwOut.SAVED_TENSORS_VC, 1),
            ]
        )
        span = layout.contiguous_span(
            FwOut.MUTATED_INPUTS, FwOut.USER_OUTPUTS, FwOut.INTERMEDIATE_BASES
        )
        self.assertEqual(span.name, "mutated_inputs+user_outputs+intermediate_bases")
        self.assertEqual((span.start, span.stop), (0, 3))

        # Skipped 0-length segments, out-of-order, duplicates, and empty args all fail.
        for bad_span in (
            (FwOut.MUTATED_INPUTS, FwOut.INTERMEDIATE_BASES),
            (FwOut.INTERMEDIATE_BASES, FwOut.SAVED_TENSORS_VC),
            (FwOut.USER_OUTPUTS, FwOut.MUTATED_INPUTS),
            (FwOut.USER_OUTPUTS, FwOut.USER_OUTPUTS),
            (),
        ):
            self.assertRaises(ValueError, layout.contiguous_span, *bad_span)
        self.assertRaises(
            KeyError,
            layout.contiguous_span,
            FwOut.SAVED_TENSORS_VC,
            FwOut.SAVED_TENSORS_NO_VC,
        )

    def test_extract_length_and_cross_layout_checks(self):
        base = [
            (FwOut.MUTATED_INPUTS, 1),
            (FwOut.USER_OUTPUTS, 2),
            (FwOut.INTERMEDIATE_BASES, 0),
            (FwOut.RNG_OFFSET, 1),
        ]
        compiled = ForwardOutputLayout([(FwOut.FW_TOKENS, 1), *base])
        runtime = ForwardOutputLayout(base)
        bw_in = BackwardInputLayout(
            [
                (BwIn.SAVED_SYMINTS, 1),
                (BwIn.SAVED_TENSORS_VC, 2),
                (BwIn.SAVED_TENSORS_NO_VC, 1),
            ]
        )

        seq = ["tok", "mut", "u0", "u1", "rng"]
        self.assertEqual(compiled.extract(FwOut.USER_OUTPUTS, seq), ["u0", "u1"])
        raw_span = compiled.contiguous_span(
            FwOut.MUTATED_INPUTS, FwOut.USER_OUTPUTS, FwOut.INTERMEDIATE_BASES
        )
        self.assertEqual(compiled.extract(raw_span, seq), ["mut", "u0", "u1"])

        raises = self.assertRaises
        raises(AssertionError, compiled.check_len, seq[:-1])
        raises(AssertionError, compiled.extract, FwOut.USER_OUTPUTS, seq[:-1])

        rt_seq = ["mut", "u0", "u1", "rng"]
        raises(ValueError, runtime.extract, compiled.user_outputs(), rt_seq)
        raises(ValueError, runtime.extract, raw_span, rt_seq)
        raises(TypeError, runtime.extract, bw_in.saved_tensors(), rt_seq)  # type: ignore[arg-type]

    def test_stage_constructors_inference_pre_partition_and_training(self):
        eq, raises = self.assertEqual, self.assertRaises
        meta_inf = _make_meta(
            num_tokens=1, is_rng_op_functionalized=True, saved_counts=None
        )
        pre = compiled_fw_out_layout(meta_inf, include_saved=False)
        for seg, start, stop in (
            (FwOut.FW_TOKENS, 0, 1),
            (FwOut.MUTATED_INPUTS, 1, 2),
            (FwOut.USER_OUTPUTS, 2, 4),
            (FwOut.INTERMEDIATE_BASES, 4, 5),
            (FwOut.RNG_OFFSET, 5, 6),
        ):
            eq(pre[seg], SegmentSlice((seg,), start, stop))
        eq(pre.total, 6)
        raises(KeyError, pre.saved_tensors)
        raises(AssertionError, compiled_fw_out_layout, meta_inf, include_saved=True)

        ov = compiled_fw_out_layout(
            meta_inf, include_saved=True, saved_counts=(2, 1, 1, 3)
        )
        eq(
            ov.saved_tensors(),
            SegmentSlice((FwOut.SAVED_TENSORS_VC, FwOut.SAVED_TENSORS_NO_VC), 6, 9),
        )
        eq(ov.saved_opaque(), SegmentSlice((FwOut.SAVED_OPAQUE,), 9, 10))
        eq(ov.saved_symints(), SegmentSlice((FwOut.SAVED_SYMINTS,), 10, 13))
        eq(ov.total, 13)

        raw = raw_returns_layout(meta_inf)
        eq(raw.total, 4)
        raises(KeyError, lambda: raw[FwOut.FW_TOKENS])
        raises(KeyError, lambda: raw[FwOut.RNG_OFFSET])

        meta_train = _make_meta(
            num_inputs=3,
            num_tangents=3,
            num_tokens=1,
            num_backward_tokens=2,
            num_graphsafe_rng_states=1,
            is_rng_op_functionalized=True,
        )
        rt_train = runtime_fw_out_layout(meta_train, include_saved=True)
        fw_outs = [f"o{i}" for i in range(rt_train.total)]
        for span, sl in (
            (rt_train.saved_tensors(), meta_train.tensors_saved_for_backwards_slice),
            (
                FwOut.SAVED_TENSORS_VC,
                meta_train.tensors_saved_for_backwards_with_vc_check_slice,
            ),
            (
                FwOut.SAVED_TENSORS_NO_VC,
                meta_train.tensors_saved_for_backwards_no_vc_check_slice,
            ),
            (FwOut.SAVED_OPAQUE, meta_train.opaque_objects_saved_for_backwards_slice),
            (FwOut.SAVED_SYMINTS, meta_train.symints_saved_for_backwards_slice),
        ):
            eq(rt_train.extract(span, fw_outs), fw_outs[sl])

        # Legacy cache BC: num_opaque_objects_saved_for_bw is None -> 0
        meta_train.num_opaque_objects_saved_for_bw = None
        eq(len(runtime_fw_out_layout(meta_train, include_saved=True).saved_opaque()), 0)
        meta_train.num_opaque_objects_saved_for_bw = 1

        bw_in = compiled_bw_in_layout(meta_train)
        for seg, start, stop in (
            (BwIn.SAVED_SYMINTS, 0, 3),
            (BwIn.SAVED_TENSORS_VC, 3, 5),
            (BwIn.SAVED_TENSORS_NO_VC, 5, 6),
            (BwIn.SAVED_OPAQUE, 6, 7),
            (BwIn.TANGENTS, 7, 10),
            (BwIn.BW_TOKENS, 10, 12),
            (BwIn.RNG_SEED_OFFSET, 12, 14),
        ):
            eq(bw_in[seg], SegmentSlice((seg,), start, stop))
        eq(bw_in.total, 14)
        self.assertNotIn(BwIn.BACKWARD_STATE, bw_in)
        self.assertNotIn(BwIn.GRAPHSAFE_RNG, bw_in)

        bw_out = compiled_bw_out_layout(meta_train)
        if bw_out is None:
            raise AssertionError("expected BackwardOutputLayout when no subclass meta")
        self.assertIsInstance(bw_out, BackwardOutputLayout)
        for seg, start, stop in (
            (BwOut.GRAD_INPUTS, 0, 3),
            (BwOut.RNG_OFFSET, 3, 4),
            (BwOut.BW_TOKENS, 4, 6),
        ):
            eq(bw_out[seg], SegmentSlice((seg,), start, stop))
        eq(bw_out.total, 6)
        eq(
            repr(bw_out),
            "BackwardOutputLayout(grad_inputs=0:3, rng_offset=3:4, bw_tokens=4:6)",
        )
        eq(bw_out_trailing_counts(meta_train), (1, 2))

    def test_bw_out_trailing_counts_simplenamespace_mock_bc(self):
        mock = SimpleNamespace(is_rng_op_functionalized=False, num_backward_tokens=2)
        self.assertEqual(bw_out_trailing_counts(mock), (0, 2))  # type: ignore[arg-type]
        mock_rng = SimpleNamespace(
            is_rng_op_functionalized=True,
            num_outputs_rng_offset=1,
            num_backward_tokens=0,
        )
        self.assertEqual(bw_out_trailing_counts(mock_rng), (1, 0))  # type: ignore[arg-type]

    def test_subclass_layouts_before_and_after_make_runtime_safe(self):
        eq, raises = self.assertEqual, self.assertRaises
        c_fw, c_bw = compiled_fw_out_layout, compiled_bw_in_layout

        def make_sub(inner, counts=None):
            sm = SubclassMeta()
            sm.fw_metadata = inner
            if counts is not None:
                sm.inner_fw_raw_return_counts = counts
            return sm

        with FakeTensorMode():
            fake_sub = torch.empty(2, 2)
        sub_inp = _make_subclass_creation_meta(0, 2, fake_sub)
        sub_tan = _make_subclass_creation_meta(0, 2, fake_sub)
        fw_meta = _make_meta(
            num_outputs=1,
            num_intermediate_bases=0,
            num_tokens=1,
            num_backward_tokens=2,
            num_graphsafe_rng_states=1,
            is_rng_op_functionalized=True,
            saved_counts=(3, 1, 0, 2),
            subclass_inp_meta=[sub_inp, PlainTensorMeta(unwrapped_idx=2)],
            subclass_tangent_meta=[sub_tan, PlainTensorMeta(unwrapped_idx=2)],
        )
        sub_meta = make_sub(
            _make_meta(
                num_inputs=3,
                num_mutated=0,
                num_tangents=3,
                is_rng_op_functionalized=True,
                saved_counts=(3, 1, 0, 2),
            )
        )

        def verify_layouts() -> None:
            fw_l = c_fw(fw_meta, sub_meta, include_saved=True)
            eq([len(fw_l[s]) for s in fw_l.segments], [1, 2, 2, 1, 1, 3, 1, 0, 2])
            eq(fw_l.total, 13)
            bw_l = c_bw(fw_meta, sub_meta)
            eq(
                [
                    len(bw_l[s])
                    for s in (
                        BwIn.TANGENTS,
                        BwIn.BW_TOKENS,
                        BwIn.RNG_SEED_OFFSET,
                    )
                ],
                [3, 2, 2],
            )
            self.assertIsNone(compiled_bw_out_layout(fw_meta, sub_meta))

        verify_layouts()
        fw_meta.make_runtime_safe()
        self.assertIsNone(sub_inp.original_subclass)
        eq(fw_meta.traced_tangents, [])
        verify_layouts()

        # Dedupe / synthetic-base reset (subclass_inp_meta == []) falls back to inner_meta.
        sc1 = (1, 0, 0, 0)
        sub_empty = make_sub(
            _make_meta(
                num_inputs=3, num_mutated=2, num_intermediate_bases=0, saved_counts=sc1
            )
        )
        fw_empty = _make_meta(num_outputs=1, num_intermediate_bases=0, saved_counts=sc1)
        eq(len(c_fw(fw_empty, sub_empty, include_saved=True).mutated_inputs()), 2)

        # Zero outer tangents must yield 0 tangents even if inner_meta has tangents.
        fw_no_tan = _make_meta(
            num_inputs=1, num_mutated=0, num_outputs=1, num_tangents=0, saved_counts=sc1
        )
        sub_no_tan = make_sub(_make_meta(num_mutated=0, saved_counts=sc1))
        eq(len(c_bw(fw_no_tan, sub_no_tan)[BwIn.TANGENTS]), 0)

        # Exact post-trace inner_fw_raw_return_counts wins over stale Pass-1 metadata.
        sub_inp_pre = _make_subclass_creation_meta(0, 5, fake_sub)
        sub_out_stale = _make_subclass_creation_meta(0, 25, fake_sub)
        fw_dyn_m = _make_meta(
            num_inputs=1,
            num_outputs=1,
            subclass_inp_meta=[sub_inp_pre],
            subclass_fw_graph_out_meta=[sub_out_stale] * 3,
        )
        sub_dyn = make_sub(
            _make_meta(num_inputs=5, num_mutated=0, num_outputs=8), counts=(6, 6, 2)
        )
        fw_dyn = c_fw(fw_dyn_m, sub_dyn, include_saved=False)
        eq(
            (
                fw_dyn.mutated_inputs(),
                fw_dyn.user_outputs(),
                fw_dyn.intermediate_bases(),
                fw_dyn.total,
            ),
            (
                SegmentSlice((FwOut.MUTATED_INPUTS,), 0, 6),
                SegmentSlice((FwOut.USER_OUTPUTS,), 6, 12),
                SegmentSlice((FwOut.INTERMEDIATE_BASES,), 12, 14),
                14,
            ),
        )

        # Fallback when inner_fw_raw_return_counts is None never uses Pass-1 subclass_fw_graph_out_meta.
        sub_fb = make_sub(
            _make_meta(
                num_inputs=4, num_mutated=0, num_outputs=4, num_intermediate_bases=0
            )
        )
        fw_nested = _make_meta(
            num_inputs=1,
            num_mutated=0,
            num_outputs=1,
            num_intermediate_bases=0,
            subclass_inp_meta=[sub_out_stale],
            subclass_fw_graph_out_meta=[sub_out_stale],
        )
        fw_fb = c_fw(fw_nested, sub_fb, include_saved=False)
        eq(
            (fw_fb.user_outputs(), fw_fb.total),
            (SegmentSlice((FwOut.USER_OUTPUTS,), 0, 4), 4),
        )

        # Validation edge cases and eq/hash.
        raises(TypeError, SegmentSlice, (FwOut.USER_OUTPUTS,), False, 1)
        seg2 = SegmentSlice((FwOut.USER_OUTPUTS,), 2, 4)
        raises(TypeError, seg2.index, True)
        raises(TypeError, seg2.index, 0.5)
        raises(ValueError, c_fw, fw_dyn_m, include_saved=False, saved_counts=sc1)
        raises(ValueError, c_fw, fw_dyn_m, include_saved=True, saved_counts=(1, 0, 0))
        bad_inp = _make_meta(
            num_outputs=1, num_intermediate_bases=0, subclass_inp_meta=[sub_inp_pre]
        )
        raises(AssertionError, c_fw, bad_inp, sub_fb, include_saved=False)
        bad_no_vc = _make_meta(saved_counts=sc1)
        bad_no_vc.num_tensors_saved_with_no_vc_check = 5
        raises(AssertionError, c_fw, bad_no_vc, include_saved=True)
        a, b, c = (
            ForwardOutputLayout([(FwOut.USER_OUTPUTS, 2)]),
            ForwardOutputLayout([(FwOut.USER_OUTPUTS, 2)]),
            ForwardOutputLayout([(FwOut.USER_OUTPUTS, 3)]),
        )
        eq((a, hash(a), len({a, b, c})), (b, hash(b), 2))
        self.assertNotEqual(a, c)

    @skipIfTorchDynamo(
        "Invokes aot_function/torch.compile directly on tensor subclasses"
    )
    def test_subclass_unwrap_fw_outs_records_exact_inner_counts(self):
        from unittest.mock import patch

        from torch._functorch._aot_autograd import graph_capture
        from torch._functorch.aot_autograd import aot_function
        from torch.testing._internal.two_tensor import TwoTensor

        captured: list[torch.fx.GraphModule] = []

        def fw_compiler(gm, _):
            captured.append(gm)
            return gm

        seen_sub_metas: list = []
        orig_sub = graph_capture.aot_dispatch_subclass

        def spy_sub(*args, **kwargs):
            info = orig_sub(*args, **kwargs)
            if info.maybe_subclass_meta is not None:
                seen_sub_metas.append(info.maybe_subclass_meta)
            return info

        def fn(x):
            x.add_(1.0)
            return x * 2

        b = TwoTensor(
            torch.randn(4, 6, requires_grad=True),
            torch.randn(4, 6, requires_grad=True),
        )
        x = (b * 2)[:, :1]
        with patch.object(graph_capture, "aot_dispatch_subclass", spy_sub):
            out = aot_function(
                fn,
                fw_compiler=fw_compiler,
                bw_compiler=lambda gm, _: gm,
                keep_inference_input_mutations=False,
            )(x)
            out.sum().backward()
        self.assertEqual(len(captured), 1)
        self.assertIsInstance(out, TwoTensor)
        self.assertIsNotNone(b.grad)
        self.assertEqual(len(seen_sub_metas), 1)
        self.assertEqual(seen_sub_metas[0].inner_fw_raw_return_counts, (2, 2, 0))

        def mk():
            return TwoTensor(
                torch.randn(4, 5, requires_grad=True),
                torch.randn(4, 5, requires_grad=True),
            )

        nested = TwoTensor(mk(), mk())
        seen_sub_metas.clear()
        with (
            functorch_config.patch(enable_autograd_cache=False),
            patch.object(graph_capture, "aot_dispatch_subclass", spy_sub),
        ):
            res = torch.compile(
                lambda x_in: x_in * 2,
                backend="aot_eager_decomp_partition",
                fullgraph=True,
            )(nested)
            res.sum().backward()
        self.assertEqual(len(seen_sub_metas), 1)
        self.assertEqual(seen_sub_metas[0].inner_fw_raw_return_counts, (0, 4, 0))

    @skipIfTorchDynamo(
        "Invokes torch.compile directly to compare layouts against traced descriptors"
    )
    def test_compiled_fw_out_layout_matches_traced_graph_descriptors(self):
        from unittest.mock import patch

        from torch._dynamo.backends.common import aot_autograd
        from torch._functorch._aot_autograd import graph_compile
        from torch._functorch._aot_autograd.descriptors import (
            SubclassSizeAOTOutput,
            SubclassStrideAOTOutput,
        )

        subclass_wrappers = (
            SubclassGetAttrAOTOutput,
            SubclassSizeAOTOutput,
            SubclassStrideAOTOutput,
        )

        def unwrap(desc):
            while isinstance(desc, subclass_wrappers):
                desc = desc.base
            return desc

        def compile_and_check(fn, args, *, unlift_tokens=True, dynamic=False):
            captured: list[tuple] = []
            orig = graph_compile._aot_stage2b_compile_forward_or_inference

            def spy(
                fw_module,
                adjusted_flat_args,
                maybe_subclass_meta,
                fw_metadata,
                *rest,
                **kwargs,
            ):
                captured.append((fw_module, fw_metadata, maybe_subclass_meta))
                return orig(
                    fw_module,
                    adjusted_flat_args,
                    maybe_subclass_meta,
                    fw_metadata,
                    *rest,
                    **kwargs,
                )

            with (
                functorch_config.patch(
                    unlift_effect_tokens=unlift_tokens, enable_autograd_cache=False
                ),
                patch.object(
                    graph_compile, "_aot_stage2b_compile_forward_or_inference", spy
                ),
            ):
                cf = torch.compile(
                    fn,
                    backend=aot_autograd(
                        fw_compiler=lambda gm, _: gm, bw_compiler=lambda gm, _: gm
                    ),
                    dynamic=dynamic,
                    fullgraph=True,
                )
                out = cf(*args)
                (out[0] if isinstance(out, tuple) else out).sum().backward()

            self.assertEqual(len(captured), 1)
            fw_mod, fw_meta, sub_meta = captured[0]
            layout = compiled_fw_out_layout(fw_meta, sub_meta, include_saved=True)
            out_node = fw_mod.graph.output_node()
            descs = out_node.meta["desc"]
            layout.check_len(out_node.args[0])
            layout.check_len(descs)
            expected_by_seg = {
                FwOut.FW_TOKENS: ForwardTokenAOTOutput,
                FwOut.MUTATED_INPUTS: InputMutationAOTOutput,
                FwOut.USER_OUTPUTS: PlainAOTOutput,
                FwOut.INTERMEDIATE_BASES: IntermediateBaseAOTOutput,
                FwOut.RNG_OFFSET: PhiloxUpdatedForwardOffsetAOTOutput,
                FwOut.SAVED_TENSORS_VC: SavedForBackwardsAOTOutput,
                FwOut.SAVED_TENSORS_NO_VC: SavedForBackwardsNoVcCheckAOTOutput,
                FwOut.SAVED_OPAQUE: SavedForBackwardsAOTOutput,
                FwOut.SAVED_SYMINTS: SavedForBackwardsAOTOutput,
            }
            self.assertTrue(set(layout.segments).issubset(expected_by_seg))
            for seg in layout.segments:
                expected_cls = expected_by_seg[seg]
                for d in layout.extract(seg, descs):
                    self.assertIs(type(unwrap(d)), expected_cls)
            for sym_node in layout.extract(FwOut.SAVED_SYMINTS, out_node.args[0]):
                self.assertIsInstance(sym_node.meta.get("val"), torch.SymInt)
            return layout

        with self.subTest("effect_tokens_and_intermediate_base"):

            def fn_tok_ib(x):
                torch.ops.aten._print("layout_test")
                base = x.sin() * 2.0
                return base.view(-1), base.transpose(0, 1)

            layout = compile_and_check(
                fn_tok_ib,
                (torch.randn(3, 4, requires_grad=True),),
                unlift_tokens=False,
            )
            self.assertEqual(len(layout[FwOut.FW_TOKENS]), 1)
            self.assertEqual(len(layout.user_outputs()), 2)
            self.assertEqual(len(layout.intermediate_bases()), 1)

        with self.subTest("mutated_subclass_with_dynamic_shapes"):

            def fn_sub(x, buf1, buf2):
                buf1.add_(1.0)
                buf2.mul_(2.0)
                return x * buf1 + buf2

            x_sub = TwoTensor(
                torch.randn(4, 5, requires_grad=True),
                torch.randn(4, 5, requires_grad=True),
            )
            buf1 = TwoTensor(torch.ones(4, 5), torch.ones(4, 5))
            buf2 = TwoTensor(torch.ones(4, 5), torch.ones(4, 5))
            layout = compile_and_check(fn_sub, (x_sub, buf1, buf2), dynamic=True)
            # Two mutated subclass inputs vs one output ensures n_mut != n_out.
            self.assertGreater(len(layout.mutated_inputs()), len(layout.user_outputs()))
            self.assertGreater(len(layout.user_outputs()), 2)

    def test_debug_validate_fw_output_descriptors(self):
        from torch._library.fake_class_registry import FakeScriptObject
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        meta = _make_meta(
            num_inputs=2,
            num_mutated=1,
            num_outputs=2,
            num_intermediate_bases=1,
            num_tokens=1,
            is_rng_op_functionalized=True,
            saved_counts=(1, 1, 1, 1),
        )
        # 1 token + 1 mutated + 2 outputs + 1 intermediate + 1 rng + 1 vc + 1 no_vc + 1 opaque + 1 sym = 10
        g = fx.Graph()
        xs = [g.placeholder(f"p{i}") for i in range(10)]
        xs[7].meta["saved_tensor_with_no_vc_check"] = True
        xs[8].meta["val"] = FakeScriptObject(object(), "dummy_opaque", None)
        xs[9].meta["val"] = ShapeEnv().create_unbacked_symint()
        out_n = g.output(tuple(xs))
        fw_mod = fx.GraphModule({}, g)

        valid_descs = [
            ForwardTokenAOTOutput(0),
            SubclassGetAttrAOTOutput(InputMutationAOTOutput(PlainAOTInput(0)), "a"),
            PlainAOTOutput(0),
            MetadataMutationAOTOutput(0),
            IntermediateBaseAOTOutput(0),
            PhiloxUpdatedForwardOffsetAOTOutput(),
            SavedForBackwardsAOTOutput(0),
            SavedForBackwardsNoVcCheckAOTOutput(1),
            SavedForBackwardsAOTOutput(2),
            SavedForBackwardsAOTOutput(3),
        ]
        out_n.meta["desc"] = valid_descs
        _debug_validate_fw_output_descriptors(fw_mod, meta, None)

        # None entries (missing joint desc) and DummyAOTOutput do not false-positive
        out_n.meta["desc"] = [None, DummyAOTOutput(0), *valid_descs[2:]]
        _debug_validate_fw_output_descriptors(fw_mod, meta, None)

        # Missing desc still validates saved node classification; a present
        # desc with the wrong length raises AssertionError.
        out_n.meta.pop("desc")
        _debug_validate_fw_output_descriptors(fw_mod, meta, None)
        out_n.meta["desc"] = valid_descs[:-1]
        with self.assertRaisesRegex(AssertionError, "expected sequence of length 10"):
            _debug_validate_fw_output_descriptors(fw_mod, meta, None)

        # Misaligned descriptor raises AssertionError naming the segment
        bad_descs = list(valid_descs)
        bad_descs[7] = SavedForBackwardsAOTOutput(
            1
        )  # VC desc inside SAVED_TENSORS_NO_VC
        out_n.meta["desc"] = bad_descs
        with self.assertRaisesRegex(AssertionError, r"FwOut\.SAVED_TENSORS_NO_VC"):
            _debug_validate_fw_output_descriptors(fw_mod, meta, None)

        # Swapping SAVED_OPAQUE and SAVED_SYMINTS is caught even though both use
        # SavedForBackwardsAOTOutput, and also when desc is absent.
        out_n.meta["desc"] = valid_descs
        swapped = list(xs)
        swapped[8], swapped[9] = swapped[9], swapped[8]
        out_n.args = (tuple(swapped),)
        with self.assertRaisesRegex(
            AssertionError, r"FwOut\.SAVED_SYMINTS.*FwOut\.SAVED_OPAQUE"
        ):
            _debug_validate_fw_output_descriptors(fw_mod, meta, None)
        out_n.meta.pop("desc")
        with self.assertRaisesRegex(
            AssertionError, r"FwOut\.SAVED_SYMINTS.*FwOut\.SAVED_OPAQUE"
        ):
            _debug_validate_fw_output_descriptors(fw_mod, meta, None)

    @skipIfTorchDynamo(
        "Invokes aot_function/torch.compile directly on tensor subclasses"
    )
    def test_debug_assert_end_to_end_training_and_subclass(self):
        with functorch_config.patch(debug_assert=True):

            def f_eager(x, y):
                x.add_(1)
                z = (x * y).sin()
                return z, z.view(-1)

            f = torch.compile(f_eager, backend="aot_eager_decomp_partition")
            x0 = torch.randn(4, 4)
            y0 = torch.randn(4, 4)

            x = x0.clone().requires_grad_(True)
            y = y0.clone().requires_grad_(True)
            x_in = x + 0
            z, zv = f(x_in, y)
            (z.sum() + zv.sum()).backward()

            xe = x0.clone().requires_grad_(True)
            ye = y0.clone().requires_grad_(True)
            xe_in = xe + 0
            ze, zve = f_eager(xe_in, ye)
            (ze.sum() + zve.sum()).backward()
            self.assertEqual(z, ze)
            self.assertEqual(zv, zve)
            self.assertEqual(x_in, xe_in)
            self.assertEqual(x.grad, xe.grad)
            self.assertEqual(y.grad, ye.grad)

            def g_eager(t):
                return t * 2 + 1

            g = torch.compile(g_eager, backend="aot_eager")
            a0, b0 = torch.randn(4), torch.randn(4)
            tt = TwoTensor(
                a0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
            )
            out = g(tt)
            out.sum().backward()
            tte = TwoTensor(
                a0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
            )
            oute = g_eager(tte)
            oute.sum().backward()
            self.assertIsInstance(tt.grad, TwoTensor)
            self.assertEqual(out.a, oute.a)
            self.assertEqual(out.b, oute.b)
            self.assertEqual(tt.grad.a, tte.grad.a)
            self.assertEqual(tt.grad.b, tte.grad.b)

    @skipIfTorchDynamo(
        "Invokes aot_function/torch.compile directly on tensor subclasses"
    )
    def test_dynamic_noncontiguous_mutated_subclass_layout_matches_graph(self):
        from torch._functorch.aot_autograd import aot_function

        nop = lambda gm, _: gm  # noqa: E731

        with functorch_config.patch(debug_assert=True):
            # Training: mutated non-grad non-contiguous dynamic TwoTensor + grad plain tensor
            def f_xy(x_in, y_in):
                x_in.add_(1.0)
                return x_in, y_in * 2

            ba, bb = torch.randn(4, 6), torch.randn(4, 6)
            y0 = torch.randn(4, 1)
            x2 = (TwoTensor(ba.clone(), bb.clone()) * 2)[:, :1]
            y2 = y0.clone().requires_grad_(True)
            out_x, out_y = aot_function(
                f_xy, fw_compiler=nop, bw_compiler=nop, dynamic=True
            )(x2, y2)
            out_y.sum().backward()

            x2e = (TwoTensor(ba.clone(), bb.clone()) * 2)[:, :1]
            y2e = y0.clone().requires_grad_(True)
            out_xe, out_ye = f_xy(x2e, y2e)
            out_ye.sum().backward()
            self.assertIsInstance(out_x, TwoTensor)
            self.assertEqual(out_x.a, out_xe.a)
            self.assertEqual(out_x.b, out_xe.b)
            self.assertEqual(x2.a, x2e.a)
            self.assertEqual(x2.b, x2e.b)
            self.assertEqual(out_y, out_ye)
            self.assertEqual(y2.grad, y2e.grad)

            # Nested TwoTensor training under dynamic=True validates end-to-end
            # forward/backward values and grads across all four leaves with debug_assert.
            a1, b1, a2, b2 = (torch.randn(4, 5) for _ in range(4))
            nt = TwoTensor(
                TwoTensor(
                    a1.clone().requires_grad_(True), b1.clone().requires_grad_(True)
                ),
                TwoTensor(
                    a2.clone().requires_grad_(True), b2.clone().requires_grad_(True)
                ),
            )
            fn_nt = lambda z: (z * 2).sin()  # noqa: E731
            out_nt = torch.compile(fn_nt, backend="aot_eager", dynamic=True)(nt)
            out_nt.sum().backward()
            nte = TwoTensor(
                TwoTensor(
                    a1.clone().requires_grad_(True), b1.clone().requires_grad_(True)
                ),
                TwoTensor(
                    a2.clone().requires_grad_(True), b2.clone().requires_grad_(True)
                ),
            )
            out_nte = fn_nt(nte)
            out_nte.sum().backward()
            self.assertIsInstance(out_nt, TwoTensor)
            for leaf in (
                lambda t: t.a.a,
                lambda t: t.a.b,
                lambda t: t.b.a,
                lambda t: t.b.b,
            ):
                self.assertEqual(leaf(out_nt), leaf(out_nte))
                self.assertEqual(leaf(nt.grad), leaf(nte.grad))

            # Nested TwoTensor inference with out-of-graph mutation under dynamic=True
            # (aot_function defaults to keep_inference_input_mutations=False).
            ia1, ib1, ia2, ib2 = (torch.randn(3, 5) for _ in range(4))
            nt_inf = TwoTensor(
                TwoTensor(ia1.clone(), ib1.clone()),
                TwoTensor(ia2.clone(), ib2.clone()),
            )
            fn_inf = lambda z: (z.mul_(2), z + 1)[1]  # noqa: E731
            out_nt_inf = aot_function(
                fn_inf, fw_compiler=nop, bw_compiler=nop, dynamic=True
            )(nt_inf)
            nt_infe = TwoTensor(
                TwoTensor(ia1.clone(), ib1.clone()),
                TwoTensor(ia2.clone(), ib2.clone()),
            )
            out_nt_infe = fn_inf(nt_infe)
            self.assertIsInstance(out_nt_inf, TwoTensor)
            for leaf in (
                lambda t: t.a.a,
                lambda t: t.a.b,
                lambda t: t.b.a,
                lambda t: t.b.b,
            ):
                self.assertEqual(leaf(out_nt_inf), leaf(out_nt_infe))
                self.assertEqual(leaf(nt_inf), leaf(nt_infe))

    @skipIfTorchDynamo("Invokes torch.compile directly with effect tokens / Inductor")
    def test_layout_migration_user_visible_fixes(self):
        from unittest.mock import patch

        from torch._functorch._aot_autograd import graph_compile

        # 1. Effect tokens with unlift_effect_tokens=False: collect_bw_donated_buffer_idxs
        # accounts for leading FW_TOKENS so backward(retain_graph=True) succeeds.
        with (
            self.subTest("effect_tokens_donated_buffers_retain_graph"),
            functorch_config.patch(unlift_effect_tokens=False, donated_buffer=True),
        ):

            def f_tok(x):
                torch.ops.aten._print("donated_tok")
                return x + x

            x = torch.randn(4, 4, requires_grad=True)
            cf_tok = torch.compile(f_tok, backend="aot_eager", fullgraph=True)
            out = cf_tok(x)
            out.sum().backward(retain_graph=True)
            self.assertEqual(x.grad, torch.full_like(x, 2.0))

        # 2. Mutated requires_grad tensor subclass compiled with Inductor reaches
        # _restride_saved_tensors_for_backward with non-empty fwd_output_strides.
        for dynamic in (False, True):
            with (
                self.subTest(mutated_subclass_inductor_restride_dynamic=dynamic),
                functorch_config.patch(enable_autograd_cache=False),
            ):
                restride_calls: list[int] = []
                orig_restride = graph_compile._restride_saved_tensors_for_backward

                def spy_restride(placeholder_list, saved_strides, bw_indices):
                    restride_calls.append(len(saved_strides))
                    # Independently verify bw_indices starts right after any
                    # leading SymInt placeholders and targets only tensors.
                    num_leading_symints = 0
                    for p in placeholder_list:
                        if isinstance(p, torch.SymInt):
                            num_leading_symints += 1
                        else:
                            break
                    self.assertEqual(
                        list(bw_indices),
                        list(
                            range(
                                num_leading_symints,
                                num_leading_symints + len(saved_strides),
                            )
                        ),
                    )
                    for bw_idx in bw_indices:
                        self.assertIsInstance(placeholder_list[bw_idx], torch.Tensor)
                    return orig_restride(placeholder_list, saved_strides, bw_indices)

                def f_sub(x):
                    x.mul_(2.0)
                    y = x.sin().contiguous()
                    return y * x

                a0 = torch.randn(6, 4).transpose(0, 1)
                b0 = torch.randn(6, 4).transpose(0, 1)
                with patch.object(
                    graph_compile, "_restride_saved_tensors_for_backward", spy_restride
                ):
                    x_base = TwoTensor(
                        a0.clone().requires_grad_(True),
                        b0.clone().requires_grad_(True),
                    )
                    x_in = x_base + 0
                    cf_sub = torch.compile(
                        f_sub, backend="inductor", dynamic=dynamic, fullgraph=True
                    )
                    out_c = cf_sub(x_in)
                    out_c.sum().backward()

                xe_base = TwoTensor(
                    a0.clone().requires_grad_(True),
                    b0.clone().requires_grad_(True),
                )
                xe_in = xe_base + 0
                out_e = f_sub(xe_in)
                out_e.sum().backward()

                self.assertEqual(len(restride_calls), 1)
                self.assertGreater(restride_calls[0], 0)
                self.assertEqual(out_c.a, out_e.a)
                self.assertEqual(out_c.b, out_e.b)
                self.assertEqual(x_in.a, xe_in.a)
                self.assertEqual(x_in.b, xe_in.b)
                self.assertEqual(x_base.grad.a, xe_base.grad.a)
                self.assertEqual(x_base.grad.b, xe_base.grad.b)

    @skipIfTorchDynamo(
        "Tests TracingContext.fw_out_layout scoping around aot_function directly"
    )
    def test_tracing_context_fw_out_layout_restored_after_compile(self):
        from torch._functorch.aot_autograd import aot_function
        from torch._guards import tracing, TracingContext

        fake_mode = FakeTensorMode()
        ctx = TracingContext(fake_mode)
        self.assertIsNone(ctx.fw_out_layout)
        with tracing(ctx):
            seen_during_compile: list[object] = []

            def spy_compiler(gm, example_inputs):
                seen_during_compile.append(ctx.fw_out_layout)
                return gm

            cf = aot_function(lambda x: (x * 2).sin(), spy_compiler)
            x = torch.randn(4, requires_grad=True)
            cf(x).sum().backward()
            # spy_compiler runs for both forward (sees ForwardOutputLayout) and
            # backward (sees restored None).
            self.assertEqual(len(seen_during_compile), 2)
            self.assertIsInstance(seen_during_compile[0], ForwardOutputLayout)
            self.assertIsNone(seen_during_compile[1])
            self.assertIsNone(ctx.fw_out_layout)

            # Restores prior non-None layout on exception unwinding too.
            sentinel = ForwardOutputLayout([(FwOut.USER_OUTPUTS, 1)])
            ctx.fw_out_layout = sentinel

            def failing_compiler(gm, example_inputs):
                self.assertIsInstance(ctx.fw_out_layout, ForwardOutputLayout)
                self.assertIsNot(ctx.fw_out_layout, sentinel)
                raise RuntimeError("boom")

            cf_fail = aot_function(lambda x: x + 1, failing_compiler)
            with self.assertRaisesRegex(RuntimeError, "boom"):
                cf_fail(torch.randn(4))
            self.assertIs(ctx.fw_out_layout, sentinel)

    @skipIfTorchDynamo(
        "Invokes torch.compile directly on tensor subclasses to verify fw_out_layout wiring"
    )
    def test_tracing_context_fw_out_layout_inference_subclass_counts(self):
        from torch._guards import TracingContext

        seen_counts: list[tuple[int, int]] = []

        def checking_fw_compiler(gm, example_inputs):
            out_n = next(iter(gm.graph.find_nodes(op="output")))
            tc = TracingContext.try_get()
            self.assertIsNotNone(tc)
            self.assertIsNotNone(tc.fw_out_layout)
            seen_counts.append((len(out_n.args[0]), tc.fw_out_layout.total))
            return gm

        with functorch_config.patch(debug_assert=True):
            # Inference: mutated non-contiguous dynamic TwoTensor returned as output.
            def f_return_x(x):
                x.add_(1.0)
                return x

            b = TwoTensor(torch.randn(4, 6), torch.randn(4, 6))
            x = (b * 2)[:, :1]
            out = torch.compile(
                f_return_x,
                backend=aot_autograd(fw_compiler=checking_fw_compiler),
                dynamic=True,
                fullgraph=True,
            )(x)
            self.assertEqual(len(seen_counts), 1)
            self.assertEqual(seen_counts[0][0], seen_counts[0][1])
            self.assertIsInstance(out, TwoTensor)

    @skipIfTorchDynamo(
        "Invokes torch.compile directly on tensor subclasses and spies on compile_fx_forward"
    )
    def test_inductor_compile_fx_forward_mutated_subclass_layout(self):
        from unittest.mock import patch

        from torch._inductor import compile_fx as compile_fx_mod

        seen_user_visible: list[list[int]] = []
        orig_compile_fx_forward = compile_fx_mod.compile_fx_forward

        def spy_compile_fx_forward(*args, **kwargs):
            orig_inner = kwargs.get("inner_compile", compile_fx_mod.compile_fx_inner)

            def spy_compile_fx_inner(gm, *inner_args, **inner_kwargs):
                out_n = next(iter(gm.graph.find_nodes(op="output")))
                seen_user_visible.append(
                    list(out_n.meta.get("user_visible_output_idxs", []))
                )
                return orig_inner(gm, *inner_args, **inner_kwargs)

            kwargs["inner_compile"] = spy_compile_fx_inner
            return orig_compile_fx_forward(*args, **kwargs)

        with functorch_config.patch(debug_assert=True):
            # Dynamic non-contiguous TwoTensor + aliased plain user outputs:
            # verify user_visible_output_idxs marks the unwrapped outputs + alias
            # and values/mutations/grads match eager.
            def f_ind_alias(x_in, y_in):
                x_in.add_(1.0)
                z = (y_in * 2).sin()
                return x_in * 2, z, z.view(-1)

            ba3, bb3 = torch.randn(4, 6), torch.randn(4, 6)
            y30 = torch.randn(4, 1)
            x3 = (TwoTensor(ba3.clone(), bb3.clone()) * 2)[:, :1]
            y3 = y30.clone().requires_grad_(True)
            with (
                torch._inductor.config.patch(
                    fx_graph_cache=False, keep_output_stride=False
                ),
                patch.object(
                    compile_fx_mod, "compile_fx_forward", spy_compile_fx_forward
                ),
            ):
                ox3, oz3, ozv3 = torch.compile(
                    f_ind_alias, backend="inductor", dynamic=True, fullgraph=True
                )(x3, y3)
            (oz3.sum() + ozv3.sum()).backward()
            x3e = (TwoTensor(ba3.clone(), bb3.clone()) * 2)[:, :1]
            y3e = y30.clone().requires_grad_(True)
            ox3e, oz3e, ozv3e = f_ind_alias(x3e, y3e)
            (oz3e.sum() + ozv3e.sum()).backward()
            # Exact alias mapping marks z.view(-1) at index 6 and its base z at index 5
            # (after 5 unwrapped dynamic TwoTensor components at indices 0..4).
            self.assertEqual(seen_user_visible, [[6, 5]])
            self.assertIsInstance(ox3, TwoTensor)
            self.assertEqual(ox3.a, ox3e.a)
            self.assertEqual(ox3.b, ox3e.b)
            self.assertEqual(x3.a, x3e.a)
            self.assertEqual(x3.b, x3e.b)
            self.assertEqual(oz3, oz3e)
            self.assertEqual(ozv3, ozv3e)
            self.assertEqual(y3.grad, y3e.grad)

            # Mutated requires_grad non-leaf TwoTensor returning (TwoTensor, plain)
            # exercises BOTH non-zero user_outputs().start (skipping 2 mutated
            # inner components) AND user_outputs().stop (including all 3 inner
            # user outputs instead of truncating to num_orig_model_outputs=2).
            seen_user_visible.clear()

            def f_mut_sub_and_plain(x_in, y_in):
                x_in.add_(1.0)
                return x_in + 1.0, (y_in * 2).sin()

            base_tt = TwoTensor(
                torch.randn(4, 4, requires_grad=True),
                torch.randn(4, 4, requires_grad=True),
            )
            x_mut = base_tt * 2
            y_plain = torch.randn(4, 4, requires_grad=True)
            with (
                torch._inductor.config.patch(
                    fx_graph_cache=False, keep_output_stride=True
                ),
                patch.object(
                    compile_fx_mod, "compile_fx_forward", spy_compile_fx_forward
                ),
            ):
                out_tt, out_p = torch.compile(
                    f_mut_sub_and_plain, backend="inductor", fullgraph=True
                )(x_mut, y_plain)
            # 2 mutated inner inputs at [0, 1]; 3 user outputs (2 subclass + 1 plain) at [2, 3, 4]
            self.assertEqual(seen_user_visible, [[2, 3, 4]])
            self.assertIsInstance(out_tt, TwoTensor)
            self.assertEqual(out_p.shape, y_plain.shape)

    def test_inductor_compile_fx_forward_mismatched_output_info_skips_non_node(self):
        # Non-Node constant (None) inside user_outputs under dynamic-subclass
        # alias fallback must be skipped rather than added to user_visible_output_idxs.
        from torch._guards import tracing, TracingContext
        from torch._inductor.compile_fx import compile_fx_forward, CompilerConfigExtra
        from torch._inductor.cudagraph_utils import BoxedDeviceIndex
        from torch._inductor.utils import BoxedBool

        g_const = fx.Graph()
        pa = g_const.placeholder("a")
        pb = g_const.placeholder("b")
        va = g_const.call_function(torch.ops.aten.add.Tensor, (pa, 1.0))
        vb = g_const.call_function(torch.ops.aten.add.Tensor, (pb, 2.0))
        g_const.output((va, vb, None))
        gm_const = fx.GraphModule({}, g_const)

        seen_const_visible: list[list[int]] = []

        def fake_inner(gm, *args, **kwargs):
            out_n = next(iter(gm.graph.find_nodes(op="output")))
            seen_const_visible.append(
                list(out_n.meta.get("user_visible_output_idxs", []))
            )
            return gm

        fake_mode = FakeTensorMode()
        ctx_const = TracingContext(fake_mode)
        # output_info has 2 entries (mismatching len(user_outputs)=3) with an alias type
        ctx_const.fw_metadata = _make_meta(
            num_inputs=2,
            num_mutated=0,
            num_outputs=2,
            num_intermediate_bases=0,
        )
        ctx_const.fw_metadata.output_info[1] = OutputAliasInfo(
            output_type=OutputType.alias_of_intermediate_base_is_user_output,
            raw_type=torch.Tensor,
            base_idx=0,
            dynamic_dims=set(),
            requires_grad=True,
            requires_grad_for_backward=True,
        )
        ctx_const.fw_out_layout = ForwardOutputLayout(
            [(FwOut.USER_OUTPUTS, 3), (FwOut.INTERMEDIATE_BASES, 0)]
        )
        with (
            tracing(ctx_const),
            torch._inductor.config.patch(keep_output_stride=False),
        ):
            with fake_mode:
                ex_inps = [torch.empty(2), torch.empty(2)]
            compile_fx_forward(
                gm_const,
                ex_inps,
                num_orig_model_outputs=2,
                num_example_inputs=2,
                compiler_config_extra=CompilerConfigExtra(
                    cudagraphs=BoxedBool(False),
                    graph_id=0,
                    forward_device_index=BoxedDeviceIndex(None),
                    forward_is_cudagraph_partitioned=BoxedBool(False),
                ),
                inner_compile=fake_inner,
                is_inference=False,
            )
        self.assertEqual(seen_const_visible, [[0, 1]])

    def test_apply_fw_post_compile_wrappers_live_and_cache_parity(self):
        from unittest.mock import patch

        from torch._functorch._aot_autograd import runtime_wrappers as rw
        from torch._functorch._aot_autograd.aot_autograd_result import (
            GenericAOTAutogradResult,
        )
        from torch._functorch._aot_autograd.runtime_wrappers import (
            apply_fw_post_compile_wrappers,
            FakifiedOutWrapper,
        )
        from torch._functorch._aot_autograd.schemas import AOTConfig

        aot_config = AOTConfig(
            fw_compiler=lambda gm, _: gm,
            bw_compiler=lambda gm, _: gm,
            partition_fn=lambda gm, _: (gm, gm),
            decompositions={},
            num_params_buffers=0,
            aot_id=0,
            keep_inference_input_mutations=False,
        )

        # Behavioral check: EffectTokensWrapper strips the leading token input/output
        # when invoked through apply_fw_post_compile_wrappers.
        token_meta = _make_meta(
            num_inputs=1, num_mutated=0, num_outputs=1, num_tokens=1
        )
        seen_inner_args: list[list[object]] = []

        def inner_fn(args):
            seen_inner_args.append(list(args))
            tok, x = args
            return [tok, x * 3]

        wrapped_fn = apply_fw_post_compile_wrappers(
            inner_fn,
            aot_config,
            fw_metadata=token_meta,
            maybe_subclass_meta=None,
            is_inference=True,
        )
        inp = torch.tensor([1.0, 2.0])
        out = wrapped_fn([inp])
        self.assertEqual(len(seen_inner_args), 1)
        self.assertEqual(len(seen_inner_args[0]), 2)
        self.assertEqual(out, [inp * 3])

        # Wrapper order parity: live _aot_stage2b_compile_forward_or_inference and
        # cache-load GenericAOTAutogradResult._apply_runtime_wrappers apply the exact
        # same inner wrapper stack (EffectTokens -> Subclass -> FunctionalizedRng)
        # with return_new_outs=is_inference, plus FakifiedOutWrapper on live compiles.
        from torch._functorch._aot_autograd.graph_compile import (
            _aot_stage2b_compile_forward_or_inference,
        )

        g_live = fx.Graph()
        p_tok = g_live.placeholder("token0")
        p_x = g_live.placeholder("x")
        g_live.output((p_tok, p_x))
        gm_live = fx.GraphModule({}, g_live)

        for is_inference in (True, False):
            with self.subTest(is_inference=is_inference):
                meta = _make_meta(
                    num_inputs=1,
                    num_mutated=0,
                    num_outputs=1,
                    num_tokens=1,
                    is_rng_op_functionalized=True,
                    saved_counts=None if is_inference else (1, 0, 0, 0),
                )
                order: list[tuple[str, object]] = []

                def make_spy(name, *attrs):
                    def _spy(self_w, fn, *args, **kwargs):
                        vals = tuple(getattr(self_w, a) for a in attrs)
                        order.append((name, vals if attrs else None))
                        return fn

                    return _spy

                sub_meta = SubclassMeta()
                sub_meta.fw_metadata = meta
                sub_meta.grad_input_metas = []
                saved_count = None if is_inference else 1

                pre_compile_calls = 0

                def spy_rng_pre_compile(*args, **kwargs):
                    nonlocal pre_compile_calls
                    pre_compile_calls += 1

                with (
                    patch.object(
                        rw.EffectTokensWrapper,
                        "post_compile",
                        make_spy("EffectTokens"),
                    ),
                    patch.object(
                        rw.AOTDispatchSubclassWrapper,
                        "post_compile",
                        make_spy(
                            "Subclass",
                            "maybe_subclass_meta",
                            "num_fw_outs_saved_for_bw",
                        ),
                    ),
                    patch.object(
                        rw.FunctionalizedRngRuntimeWrapper,
                        "pre_compile",
                        spy_rng_pre_compile,
                    ),
                    patch.object(
                        rw.FunctionalizedRngRuntimeWrapper,
                        "post_compile",
                        make_spy("Rng", "return_new_outs"),
                    ),
                    patch.object(
                        FakifiedOutWrapper,
                        "post_compile",
                        make_spy("Fakified"),
                    ),
                ):
                    _aot_stage2b_compile_forward_or_inference(
                        gm_live,
                        [None, torch.empty(2)],
                        sub_meta,
                        meta,
                        aot_config,
                        lambda gm, _: (lambda args: args),
                        is_inference=is_inference,
                        num_fw_outs_saved_for_bw=saved_count,
                    )
                    live_order = list(order)
                    order.clear()

                    # Construct minimal cache entry with only fields read by _apply_runtime_wrappers.
                    res = GenericAOTAutogradResult.__new__(GenericAOTAutogradResult)
                    res.maybe_subclass_meta = sub_meta
                    res.runtime_metadata = meta
                    res.num_fw_outs_saved_for_bw = saved_count
                    res.indices_of_inps_to_detach = []
                    res.dispatch_wrappers = []
                    res.serialized_bw_module = None
                    res.compiled_bw = (
                        None
                        if is_inference
                        else SimpleNamespace(
                            num_symints_saved_for_bw_=0,
                            backward_state_indices=[],
                        )
                    )
                    res._apply_runtime_wrappers(
                        lambda args: args,
                        None if is_inference else (lambda args: args),
                        not is_inference,
                        aot_config,
                    )
                    cache_order = list(order)

                expected_shared = [
                    ("EffectTokens", None),
                    ("Subclass", (sub_meta, saved_count)),
                    ("Rng", (is_inference,)),
                ]
                self.assertEqual(live_order, [*expected_shared, ("Fakified", None)])
                self.assertEqual(cache_order, expected_shared)
                self.assertEqual(pre_compile_calls, 0 if is_inference else 1)

    def test_partitioner_fw_graphsafe_rng_before_seed_offset(self):
        from unittest.mock import patch

        from torch._functorch._aot_autograd._partitioner_rng import (
            _find_fw_graphsafe_rng_insert_after,
            apply_graphsafe_rng_functionalization,
            thread_graphsafe_rng_from_hops,
        )

        def make_hop_outer(outer_ph_names, is_backward):
            sub_g = fx.Graph()
            rng_name = "bwd_rng_state_0" if is_backward else "fwd_rng_state_0"
            s_p0 = sub_g.placeholder("x")
            s_rng = sub_g.placeholder(rng_name)
            s_rng.meta["val"] = torch.empty(0)
            sub_g.output((s_p0,))
            sub_gm = fx.GraphModule({}, sub_g)

            g = fx.Graph()
            phs = [g.placeholder(n) for n in outer_ph_names]
            get_sub = g.get_attr("sub")
            call = g.call_function(
                torch.ops.higher_order.invoke_subgraph, (get_sub, "sub_id", phs[0])
            )
            g.output((call,))
            gm = fx.GraphModule({"sub": sub_gm}, g)
            return gm

        # Forward with primals + fwd_seed/fwd_base_offset: fwd_rng_state_0 goes before seed/offset
        fw_gm = make_hop_outer(["p0", "fwd_seed", "fwd_base_offset"], is_backward=False)
        fw_phs = list(fw_gm.graph.find_nodes(op="placeholder"))
        self.assertEqual(_find_fw_graphsafe_rng_insert_after(fw_phs).name, "p0")
        fw_gm = thread_graphsafe_rng_from_hops(fw_gm, is_backward=False)
        self.assertEqual(
            [n.name for n in fw_gm.graph.find_nodes(op="placeholder")],
            ["p0", "fwd_rng_state_0", "fwd_seed", "fwd_base_offset"],
        )

        # Forward with 0 primals (only fwd_seed/fwd_base_offset): fwd_rng_state_0 goes first
        fw_empty_gm = make_hop_outer(["fwd_seed", "fwd_base_offset"], is_backward=False)
        self.assertIsNone(
            _find_fw_graphsafe_rng_insert_after(
                list(fw_empty_gm.graph.find_nodes(op="placeholder"))
            )
        )
        fw_empty_gm = thread_graphsafe_rng_from_hops(fw_empty_gm, is_backward=False)
        self.assertEqual(
            [n.name for n in fw_empty_gm.graph.find_nodes(op="placeholder")],
            ["fwd_rng_state_0", "fwd_seed", "fwd_base_offset"],
        )

        # Backward keeps bwd_rng_state_0 at the tail (after bwd_seed/bwd_base_offset)
        bw_gm = make_hop_outer(
            ["tangents_1", "bwd_seed", "bwd_base_offset"], is_backward=True
        )
        bw_gm = thread_graphsafe_rng_from_hops(bw_gm, is_backward=True)
        self.assertEqual(
            [n.name for n in bw_gm.graph.find_nodes(op="placeholder")],
            ["tangents_1", "bwd_seed", "bwd_base_offset", "bwd_rng_state_0"],
        )

        # apply_graphsafe_rng_functionalization with last_fwd_input=None (0-primal
        # forward graph containing only fwd_seed/fwd_base_offset) preserves order
        # across multiple inserted rng states before fwd_seed.
        fw_g0 = fx.Graph()
        f_seed = fw_g0.placeholder("fwd_seed")
        f_off = fw_g0.placeholder("fwd_base_offset")
        f_rand0 = fw_g0.call_function(torch.ops.aten.rand.default, ([2],))
        f_rand1 = fw_g0.call_function(torch.ops.aten.rand.default, ([2],))
        fw_g0.output((f_rand0, f_rand1))
        fw_m0 = fx.GraphModule({}, fw_g0)

        bw_g0 = fx.Graph()
        b_tan = bw_g0.placeholder("tangents_1")
        b_rand0 = bw_g0.call_function(torch.ops.aten.rand.default, ([2],))
        b_rand1 = bw_g0.call_function(torch.ops.aten.rand.default, ([2],))
        bw_g0.output((b_tan,))
        bw_m0 = fx.GraphModule({}, bw_g0)

        last_fw_in = _find_fw_graphsafe_rng_insert_after([f_seed, f_off])
        self.assertIsNone(last_fw_in)
        dummy_gen = SimpleNamespace(
            clone_state=lambda: torch.empty(0, dtype=torch.uint8)
        )
        with patch(
            "torch._functorch._aot_autograd._partitioner_rng.get_default_generator",
            return_value=dummy_gen,
        ):
            last_fw_in, last_bw_in = apply_graphsafe_rng_functionalization(
                fw_m0,
                bw_m0,
                f_rand0,
                b_rand0,
                torch.device("cpu", 0),
                rng_count=0,
                last_fwd_input=last_fw_in,
                last_bwd_input=b_tan,
            )
            apply_graphsafe_rng_functionalization(
                fw_m0,
                bw_m0,
                f_rand1,
                b_rand1,
                torch.device("cpu", 0),
                rng_count=1,
                last_fwd_input=last_fw_in,
                last_bwd_input=last_bw_in,
            )
        self.assertEqual(
            [n.name for n in fw_m0.graph.find_nodes(op="placeholder")],
            ["fwd_rng_state_0", "fwd_rng_state_1", "fwd_seed", "fwd_base_offset"],
        )
        self.assertEqual(
            [n.name for n in bw_m0.graph.find_nodes(op="placeholder")],
            ["tangents_1", "bwd_rng_state_0", "bwd_rng_state_1"],
        )

    @skipIfTorchDynamo("Invokes aot_function directly with functionalized RNG")
    def test_functionalized_rng_pre_compile_gates_and_inference_no_double_append(self):
        from unittest.mock import patch

        from torch._functorch._aot_autograd.runtime_wrappers import (
            FunctionalizedRngRuntimeWrapper,
        )
        from torch._functorch._aot_autograd.schemas import AOTConfig
        from torch._functorch.aot_autograd import aot_function
        from torch._prims_common import CUDARngStateHelper

        aot_cfg = AOTConfig(
            fw_compiler=lambda gm, _: gm,
            bw_compiler=lambda gm, _: gm,
            partition_fn=lambda gm, _: (gm, gm),
            decompositions={},
            num_params_buffers=0,
            aot_id=0,
            keep_inference_input_mutations=False,
        )
        wrapper = FunctionalizedRngRuntimeWrapper()

        def fake_rng_state(_fake_mode=None):
            return (
                torch.tensor(0, dtype=torch.int64),
                torch.tensor(0, dtype=torch.int64),
            )

        with (
            patch.object(
                CUDARngStateHelper,
                "get_torch_state_as_tuple",
                staticmethod(fake_rng_state),
            ),
            patch.object(
                CUDARngStateHelper,
                "set_new_offset",
                staticmethod(lambda offset, _fake_mode=None: None),
            ),
        ):
            # Guard that pre_compile reads fw_metadata.is_rng_op_functionalized
            # (matching post_compile) rather than reading config directly.
            with functorch_config.patch(functionalize_rng_ops=True), FakeTensorMode():
                args_no_rng: list = [torch.empty(2)]
                wrapper.pre_compile(
                    fx.GraphModule({}, fx.Graph()),
                    args_no_rng,
                    aot_cfg,
                    fw_metadata=_make_meta(is_rng_op_functionalized=False),
                )
                self.assertEqual(len(args_no_rng), 1)

                args_with_rng: list = [torch.empty(2)]
                wrapper.pre_compile(
                    fx.GraphModule({}, fx.Graph()),
                    args_with_rng,
                    aot_cfg,
                    fw_metadata=_make_meta(is_rng_op_functionalized=True),
                )
                self.assertEqual(len(args_with_rng), 3)

            # Inference with functionalize_rng_ops=True:
            # create_functionalized_rng_ops_wrapper already appends (seed, offset)
            # so fw_module has 3 placeholders and must receive 3 (not 5) example inputs.
            seen_arities, checking_compiler = _make_arity_spy_compiler()
            with functorch_config.patch(debug_assert=True, functionalize_rng_ops=True):
                cf = aot_function(lambda x: x + 1, checking_compiler)
                x = torch.randn(4)
                self.assertEqual(cf(x), x + 1)
                self.assertEqual(seen_arities, [(3, 3)])

    def test_compiled_fw_in_layout_and_debug_input_validation(self):
        from torch._functorch._aot_autograd.descriptors import (
            ForwardTokenAOTInput,
            PhiloxForwardBaseOffsetAOTInput,
            PhiloxForwardSeedAOTInput,
        )
        from torch._functorch._aot_autograd.graph_compile import (
            _debug_validate_fw_input_layout,
        )

        outer_meta = _make_meta(
            num_inputs=2,
            num_tokens=1,
            is_rng_op_functionalized=True,
            num_graphsafe_rng_states=3,
        )

        # Plain (non-subclass) layout uses outer_meta.input_info directly
        plain_in = compiled_fw_in_layout(outer_meta, None, include_graphsafe_rng=True)
        self.assertIsInstance(plain_in, ForwardInputLayout)
        self.assertEqual(
            plain_in[FwIn.FW_TOKENS], SegmentSlice((FwIn.FW_TOKENS,), 0, 1)
        )
        self.assertEqual(plain_in[FwIn.PRIMALS], SegmentSlice((FwIn.PRIMALS,), 1, 3))
        self.assertEqual(
            plain_in[FwIn.GRAPHSAFE_RNG], SegmentSlice((FwIn.GRAPHSAFE_RNG,), 3, 6)
        )
        self.assertEqual(
            plain_in[FwIn.RNG_SEED_OFFSET], SegmentSlice((FwIn.RNG_SEED_OFFSET,), 6, 8)
        )
        self.assertEqual(plain_in.total, 8)

        # Subclass layout uses unwrapped inner_meta.input_info for PRIMALS
        inner_meta = _make_meta(num_inputs=5)
        sub_meta = SubclassMeta()
        sub_meta.fw_metadata = inner_meta
        tr_in = compiled_fw_in_layout(outer_meta, sub_meta, include_graphsafe_rng=True)
        self.assertEqual(tr_in[FwIn.PRIMALS], SegmentSlice((FwIn.PRIMALS,), 1, 6))
        self.assertEqual(
            tr_in[FwIn.GRAPHSAFE_RNG], SegmentSlice((FwIn.GRAPHSAFE_RNG,), 6, 9)
        )
        self.assertEqual(
            tr_in[FwIn.RNG_SEED_OFFSET], SegmentSlice((FwIn.RNG_SEED_OFFSET,), 9, 11)
        )
        self.assertEqual(tr_in.total, 11)

        # Inference compiled layout omits GRAPHSAFE_RNG
        inf_in = compiled_fw_in_layout(
            outer_meta, sub_meta, include_graphsafe_rng=False
        )
        self.assertNotIn(FwIn.GRAPHSAFE_RNG, inf_in)
        with self.assertRaisesRegex(KeyError, "graphsafe_rng"):
            _ = inf_in[FwIn.GRAPHSAFE_RNG]
        self.assertEqual(
            inf_in[FwIn.RNG_SEED_OFFSET], SegmentSlice((FwIn.RNG_SEED_OFFSET,), 6, 8)
        )
        self.assertEqual(inf_in.total, 8)

        # Debug validator passes on canonical order and reports labeled errors
        from torch._functorch._aot_autograd.descriptors import DummyAOTInput

        meta = _make_meta(
            num_inputs=2,
            num_tokens=1,
            is_rng_op_functionalized=True,
            num_graphsafe_rng_states=1,
        )

        def build_fw_in_gm(specs):
            g = fx.Graph()
            phs = []
            for name, desc, val in specs:
                p = g.placeholder(name)
                if desc is not None:
                    p.meta["desc"] = desc
                if val is not None:
                    p.meta["val"] = val
                phs.append(p)
            g.output((phs[0],))
            return fx.GraphModule({}, g)

        t_a = torch.empty(2, 3, dtype=torch.float32)
        t_b = torch.empty(4, 5, dtype=torch.float64)
        # Use distinct tensor instances in placeholder meta["val"] vs valid_args
        # so the accept path exercises the dtype/ndim/shape comparison rather
        # than short-circuiting on `p_val is arg`.
        valid_specs = [
            ("token0", ForwardTokenAOTInput(0), None),
            ("primals_1", None, torch.empty_like(t_a)),
            ("primals_2", None, torch.empty_like(t_b)),
            ("fwd_rng_state_0", None, None),
            ("fwd_seed", PhiloxForwardSeedAOTInput(), None),
            ("fwd_base_offset", PhiloxForwardBaseOffsetAOTInput(), None),
        ]
        valid_args = [None, t_a, t_b, None, None, None]
        gm = build_fw_in_gm(valid_specs)
        _debug_validate_fw_input_layout(gm, valid_args, meta, None, is_inference=False)

        # Inference layout (no GRAPHSAFE_RNG) and DummyAOTInput pass cleanly
        inf_specs = [
            ("token0", DummyAOTInput(0), None),
            ("primals_1", None, torch.empty_like(t_a)),
            ("primals_2", None, torch.empty_like(t_b)),
            ("arg3_1", DummyAOTInput(1), None),
            ("arg4_1", DummyAOTInput(2), None),
        ]
        _debug_validate_fw_input_layout(
            build_fw_in_gm(inf_specs),
            [None, t_a, t_b, None, None],
            meta,
            None,
            is_inference=True,
        )

        with self.subTest("args_count_mismatch"):
            with self.assertRaisesRegex(
                AssertionError, r"forward adjusted_flat_args length.*ForwardInputLayout"
            ):
                _debug_validate_fw_input_layout(
                    gm, valid_args[:-1], meta, None, is_inference=False
                )

        with self.subTest("placeholder_count_mismatch"):
            with self.assertRaisesRegex(
                AssertionError, r"forward graph placeholder count.*ForwardInputLayout"
            ):
                _debug_validate_fw_input_layout(
                    build_fw_in_gm(valid_specs[:-1]),
                    valid_args,
                    meta,
                    None,
                    is_inference=False,
                )

        with self.subTest("swapped_primal_args_shape_dtype"):
            with self.assertRaisesRegex(AssertionError, r"primal slot 0 mismatch"):
                _debug_validate_fw_input_layout(
                    gm,
                    [None, t_b, t_a, None, None, None],
                    meta,
                    None,
                    is_inference=False,
                )

        with self.subTest("swapped_primal_args_same_dtype_diff_shape"):
            t_a_diff = torch.empty(3, 2, dtype=torch.float32)
            with self.assertRaisesRegex(
                AssertionError, r"primal slot 0 mismatch.*\(2, 3\).*\(3, 2\)"
            ):
                _debug_validate_fw_input_layout(
                    gm,
                    [None, t_a_diff, t_b, None, None, None],
                    meta,
                    None,
                    is_inference=False,
                )

        bad_cases = [
            (
                "bad_token_desc",
                [("token0", PhiloxForwardSeedAOTInput(), None), *valid_specs[1:]],
                r"FwIn\.FW_TOKENS",
            ),
            (
                "non_primal_desc_in_primals",
                [
                    valid_specs[0],
                    ("primals_1", ForwardTokenAOTInput(1), t_a),
                    *valid_specs[2:],
                ],
                r"FwIn\.PRIMALS",
            ),
            (
                "rng_state_name_in_primals",
                [
                    valid_specs[0],
                    ("fwd_rng_state_bad", None, t_a),
                    *valid_specs[2:],
                ],
                r"FwIn\.PRIMALS",
            ),
            (
                "graphsafe_rng_after_seed_offset",
                [
                    *valid_specs[:3],
                    valid_specs[4],
                    valid_specs[5],
                    valid_specs[3],
                ],
                r"FwIn\.GRAPHSAFE_RNG",
            ),
            (
                "swapped_offset_seed_desc",
                [*valid_specs[:4], valid_specs[5], valid_specs[4]],
                r"RNG_SEED_OFFSET\[0\].*PhiloxForwardSeedAOTInput",
            ),
            (
                "swapped_offset_seed_no_desc_name_check",
                [
                    *valid_specs[:4],
                    ("fwd_base_offset", None, None),
                    ("fwd_seed", None, None),
                ],
                r"RNG_SEED_OFFSET\[0\].*fwd_seed",
            ),
            (
                "fwd_seed_in_primals_no_desc",
                [
                    valid_specs[0],
                    ("fwd_seed", None, None),
                    valid_specs[2],
                    valid_specs[3],
                    valid_specs[1],
                    valid_specs[5],
                ],
                r"FwIn\.PRIMALS.*non-primal segment",
            ),
        ]
        for name, specs, regex in bad_cases:
            with self.subTest(name):
                with self.assertRaisesRegex(AssertionError, regex):
                    _debug_validate_fw_input_layout(
                        build_fw_in_gm(specs),
                        valid_args,
                        meta,
                        None,
                        is_inference=False,
                    )

    def test_debug_validate_partitioned_saved_outputs(self):
        from torch._functorch._aot_autograd._partitioner_utils import (
            _debug_validate_partitioned_saved_outputs,
        )
        from torch._library.fake_class_registry import FakeScriptObject
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        shape_env = ShapeEnv()
        s0 = shape_env.create_unbacked_symint()
        s1 = shape_env.create_unbacked_symint()
        opq_val = FakeScriptObject(object(), "dummy_opaque", None)
        opq_val2 = FakeScriptObject(object(), "dummy_opaque2", None)

        meta_by_name = {
            "vc": {"val": torch.empty(2, dtype=torch.float32)},
            "vc_same_rank": {"val": torch.empty(3, dtype=torch.float32)},
            "vc2": {"val": torch.empty(2, 2, dtype=torch.float16)},
            "no_vc": {
                "saved_tensor_with_no_vc_check": True,
                "val": torch.empty(2, dtype=torch.float32),
            },
            "opq": {"val": opq_val},
            "opq2": {"val": opq_val2},
            "sym": {"val": s0},
            "sym2": {"val": s1},
        }

        def make_fw_bw(fw_order, bw_order, descs=None, extra_bw_ph=None):
            fw_g = fx.Graph()
            fw_user = fw_g.placeholder("user_out")
            fw_saved = []
            for name in fw_order:
                n = fw_g.placeholder(name)
                n.meta.update(meta_by_name[name])
                fw_saved.append(n)
            out_n = fw_g.output((fw_user, *fw_saved))
            if descs is not None:
                out_n.meta["desc"] = descs

            bw_g = fx.Graph()
            bw_ps = []
            for name in bw_order:
                p = bw_g.placeholder(name)
                p.meta.update(meta_by_name[name])
                bw_ps.append(p)
            if extra_bw_ph is not None:
                bw_g.placeholder(extra_bw_ph)
            bw_g.placeholder("tangents_1")
            bw_g.output((bw_ps[0],))
            return fx.GraphModule({}, fw_g), fx.GraphModule({}, bw_g)

        valid_descs = [
            PlainAOTOutput(0),
            SavedForBackwardsAOTOutput(0),
            SavedForBackwardsNoVcCheckAOTOutput(1),
            SavedForBackwardsAOTOutput(2),
            SavedForBackwardsAOTOutput(3),
        ]
        fw_ok, bw_ok = make_fw_bw(
            ("vc", "no_vc", "opq", "sym"),
            ("sym", "vc", "no_vc", "opq"),
            descs=valid_descs,
        )
        _debug_validate_partitioned_saved_outputs(fw_ok, bw_ok, num_fwd_outputs=1)

        with self.subTest("fw_out_of_order"):
            fw_m, bw_m = make_fw_bw(
                ("no_vc", "vc", "opq", "sym"), ("sym", "vc", "no_vc", "opq")
            )
            with self.assertRaisesRegex(
                AssertionError,
                r"FwOut\.SAVED_TENSORS_NO_VC, expected FwOut\.SAVED_TENSORS_VC",
            ):
                _debug_validate_partitioned_saved_outputs(fw_m, bw_m, num_fwd_outputs=1)

        with self.subTest("bw_segment_mismatch"):
            fw_m, bw_m = make_fw_bw(
                ("vc", "no_vc", "opq", "sym"), ("sym", "no_vc", "vc", "opq")
            )
            with self.assertRaisesRegex(
                AssertionError,
                r"backward placeholder 1.*BwIn\.SAVED_TENSORS_NO_VC.*BwIn\.SAVED_TENSORS_VC",
            ):
                _debug_validate_partitioned_saved_outputs(fw_m, bw_m, num_fwd_outputs=1)

        with self.subTest("missing_bw_saved_placeholder"):
            fw_m, bw_m = make_fw_bw(("vc", "vc2", "sym"), ("sym", "vc"))
            with self.assertRaisesRegex(
                AssertionError,
                r"tangents_1.*BwIn\.SAVED_TENSORS_VC.*missing saved backward input",
            ):
                _debug_validate_partitioned_saved_outputs(fw_m, bw_m, num_fwd_outputs=1)

        with self.subTest("extra_bw_saved_placeholder"):
            fw_m, bw_m = make_fw_bw(
                ("vc", "sym"), ("sym", "vc"), extra_bw_ph="extra_saved"
            )
            with self.assertRaisesRegex(
                AssertionError, r"extra_saved.*extra saved input"
            ):
                _debug_validate_partitioned_saved_outputs(fw_m, bw_m, num_fwd_outputs=1)

        with self.subTest("within_segment_tensor_swap"):
            fw_m, bw_m = make_fw_bw(("vc", "vc2", "sym"), ("sym", "vc2", "vc"))
            with self.assertRaisesRegex(
                AssertionError, r"saved tensor mismatch at BwIn\.SAVED_TENSORS_VC\[0\]"
            ):
                _debug_validate_partitioned_saved_outputs(fw_m, bw_m, num_fwd_outputs=1)

        with self.subTest("same_dtype_rank_diff_shape_swap"):
            fw_m, bw_m = make_fw_bw(
                ("vc", "vc_same_rank", "sym"), ("sym", "vc_same_rank", "vc")
            )
            with self.assertRaisesRegex(
                AssertionError,
                r"saved tensor mismatch at BwIn\.SAVED_TENSORS_VC\[0\].*\(2,\).*\(3,\)",
            ):
                _debug_validate_partitioned_saved_outputs(fw_m, bw_m, num_fwd_outputs=1)

        with self.subTest("swapped_saved_symints"):
            fw_m, bw_m = make_fw_bw(("vc", "sym", "sym2"), ("sym2", "sym", "vc"))
            with self.assertRaisesRegex(
                AssertionError, r"saved SymInt mismatch at BwIn\.SAVED_SYMINTS\[0\]"
            ):
                _debug_validate_partitioned_saved_outputs(fw_m, bw_m, num_fwd_outputs=1)

        with self.subTest("swapped_saved_opaque"):
            fw_m, bw_m = make_fw_bw(("vc", "opq", "opq2"), ("vc", "opq2", "opq"))
            with self.assertRaisesRegex(
                AssertionError, r"saved opaque mismatch at BwIn\.SAVED_OPAQUE\[0\]"
            ):
                _debug_validate_partitioned_saved_outputs(fw_m, bw_m, num_fwd_outputs=1)

        with self.subTest("wrong_desc_length"):
            fw_m, bw_m = make_fw_bw(
                ("vc", "no_vc", "opq", "sym"),
                ("sym", "vc", "no_vc", "opq"),
                descs=valid_descs[:-1],
            )
            with self.assertRaisesRegex(
                AssertionError, r"output desc length \(4\) != output count \(5\)"
            ):
                _debug_validate_partitioned_saved_outputs(fw_m, bw_m, num_fwd_outputs=1)

        with self.subTest("wrong_desc_idx"):
            bad_idx_descs = list(valid_descs)
            bad_idx_descs[2] = SavedForBackwardsNoVcCheckAOTOutput(5)
            fw_m, bw_m = make_fw_bw(
                ("vc", "no_vc", "opq", "sym"),
                ("sym", "vc", "no_vc", "opq"),
                descs=bad_idx_descs,
            )
            with self.assertRaisesRegex(
                AssertionError,
                r"saved desc\[1\] is SavedForBackwardsNoVcCheckAOTOutput\(idx=5\), "
                r"expected SavedForBackwardsNoVcCheckAOTOutput\(idx=1\)",
            ):
                _debug_validate_partitioned_saved_outputs(fw_m, bw_m, num_fwd_outputs=1)

        with self.subTest("wrong_desc_class"):
            bad_cls_descs = list(valid_descs)
            bad_cls_descs[2] = SavedForBackwardsAOTOutput(1)
            fw_m, bw_m = make_fw_bw(
                ("vc", "no_vc", "opq", "sym"),
                ("sym", "vc", "no_vc", "opq"),
                descs=bad_cls_descs,
            )
            with self.assertRaisesRegex(
                AssertionError,
                r"saved desc\[1\] is SavedForBackwardsAOTOutput\(idx=1\), "
                r"expected SavedForBackwardsNoVcCheckAOTOutput\(idx=1\)",
            ):
                _debug_validate_partitioned_saved_outputs(fw_m, bw_m, num_fwd_outputs=1)

    @skipIfTorchDynamo(
        "Invokes torch.compile directly with built-in partitioners to verify validator wiring"
    )
    def test_builtin_partitioners_validate_saved_outputs_under_debug_assert(self):
        from unittest.mock import patch

        from torch._functorch import partitioners as part_mod

        class _StashNoVcFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                # Distinct compute-heavy ops so both default_partition and min_cut
                # save both the VC tensor and the no-vc-check stashed tensor, plus
                # a SymInt from the dynamic input shape used in backward.
                stashed = torch.mm(x, x)
                saved = torch.mm(x, x + 1.0)
                ctx.stashed = stashed
                ctx.n = x.shape[0]
                ctx.save_for_backward(saved)
                return (stashed + saved).sin()

            @staticmethod
            def backward(ctx, grad):
                (saved,) = ctx.saved_tensors
                return (torch.mm(grad, ctx.stashed) + grad * saved) / ctx.n

        def fn(x):
            return _StashNoVcFn.apply(x)

        for name, part_fn in (
            ("default_partition", part_mod.default_partition),
            (
                "min_cut_rematerialization_partition",
                part_mod.min_cut_rematerialization_partition,
            ),
        ):
            seen_descs: list[list[object]] = []
            seen_fw_last_val: list[object] = []
            seen_bw_first_val: list[object] = []

            def spy_fw(gm, example_inputs):
                out_n = next(reversed(gm.graph.find_nodes(op="output")))
                seen_descs.append(list(out_n.meta.get("desc", [])))
                seen_fw_last_val.append(out_n.args[0][-1].meta.get("val"))
                return gm

            def spy_bw(gm, example_inputs):
                first_ph = next(iter(gm.graph.find_nodes(op="placeholder")))
                seen_bw_first_val.append(first_ph.meta.get("val"))
                return gm

            with (
                self.subTest(partitioner=name),
                functorch_config.patch(debug_assert=True),
                patch.object(
                    part_mod,
                    "_debug_validate_partitioned_saved_outputs",
                    wraps=part_mod._debug_validate_partitioned_saved_outputs,
                ) as spy_validate,
            ):
                x0 = torch.randn(4, 4)
                x = x0.clone().requires_grad_(True)
                xe = x0.clone().requires_grad_(True)
                cf = torch.compile(
                    fn,
                    backend=aot_autograd(
                        fw_compiler=spy_fw,
                        bw_compiler=spy_bw,
                        partition_fn=part_fn,
                    ),
                    dynamic=True,
                    fullgraph=True,
                )
                out = cf(x)
                out.sum().backward()
                oute = fn(xe)
                oute.sum().backward()
                self.assertEqual(out, oute)
                self.assertEqual(x.grad, xe.grad)
                self.assertEqual(spy_validate.call_count, 1)
                self.assertEqual(len(seen_descs), 1)
                vc_idxs = [
                    i
                    for i, d in enumerate(seen_descs[0])
                    if type(d) is SavedForBackwardsAOTOutput
                ]
                no_vc_idxs = [
                    i
                    for i, d in enumerate(seen_descs[0])
                    if type(d) is SavedForBackwardsNoVcCheckAOTOutput
                ]
                self.assertTrue(vc_idxs, f"missing VC desc in {seen_descs[0]}")
                self.assertTrue(no_vc_idxs, f"missing no-vc desc in {seen_descs[0]}")
                self.assertLess(vc_idxs[0], no_vc_idxs[0])
                self.assertIsInstance(seen_fw_last_val[0], torch.SymInt)
                self.assertIsInstance(seen_bw_first_val[0], torch.SymInt)


def _make_arity_spy_compiler():
    seen_arities: list[tuple[int, int]] = []

    def checking_compiler(gm, example_inputs):
        phs = list(gm.graph.find_nodes(op="placeholder"))
        seen_arities.append((len(phs), len(example_inputs)))
        return gm

    return seen_arities, checking_compiler


class TestAOTAutogradLayoutsDevice(TestCase):
    hw_classification = HardwareClassification.CUDA

    @skipIfTorchDynamo(
        "Invokes aot_function/torch.compile directly with functionalized RNG"
    )
    def test_functionalized_rng_inference_and_graphsafe_order(self, device):
        from torch._functorch.aot_autograd import aot_function
        from torch._functorch.partitioners import min_cut_rematerialization_partition
        from torch._higher_order_ops.wrap import tag_activation_checkpoint

        seen_arities, checking_compiler = _make_arity_spy_compiler()

        with functorch_config.patch(debug_assert=True, functionalize_rng_ops=True):
            # Real CUDA inference RNG op: must not double-append (seed, offset)
            cf_cuda = aot_function(lambda t: torch.rand_like(t) + t, checking_compiler)
            xc = torch.randn(4, device=device)
            out_c = cf_cuda(xc)
            self.assertEqual(out_c.shape, xc.shape)
            self.assertEqual(seen_arities, [(3, 3)])

            # Combined functionalize_rng_ops + graphsafe_rng_functionalization on
            # CUDA: functionalize_rng_ops adds fwd_seed/fwd_base_offset while
            # tag_activation_checkpoint around aten.randperm.default forces a
            # non-Philox recomputable RNG op through graphsafe_rng_functionalization
            # so both fwd_rng_state_0 and fwd_seed appear in the same forward graph.
            seen_fw_phs: list[list[str]] = []

            def ph_spy_fw(gm, example_inputs):
                phs = [n.name for n in gm.graph.find_nodes(op="placeholder")]
                seen_fw_phs.append(phs)
                self.assertEqual(len(phs), len(example_inputs))
                return gm

            body_g = fx.Graph()
            gt = body_g.placeholder("t")
            gp = body_g.call_function(
                torch.ops.aten.randperm.default,
                (16,),
                {"device": torch.device(device)},
            )
            gf = body_g.call_function(
                torch.ops.prims.convert_element_type.default, (gp, torch.float32)
            )
            gm_mul = body_g.call_function(torch.ops.aten.mul.Tensor, (gt, gf))
            gm_sin = body_g.call_function(torch.ops.aten.sin.default, (gm_mul,))
            gm_sq = body_g.call_function(torch.ops.aten.mul.Tensor, (gm_sin, gm_sin))
            body_g.output((gm_sq,))
            body_gm = fx.GraphModule({}, body_g)

            def combined_fn(t):
                return tag_activation_checkpoint(body_gm, t)[
                    0
                ] + torch.nn.functional.dropout(t, p=0.5)

            with functorch_config.patch(graphsafe_rng_functionalization=True):
                cf_train = torch.compile(
                    combined_fn,
                    backend=aot_autograd(
                        fw_compiler=ph_spy_fw,
                        bw_compiler=lambda gm, _: gm,
                        partition_fn=min_cut_rematerialization_partition,
                    ),
                    fullgraph=True,
                )
                xt = torch.randn(16, device=device, requires_grad=True)
                yt = cf_train(xt)
                yt.sum().backward()
                self.assertEqual(len(seen_fw_phs), 1)
                phs = seen_fw_phs[0]
                rng_idxs = [
                    i for i, n in enumerate(phs) if n.startswith("fwd_rng_state_")
                ]
                seed_idxs = [i for i, n in enumerate(phs) if n.startswith("fwd_seed")]
                self.assertTrue(rng_idxs, f"missing fwd_rng_state_* in {phs}")
                self.assertTrue(seed_idxs, f"missing fwd_seed in {phs}")
                self.assertLess(rng_idxs[0], seed_idxs[0])
                self.assertIsNotNone(xt.grad)


instantiate_device_type_tests(TestAOTAutogradLayoutsDevice, globals(), only_for="cuda")


if __name__ == "__main__":
    run_tests()
