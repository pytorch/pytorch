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
    PARTITIONER_SAVED_COUNTS_META_KEY,
    raw_returns_layout,
    runtime_fw_out_layout,
    SegmentLayout,
    SegmentNotInLayoutError,
    SegmentSlice,
)
from torch._functorch._aot_autograd.runtime_wrappers import (
    apply_fw_post_compile_wrappers,
    apply_outer_post_compile_wrappers,
    FunctionalizedRngRuntimeWrapper,
)
from torch._functorch._aot_autograd.schemas import (
    AOTConfig,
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
        self.assertNotEqual(FwOut.RNG_OFFSET, BwOut.RNG_OFFSET)
        self.assertNotEqual(FwOut.SAVED_SYMINTS, BwIn.SAVED_SYMINTS)
        self.assertNotEqual(FwOut.SAVED_TENSORS_VC, BwIn.SAVED_TENSORS_VC)
        self.assertNotEqual(BwIn.BW_TOKENS, BwOut.BW_TOKENS)
        self.assertNotEqual(FwOut.RNG_OFFSET, "rng_offset")

    def test_segment_slice_value_semantics_and_indexing(self):
        s = SegmentSlice((FwOut.USER_OUTPUTS,), start=4, stop=6)
        self.assertEqual(s.name, "user_outputs")
        self.assertEqual(s.slice, slice(4, 6))
        self.assertEqual(s.slice_src, "4:6")
        self.assertEqual(len(s), 2)
        self.assertTrue(bool(s))
        self.assertEqual(list(s.indices()), [4, 5])
        self.assertEqual(s.index(0), 4)
        self.assertEqual(s.index(1), 5)
        with self.assertRaises(IndexError):
            s.index(-1)
        with self.assertRaises(IndexError):
            s.index(2)
        with self.assertRaises(AssertionError):
            s.single_index()

        empty = SegmentSlice((FwOut.INTERMEDIATE_BASES,), start=6, stop=6)
        self.assertEqual(len(empty), 0)
        self.assertFalse(bool(empty))
        self.assertEqual(list(empty.indices()), [])
        with self.assertRaises(IndexError):
            empty.index(0)
        with self.assertRaises(AssertionError):
            empty.single_index()

        single = SegmentSlice((FwOut.RNG_OFFSET,), start=6, stop=7)
        self.assertEqual(single.single_index(), 6)

        self.assertEqual(s, SegmentSlice((FwOut.USER_OUTPUTS,), start=4, stop=6))
        self.assertEqual(hash(s), hash(SegmentSlice((FwOut.USER_OUTPUTS,), 4, 6)))
        self.assertNotEqual(s, SegmentSlice((BwIn.TANGENTS,), start=4, stop=6))

        with self.assertRaises(ValueError):
            SegmentSlice((), start=0, stop=0)
        with self.assertRaises(ValueError):
            SegmentSlice((FwOut.USER_OUTPUTS,), start=-1, stop=1)
        with self.assertRaises(ValueError):
            SegmentSlice((FwOut.USER_OUTPUTS,), start=3, stop=2)

    def test_layout_construction_validation(self):
        with self.assertRaises(TypeError):
            SegmentLayout([(FwOut.USER_OUTPUTS, 1)])

        # Out of canonical order
        with self.assertRaises(ValueError):
            ForwardOutputLayout([(FwOut.USER_OUTPUTS, 1), (FwOut.MUTATED_INPUTS, 1)])

        # Duplicate segment
        with self.assertRaises(ValueError):
            ForwardOutputLayout([(FwOut.USER_OUTPUTS, 1), (FwOut.USER_OUTPUTS, 0)])

        # Negative and bool counts
        with self.assertRaises(ValueError):
            ForwardOutputLayout([(FwOut.USER_OUTPUTS, -1)])
        with self.assertRaises(ValueError):
            ForwardOutputLayout([(FwOut.USER_OUTPUTS, True)])

        # Wrong boundary enum
        with self.assertRaises(TypeError):
            ForwardOutputLayout([(BwIn.TANGENTS, 1)])  # type: ignore[list-item]

    def test_membership_lookup_and_error_types(self):
        layout = ForwardOutputLayout(
            [
                (FwOut.MUTATED_INPUTS, 0),
                (FwOut.USER_OUTPUTS, 2),
                (FwOut.INTERMEDIATE_BASES, 1),
            ]
        )

        # Schema membership vs truthiness
        self.assertIn(FwOut.MUTATED_INPUTS, layout)
        self.assertFalse(bool(layout.mutated_inputs()))
        self.assertIn(FwOut.USER_OUTPUTS, layout)
        self.assertTrue(bool(layout.user_outputs()))
        self.assertNotIn(FwOut.SAVED_SYMINTS, layout)
        self.assertNotIn(BwIn.SAVED_SYMINTS, layout)
        self.assertNotIn("user_outputs", layout)

        # Strict lookup raises SegmentNotInLayoutError (LookupError, NOT AttributeError)
        self.assertTrue(issubclass(SegmentNotInLayoutError, LookupError))
        self.assertFalse(issubclass(SegmentNotInLayoutError, AttributeError))
        with self.assertRaises(SegmentNotInLayoutError):
            _ = layout[FwOut.SAVED_SYMINTS]
        with self.assertRaises(SegmentNotInLayoutError):
            layout.saved_symints()

        # Non-raising lookup
        self.assertIsNone(layout.get(FwOut.SAVED_SYMINTS))
        self.assertEqual(
            layout.get(FwOut.MUTATED_INPUTS),
            SegmentSlice((FwOut.MUTATED_INPUTS,), 0, 0),
        )
        self.assertEqual(
            layout.get(FwOut.USER_OUTPUTS),
            SegmentSlice((FwOut.USER_OUTPUTS,), 0, 2),
        )

        # Cross-enum lookup raises TypeError even on .get()
        with self.assertRaises(TypeError):
            _ = layout[BwIn.TANGENTS]  # type: ignore[index]
        with self.assertRaises(TypeError):
            layout.get(BwIn.TANGENTS)  # type: ignore[arg-type]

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

        span = layout.raw_returns()
        self.assertEqual(span.name, "mutated_inputs+user_outputs+intermediate_bases")
        self.assertEqual((span.start, span.stop), (0, 3))

        # Skipping a 0-length intermediate segment MUST fail
        with self.assertRaises(ValueError):
            layout.contiguous_span(FwOut.MUTATED_INPUTS, FwOut.INTERMEDIATE_BASES)
        with self.assertRaises(ValueError):
            layout.contiguous_span(FwOut.INTERMEDIATE_BASES, FwOut.SAVED_TENSORS_VC)

        # Out-of-order or duplicate 0-length segments MUST fail
        with self.assertRaises(ValueError):
            layout.contiguous_span(FwOut.USER_OUTPUTS, FwOut.MUTATED_INPUTS)
        with self.assertRaises(ValueError):
            layout.contiguous_span(FwOut.USER_OUTPUTS, FwOut.USER_OUTPUTS)

        # Empty args and absent segments
        with self.assertRaises(ValueError):
            layout.contiguous_span()
        with self.assertRaises(SegmentNotInLayoutError):
            layout.contiguous_span(FwOut.SAVED_TENSORS_VC, FwOut.SAVED_TENSORS_NO_VC)

    def test_extract_length_and_cross_layout_checks(self):
        compiled = ForwardOutputLayout(
            [
                (FwOut.FW_TOKENS, 1),
                (FwOut.MUTATED_INPUTS, 1),
                (FwOut.USER_OUTPUTS, 2),
                (FwOut.INTERMEDIATE_BASES, 0),
                (FwOut.RNG_OFFSET, 1),
            ]
        )
        runtime = ForwardOutputLayout(
            [
                (FwOut.MUTATED_INPUTS, 1),
                (FwOut.USER_OUTPUTS, 2),
                (FwOut.INTERMEDIATE_BASES, 0),
                (FwOut.RNG_OFFSET, 1),
            ]
        )
        bw_in = BackwardInputLayout(
            [
                (BwIn.SAVED_SYMINTS, 1),
                (BwIn.SAVED_TENSORS_VC, 2),
                (BwIn.SAVED_TENSORS_NO_VC, 1),
            ]
        )

        seq = ["tok", "mut", "u0", "u1", "rng"]
        self.assertEqual(compiled.extract(FwOut.USER_OUTPUTS, seq), ["u0", "u1"])
        self.assertEqual(
            compiled.extract(compiled.raw_returns(), seq), ["mut", "u0", "u1"]
        )
        self.assertEqual(compiled.extract_single(FwOut.RNG_OFFSET, seq), "rng")

        # Length mismatch raises AssertionError
        with self.assertRaises(AssertionError):
            compiled.check_len(seq[:-1])
        with self.assertRaises(AssertionError):
            compiled.extract(FwOut.USER_OUTPUTS, seq[:-1])
        with self.assertRaises(AssertionError):
            compiled.extract_single(FwOut.RNG_OFFSET, seq[:-1])

        # extract_single rejects non-unit segment
        with self.assertRaises(AssertionError):
            compiled.extract_single(FwOut.USER_OUTPUTS, seq)

        # Cross-stage slice swap rejected (offsets differ!)
        runtime_seq = ["mut", "u0", "u1", "rng"]
        with self.assertRaises(ValueError):
            runtime.extract(compiled.user_outputs(), runtime_seq)
        with self.assertRaises(ValueError):
            runtime.extract(compiled.raw_returns(), runtime_seq)

        # Cross-boundary slice swap rejected with TypeError
        with self.assertRaises(TypeError):
            runtime.extract(bw_in.saved_tensors(), runtime_seq)  # type: ignore[arg-type]

    def test_stage_constructors_inference_pre_partition_and_training(self):
        # Pre-partition / inference: saved_* counts are None
        meta_inf = _make_meta(
            num_inputs=2,
            num_mutated=1,
            num_outputs=2,
            num_intermediate_bases=1,
            num_tokens=1,
            is_rng_op_functionalized=True,
            saved_counts=None,
        )
        pre = compiled_fw_out_layout(meta_inf, include_saved=False)
        self.assertEqual(pre.fw_tokens(), SegmentSlice((FwOut.FW_TOKENS,), 0, 1))
        self.assertEqual(
            pre.mutated_inputs(), SegmentSlice((FwOut.MUTATED_INPUTS,), 1, 2)
        )
        self.assertEqual(pre.user_outputs(), SegmentSlice((FwOut.USER_OUTPUTS,), 2, 4))
        self.assertEqual(
            pre.intermediate_bases(), SegmentSlice((FwOut.INTERMEDIATE_BASES,), 4, 5)
        )
        self.assertEqual(pre.rng_offset(), SegmentSlice((FwOut.RNG_OFFSET,), 5, 6))
        self.assertEqual(pre.total, 6)
        with self.assertRaises(SegmentNotInLayoutError):
            pre.saved_tensors()

        # Requesting include_saved=True before categorization without saved_counts fails loudly
        with self.assertRaises(AssertionError):
            compiled_fw_out_layout(meta_inf, include_saved=True)

        # Pre-categorization override via saved_counts=(vc, no_vc, opaque, symints)
        override = compiled_fw_out_layout(
            meta_inf, include_saved=True, saved_counts=(2, 1, 1, 3)
        )
        self.assertEqual(
            override.saved_tensors(),
            SegmentSlice((FwOut.SAVED_TENSORS_VC, FwOut.SAVED_TENSORS_NO_VC), 6, 9),
        )
        self.assertEqual(
            override.saved_opaque(), SegmentSlice((FwOut.SAVED_OPAQUE,), 9, 10)
        )
        self.assertEqual(
            override.saved_symints(), SegmentSlice((FwOut.SAVED_SYMINTS,), 10, 13)
        )
        self.assertEqual(override.total, 13)

        # Inference runtime layout strips tokens and rng_offset
        rt_inf = runtime_fw_out_layout(
            meta_inf, include_saved=False, include_rng_offset=False
        )
        self.assertEqual(rt_inf, raw_returns_layout(meta_inf))
        with self.assertRaises(SegmentNotInLayoutError):
            rt_inf.fw_tokens()
        with self.assertRaises(SegmentNotInLayoutError):
            rt_inf.rng_offset()

        # Full training layout cross-checked against ViewAndMutationMeta.*_slice
        meta_train = _make_meta(
            num_inputs=3,
            num_mutated=1,
            num_outputs=2,
            num_intermediate_bases=1,
            num_tangents=3,
            num_tokens=1,
            num_backward_tokens=2,
            num_graphsafe_rng_states=1,
            is_rng_op_functionalized=True,
            saved_counts=(2, 1, 1, 3),
        )
        rt_train = runtime_fw_out_layout(meta_train, include_saved=True)
        fw_outs = [f"o{i}" for i in range(rt_train.total)]
        self.assertEqual(
            rt_train.extract(rt_train.saved_tensors(), fw_outs),
            fw_outs[meta_train.tensors_saved_for_backwards_slice],
        )
        self.assertEqual(
            rt_train.extract(FwOut.SAVED_TENSORS_VC, fw_outs),
            fw_outs[meta_train.tensors_saved_for_backwards_with_vc_check_slice],
        )
        self.assertEqual(
            rt_train.extract(FwOut.SAVED_TENSORS_NO_VC, fw_outs),
            fw_outs[meta_train.tensors_saved_for_backwards_no_vc_check_slice],
        )
        self.assertEqual(
            rt_train.extract(FwOut.SAVED_OPAQUE, fw_outs),
            fw_outs[meta_train.opaque_objects_saved_for_backwards_slice],
        )
        self.assertEqual(
            rt_train.extract(FwOut.SAVED_SYMINTS, fw_outs),
            fw_outs[meta_train.symints_saved_for_backwards_slice],
        )

        # Older pickled cache entry BC: num_opaque_objects_saved_for_bw is None -> 0
        meta_train.num_opaque_objects_saved_for_bw = None
        rt_legacy = runtime_fw_out_layout(meta_train, include_saved=True)
        self.assertEqual(len(rt_legacy.saved_opaque()), 0)

        # Compiled backward input layout
        meta_train.num_opaque_objects_saved_for_bw = 1
        bw_in = compiled_bw_in_layout(
            meta_train, has_backward_state=True, include_graphsafe_rng=True
        )
        self.assertEqual(
            bw_in.saved_symints(), SegmentSlice((BwIn.SAVED_SYMINTS,), 0, 3)
        )
        self.assertEqual(
            bw_in.saved_tensors_vc(), SegmentSlice((BwIn.SAVED_TENSORS_VC,), 3, 5)
        )
        self.assertEqual(
            bw_in.saved_tensors_no_vc(), SegmentSlice((BwIn.SAVED_TENSORS_NO_VC,), 5, 6)
        )
        self.assertEqual(bw_in.saved_opaque(), SegmentSlice((BwIn.SAVED_OPAQUE,), 6, 7))
        self.assertEqual(bw_in.tangents(), SegmentSlice((BwIn.TANGENTS,), 7, 10))
        self.assertEqual(bw_in.bw_tokens(), SegmentSlice((BwIn.BW_TOKENS,), 10, 12))
        self.assertEqual(
            bw_in.rng_seed_offset(), SegmentSlice((BwIn.RNG_SEED_OFFSET,), 12, 14)
        )
        self.assertEqual(
            bw_in.backward_state(), SegmentSlice((BwIn.BACKWARD_STATE,), 14, 15)
        )
        self.assertEqual(
            bw_in.graphsafe_rng(), SegmentSlice((BwIn.GRAPHSAFE_RNG,), 15, 16)
        )
        self.assertEqual(bw_in.total, 16)

        bw_in_no_gs = compiled_bw_in_layout(
            meta_train, has_backward_state=False, include_graphsafe_rng=False
        )
        self.assertEqual(len(bw_in_no_gs.backward_state()), 0)
        with self.assertRaises(SegmentNotInLayoutError):
            bw_in_no_gs.graphsafe_rng()

        # Compiled backward output layout (no subclass)
        bw_out = compiled_bw_out_layout(meta_train)
        if bw_out is None:
            raise AssertionError("expected BackwardOutputLayout when no subclass meta")
        self.assertIsInstance(bw_out, BackwardOutputLayout)
        self.assertEqual(bw_out.grad_inputs(), SegmentSlice((BwOut.GRAD_INPUTS,), 0, 3))
        self.assertEqual(bw_out.rng_offset(), SegmentSlice((BwOut.RNG_OFFSET,), 3, 4))
        self.assertEqual(bw_out.bw_tokens(), SegmentSlice((BwOut.BW_TOKENS,), 4, 6))
        self.assertEqual(bw_out.total, 6)
        self.assertEqual(
            repr(bw_out),
            "BackwardOutputLayout(grad_inputs=0:3, rng_offset=3:4, bw_tokens=4:6)",
        )
        self.assertEqual(bw_out_trailing_counts(meta_train), (1, 2))

    def test_bw_out_trailing_counts_simplenamespace_mock_bc(self):
        # Matches SimpleNamespace mocks in test_aotdispatch.py that omit
        # num_outputs_rng_offset when is_rng_op_functionalized is False.
        mock_meta = SimpleNamespace(
            is_rng_op_functionalized=False,
            num_backward_tokens=2,
        )
        self.assertEqual(bw_out_trailing_counts(mock_meta), (0, 2))  # type: ignore[arg-type]

        mock_meta_rng = SimpleNamespace(
            is_rng_op_functionalized=True,
            num_outputs_rng_offset=1,
            num_backward_tokens=0,
        )
        self.assertEqual(bw_out_trailing_counts(mock_meta_rng), (1, 0))  # type: ignore[arg-type]

    def test_subclass_layouts_before_and_after_make_runtime_safe(self):
        # Outer: 2 inputs (input 0 is a TwoTensor subclass with arg_count=2, mutated;
        # input 1 is a plain tensor, not mutated); 1 subclass tangent with arg_count=2
        # plus 1 plain tangent.
        with FakeTensorMode():
            fake_sub = torch.empty(2, 2)
        sub_inp = _make_subclass_creation_meta(
            flat_tensor_start_idx=0,
            arg_count=2,
            original_subclass=fake_sub,
        )
        sub_tan = _make_subclass_creation_meta(
            flat_tensor_start_idx=0,
            arg_count=2,
            original_subclass=fake_sub,
        )
        fw_meta = _make_meta(
            num_inputs=2,
            num_mutated=1,
            num_outputs=1,
            num_intermediate_bases=0,
            num_tangents=2,
            num_tokens=1,
            num_backward_tokens=2,
            num_graphsafe_rng_states=1,
            is_rng_op_functionalized=True,
            saved_counts=(3, 1, 0, 2),
            subclass_inp_meta=[sub_inp, PlainTensorMeta(unwrapped_idx=2)],
            subclass_tangent_meta=[sub_tan, PlainTensorMeta(unwrapped_idx=2)],
        )
        # Inner metadata has stale tokens=0, num_backward_tokens=0,
        # num_graphsafe_rng_states=0, and unexpanded mutated inputs=0,
        # while inner user outputs expanded to 2 dense tensors.
        inner_meta = _make_meta(
            num_inputs=3,
            num_mutated=0,
            num_outputs=2,
            num_intermediate_bases=1,
            num_tangents=3,
            num_tokens=0,
            num_backward_tokens=0,
            num_graphsafe_rng_states=0,
            is_rng_op_functionalized=True,
            saved_counts=(3, 1, 0, 2),
        )
        subclass_meta = SubclassMeta()
        subclass_meta.fw_metadata = inner_meta

        def verify_layouts() -> None:
            fw_layout = compiled_fw_out_layout(
                fw_meta, subclass_meta, include_saved=True
            )
            # fw_tokens from fw_meta (1), mutated_inputs expanded via arg_count (2),
            # user_outputs & intermediate_bases from inner_meta (2, 1)
            self.assertEqual(len(fw_layout.fw_tokens()), 1)
            self.assertEqual(len(fw_layout.mutated_inputs()), 2)
            self.assertEqual(len(fw_layout.user_outputs()), 2)
            self.assertEqual(len(fw_layout.intermediate_bases()), 1)
            self.assertEqual(len(fw_layout.rng_offset()), 1)
            self.assertEqual(len(fw_layout.saved_tensors_vc()), 3)
            self.assertEqual(len(fw_layout.saved_tensors_no_vc()), 1)
            self.assertEqual(len(fw_layout.saved_opaque()), 0)
            self.assertEqual(len(fw_layout.saved_symints()), 2)
            self.assertEqual(fw_layout.total, 13)

            bw_layout = compiled_bw_in_layout(
                fw_meta, subclass_meta, has_backward_state=True
            )
            # tangents expanded via subclass_tangent_meta (2 + 1 = 3),
            # bw_tokens & graphsafe_rng from fw_meta (2, 1)
            self.assertEqual(len(bw_layout.tangents()), 3)
            self.assertEqual(len(bw_layout.bw_tokens()), 2)
            self.assertEqual(len(bw_layout.rng_seed_offset()), 2)
            self.assertEqual(len(bw_layout.backward_state()), 1)
            self.assertEqual(len(bw_layout.graphsafe_rng()), 1)

            # Backward output layout returns None under subclasses
            self.assertIsNone(compiled_bw_out_layout(fw_meta, subclass_meta))

        # Before make_runtime_safe()
        verify_layouts()

        # After make_runtime_safe(): original_subclass is None, traced_tangents == []
        fw_meta.make_runtime_safe()
        self.assertIsNone(sub_inp.original_subclass)
        self.assertEqual(fw_meta.traced_tangents, [])
        verify_layouts()

        # Dedupe / synthetic-base reset: subclass_inp_meta == [] falls back to inner_meta
        fw_meta_empty = _make_meta(
            num_inputs=2,
            num_mutated=1,
            num_outputs=1,
            num_intermediate_bases=0,
            saved_counts=(1, 0, 0, 0),
            subclass_inp_meta=[],
        )
        inner_meta_2 = _make_meta(
            num_inputs=3,
            num_mutated=2,
            num_outputs=2,
            num_intermediate_bases=0,
            saved_counts=(1, 0, 0, 0),
        )
        sub_meta_empty = SubclassMeta()
        sub_meta_empty.fw_metadata = inner_meta_2
        fw_layout_empty = compiled_fw_out_layout(
            fw_meta_empty, sub_meta_empty, include_saved=True
        )
        self.assertEqual(len(fw_layout_empty.mutated_inputs()), 2)

        # Subclass graph with zero outer tangents (output_types == []) must yield
        # 0 tangents even if inner_meta.output_types is non-empty.
        fw_meta_no_tangents = _make_meta(
            num_inputs=1,
            num_mutated=0,
            num_outputs=1,
            num_tangents=0,
            saved_counts=(1, 0, 0, 0),
        )
        inner_meta_diff = _make_meta(
            num_inputs=2,
            num_mutated=0,
            num_outputs=2,
            num_tangents=2,
            saved_counts=(1, 0, 0, 0),
        )
        sub_meta_no_tangents = SubclassMeta()
        sub_meta_no_tangents.fw_metadata = inner_meta_diff
        bw_no_tangents = compiled_bw_in_layout(
            fw_meta_no_tangents, sub_meta_no_tangents
        )
        self.assertEqual(len(bw_no_tangents.tangents()), 0)

        # Exact post-trace inner_fw_raw_return_counts on SubclassMeta wins over
        # stale Pass-1 subclass_inp_meta, subclass_fw_graph_out_meta, and
        # pre-from_fun inner_meta counts.
        sub_inp_pre = _make_subclass_creation_meta(
            flat_tensor_start_idx=0, arg_count=5, original_subclass=fake_sub
        )
        sub_out_stale = _make_subclass_creation_meta(
            flat_tensor_start_idx=0, arg_count=25, original_subclass=fake_sub
        )
        fw_meta_dyn = _make_meta(
            num_inputs=1,
            num_mutated=1,
            num_outputs=1,
            num_intermediate_bases=1,
            subclass_inp_meta=[sub_inp_pre],
            subclass_fw_graph_out_meta=[sub_out_stale, sub_out_stale, sub_out_stale],
        )
        inner_meta_dyn = _make_meta(
            num_inputs=5, num_mutated=0, num_outputs=8, num_intermediate_bases=1
        )
        sub_meta_dyn = SubclassMeta()
        sub_meta_dyn.fw_metadata = inner_meta_dyn
        sub_meta_dyn.inner_fw_raw_return_counts = (6, 6, 2)
        fw_dyn_layout = compiled_fw_out_layout(
            fw_meta_dyn, sub_meta_dyn, include_saved=False
        )
        self.assertEqual(
            fw_dyn_layout.mutated_inputs(),
            SegmentSlice((FwOut.MUTATED_INPUTS,), 0, 6),
        )
        self.assertEqual(
            fw_dyn_layout.user_outputs(),
            SegmentSlice((FwOut.USER_OUTPUTS,), 6, 12),
        )
        self.assertEqual(
            fw_dyn_layout.intermediate_bases(),
            SegmentSlice((FwOut.INTERMEDIATE_BASES,), 12, 14),
        )
        self.assertEqual(fw_dyn_layout.total, 14)

        # When inner_fw_raw_return_counts is None (legacy cache / pre-trace),
        # fall back to subclass_inp_meta + inner_meta (never Pass-1 upper-bound
        # subclass_fw_graph_out_meta).
        sub_meta_fallback = SubclassMeta()
        sub_meta_fallback.fw_metadata = _make_meta(
            num_inputs=4, num_mutated=0, num_outputs=4, num_intermediate_bases=0
        )
        fw_meta_nested = _make_meta(
            num_inputs=1,
            num_mutated=0,
            num_outputs=1,
            num_intermediate_bases=0,
            subclass_inp_meta=[sub_out_stale],
            subclass_fw_graph_out_meta=[sub_out_stale],
        )
        fw_fb_layout = compiled_fw_out_layout(
            fw_meta_nested, sub_meta_fallback, include_saved=False
        )
        self.assertEqual(
            fw_fb_layout.user_outputs(), SegmentSlice((FwOut.USER_OUTPUTS,), 0, 4)
        )
        self.assertEqual(fw_fb_layout.total, 4)

        # Validation edge cases: bool/float slice offsets, bool bounds,
        # contradictory saved_counts, mismatched subclass_inp_meta, num_vc < 0, eq/hash.
        with self.assertRaises(TypeError):
            SegmentSlice((FwOut.USER_OUTPUTS,), False, 1)  # type: ignore[arg-type]
        seg2 = SegmentSlice((FwOut.USER_OUTPUTS,), 2, 4)
        with self.assertRaises(TypeError):
            seg2.index(True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            seg2.index(0.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            compiled_fw_out_layout(
                fw_meta_dyn, include_saved=False, saved_counts=(1, 0, 0, 0)
            )
        with self.assertRaises(ValueError):
            runtime_fw_out_layout(
                fw_meta_dyn, include_saved=False, saved_counts=(1, 0, 0, 0)
            )
        with self.assertRaises(ValueError):
            compiled_fw_out_layout(
                fw_meta_dyn,
                include_saved=True,
                saved_counts=(1, 0, 0),  # type: ignore[arg-type]
            )
        bad_inp_meta = _make_meta(
            num_inputs=2,
            num_mutated=1,
            num_outputs=1,
            num_intermediate_bases=0,
            subclass_inp_meta=[sub_inp_pre],
        )
        with self.assertRaises(AssertionError):
            compiled_fw_out_layout(bad_inp_meta, sub_meta_fallback, include_saved=False)
        bad_no_vc = _make_meta(saved_counts=(1, 0, 0, 0))
        bad_no_vc.num_tensors_saved_with_no_vc_check = 5
        with self.assertRaises(AssertionError):
            compiled_fw_out_layout(bad_no_vc, include_saved=True)
        a = ForwardOutputLayout([(FwOut.USER_OUTPUTS, 2)])
        b = ForwardOutputLayout([(FwOut.USER_OUTPUTS, 2)])
        c = ForwardOutputLayout([(FwOut.USER_OUTPUTS, 3)])
        self.assertEqual(a, b)
        self.assertEqual(hash(a), hash(b))
        self.assertNotEqual(a, c)
        self.assertEqual(len({a, b, c}), 2)

    def test_subclass_unwrap_fw_outs_records_exact_inner_counts(self):
        from torch._functorch.aot_autograd import aot_function
        from torch.testing._internal.two_tensor import TwoTensor

        captured: list[tuple] = []

        def fw_compiler(gm, _):
            captured.append(gm)
            return gm

        def fn(x):
            x.add_(1.0)
            return x * 2

        b = TwoTensor(torch.randn(4, 6), torch.randn(4, 6))
        x = (b * 2)[:, :1].detach().requires_grad_(True)
        out = aot_function(
            fn,
            fw_compiler=fw_compiler,
            bw_compiler=lambda gm, _: gm,
            keep_inference_input_mutations=False,
        )(x)
        out.sum().backward()
        self.assertEqual(len(captured), 1)
        self.assertIsInstance(out, TwoTensor)
        self.assertIsNotNone(x.grad)

        # Also verify dynamic-shape specialization records exact inner counts
        # matching compiled_fw_out_layout under torch.compile.
        from unittest.mock import patch

        from torch._functorch._aot_autograd import graph_capture

        seen_sub_metas: list = []
        orig_sub = graph_capture.aot_dispatch_subclass

        def spy_sub(*args, **kwargs):
            info = orig_sub(*args, **kwargs)
            if info.maybe_subclass_meta is not None:
                seen_sub_metas.append(info.maybe_subclass_meta)
            return info

        t1 = TwoTensor(
            torch.randn(4, 5, requires_grad=True),
            torch.randn(4, 5, requires_grad=True),
        )
        t2 = TwoTensor(
            torch.randn(4, 5, requires_grad=True),
            torch.randn(4, 5, requires_grad=True),
        )
        nested = TwoTensor(t1, t2)
        with patch.object(graph_capture, "aot_dispatch_subclass", spy_sub):
            res = torch.compile(
                lambda x_in: x_in * 2,
                backend="aot_eager_decomp_partition",
                dynamic=True,
                fullgraph=True,
            )(nested)
            res.sum().backward()
        self.assertEqual(len(seen_sub_metas), 1)
        sub_meta = seen_sub_metas[0]
        self.assertEqual(sub_meta.inner_fw_raw_return_counts, (0, 4, 0))

    def test_debug_validate_fw_output_descriptors(self):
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

        # Missing or mismatched-length desc is skipped gracefully
        out_n.meta.pop("desc")
        _debug_validate_fw_output_descriptors(fw_mod, meta, None)
        out_n.meta["desc"] = valid_descs[:-1]
        _debug_validate_fw_output_descriptors(fw_mod, meta, None)

        # Misaligned descriptor raises AssertionError
        bad_descs = list(valid_descs)
        bad_descs[7] = SavedForBackwardsAOTOutput(
            1
        )  # VC desc inside SAVED_TENSORS_NO_VC
        out_n.meta["desc"] = bad_descs
        with self.assertRaises(AssertionError):
            _debug_validate_fw_output_descriptors(fw_mod, meta, None)

    def test_debug_assert_end_to_end_training_and_subclass(self):
        with functorch_config.patch(debug_assert=True):

            @torch.compile(backend="aot_eager_decomp_partition")
            def f(x, y):
                x.add_(1)
                z = (x * y).sin()
                return z, z.view(-1)

            x = torch.randn(4, 4, requires_grad=True)
            y = torch.randn(4, 4, requires_grad=True)
            x_in = x + 0
            z, zv = f(x_in, y)
            (z.sum() + zv.sum()).backward()
            self.assertIsNotNone(y.grad)

            @torch.compile(backend="aot_eager")
            def g(t):
                return t * 2 + 1

            a = torch.randn(4, requires_grad=True)
            b = torch.randn(4, requires_grad=True)
            tt = TwoTensor(a, b)
            out = g(tt)
            out.sum().backward()
            self.assertIsInstance(tt.grad, TwoTensor)

    def test_dynamic_noncontiguous_mutated_subclass_layout_matches_graph(self):
        from torch._functorch.aot_autograd import aot_function

        nop = lambda gm, _: gm  # noqa: E731

        with functorch_config.patch(debug_assert=True):
            # Training: mutated non-grad non-contiguous dynamic TwoTensor + grad plain tensor
            def f_xy(x_in, y_in):
                x_in.add_(1.0)
                return x_in, y_in * 2

            b2 = TwoTensor(torch.randn(4, 6), torch.randn(4, 6))
            x2 = (b2 * 2)[:, :1]
            y2 = torch.randn(4, 1, requires_grad=True)
            out_x, out_y = aot_function(
                f_xy, fw_compiler=nop, bw_compiler=nop, dynamic=True
            )(x2, y2)
            out_y.sum().backward()
            self.assertIsInstance(out_x, TwoTensor)
            self.assertIsNotNone(y2.grad)

            # Nested TwoTensor under dynamic=True: Pass-1 subclass_fw_graph_out_meta
            # records upper-bound arg_count (25) while Pass-2 inner graph emits 4.
            t1 = TwoTensor(
                torch.randn(4, 5, requires_grad=True),
                torch.randn(4, 5, requires_grad=True),
            )
            t2 = TwoTensor(
                torch.randn(4, 5, requires_grad=True),
                torch.randn(4, 5, requires_grad=True),
            )
            nt = TwoTensor(t1, t2)
            out_nt = torch.compile(
                lambda z: (z * 2).sin(), backend="aot_eager", dynamic=True
            )(nt)
            out_nt.sum().backward()
            self.assertIsInstance(out_nt, TwoTensor)

            # Nested TwoTensor inference with out-of-graph mutation under dynamic=True
            nt_inf = TwoTensor(
                TwoTensor(torch.randn(3, 5), torch.randn(3, 5)),
                TwoTensor(torch.randn(3, 5), torch.randn(3, 5)),
            )
            out_nt_inf = torch.compile(
                lambda z: (z.mul_(2), z + 1)[1],
                backend="aot_eager",
                dynamic=True,
                fullgraph=True,
            )(nt_inf)
            self.assertIsInstance(out_nt_inf, TwoTensor)

    def test_tracing_context_fw_out_layout_restored_after_compile(self):
        from torch._functorch.aot_autograd import aot_function
        from torch._guards import tracing, TracingContext
        from torch._subclasses.fake_tensor import FakeTensorMode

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

    def test_inductor_compile_fx_forward_mutated_subclass_layout(self):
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

            # Nested TwoTensor inference with out-of-graph mutation under dynamic=True
            nt_inf = TwoTensor(
                TwoTensor(torch.randn(3, 5), torch.randn(3, 5)),
                TwoTensor(torch.randn(3, 5), torch.randn(3, 5)),
            )
            seen_counts.clear()
            out_nt_inf = torch.compile(
                lambda z: (z.mul_(2), z + 1)[1],
                backend=aot_autograd(fw_compiler=checking_fw_compiler),
                dynamic=True,
                fullgraph=True,
            )(nt_inf)
            self.assertEqual(len(seen_counts), 1)
            self.assertEqual(seen_counts[0][0], seen_counts[0][1])
            self.assertIsInstance(out_nt_inf, TwoTensor)

            # Inductor compile_fx_forward alias-marking with mutated dynamic
            # non-contiguous TwoTensor + aliased plain user outputs.
            def f_ind_alias(x_in, y_in):
                x_in.add_(1.0)
                z = (y_in * 2).sin()
                return x_in * 2, z, z.view(-1)

            b3 = TwoTensor(torch.randn(4, 6), torch.randn(4, 6))
            x3 = (b3 * 2)[:, :1]
            y3 = torch.randn(4, 1, requires_grad=True)
            ox3, oz3, ozv3 = torch.compile(
                f_ind_alias, backend="inductor", dynamic=True, fullgraph=True
            )(x3, y3)
            (oz3.sum() + ozv3.sum()).backward()
            self.assertIsInstance(ox3, TwoTensor)
            self.assertIsNotNone(y3.grad)

            # Mutated requires_grad non-leaf TwoTensor returning (TwoTensor, plain)
            # exercises BOTH non-zero user_outputs().start (skipping 2 mutated
            # inner components) AND user_outputs().stop (including all 3 inner
            # user outputs instead of truncating to num_orig_model_outputs=2).
            from unittest.mock import patch

            from torch._inductor import compile_fx as compile_fx_mod

            seen_user_visible: list[list[int]] = []
            orig_compile_fx_forward = compile_fx_mod.compile_fx_forward
            orig_compile_fx_inner = compile_fx_mod.compile_fx_inner

            def spy_compile_fx_inner(gm, *args, **kwargs):
                out_n = next(iter(gm.graph.find_nodes(op="output")))
                seen_user_visible.append(
                    list(out_n.meta.get("user_visible_output_idxs", []))
                )
                return orig_compile_fx_inner(gm, *args, **kwargs)

            def spy_compile_fx_forward(*args, **kwargs):
                kwargs["inner_compile"] = spy_compile_fx_inner
                return orig_compile_fx_forward(*args, **kwargs)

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

            # Non-Node constant (None) inside user_outputs under dynamic-subclass
            # alias fallback must be skipped rather than added to user_visible_output_idxs.
            from torch._guards import tracing, TracingContext
            from torch._inductor.compile_fx import (
                compile_fx_forward,
                CompilerConfigExtra,
            )
            from torch._subclasses.fake_tensor import FakeTensorMode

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
                        cudagraphs=False,
                        graph_id=0,
                        forward_device_index=None,
                        forward_is_cudagraph_partitioned=False,
                    ),
                    inner_compile=fake_inner,
                    is_inference=False,
                )
            self.assertEqual(seen_const_visible, [[0, 1]])

    def test_layout_transitions_strip_prefix_without_and_saved_outputs(self):
        meta = _make_meta(
            num_inputs=2,
            num_mutated=1,
            num_outputs=2,
            num_intermediate_bases=1,
            num_tokens=2,
            is_rng_op_functionalized=True,
            saved_counts=(3, 1, 2, 4),
        )
        compiled = compiled_fw_out_layout(meta, include_saved=True)
        self.assertEqual(
            compiled.saved_outputs(),
            SegmentSlice(
                (
                    FwOut.SAVED_TENSORS_VC,
                    FwOut.SAVED_TENSORS_NO_VC,
                    FwOut.SAVED_OPAQUE,
                    FwOut.SAVED_SYMINTS,
                ),
                7,
                17,
            ),
        )

        # strip_prefix shifts offsets and rejects non-leading or wrong-enum segments
        no_tokens = compiled.strip_prefix(FwOut.FW_TOKENS)
        self.assertEqual(no_tokens, runtime_fw_out_layout(meta, include_saved=True))
        self.assertEqual(
            no_tokens.mutated_inputs(), SegmentSlice((FwOut.MUTATED_INPUTS,), 0, 1)
        )
        self.assertEqual(
            no_tokens.saved_outputs(),
            SegmentSlice(
                (
                    FwOut.SAVED_TENSORS_VC,
                    FwOut.SAVED_TENSORS_NO_VC,
                    FwOut.SAVED_OPAQUE,
                    FwOut.SAVED_SYMINTS,
                ),
                5,
                15,
            ),
        )
        with self.assertRaises(ValueError):
            no_tokens.strip_prefix(FwOut.USER_OUTPUTS)
        with self.assertRaises(TypeError):
            no_tokens.strip_prefix(BwOut.RNG_OFFSET)  # type: ignore[arg-type]

        # without removes non-leading segment and shifts trailing offsets
        no_rng_tr = no_tokens.without(FwOut.RNG_OFFSET)
        self.assertEqual(
            no_rng_tr.saved_outputs(),
            SegmentSlice(
                (
                    FwOut.SAVED_TENSORS_VC,
                    FwOut.SAVED_TENSORS_NO_VC,
                    FwOut.SAVED_OPAQUE,
                    FwOut.SAVED_SYMINTS,
                ),
                4,
                14,
            ),
        )
        inf_compiled = compiled_fw_out_layout(meta, include_saved=False)
        inf_no_tokens = inf_compiled.strip_prefix(FwOut.FW_TOKENS)
        inf_final = inf_no_tokens.without(FwOut.RNG_OFFSET)
        self.assertEqual(inf_final, raw_returns_layout(meta))
        with self.assertRaises(SegmentNotInLayoutError):
            inf_final.without(FwOut.RNG_OFFSET)
        with self.assertRaises(SegmentNotInLayoutError):
            inf_final.saved_outputs()
        with self.assertRaises(TypeError):
            inf_final.without(BwIn.TANGENTS)  # type: ignore[arg-type]

    def test_post_compile_wrapper_builders_layout_transitions_and_guards(self):
        aot_config = AOTConfig(
            fw_compiler=lambda gm, _: gm,
            bw_compiler=lambda gm, _: gm,
            partition_fn=lambda gm, _: (gm, gm),
            decompositions={},
            num_params_buffers=0,
            aot_id=0,
            keep_inference_input_mutations=False,
        )
        dummy_fn = lambda args: args  # noqa: E731

        # Inference with tokens + functionalized RNG -> raw_returns_layout
        inf_meta = _make_meta(
            num_inputs=2,
            num_mutated=1,
            num_outputs=2,
            num_intermediate_bases=1,
            num_tokens=1,
            is_rng_op_functionalized=True,
        )
        _, inf_layout = apply_fw_post_compile_wrappers(
            dummy_fn,
            aot_config,
            fw_metadata=inf_meta,
            maybe_subclass_meta=None,
            is_inference=True,
        )
        self.assertEqual(inf_layout, raw_returns_layout(inf_meta))

        # Autograd with saved outputs -> runtime_fw_out_layout(include_saved=True)
        bw_meta = _make_meta(
            num_inputs=2,
            num_mutated=1,
            num_outputs=1,
            is_rng_op_functionalized=True,
            saved_counts=(2, 1, 0, 1),
        )
        with functorch_config.patch(debug_assert=True):
            _, bw_layout = apply_fw_post_compile_wrappers(
                dummy_fn,
                aot_config,
                fw_metadata=bw_meta,
                maybe_subclass_meta=None,
                is_inference=False,
                num_fw_outs_saved_for_bw=4,
            )
            self.assertEqual(
                bw_layout, runtime_fw_out_layout(bw_meta, include_saved=True)
            )

            # Mismatched num_fw_outs_saved_for_bw fails loudly under debug_assert
            with self.assertRaises(AssertionError):
                apply_fw_post_compile_wrappers(
                    dummy_fn,
                    aot_config,
                    fw_metadata=bw_meta,
                    maybe_subclass_meta=None,
                    is_inference=False,
                    num_fw_outs_saved_for_bw=3,
                )

            # Misconfigured return_new_outs=False on inference fails in outer builder
            _, bad_inf_layout = apply_fw_post_compile_wrappers(
                dummy_fn,
                aot_config,
                fw_metadata=bw_meta,
                maybe_subclass_meta=None,
                is_inference=True,
                functionalized_rng_wrapper=FunctionalizedRngRuntimeWrapper(
                    return_new_outs=False
                ),
            )
            with self.assertRaises(AssertionError):
                apply_outer_post_compile_wrappers(
                    dummy_fn,
                    [],
                    aot_config,
                    fw_metadata=bw_meta,
                    fw_out_layout=bad_inf_layout,
                )

            # Mismatched autograd_compile_spec fields fail loudly under debug_assert
            spec = SimpleNamespace(
                compiled_fw_func=dummy_fn,
                fw_metadata=bw_meta,
                aot_config=aot_config,
                indices_of_inps_to_detach=[0],
                disable_amp=False,
            )
            other_fn = lambda *args: args  # noqa: E731
            other_meta = _make_meta(num_inputs=1, num_mutated=0, num_outputs=1)
            other_cfg = AOTConfig(
                fw_compiler=lambda gm, _: gm,
                bw_compiler=lambda gm, _: gm,
                partition_fn=lambda gm, _: (gm, gm),
                decompositions={},
                num_params_buffers=0,
                aot_id=1,
                keep_inference_input_mutations=False,
            )
            bad_spec_kwargs = [
                {"compiled_fw_func": other_fn},
                {"fw_metadata": other_meta},
                {"aot_config": other_cfg},
                {"indices_of_inps_to_detach": [1]},
                {"disable_amp": True},
            ]
            for overrides in bad_spec_kwargs:
                kw = {
                    "compiled_fw_func": dummy_fn,
                    "fw_metadata": bw_meta,
                    "aot_config": aot_config,
                    "indices_of_inps_to_detach": [0],
                    "disable_amp": False,
                }
                kw.update(overrides)
                with self.assertRaises(AssertionError):
                    apply_outer_post_compile_wrappers(
                        kw["compiled_fw_func"],  # type: ignore[arg-type]
                        [],
                        kw["aot_config"],  # type: ignore[arg-type]
                        fw_metadata=kw["fw_metadata"],  # type: ignore[arg-type]
                        autograd_compile_spec=spec,  # type: ignore[arg-type]
                        indices_of_inps_to_detach=kw["indices_of_inps_to_detach"],  # type: ignore[arg-type]
                        disable_amp=kw["disable_amp"],  # type: ignore[arg-type]
                    )

        # Verify cached graphs with lifted effect tokens (unlift_effect_tokens=False)
        # hit the cache and run cleanly via EffectTokensWrapper for both inference
        # and training (forward + backward effect tokens).
        from torch._dynamo.utils import counters
        from torch._higher_order_ops.effects import _EffectType, _register_effectful_op
        from torch._inductor.utils import fresh_cache

        @torch.library.custom_op("layout_test::effectful_inc", mutates_args=())
        def effectful_inc(x: torch.Tensor) -> torch.Tensor:
            return x + 1

        @effectful_inc.register_fake
        def _(x: torch.Tensor) -> torch.Tensor:
            return torch.empty_like(x)

        effectful_inc.register_autograd(
            lambda ctx, grad: torch.ops.layout_test.effectful_inc(grad)
        )

        eff_handle = _register_effectful_op(
            torch.ops.layout_test.effectful_inc.default, _EffectType.ORDERED
        )
        self.addCleanup(eff_handle.destroy)
        with (
            fresh_cache(),
            functorch_config.patch(
                enable_autograd_cache=True,
                force_autograd_cache=True,
                bundled_autograd_cache=True,
                unlift_effect_tokens=False,
                debug_assert=True,
            ),
            torch._inductor.config.patch(fx_graph_cache=True),
        ):
            counters.clear()
            fn_eff = torch.compile(
                lambda x: torch.ops.layout_test.effectful_inc(x) * 2,
                backend="aot_eager",
            )
            inp = torch.randn(4)
            out1 = fn_eff(inp)
            torch._dynamo.reset()
            out2 = fn_eff(inp)
            self.assertEqual(out1, (inp + 1) * 2)
            self.assertEqual(out2, out1)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_bypass"], 0)

            # Training (forward + backward effect tokens)
            counters.clear()
            x1 = torch.randn(4, requires_grad=True)
            fn_eff(x1).sum().backward()
            torch._dynamo.reset()
            x2 = x1.detach().clone().requires_grad_(True)
            fn_eff(x2).sum().backward()
            self.assertEqual(x2.grad, x1.grad)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_saved"], 1)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)
            self.assertEqual(counters["aot_autograd"]["autograd_cache_bypass"], 0)

    def test_partitioner_fw_graphsafe_rng_before_seed_offset(self):
        from unittest.mock import patch

        from torch._functorch.partitioners import (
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
            "torch._functorch.partitioners.get_default_generator",
            return_value=dummy_gen,
        ):
            last_fw_in, last_bw_in = apply_graphsafe_rng_functionalization(
                fw_m0,
                bw_m0,
                f_rand0,
                b_rand0,
                torch.device("cuda", 0),
                rng_count=0,
                last_fwd_input=last_fw_in,
                last_bwd_input=b_tan,
            )
            apply_graphsafe_rng_functionalization(
                fw_m0,
                bw_m0,
                f_rand1,
                b_rand1,
                torch.device("cuda", 0),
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

    def test_functionalized_rng_pre_compile_gates_and_inference_no_double_append(self):
        from unittest.mock import patch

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
            # pre_compile gates on fw_metadata.is_rng_op_functionalized, not config flag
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
            seen_arities: list[tuple[int, int]] = []

            def checking_compiler(gm, example_inputs):
                phs = list(gm.graph.find_nodes(op="placeholder"))
                seen_arities.append((len(phs), len(example_inputs)))
                return gm

            with functorch_config.patch(debug_assert=True, functionalize_rng_ops=True):
                cf = aot_function(lambda x: x + 1, checking_compiler)
                x = torch.randn(4)
                self.assertEqual(cf(x), x + 1)
                self.assertEqual(seen_arities, [(3, 3)])

    def test_fw_in_layouts_and_subclass_order(self):
        # FwIn enum does not collide with FwOut/BwIn/BwOut despite shared names
        self.assertNotEqual(FwIn.FW_TOKENS, FwOut.FW_TOKENS)
        self.assertNotEqual(FwIn.GRAPHSAFE_RNG, BwIn.GRAPHSAFE_RNG)
        self.assertNotEqual(FwIn.RNG_SEED_OFFSET, BwIn.RNG_SEED_OFFSET)

        outer_meta = _make_meta(
            num_inputs=2,
            num_tokens=1,
            is_rng_op_functionalized=True,
            num_graphsafe_rng_states=3,
        )
        inner_meta = _make_meta(num_inputs=5)
        sub_meta = SubclassMeta()
        sub_meta.fw_metadata = inner_meta

        # Training compiled layout: (FW_TOKENS, PRIMALS, GRAPHSAFE_RNG, RNG_SEED_OFFSET)
        tr_in = compiled_fw_in_layout(outer_meta, sub_meta, include_graphsafe_rng=True)
        self.assertIsInstance(tr_in, ForwardInputLayout)
        self.assertEqual(tr_in.fw_tokens(), SegmentSlice((FwIn.FW_TOKENS,), 0, 1))
        self.assertEqual(tr_in.primals(), SegmentSlice((FwIn.PRIMALS,), 1, 6))
        self.assertEqual(
            tr_in.graphsafe_rng(), SegmentSlice((FwIn.GRAPHSAFE_RNG,), 6, 9)
        )
        self.assertEqual(
            tr_in.rng_seed_offset(), SegmentSlice((FwIn.RNG_SEED_OFFSET,), 9, 11)
        )
        self.assertEqual(tr_in.total, 11)

        # Inference compiled layout omits GRAPHSAFE_RNG
        inf_in = compiled_fw_in_layout(
            outer_meta, sub_meta, include_graphsafe_rng=False
        )
        self.assertNotIn(FwIn.GRAPHSAFE_RNG, inf_in)
        with self.assertRaises(SegmentNotInLayoutError):
            inf_in.graphsafe_rng()
        self.assertEqual(
            inf_in.rng_seed_offset(), SegmentSlice((FwIn.RNG_SEED_OFFSET,), 6, 8)
        )
        self.assertEqual(inf_in.total, 8)

    def test_is_builtin_partitioner(self):
        import functools
        from unittest.mock import patch

        from torch._functorch._aot_autograd.graph_compile import _is_builtin_partitioner
        from torch._functorch.partitioners import (
            default_partition,
            min_cut_rematerialization_partition,
        )
        from torch._inductor import compile_fx, config as inductor_config

        self.assertTrue(_is_builtin_partitioner(default_partition))
        self.assertTrue(_is_builtin_partitioner(min_cut_rematerialization_partition))
        self.assertTrue(
            _is_builtin_partitioner(
                functools.partial(default_partition, num_fwd_outputs=1)
            )
        )

        class CustomPartial(functools.partial):
            pass

        self.assertFalse(_is_builtin_partitioner(CustomPartial(default_partition)))

        @functools.wraps(compile_fx.partition_fn)
        def wrapped_compile_fx_partition(*args, **kwargs):
            return compile_fx.partition_fn(*args, **kwargs)

        self.assertFalse(_is_builtin_partitioner(wrapped_compile_fx_partition))
        self.assertFalse(_is_builtin_partitioner(lambda gm, inps: (gm, gm)))

        with inductor_config.patch(custom_partitioner_fn=None):
            self.assertTrue(_is_builtin_partitioner(compile_fx.partition_fn))
            self.assertTrue(
                _is_builtin_partitioner(
                    functools.partial(
                        compile_fx.partition_fn,
                        partitioner_fn_override=default_partition,
                    )
                )
            )
            self.assertFalse(
                _is_builtin_partitioner(
                    functools.partial(
                        compile_fx.partition_fn,
                        partitioner_fn_override=wrapped_compile_fx_partition,
                    )
                )
            )
            # Monkeypatching compile_fx.min_cut_rematerialization_partition must
            # not be mistaken for an unmodified builtin partitioner.
            with patch.object(
                compile_fx,
                "min_cut_rematerialization_partition",
                wrapped_compile_fx_partition,
            ):
                self.assertFalse(_is_builtin_partitioner(compile_fx.partition_fn))

        with inductor_config.patch(custom_partitioner_fn=object()):
            self.assertFalse(_is_builtin_partitioner(compile_fx.partition_fn))

    def test_partitioner_saved_counts_meta_and_custom_partitioner_fallback(self):
        from torch._functorch.aot_autograd import aot_function
        from torch._functorch.partitioners import default_partition

        nop = lambda gm, _: gm  # noqa: E731

        seen_meta: list[object] = []

        def recording_partition(joint_module, joint_inputs, **kwargs):
            fw_m, bw_m = default_partition(joint_module, joint_inputs, **kwargs)
            seen_meta.append(fw_m.meta.get(PARTITIONER_SAVED_COUNTS_META_KEY))
            return fw_m, bw_m

        def custom_no_hint_partition(joint_module, joint_inputs, **kwargs):
            fw_m, bw_m = default_partition(joint_module, joint_inputs, **kwargs)
            fw_m.meta.pop(PARTITIONER_SAVED_COUNTS_META_KEY, None)
            return fw_m, bw_m

        def f(x, y):
            return (x * y).sin()

        with functorch_config.patch(debug_assert=True):
            cf = aot_function(f, nop, partition_fn=recording_partition)
            x = torch.randn(4, 4, requires_grad=True)
            y = torch.randn(4, 4, requires_grad=True)
            cf(x, y).sum().backward()
            self.assertEqual(len(seen_meta), 1)
            self.assertIsInstance(seen_meta[0], tuple)
            self.assertEqual(len(seen_meta[0]), 4)
            self.assertGreater(seen_meta[0][0], 0)

            # Builtin partitioner runs debug_assert cross-check cleanly
            cf_builtin = aot_function(f, nop, partition_fn=default_partition)
            xb = x.detach().clone().requires_grad_(True)
            yb = y.detach().clone().requires_grad_(True)
            cf_builtin(xb, yb).sum().backward()
            self.assertEqual(xb.grad, x.grad)

            # Corrupting PARTITIONER_SAVED_COUNTS_META_KEY on a builtin
            # partitioner raises under debug_assert=True.
            from torch._functorch._aot_autograd.graph_compile import (
                _categorize_saved_tensors_for_backward,
            )

            fw_bad_g = fx.Graph()
            p0 = fw_bad_g.placeholder("p0")
            p0.meta["val"] = torch.ones(2)
            fw_bad_g.output((p0,))
            fw_bad_mod = fx.GraphModule({}, fw_bad_g)
            fw_bad_mod.meta[PARTITIONER_SAVED_COUNTS_META_KEY] = (0, 1, 0, 0)
            bw_empty_g = fx.Graph()
            bw_empty_g.output(())
            bw_empty_mod = fx.GraphModule({}, bw_empty_g)
            bad_meta = _make_meta(num_inputs=1, num_mutated=0, num_outputs=0)
            with self.assertRaisesRegex(AssertionError, "partitioner saved counts"):
                _categorize_saved_tensors_for_backward(
                    fw_bad_mod,
                    bw_empty_mod,
                    bad_meta,
                    bad_meta,
                    num_inner_fwd_outputs=0,
                    is_builtin_partitioner=True,
                )

            # Custom partitioner omitting meta hint works cleanly
            cf_custom = aot_function(f, nop, partition_fn=custom_no_hint_partition)
            x2 = x.detach().clone().requires_grad_(True)
            y2 = y.detach().clone().requires_grad_(True)
            cf_custom(x2, y2).sum().backward()
            self.assertEqual(x2.grad, x.grad)
            self.assertEqual(y2.grad, y.grad)

            # Custom wrapper partitioner that delegates to default_partition and
            # appends a saved output inherits a stale meta hint, which must not
            # crash debug_assert or donated saved-tensor hook filtering.
            def wrapper_mutating_partition(joint_module, joint_inputs, **kwargs):
                fw_m, bw_m = default_partition(joint_module, joint_inputs, **kwargs)
                fw_out = next(iter(fw_m.graph.find_nodes(op="output")))
                extra_out = fw_out.args[0][0]
                fw_out.args = ((*fw_out.args[0], extra_out),)
                fw_out.meta.pop("desc", None)
                bw_phs = list(bw_m.graph.find_nodes(op="placeholder"))
                with bw_m.graph.inserting_before(bw_phs[-1]):
                    extra_ph = bw_m.graph.placeholder("extra_unused_saved")
                    extra_ph.meta["val"] = extra_out.meta["val"]
                fw_m.recompile()
                bw_m.recompile()
                return fw_m, bw_m

            cf_wrap = aot_function(f, nop, partition_fn=wrapper_mutating_partition)
            x3 = x.detach().clone().requires_grad_(True)
            y3 = y.detach().clone().requires_grad_(True)
            cf_wrap(x3, y3).sum().backward()
            self.assertEqual(x3.grad, x.grad)
            self.assertEqual(y3.grad, y.grad)

            # Custom wrapper partitioner that changes the saved-value mix while
            # preserving total saved length (e.g. swapping a saved SymInt for a
            # donated intermediate tensor) still packs both donated tensors
            # under saved_tensors_hooks_filtering_mode="donated".
            seen_fw_graphs: list[fx.GraphModule] = []

            def spy_fw_compiler(gm, example_inputs):
                seen_fw_graphs.append(gm)
                return gm

            def mix_swapping_wrapper_partition(joint_module, joint_inputs, **kwargs):
                fw_m, bw_m = default_partition(joint_module, joint_inputs, **kwargs)
                fw_out = next(iter(fw_m.graph.find_nodes(op="output")))
                fw_phs = list(fw_m.graph.find_nodes(op="placeholder"))
                with fw_m.graph.inserting_before(fw_out):
                    extra_mid = fw_m.graph.call_function(
                        torch.ops.aten.add.Tensor, (fw_phs[-1], 1.0)
                    )
                    extra_mid.meta["val"] = fw_phs[-1].meta["val"] + 1.0
                outs = list(fw_out.args[0])
                sym_idx = next(
                    i
                    for i, n in enumerate(outs)
                    if isinstance(n, fx.Node)
                    and isinstance(n.meta.get("val"), torch.SymInt)
                )
                outs.pop()
                outs.insert(sym_idx, extra_mid)
                fw_out.args = (tuple(outs),)
                fw_out.meta.pop("desc", None)
                bw_phs = list(bw_m.graph.find_nodes(op="placeholder"))
                bw_sym_phs = [
                    n for n in bw_phs if isinstance(n.meta.get("val"), torch.SymInt)
                ]
                dropped_sym = bw_sym_phs[-1]
                bw_first_tangent = next(
                    n for n in bw_phs if n.name.startswith("tangents_")
                )
                with bw_m.graph.inserting_before(bw_first_tangent):
                    new_bw_ph = bw_m.graph.placeholder(extra_mid.name)
                    new_bw_ph.meta["val"] = extra_mid.meta["val"]
                last_bw_ph = list(bw_m.graph.find_nodes(op="placeholder"))[-1]
                with bw_m.graph.inserting_after(last_bw_ph):
                    sym_dim = bw_m.graph.call_function(
                        torch.ops.aten.sym_size.int, (new_bw_ph, 1)
                    )
                    sym_dim.meta["val"] = dropped_sym.meta["val"]
                dropped_sym.replace_all_uses_with(sym_dim)
                bw_m.graph.erase_node(dropped_sym)
                fw_m.recompile()
                bw_m.recompile()
                return fw_m, bw_m

            def dyn_fn(a, b):
                return ((a + b).sin()).sum()

            pack_gm = fx.symbolic_trace(lambda t: t.neg())
            unpack_gm = fx.symbolic_trace(lambda t: t.neg())
            with (
                functorch_config.patch(
                    donated_buffer=True,
                    saved_tensors_hooks_filtering_mode="donated",
                ),
                torch.autograd.graph.saved_tensors_hooks(pack_gm, unpack_gm),
            ):
                compiled_swap = torch.compile(
                    dyn_fn,
                    backend=aot_autograd(
                        fw_compiler=spy_fw_compiler,
                        bw_compiler=nop,
                        partition_fn=mix_swapping_wrapper_partition,
                    ),
                    dynamic=True,
                )
                a = torch.randn(4, 5, requires_grad=True)
                b = torch.randn(4, 5, requires_grad=True)
                compiled_swap(a, b).backward()
                self.assertEqual(len(seen_fw_graphs), 1)
                fw_out_nodes = next(
                    iter(seen_fw_graphs[0].graph.find_nodes(op="output"))
                ).args[0]
                packed_outs = [
                    n
                    for n in fw_out_nodes
                    if isinstance(n, fx.Node) and n.target is torch.ops.aten.neg.default
                ]
                self.assertEqual(len(packed_outs), 2)


class TestAOTAutogradLayoutsCUDA(TestCase):
    hw_classification = HardwareClassification.CUDA

    def test_functionalized_rng_inference_and_graphsafe_order(self, device):
        from torch._functorch.aot_autograd import aot_function
        from torch._functorch.partitioners import min_cut_rematerialization_partition
        from torch._higher_order_ops.wrap import tag_activation_checkpoint

        seen_arities: list[tuple[int, int]] = []

        def checking_compiler(gm, example_inputs):
            phs = list(gm.graph.find_nodes(op="placeholder"))
            seen_arities.append((len(phs), len(example_inputs)))
            return gm

        with functorch_config.patch(debug_assert=True, functionalize_rng_ops=True):
            # Real CUDA inference RNG op: must not double-append (seed, offset)
            cf_cuda = aot_function(lambda t: torch.rand_like(t) + t, checking_compiler)
            xc = torch.randn(4, device=device)
            out_c = cf_cuda(xc)
            self.assertEqual(out_c.shape, xc.shape)
            self.assertEqual(seen_arities, [(3, 3)])

            # Combined functionalize_rng_ops + graphsafe_rng_functionalization +
            # tag_activation_checkpoint on CUDA: fwd_rng_state_0 sits before
            # fwd_seed/fwd_base_offset and matches runtime calling convention.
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
                )
                xt = torch.randn(16, device=device, requires_grad=True)
                yt = cf_train(xt)
                yt.sum().backward()
                self.assertEqual(len(seen_fw_phs), 1)
                phs = seen_fw_phs[0]
                rng_idx = next(
                    i for i, n in enumerate(phs) if n.startswith("fwd_rng_state_")
                )
                seed_idx = next(
                    i for i, n in enumerate(phs) if n.startswith("fwd_seed")
                )
                self.assertLess(rng_idx, seed_idx)
                self.assertIsNotNone(xt.grad)


instantiate_device_type_tests(TestAOTAutogradLayoutsCUDA, globals(), only_for="cuda")


if __name__ == "__main__":
    run_tests()
