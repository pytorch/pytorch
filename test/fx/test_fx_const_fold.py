# Owner(s): ["module: fx"]

import copy
import operator

import torch
import torch.fx
from torch.fx.experimental import const_fold
from torch.fx.passes.shape_prop import _extract_tensor_metadata, ShapeProp
from torch.testing._internal.common_utils import (
    HardwareClassification,
    raise_on_run_directly,
    TestCase,
)


def _requires_grad_leaf() -> torch.Tensor:
    return torch.zeros(3, requires_grad=True)


class TestConstFold(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def _get_attr(self, node):
        mod = node.graph.owning_module
        target = str(node.target)
        target_atoms = target.split(".")
        curr_obj = mod
        for i, atom in enumerate(target_atoms):
            if not hasattr(curr_obj, atom):
                raise RuntimeError(
                    f"Node referenced nonexistent target '{'.'.join(target_atoms[:i])}'; "
                    f" original whole target: '{target}'"
                )
            curr_obj = getattr(curr_obj, atom)
        return curr_obj

    def _verify_const_fold_mod(self, mod_folded: const_fold.FoldedGraphModule):
        self.assertTrue(mod_folded.const_subgraph_module is not None)

        # Check that we don't have the const or non-const fold graphs in the gm, and
        # that we do have the const folded get_attr.
        found_folded_attrs = False
        for n in mod_folded.graph.nodes:
            if n.op == "get_attr" and n.target.startswith("_FX_CONST_FOLDED_ATTRS"):
                found_folded_attrs = True
            elif n.op == "call_module":
                self.assertTrue(n.target not in {"submod_0", "submod_1"})
        self.assertTrue(found_folded_attrs)

    def test_const_fold_basic_one_attr_no_name_collision(self):
        r"""
        Perform constant folding conversion, from original mod to split constant folding
        module with two split subgraphs, where there's a single attr to fold and
        a single output attr result to replace.

           attr1                 attr1
            | |                   | |
        x   add                   add
         \ /                       |
         sub   y                 output     (becomes attr add_1)
            \ /         ==> -------+------- (const/base subgraph split)
            mul  attr2       x   /          (input from previous subgraph
              \ /             \ /            is attr)
              add             sub   y
               |                 \ /
             output              mul  attr2
                                   \ /
                                   add
                                    |
                                  output
        """

        class ConstFoldTestModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attr_1 = torch.nn.Parameter(torch.tensor([[-0.9]]))
                self.attr_2 = torch.nn.Parameter(torch.tensor([[17.1]]))

            def forward(self, x, y):
                a = self.attr_1 + self.attr_1
                x = x - a
                return x * y + self.attr_2

        mod = ConstFoldTestModule()
        mod_folded: const_fold.FoldedGraphModule = const_fold.split_const_subgraphs(mod)
        self._verify_const_fold_mod(mod_folded)

        # Now run both folded and non-folded to check results equal.
        in_x, in_y = torch.tensor([[-0.45]]), torch.tensor([0.9])
        base_result = mod(in_x, in_y)
        fold_result = mod_folded(in_x, in_y)
        self.assertTrue(torch.equal(fold_result, base_result))

    def test_const_fold_basic_one_attr_name_collision(self):
        r"""
        Perform constant folding conversion, from original mod to split constant folding
        module with two split subgraphs, where there's a single attr to fold and
        a single output attr result to replace. Name the attrs such that they will
        collide by name with folded attrs.

           add_1                 add_1
            | |                   | |
        x   add                   add
         \ /                       |
         sub   y                 output     (becomes attr add_1)
            \ /         ==> -------+------- (const/base subgraph split)
            mul  add_2       x   /          (input from previous subgraph
              \ /             \ /            is attr)
              add             sub   y
               |                 \ /
             output              mul  add_2
                                   \ /
                                   add
                                    |
                                  output
        """

        class ConstFoldTestModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                # Note: Named as such to result in name collision.
                self.add_1__CF = torch.nn.Parameter(torch.tensor([[1.0]]))
                self.add_2__CF = torch.nn.Parameter(torch.tensor([[17.1]]))

            def forward(self, x, y):
                a = self.add_1__CF + self.add_1__CF
                x = x - a
                return x * y + self.add_2__CF

        mod = ConstFoldTestModule()
        mod_folded: const_fold.FoldedGraphModule = const_fold.split_const_subgraphs(mod)
        self._verify_const_fold_mod(mod_folded)

        # Now run both folded and non-folded to check results equal.
        in_x, in_y = torch.tensor([[5.0]]), torch.tensor([4.0])
        base_result = mod(in_x, in_y)
        fold_result = mod_folded(in_x, in_y)
        self.assertTrue(torch.equal(fold_result, base_result))

    def test_const_fold_basic_placeholder_reordered(self):
        """
        Test code path where placeholder comes after normal op node in FX
        """

        class ConstFoldTestModule(torch.nn.Module):
            def forward(self, x, y):
                return x * 2 + y

        mod = ConstFoldTestModule()
        mod = torch.fx.symbolic_trace(mod)
        yy = None
        for n in mod.graph.nodes:
            if n.op == "placeholder" and n.target == "y":
                yy = n
            elif yy is not None and n.op == "call_function":
                yy.prepend(n)
                break

        mod_folded: const_fold.FoldedGraphModule = const_fold.split_const_subgraphs(mod)

        self.assertTrue(mod_folded.const_subgraph_module is None)
        # Now run both folded and non-folded to check results equal.
        in_x = torch.tensor([[-0.45]])
        in_y = torch.tensor([[0.45]])
        base_result = mod(in_x, in_y)
        fold_result = mod_folded(in_x, in_y)
        self.assertTrue(torch.equal(fold_result, base_result))

    def test_const_fold_noop(self):
        r"""
        Check that a graph with no constant folding is handled correctly.

        x  attr1
         \ /
         sub
          |
        output
        """

        class ConstFoldTestModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attr1 = torch.nn.Parameter(torch.tensor([[-0.9]]))

            def forward(self, x):
                return x - self.attr1

        mod = ConstFoldTestModule()
        mod_folded: const_fold.FoldedGraphModule = const_fold.split_const_subgraphs(mod)

        # Check that the folded graph module is None, since there was no folding to do.
        self.assertTrue(mod_folded.const_subgraph_module is None)

        # Now run both folded and non-folded to check results equal.
        in_x = torch.tensor([[-0.45]])
        base_result = mod(in_x)
        fold_result = mod_folded(in_x)
        self.assertTrue(torch.equal(fold_result, base_result))

    def test_const_fold_basic_two_attr_three_input(self):
        r"""
        Perform constant folding conversion, from original mod to split constant
        folding module with two split subgraphs, where there are two attrs to
        fold into a single output, and there are three placeholder inputs.

        attr1   attr2         attr1   attr2
            \   /                 \   /
         x   add                   add
          \ /                       |
          sub     y               output     (becomes attr add_1)
             \   /     ==>   -------+------- (const/base subgraph split)
              mul  z           x   /         (input from previous subgraph
                \ /             \ /           is attr)
                div              sub  y
                 |                 \ /
               output              mul  z
                                     \ /
                                     div
                                      |
                                    output
        """

        class ConstFoldTestModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attr1 = torch.nn.Parameter(torch.tensor([[-0.9]]))
                self.attr1 = torch.nn.Parameter(torch.tensor([[1.32]]))

            def forward(self, x, y, z):
                a = self.attr1 + self.attr1
                sub = x - a
                mul = sub * y
                return mul / z

        mod = ConstFoldTestModule()
        mod_folded: const_fold.FoldedGraphModule = const_fold.split_const_subgraphs(mod)
        self._verify_const_fold_mod(mod_folded)

        # Now run both folded and non-folded to check results equal.
        in_x, in_y, in_z = (
            torch.tensor([[-0.45]]),
            torch.tensor([0.9]),
            torch.tensor([1.1]),
        )
        base_result = mod(in_x, in_y, in_z)
        fold_result = mod_folded(in_x, in_y, in_z)
        self.assertTrue(torch.equal(fold_result, base_result))

    def test_const_fold_basic_two_attr(self):
        r"""
        Perform constant folding conversion, from original mod to split constant
        folding module with two split subgraphs, where there are two attrs to
        fold into a single output.

        attr1  attr2                attr1  attr2
            \ /                         \ /
        x   add                         add       (becomes attr add_1)
         \ /            ==>       -------+------- (const/base subgraph split)
         sub                         x   |        (input from previous subgraph is attr)
          |                           \ /
        output                        sub
                                       |
                                     output
        """

        class ConstFoldTestModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attr1 = torch.nn.Parameter(torch.randn(2, 3))
                self.attr2 = torch.nn.Parameter(torch.randn(2, 3))

            def forward(self, x):
                y = self.attr1 + self.attr2
                return x + y

        mod = ConstFoldTestModule()
        mod_folded: const_fold.FoldedGraphModule = const_fold.split_const_subgraphs(mod)
        self._verify_const_fold_mod(mod_folded)

        # Now run both folded and non-folded to check results equal.
        in_x = torch.randn(2, 3)
        fold_result = mod_folded(in_x)
        base_result = mod(in_x)
        self.assertTrue(torch.equal(fold_result, base_result))

    def test_const_fold_multi_const_folded_attrs(self):
        r"""
        Perform constant folding conversion, from original mod to split constant
        folding module with two split subgraphs, where there are two attrs to
        fold into two new attrs.

           attr1        attr2          attr1     attr2
           /    \         |           /     \      |
        permute  |       sum       permute   |    sum
            \   /        /                \ /      |
         x   add    y   /                 add      |
          \ /        \ /                   |       |
          sub        add                 output  output     (become attrs add_1 and mul_1)
             \       /        ==>   --------+-------+------ (const/base subgraph split)
              \     /                   x   |   y   |       (inputs from previous subgraph
                add                      \ /     \ /         are attrs)
                 |                       sub     add
               linear                       \   /
                 |                           add
               sigmoid                        |
                 |                          linear
               output                         |
                                            sigmoid
                                              |
                                            output
        """

        class ConstFoldTestModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attr1 = torch.nn.Parameter(torch.randn(4, 4))
                self.attr2 = torch.nn.Parameter(torch.randn(4, 4))
                self.lin = torch.nn.Linear(4, 4)

            def forward(self, x, y):
                a = self.attr1 + self.attr1.permute(1, 0)
                x = x - a
                amax = torch.sum(self.attr2, dim=1)
                y = y + amax
                return torch.sigmoid(self.lin(x + y))

        mod = ConstFoldTestModule()
        mod_folded: const_fold.FoldedGraphModule = const_fold.split_const_subgraphs(mod)
        self._verify_const_fold_mod(mod_folded)

        # Now run both folded and non-folded to check results equal.
        in_x, in_y = torch.randn(4, 4), torch.randn(4)
        fold_result = mod_folded(in_x, in_y)
        base_result = mod(in_x, in_y)
        self.assertTrue(torch.equal(fold_result, base_result))

    def test_const_fold_submod_hierarchy(self):
        r"""
        Perform constant folding conversion, from original mod to split constant folding
        module where one of the folded attrs comes from a submod deeper in the hierarchy
        of the base module.
        """

        class TracedThroughModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.internal_attr = torch.nn.Parameter(torch.randn(2, 3))

            def forward(self):
                return self.internal_attr

        class ConstFoldTestModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.my_mod = TracedThroughModule()
                self.attr = torch.nn.Parameter(torch.randn(2, 3))

            def forward(self, x):
                return self.attr + self.my_mod() + x

        mod = ConstFoldTestModule()
        mod_folded: const_fold.FoldedGraphModule = const_fold.split_const_subgraphs(mod)
        self._verify_const_fold_mod(mod_folded)

        # Now run both folded and non-folded to check results equal.
        in_x = torch.randn(2, 3)
        fold_result = mod_folded(in_x)
        base_result = mod(in_x)
        self.assertTrue(torch.equal(fold_result, base_result))

    def test_retain_node_meta(self):
        r"""
        Perform constant folding conversion, and validate that node meta is retained.
        """

        class ConstFoldTestModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attr = torch.nn.Parameter(torch.randn(2, 3))

            def forward(self, x):
                a = self.attr + self.attr
                return x - a

        mod = ConstFoldTestModule()
        gm = torch.fx.symbolic_trace(mod)

        # Add a count for each node to check after we const fold.
        for idx, node in enumerate(gm.graph.nodes):
            if node.op != "output":
                node.meta["meta_idx"] = idx

        # Pre-folding:
        # idx 0: placeholder
        # idx 1: get_attr (will no longer be used, hence removed)
        # idx 2: add (will be folded into a get_attr)
        # idx 3: sub

        gm_folded: const_fold.FoldedGraphModule = const_fold.split_const_subgraphs(gm)
        self._verify_const_fold_mod(gm_folded)

        # Post-folding:
        # idx 0: placeholder
        # idx 2: get_attr (replaced original add; original get_attr was removed)
        # idx 3: sub

        # Check the expected indices are still here.
        for node in gm_folded.graph.nodes:
            if node.op == "placeholder":
                self.assertEqual(node.meta["meta_idx"], 0)
            elif node.op == "get_attr":
                self.assertEqual(node.meta["meta_idx"], 2)
            elif node.op == "call_function" and node.target == operator.sub:
                self.assertEqual(node.meta["meta_idx"], 3)
            else:
                self.assertEqual(node.op, "output")

        # Now run both folded and non-folded to check results equal.
        in_x = torch.randn(2, 3)
        fold_result = gm_folded(in_x)
        base_result = mod(in_x)
        self.assertTrue(torch.equal(fold_result, base_result))

    def test_const_fold_has_inlined_call_module_node(self):
        class ConstFoldTestModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attr = torch.nn.Parameter(torch.randn(2, 3))
                self.mod = torch.nn.Identity()
                self.mod.relu = torch.nn.ReLU()

            def forward(self, x):
                a = self.attr + self.attr
                return self.mod.relu(x - a)

        mod = ConstFoldTestModule()
        gm_folded = const_fold.split_const_subgraphs(mod)

        # Now run both folded and non-folded to check results equal.
        in_x = torch.randn(2, 3)
        fold_result = gm_folded(in_x)
        base_result = mod(in_x)
        self.assertTrue(torch.equal(fold_result, base_result))

    def test_const_fold_module_attr(self):
        class ConstFoldTestModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.const = torch.nn.Parameter(torch.randn(2, 3))
                self.mod = torch.nn.Identity()
                self.mod.attr = torch.nn.Parameter(torch.randn(2, 3))

            def forward(self, x):
                a = self.const + self.mod.attr
                x = x + a
                return x + self.mod.attr

        mod = ConstFoldTestModule()
        gm_folded = const_fold.split_const_subgraphs(mod)

        # Now run both folded and non-folded to check results equal.
        in_x = torch.randn(2, 3)
        fold_result = gm_folded(in_x)
        base_result = mod(in_x)
        self.assertTrue(torch.equal(fold_result, base_result))

    def test_const_fold_unused_placeholder(self):
        class ConstFoldTestModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.const = torch.nn.Parameter(torch.randn(2, 3))

            def forward(self, x, y, z):
                a = self.const + self.const
                return y + a

        mod = ConstFoldTestModule()
        gm_folded = const_fold.split_const_subgraphs(mod)

        # Now run both folded and non-folded to check results equal.
        in_x = torch.randn(2, 3)
        fold_result = gm_folded(in_x, in_x, in_x)
        base_result = mod(in_x, in_x, in_x)
        self.assertTrue(torch.equal(fold_result, base_result))

    def test_dict_output(self):
        class ConstFoldTestModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.const = torch.nn.Parameter(torch.randn(2, 3))

            def forward(self, x):
                a = self.const + self.const
                return {"result": x + a}

        mod = ConstFoldTestModule()
        gm_folded = const_fold.split_const_subgraphs(mod)

        # Now run both folded and non-folded to check results equal.
        in_x = torch.randn(2, 3)
        fold_result = gm_folded(in_x)
        base_result = mod(in_x)
        self.assertTrue(torch.equal(fold_result["result"], base_result["result"]))

    def test_two_outputs(self):
        class ConstFoldTestModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.const = torch.nn.Parameter(torch.randn(2, 3))

            def forward(self, x):
                a = self.const + self.const
                return x, x + a

        mod = ConstFoldTestModule()
        gm_folded = const_fold.split_const_subgraphs(mod)

        # Now run both folded and non-folded to check results equal.
        in_x = torch.randn(2, 3)
        fold_result = gm_folded(in_x)
        base_result = mod(in_x)
        self.assertTrue(torch.equal(fold_result[0], base_result[0]))
        self.assertTrue(torch.equal(fold_result[1], base_result[1]))

    def test_three_outputs(self):
        class ConstFoldTestModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.const = torch.nn.Parameter(torch.randn(2, 3))

            def forward(self, x):
                a = self.const + self.const
                return x, x + a, x + a

        mod = ConstFoldTestModule()
        gm_folded = const_fold.split_const_subgraphs(mod)

        # Now run both folded and non-folded to check results equal.
        in_x = torch.randn(2, 3)
        fold_result = gm_folded(in_x)
        base_result = mod(in_x)
        self.assertTrue(torch.equal(fold_result[0], base_result[0]))
        self.assertTrue(torch.equal(fold_result[1], base_result[1]))
        self.assertTrue(torch.equal(fold_result[2], base_result[2]))

    def test_check_inline_non_const(self):
        r"""
        Perform constant folding conversion and check that the non-const module is inlined
        correctly.
        """

        class ConstFoldTestModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attr = torch.nn.Parameter(torch.randn(2, 3))

            def forward(self, x):
                a = self.attr + self.attr
                return (x - a * x) / 2

        mod = ConstFoldTestModule()
        gm = torch.fx.symbolic_trace(mod)

        gm_folded: const_fold.FoldedGraphModule = const_fold.split_const_subgraphs(gm)
        self._verify_const_fold_mod(gm_folded)

        # Check there are no call modules, because they've been inlined or extracted for
        # const folding.
        for node in gm_folded.graph.nodes:
            self.assertNotEqual(node.op, "call_module")

        # Now run both folded and non-folded to check results equal.
        in_x = torch.randn(2, 3)
        fold_result = gm_folded(in_x)
        base_result = mod(in_x)
        self.assertTrue(torch.equal(fold_result, base_result))

    def test_check_inline_non_const_mult_return(self):
        r"""
        Perform constant folding conversion and check that the non-const module is inlined
        correctly.
        """

        class ConstFoldTestModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attr = torch.nn.Parameter(torch.randn(2, 3))

            def forward(self, x):
                a = self.attr + self.attr
                return x - a, x / 2

        mod = ConstFoldTestModule()
        gm = torch.fx.symbolic_trace(mod)

        gm_folded: const_fold.FoldedGraphModule = const_fold.split_const_subgraphs(gm)
        self._verify_const_fold_mod(gm_folded)

        # Check there are no call modules, because they've been inlined or extracted for
        # const folding.
        for node in gm_folded.graph.nodes:
            self.assertNotEqual(node.op, "call_module")

        # Now run both folded and non-folded to check results equal.
        in_x = torch.randn(2, 3)
        fold_result = gm_folded(in_x)
        base_result = mod(in_x)
        self.assertTrue(torch.equal(fold_result[0], base_result[0]))
        self.assertTrue(torch.equal(fold_result[1], base_result[1]))

    def test_check_skip_folding_quant_dequant_pattern(self):
        r"""
        Set up skip_folding_quant_dequant function to skip quant/dequant pattern.
        This example shows how to use skip_folding_node_fn.
        """

        class ConstFoldTestModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(4, 4))
                self.bias = torch.nn.Parameter(torch.randn(4))
                self.relu = torch.nn.ReLU()

            def forward(self, x):
                quant_weight = torch.quantize_per_tensor(
                    self.weight, 0.5, 3, torch.quint8
                )
                dequant_weight = torch.dequantize(quant_weight)
                output = torch.nn.functional.linear(x, dequant_weight, self.bias)
                return self.relu(output)

        mod = ConstFoldTestModule()
        in_x = torch.randn(2, 4)
        gm = torch.fx.symbolic_trace(mod)

        def skip_folding_quant_dequant(node: torch.fx.Node):
            if node.target != torch.quantize_per_tensor:
                return False
            # If quantize_per_node -> dequantize, then skip folding.
            for user in node.users:
                if user.target == torch.dequantize:
                    return True
            return False

        gm_folded: const_fold.FoldedGraphModule = const_fold.split_const_subgraphs(
            gm, skip_folding_node_fn=skip_folding_quant_dequant
        )

        # Check that the folded graph module is None, since there was no folding to do.
        self.assertTrue(gm_folded.const_subgraph_module is None)

        # Now run both folded and non-folded to check results equal.
        fold_result = gm_folded(in_x)
        base_result = mod(in_x)
        self.assertTrue(torch.equal(fold_result, base_result))

    def test_fold_module(self):
        r"""
        Perform constant folding with a call_module node.
        """

        class ConstFoldTestModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lin_input = torch.nn.Parameter(torch.randn(4, 4))
                self.lin = torch.nn.Linear(4, 4)

            def forward(self, x):
                return self.lin(self.lin_input) + x

        mod = ConstFoldTestModule()
        mod_folded: const_fold.FoldedGraphModule = const_fold.split_const_subgraphs(mod)
        self._verify_const_fold_mod(mod_folded)

        # Now run both folded and non-folded to check results equal.
        inp = torch.randn(4, 4)
        self.assertTrue(torch.equal(mod_folded(inp), mod(inp)))

    def test_const_fold_tensor_meta(self):
        self._test_const_fold_tensor_meta(True)
        self._test_const_fold_tensor_meta(False)

    def _test_const_fold_tensor_meta(self, requires_grad):
        """
        Verify tensor_meta is handled correctly.
        """

        class ConstFoldTestModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attr_1 = torch.nn.Parameter(torch.tensor([[-0.9]]), requires_grad)
                self.attr_2 = torch.nn.Parameter(torch.tensor([[17.1]]), requires_grad)

            def forward(self, x, y):
                a = self.attr_1 + self.attr_1
                x = x - a
                return x * y + self.attr_2

        mod = ConstFoldTestModule()
        gm = torch.fx.symbolic_trace(mod)
        in_x, in_y = torch.tensor([[-0.45]]), torch.tensor([0.9])
        ShapeProp(gm).propagate(in_x, in_y)
        mod_folded: const_fold.FoldedGraphModule = const_fold.split_const_subgraphs(
            gm, device_for_folded_attrs="cpu"
        )
        self._verify_const_fold_mod(mod_folded)

        mod_folded.run_folding()

        for n in mod_folded.graph.nodes:
            if n.op == "get_attr":
                attr = self._get_attr(n)
                self.assertEqual(_extract_tensor_metadata(attr), n.meta["tensor_meta"])

        # Now run both folded and non-folded to check results equal.
        base_result = mod(in_x, in_y)
        fold_result = mod_folded(in_x, in_y)
        self.assertTrue(torch.equal(fold_result, base_result))

    def test_fold_pure_subgraph(self):
        class SubModule(torch.nn.Module):
            def forward(self):
                return torch.full((5, 10), 2.0) + 1

        # Create a parent graph with this module as a subgraph and output
        ep = torch.export.export(SubModule(), ())
        parent_graph = torch.fx.Graph()
        call_mod = parent_graph.call_module("sub", args=())
        get_item = parent_graph.call_function(
            operator.getitem, args=(call_mod, slice(None))
        )
        parent_graph.output((get_item,))
        parent = torch.fx.GraphModule({"sub": ep.module()}, parent_graph)

        mod_folded: const_fold.FoldedGraphModule = const_fold.split_const_subgraphs(
            parent, device_for_folded_attrs="cpu"
        )
        self._verify_const_fold_mod(mod_folded)

    def test_do_not_fold_impure_subgraph(self):
        """
        Skip folding any subgraph containing impure ops.
        """

        class SubModule(torch.nn.Module):
            def forward(self):
                return torch.randn(5, 10) + 1

        # Create a parent graph with this module as a subgraph and output
        ep = torch.export.export(SubModule(), ())
        parent_graph = torch.fx.Graph()
        call_mod = parent_graph.call_module("sub", args=())
        get_item = parent_graph.call_function(
            operator.getitem, args=(call_mod, slice(None))
        )
        parent_graph.output((get_item,))
        parent = torch.fx.GraphModule({"sub": ep.module()}, parent_graph)

        mod_folded: const_fold.FoldedGraphModule = const_fold.split_const_subgraphs(
            parent, device_for_folded_attrs="cpu"
        )
        self.assertIsNone(mod_folded.const_subgraph_module)

    def test_skip_folding_node_fn_in_subgraph(self):
        """
        A call_module node can only be folded as a whole, so if its subgraph
        contains a node that skip_folding_node_fn says to skip, the whole
        call_module node should be skipped.
        """

        class SubModule(torch.nn.Module):
            def forward(self):
                return torch.full((5, 10), 2.0) + 1

        def _make_parent() -> torch.fx.GraphModule:
            ep = torch.export.export(SubModule(), ())
            parent_graph = torch.fx.Graph()
            call_mod = parent_graph.call_module("sub", args=())
            get_item = parent_graph.call_function(
                operator.getitem, args=(call_mod, slice(None))
            )
            parent_graph.output((get_item,))
            return torch.fx.GraphModule({"sub": ep.module()}, parent_graph)

        # skip_folding_node_fn matches a node *inside* the submodule, so the
        # whole call_module node must be skipped and nothing gets folded.
        def skip_full(node: torch.fx.Node) -> bool:
            return node.target == torch.ops.aten.full.default

        mod_folded: const_fold.FoldedGraphModule = const_fold.split_const_subgraphs(
            _make_parent(),
            skip_folding_node_fn=skip_full,
            device_for_folded_attrs="cpu",
        )
        self.assertIsNone(mod_folded.const_subgraph_module)

        # Control: when skip_folding_node_fn matches nothing in the submodule,
        # the same pure subgraph is still folded as usual.
        def skip_nothing(node: torch.fx.Node) -> bool:
            return False

        mod_folded = const_fold.split_const_subgraphs(
            _make_parent(),
            skip_folding_node_fn=skip_nothing,
            device_for_folded_attrs="cpu",
        )
        self._verify_const_fold_mod(mod_folded)

    def test_skip_folding_dynamic_node_in_subgraph(self):
        """
        A dynamic (symbolic-shape) node inside a call_module subgraph. A call_module
        folds atomically, so folding it makes const folding *execute* the subgraph
        at compile time, which crashes with "NameError: name 's..' is not defined"
        because the shape symbol is only bound at runtime.
        """
        import torch.utils._pytree as pytree
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        def _make_parent() -> torch.fx.GraphModule:
            # Submodule whose forward materializes a tensor of symbolic size
            sub_graph = torch.fx.Graph()
            sym = ShapeEnv().create_unbacked_symint()
            full = sub_graph.call_function(
                torch.ops.aten.full.default,
                args=([sym, 1], 0),
                kwargs={"dtype": torch.bfloat16},
            )
            sub_graph.output((full,))
            sub = torch.fx.GraphModule(torch.nn.Module(), sub_graph)

            parent_graph = torch.fx.Graph()
            call_mod = parent_graph.call_module("sub", args=())
            get_item = parent_graph.call_function(operator.getitem, args=(call_mod, 0))
            parent_graph.output((get_item,))
            return torch.fx.GraphModule({"sub": sub}, parent_graph)

        # Skips nodes carrying a symbolic value. they can't be evaluated at
        # compile time, so folding them would fail.
        def skip_dynamic(node: torch.fx.Node) -> bool:
            return any(
                isinstance(a, torch.SymInt)
                for a in pytree.tree_leaves((node.args, node.kwargs))
            )

        # Folding this subgraph without skipping fails, because the symbolic size
        # is unbound at compile time
        with self.assertRaises(Exception):
            unguarded = const_fold.split_const_subgraphs(
                _make_parent(), device_for_folded_attrs="cpu"
            )
            unguarded.run_folding()

        # With skip_dynamic, the dynamic node inside the submodule is skipped, so
        # the call_module is not folded and running folding is a safe no-op.
        mod_folded = const_fold.split_const_subgraphs(
            _make_parent(),
            skip_folding_node_fn=skip_dynamic,
            device_for_folded_attrs="cpu",
        )
        self.assertIsNone(mod_folded.const_subgraph_module)
        mod_folded.run_folding()

    def test_const_fold_partial_graph(self):
        """
        If a model graph is partially const folded,
        the non-const subgraph should be inlined back and erased.
        """

        class TestModule(torch.nn.Module):
            def __init__(self, p):
                super().__init__()
                self.p = p

            def forward(self, x):
                probs = torch.empty_permuted(x.shape, [0, 1])
                mask = torch.bernoulli(probs, 1 - self.p)
                return x * mask / (1 - self.p)

        ep = torch.export.export(TestModule(0.4), (torch.randn(5, 10),))

        mod_folded: const_fold.FoldedGraphModule = const_fold.split_const_subgraphs(
            ep.module(), device_for_folded_attrs="cpu"
        )
        self._verify_const_fold_mod(mod_folded)

    def test_const_fold_is_impure_node_preserves_dead_node(self):
        r"""
        Const folding runs dead-code elimination, which by default drops a node
        with no users when ``Node.is_impure()`` is False. A caller can pass
        ``is_impure_node`` to preserve such a node -- e.g. a destination-passing
        op whose only effect is writing a buffer through an ``out=`` kwarg its
        schema does not declare as mutated, so the default check treats it as
        pure dead code.
        """

        class ConstFoldTestModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attr1 = torch.nn.Parameter(torch.randn(2, 3))
                self.attr2 = torch.nn.Parameter(torch.randn(2, 3))

            def forward(self, x):
                folded = self.attr1 + self.attr2  # const-foldable subgraph
                _unused = torch.relu(x)  # no users -> dead-code candidate
                return x + folded

        def _num_userless_relus(gm: torch.fx.GraphModule) -> int:
            return sum(
                1
                for n in gm.graph.nodes
                if n.op == "call_function"
                and "relu" in str(n.target)
                and len(n.users) == 0
            )

        def _is_userless_relu(n: torch.fx.Node) -> bool:
            return (
                n.op == "call_function"
                and "relu" in str(n.target)
                and len(n.users) == 0
            )

        # Default: the user-less relu is dead-code-eliminated.
        mod_default = const_fold.split_const_subgraphs(ConstFoldTestModule())
        self.assertEqual(_num_userless_relus(mod_default), 0)

        # With is_impure_node marking the user-less relu impure, it survives.
        mod_kept = const_fold.split_const_subgraphs(
            ConstFoldTestModule(), is_impure_node=_is_userless_relu
        )
        self.assertEqual(_num_userless_relus(mod_kept), 1)

    def _global_state_module(self, exit_autocast: bool = True) -> torch.fx.GraphModule:
        r"""
        A graph like Dynamo's for::

            y = x.sin()
            a = w * 3  # folds: after `sin`, outside any region
            with torch.no_grad():
                b = w.cos()  # folds: the buffer does not require grad
                c = p * 2  # stays: the parameter requires grad
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    d = w @ w  # stays: autocast computes it in bfloat16
                    e = (y + a) @ d
                    with torch.autocast("cpu", enabled=False):
                        g = w.exp()  # stays: inside the outer autocast region
            f = w.t()  # folds: after the regions
            return e.float() + g.sum(0) + b + c + f.sum(0)
        """
        root = torch.nn.Module()
        root.register_buffer("w", torch.arange(16.0).reshape(4, 4) / 7)
        root.p = torch.nn.Parameter(torch.full((4,), 1.5))
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        w = graph.get_attr("w")
        p = graph.get_attr("p")
        y = graph.call_function(torch.sin, (x,))
        a = graph.call_function(operator.mul, (w, 3))
        graph.call_function(torch._C._set_grad_enabled, (False,))
        b = graph.call_function(torch.cos, (w,))
        c = graph.call_function(operator.mul, (p, 2))
        outer = graph.call_function(
            torch.amp._enter_autocast, ("cpu", torch.bfloat16, True, None)
        )
        d = graph.call_function(torch.matmul, (w, w))
        e = graph.call_function(
            torch.matmul, (graph.call_function(operator.add, (y, a)), d)
        )
        inner = graph.call_function(
            torch.amp._enter_autocast, ("cpu", None, False, None)
        )
        g = graph.call_function(torch.exp, (w,))
        graph.call_function(torch.amp._exit_autocast, (inner,))
        if exit_autocast:
            graph.call_function(torch.amp._exit_autocast, (outer,))
        graph.call_function(torch._C._set_grad_enabled, (True,))
        f = graph.call_function(torch.t, (w,))
        out = graph.call_method("float", (e,))
        for term in (graph.call_method("sum", (g, 0)), b, c):
            out = graph.call_function(operator.add, (out, term))
        out = graph.call_function(operator.add, (out, graph.call_method("sum", (f, 0))))
        graph.output(out)
        return torch.fx.GraphModule(root, graph)

    def _folded_targets(self, mod_folded: const_fold.FoldedGraphModule) -> list:
        return [
            n.target
            for n in mod_folded.const_subgraph_module.graph.nodes
            if n.op not in ("placeholder", "get_attr", "output")
        ]

    def test_const_fold_grad_and_autocast_regions(self):
        gm = self._global_state_module()
        nodes, code = list(gm.graph.nodes), gm.code
        x = torch.randn(4, 4, requires_grad=True)
        expected = gm(x)

        mod_folded = const_fold.split_const_subgraphs(gm)
        result = mod_folded(x)

        self.assertEqual(result, expected, atol=0, rtol=0)
        self.assertEqual(result.requires_grad, expected.requires_grad)
        self.assertEqual(
            self._folded_targets(mod_folded),
            [operator.mul, torch.cos, torch.t, "sum"],
        )
        # The caller's module is not reordered.
        self.assertEqual(list(gm.graph.nodes), nodes)
        self.assertEqual(gm.code, code)

    def test_const_fold_may_require_grad_after_grad_mode_change(self):
        toggle = torch._C._functorch.set_inplace_requires_grad_allowed

        def requires_grad_unused(g, p2):
            t = g.call_function(torch.zeros, (3,))
            g.call_method("requires_grad_", (t,))
            return t

        def requires_grad_other_read(g, p2):
            # A second read of the attribute that `requires_grad_()` changes.
            g.call_method("requires_grad_", (g.get_attr("w"),))
            return g.get_attr("w")

        def requires_grad_dynamo(g, p2):
            t = g.call_function(torch.zeros, (3,))
            g.call_function(toggle, (True,))
            g.call_method("requires_grad_", (t,))
            g.call_function(toggle, (False,))
            return t

        def recorded_example_value(g, p2):
            # Only the recorded value shows that the result requires grad.
            t = g.call_function(_requires_grad_leaf)
            t.meta["example_value"] = _requires_grad_leaf()
            return t

        # Each case makes `t`, which may require grad, before or inside a no_grad
        # region. Neither `-t` (in the region) nor `t.exp()` (after it) may fold.
        cases = {
            "requires_grad_unused": requires_grad_unused,
            "requires_grad_dynamo": requires_grad_dynamo,
            "requires_grad_other_read": requires_grad_other_read,
            "requires_grad_used": lambda g, p2: g.call_method(
                "requires_grad_", (g.call_function(torch.zeros, (3,)),)
            ),
            "call_module": lambda g, p2: g.call_module("lin", (g.get_attr("w"),)),
            "parameter": lambda g, p2: g.call_function(
                torch.nn.Parameter, (g.call_function(torch.zeros, (3,)),)
            ),
            "requires_grad_kwarg": lambda g, p2: g.call_function(
                torch.full, ((3,), 1.0), {"requires_grad": True}
            ),
            "recorded_example_value": recorded_example_value,
            "derived_before_region": lambda g, p2: p2,
        }
        for name, make_t in cases.items():
            with self.subTest(name):
                root = torch.nn.Module()
                root.p = torch.nn.Parameter(torch.ones(3))
                root.register_buffer("w", torch.ones(3))
                root.lin = torch.nn.Linear(3, 3)
                g = torch.fx.Graph()
                x = g.placeholder("x")
                p2 = g.call_function(operator.mul, (g.get_attr("p"), 2))
                g.call_function(torch._C._set_grad_enabled, (False,))
                inside = g.call_function(torch.neg, (make_t(g, p2),))
                g.call_function(torch._C._set_grad_enabled, (True,))
                after = g.call_function(torch.exp, (inside.args[0],))
                k = g.call_function(torch.mul, (g.call_function(torch.ones, (3,)), 2))
                g.output((g.call_function(operator.add, (x, k)), inside, after))
                gm = torch.fx.GraphModule(root, g)
                x = torch.randn(3)
                # A copy, since running the graph can change `w` in place.
                expected = copy.deepcopy(gm)(x)

                mod_folded = const_fold.split_const_subgraphs(gm)
                result = mod_folded(x)

                self.assertEqual(result, expected, atol=0, rtol=0)
                self.assertEqual(
                    [r.requires_grad for r in result],
                    [e.requires_grad for e in expected],
                )
                folded = self._folded_targets(mod_folded)
                # `p * 2` comes before the grad-mode change, so it still folds.
                self.assertIn(operator.mul, folded)
                self.assertIn(torch.ones, folded)
                self.assertNotIn(torch.neg, folded)
                self.assertNotIn(torch.exp, folded)
                # Calls with unused results are kept.
                for op, target in (
                    ("call_method", "requires_grad_"),
                    ("call_function", toggle),
                ):
                    self.assertEqual(
                        len(mod_folded.graph.find_nodes(op=op, target=target)),
                        len(gm.graph.find_nodes(op=op, target=target)),
                    )

    def test_const_fold_global_state_dce_random_default(self):
        # With no `is_impure_node`, DCE treats unused random ops as
        # `eliminate_dead_code` does: kept unless a TracingContext is active
        # with `fallback_random` off.
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        graph.call_function(torch._C._set_grad_enabled, (False,))
        rand = torch.ops.aten.rand.default
        graph.call_function(rand, ([3],))
        graph.call_function(torch._C._set_grad_enabled, (True,))
        k = graph.call_function(torch.mul, (graph.call_function(torch.ones, (3,)), 2))
        graph.output(graph.call_function(operator.add, (x, k)))

        def kept_rand(mod_folded: const_fold.FoldedGraphModule) -> int:
            return len(mod_folded.graph.find_nodes(op="call_function", target=rand))

        gm = torch.fx.GraphModule(torch.nn.Module(), graph)
        self.assertEqual(kept_rand(const_fold.split_const_subgraphs(gm)), 1)
        with (
            torch._guards.tracing(torch._guards.TracingContext(None)),
            torch._inductor.config.patch(fallback_random=False),
        ):
            mod_folded = const_fold.split_const_subgraphs(gm)
        self.assertEqual(kept_rand(mod_folded), 0)
        # Removed by DCE, not folded.
        self.assertNotIn(rand, self._folded_targets(mod_folded))

    def test_const_fold_global_state_keeps_calls_with_caller_impure_check(self):
        # A caller's `is_impure_node` decides for other nodes, but the
        # grad-mode and autocast calls, whose results are unused, are kept.
        gm = self._global_state_module()
        x = torch.randn(4, 4, requires_grad=True)
        expected = gm(x)

        mod_folded = const_fold.split_const_subgraphs(
            gm, is_impure_node=lambda n: n.op in {"placeholder", "output"}
        )
        result = mod_folded(x)

        self.assertEqual(result, expected, atol=0, rtol=0)
        self.assertEqual(result.requires_grad, expected.requires_grad)
        for fn in (torch._C._set_grad_enabled, torch.amp._exit_autocast):
            self.assertEqual(
                len(mod_folded.graph.find_nodes(op="call_function", target=fn)),
                len(gm.graph.find_nodes(op="call_function", target=fn)),
            )

    def test_const_fold_unexited_autocast_region(self):
        gm = self._global_state_module(exit_autocast=False)
        nodes = list(gm.graph.nodes)

        mod_folded = const_fold.split_const_subgraphs(gm)

        self.assertIsNone(mod_folded.const_subgraph_module)
        self.assertEqual(list(mod_folded.graph.nodes), nodes)


if __name__ == "__main__":
    raise_on_run_directly("test/test_fx.py")
