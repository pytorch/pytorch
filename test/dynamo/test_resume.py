# Owner(s): ["module: dynamo"]

import dataclasses
import dis
from unittest import mock

import torch
import torch._dynamo.test_case
import torch._dynamo.testing
from torch._dynamo import resume_execution
from torch._dynamo.bytecode_transformation import (
    cleaned_instructions,
    create_instruction,
)


def fn_creator():
    var1 = 1

    def fn(x):
        x = x + 1
        var2 = 1
        torch._dynamo.graph_break()
        x = x + var1

        def inner_fn():
            return var2

        return x

    return fn


class ResumeFunctionTests(torch._dynamo.test_case.TestCase):
    def test_freevars(self):
        fn = fn_creator()
        opt_fn = torch.compile(fn, backend="eager")
        opt_fn(torch.randn(10))
        entries = [v for k, v in list(globals().items()) if k.startswith("__resume_at")]
        self.assertEqual(len(entries), 1)
        # When freevars are present, install_resume_function_global stores a
        # factory that closes over the code object (first closure cell).
        code = entries[0].__closure__[0].cell_contents
        # co_freevars of resume functions, are sorted concatenation of the original function's co_freevars and co_cellvars
        self.assertEqual(code.co_freevars, ("var1", "var2"))

    def _check_graph_break_in_generated_fn(self, body, *args):
        src = "\n".join(
            [
                "def fn(x, flag):",
                *body,
                "    torch._dynamo.graph_break()",
                "    return x + 1",
            ]
        )
        scope = {"torch": torch}
        exec(src, scope)
        fn = scope["fn"]
        cnt = torch._dynamo.testing.CompileCounter()
        self.assertEqual(torch.compile(fn, backend=cnt)(*args), fn(*args))
        self.assertEqual(cnt.frame_count, 2)

    def test_graph_break_after_many_with_blocks(self):
        body = ["    with torch.no_grad():\n        x = x + 1"] * 400
        self._check_graph_break_in_generated_fn(body, torch.zeros(2), True)

    def test_graph_break_after_many_branches_in_with_block(self):
        body = ["    with torch.no_grad():"]
        body += ["        if flag:\n            x = x + 1"] * 200
        body += ["        x = x * 2"]
        self._check_graph_break_in_generated_fn(body, torch.zeros(2), True)

    def test_resume_offset_lookup_does_not_assemble(self):
        def fn(x):
            with torch.no_grad():
                a = x + 1
                torch._dynamo.graph_break()
                b = x * 2
                torch._dynamo.graph_break()
                c = x - 3
            return a, b, c

        x = torch.ones(2, requires_grad=True)
        counter = torch._dynamo.testing.CompileCounter()
        with mock.patch.object(
            resume_execution,
            "transform_code_object",
            wraps=resume_execution.transform_code_object,
        ) as transform:
            actual = torch.compile(fn, backend=counter)(x)

        self.assertEqual(actual, fn(x))
        # Each segment uses the grad-enabled input, so a resume function that
        # loses no_grad would return a tensor that requires grad.
        self.assertEqual([t.requires_grad for t in actual], [False, False, False])
        self.assertTrue(torch.is_grad_enabled())
        self.assertEqual(counter.frame_count, 3)
        # Only the two resume functions should need bytecode assembly.
        self.assertEqual(transform.call_count, 2)

    def test_deepcopy_instructions(self):
        def fn(x, flag):
            with torch.no_grad():
                if flag:
                    x = x + 1
            return x

        insts = cleaned_instructions(fn.__code__)
        copies = resume_execution._deepcopy_instructions(insts)
        self.assertEqual(len(insts), len(copies))
        copy_of = dict(zip(insts, copies))
        immutable = (int, str, dis.Positions, type(None))
        self.assertTrue(any(inst.target for inst in insts))
        for inst, new in copy_of.items():
            self.assertIsNot(inst, new)
            for field in dataclasses.fields(inst):
                old_value, value = getattr(inst, field.name), getattr(new, field.name)
                if field.name == "target":
                    self.assertIs(value, copy_of[old_value] if old_value else None)
                elif field.name == "exn_tab_entry":
                    if old_value is not None:
                        self.assertIsNot(value, old_value)
                        self.assertIs(value.target, copy_of[old_value.target])
                else:
                    self.assertEqual(value, old_value)
                    # The copy shares these, so they must be immutable.
                    if field.name != "argval":
                        self.assertIsInstance(value, immutable)

        mutable = create_instruction("LOAD_CONST", argval=[1])
        (new,) = resume_execution._deepcopy_instructions([mutable])
        self.assertIsNot(new.argval, mutable.argval)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
