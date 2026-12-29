# Owner(s): ["module: dynamo"]

import dis
from unittest import mock

import torch
import torch._dynamo.test_case
import torch._dynamo.testing
from torch._dynamo import resume_execution
from torch._dynamo.bytecode_transformation import _cached_cleaned_instructions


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
        return self._check_compiled_src(src, *args)

    def _check_compiled_src(self, src, *args):
        scope = {"torch": torch}
        exec(src, scope)
        fn = scope["fn"]
        cnt = torch._dynamo.testing.CompileCounter()
        self.assertEqual(torch.compile(fn, backend=cnt)(*args), fn(*args))
        self.assertEqual(cnt.frame_count, 2)
        return scope

    def test_graph_break_after_many_with_blocks(self):
        body = ["    with torch.no_grad():\n        x = x + 1"] * 400
        self._check_graph_break_in_generated_fn(body, torch.zeros(2), True)

    def test_graph_break_after_many_branches_in_with_block(self):
        body = ["    with torch.no_grad():"]
        body += ["        if flag:\n            x = x + 1"] * 200
        body += ["        x = x * 2"]
        self._check_graph_break_in_generated_fn(body, torch.zeros(2), True)

    def test_resume_exception_table_start_with_extended_arg(self):
        # Assign v299 after the break so it keeps a high local index in the resume code.
        src = "\n".join(
            [
                "def fn(x):",
                *(f"    v{i} = 0" for i in range(299)),
                "    x = x + 1",
                "    torch._dynamo.graph_break()",
                "    v299 = x * 2",
                "    try:",
                "        return v299 + x",
                "    except RuntimeError:",
                "        return x - 1",
            ]
        )
        scope = self._check_compiled_src(src, torch.ones(2))
        (resume,) = [v for k, v in scope.items() if k.startswith("__resume_at")]
        code = resume.__code__
        start = dis.Bytecode(code).exception_entries[0].start
        self.assertEqual(code.co_code[start], dis.EXTENDED_ARG)

    def test_resume_function_drops_dead_code(self):
        body = ["    x = x + 1"] * 100
        scope = self._check_graph_break_in_generated_fn(body, torch.ones(2), True)
        code = scope["fn"].__code__
        (resume,) = resume_execution.ContinueExecutionCache.cache[code].values()
        self.assertLess(len(resume.co_code), len(code.co_code) // 4)

    def test_resume_functions_with_other_dead_code_differ(self):
        # Caches and compile packages compare code objects.
        codes = []
        for op in "+-":
            src = f"def fn(x):\n    x = x {op} 1\n    torch._dynamo.graph_break()\n    return x * 2"
            code = self._check_compiled_src(src, torch.ones(2))["fn"].__code__
            codes += resume_execution.ContinueExecutionCache.cache[code].values()
        self.assertNotEqual(*codes)

    def test_unhashable_module_name(self):
        src = "__name__ = []\ndef fn(x):\n    x = x + 1\n    torch._dynamo.graph_break()\n    return x + 1"
        self._check_compiled_src(src, torch.ones(2))

    def test_graph_breaks_before_dead_code(self):
        # After the first break the else branch is dead. It comes after the second
        # break, so that break only finds its original offset if both sides drop it.
        def fn(x, flag):
            with torch.no_grad():
                if flag:
                    a = x + 1
                    torch._dynamo.graph_break()
                    b = x * 2
                    torch._dynamo.graph_break()
                    c = x - 3
                else:
                    a = b = c = x.sin().cos()
            return a, b, c, x + 4

        x = torch.ones(2, requires_grad=True)
        counter = torch._dynamo.testing.CompileCounter()
        actual = torch.compile(fn, backend=counter)(x, True)
        self.assertEqual(actual, fn(x, True))
        # Each part has to enter no_grad again, and the last one has to leave it.
        self.assertEqual([y.requires_grad for y in actual], [False, False, False, True])
        self.assertTrue(torch.is_grad_enabled())
        self.assertEqual(counter.frame_count, 3)

    def test_graph_breaks_in_loop_that_cannot_repeat(self):
        # Dynamo skips a function if a loop goes on after the graph break. It does not
        # look past a return, so the first break is fine. After that break the loop can
        # only end, so its dead code must not make the second break skip the function.
        def fn(x, flag):
            while True:
                if flag:
                    x = x + 1
                    torch._dynamo.graph_break()
                    if x.dim() == 0:
                        return x
                    x = x * 2
                    torch._dynamo.graph_break()
                    break
                x = x - 1
            x = x + 4
            return x * 5

        x = torch.ones(2)
        counter = torch._dynamo.testing.CompileCounter()
        self.assertEqual(torch.compile(fn, backend=counter)(x, True), fn(x, True))
        self.assertEqual(counter.frame_count, 3)

    def test_except_block_after_dead_return_is_not_a_loop(self):
        # Python 3.12+ puts the except block at the end of the function. It jumps back to
        # the code after the try block, and no return comes before it here: the only one
        # is dead after the first graph break.
        def fn(x, flag):
            if flag:
                x = x + 1
                torch._dynamo.graph_break()
                try:
                    x = x * 2
                except ValueError:
                    x = x - 5
                x = x + 7
                torch._dynamo.graph_break()
                x = x + 8
                raise RuntimeError(f"end {x.sum().item()}")
            else:
                return x - 1

        counter = torch._dynamo.testing.CompileCounter()
        for f in (fn, torch.compile(fn, backend=counter)):
            with self.assertRaisesRegex(RuntimeError, "^end 38.0$"):
                f(torch.ones(2), True)
        self.assertEqual(counter.frame_count, 3)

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

    def test_cached_instructions_not_modified(self):
        def fn(x, flag):
            with torch.no_grad():
                if flag:
                    x = x + 1
                torch._dynamo.graph_break()
                x = x + 2
                torch._dynamo.graph_break()
            return x + 3

        def snapshot():
            insts = _cached_cleaned_instructions(fn.__code__, False)
            index = {inst: i for i, inst in enumerate(insts)}
            return [
                (inst.opname, inst.arg, inst.offset, inst.starts_line, inst.positions)
                + (index[inst.target] if inst.target else None,)
                + (index[inst.exn_tab_entry.target] if inst.exn_tab_entry else None,)
                for inst in insts
            ]

        before = snapshot()
        x = torch.ones(2)
        counter = torch._dynamo.testing.CompileCounter()
        self.assertEqual(torch.compile(fn, backend=counter)(x, True), fn(x, True))
        self.assertEqual(counter.frame_count, 3)
        self.assertEqual(snapshot(), before)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
