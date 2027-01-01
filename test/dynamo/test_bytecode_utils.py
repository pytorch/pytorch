# Owner(s): ["module: dynamo"]

import collections
import contextlib
import dis
import sys
import types
import unittest

import torch
import torch._dynamo.test_case
from torch._dynamo import bytecode_analysis, bytecode_transformation
from torch._dynamo.convert_frame import first_real_inst_idx
from torch._dynamo.testing import skipIfNotPy311, skipIfNotPy312
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
)


def coalesced_co_lines(code):
    # co_lines() entries are not guaranteed to be maximally coalesced: our
    # linetable assembler can emit adjacent entries with the same line number
    # (e.g. around EXTENDED_ARG) that CPython's compiler would fold into one.
    # This is a benign encoding difference (co_positions is unaffected), so
    # merge contiguous same-line entries before comparing.
    result = []
    for start, end, lineno in code.co_lines():
        if result and result[-1][2] == lineno and result[-1][1] == start:
            result[-1] = (result[-1][0], end, lineno)
        else:
            result.append((start, end, lineno))
    return result


@instantiate_parametrized_tests
class BytecodeTests(torch._dynamo.test_case.TestCase):
    def test_first_real_inst_idx(self):
        def plain(x):
            return x + 1

        def make_closure(x):
            def closure(y):
                return x + y

            return closure

        def generator(x):
            yield x

        for fn in (plain, make_closure, make_closure(1), generator):
            code = fn.__code__
            resume = next(i for i in dis.get_instructions(code) if i.opname == "RESUME")
            self.assertEqual(first_real_inst_idx(code), resume.offset // 2)

    def test_instruction_compares_by_identity(self):
        a, b = (
            bytecode_transformation.create_instruction("LOAD_CONST", argval=1)
            for _ in range(2)
        )
        self.assertEqual(a, a)
        self.assertNotEqual(a, b)
        index = {a: 0, b: 1}
        a.argval = 2
        self.assertEqual((index[a], index[b]), (0, 1))
        self.assertEqual([a, b].index(b), 1)

    def test_get_const_index_uses_identity(self):
        first = []
        equal_but_distinct = []
        code_options = {"co_consts": (first,)}
        const_indices = {id(first): 0}

        self.assertEqual(
            bytecode_transformation.get_const_index(
                code_options, equal_but_distinct, const_indices
            ),
            1,
        )
        self.assertEqual(
            bytecode_transformation.get_const_index(
                code_options, equal_but_distinct, const_indices
            ),
            1,
        )
        self.assertIs(code_options["co_consts"][1], equal_but_distinct)

    @skipIfNotPy311
    def test_linetable_311_writer1(self):
        def fn():
            a = 10
            b = 20
            # prevent LOAD_FAST_LOAD_FAST in 3.13 by wrapping b with g()
            c = a + g(b)
            f = "linetable_writer"
            return f"Test if {f} generates correct co_linetable: {c}"

        keys = bytecode_transformation.get_code_keys()
        code_options = {k: getattr(fn.__code__, k) for k in keys}
        result = bytecode_transformation.clean_and_assemble_instructions(
            bytecode_transformation.cleaned_instructions(fn.__code__),
            keys,
            code_options,
        )
        l1, l2 = list(fn.__code__.co_positions()), list(result[1].co_positions())
        self.assertEqual(len(l1), len(l2))
        for p1, p2 in zip(l1, l2):
            self.assertEqual(p1, p2)
        self.assertEqual(coalesced_co_lines(fn.__code__), coalesced_co_lines(result[1]))

    @skipIfNotPy311
    def test_linetable_311_writer2(self):
        """
        test large ops (LOAD_METHOD) and EXTENDED_ARGS
        fn_str is in the form:
        def fn():
            ...
            x0 = 1
            x1 = 1
            ...
            l = [x0, x1, ...]
        """
        fn_str = f"""\
def fn():
    foo.bar(1, 2, 3)
{str(chr(10)).join(" " * 4 + "x" + str(i) + " = 1" for i in range(1 << 9))}
    l = [{" ".join("x" + str(i) + "," for i in range(1 << 9))}]
        """
        locals = {}
        exec(fn_str, {}, locals)
        fn = locals["fn"]
        orig_inst_str = "\n".join(list(map(str, dis.get_instructions(fn))))
        self.assertIn("EXTENDED_ARG", orig_inst_str)
        load_method_str = "LOAD_ATTR" if sys.version_info >= (3, 12) else "LOAD_METHOD"
        self.assertIn(load_method_str, orig_inst_str)
        keys = bytecode_transformation.get_code_keys()
        code_options = {k: getattr(fn.__code__, k) for k in keys}
        result = bytecode_transformation.clean_and_assemble_instructions(
            bytecode_transformation.cleaned_instructions(fn.__code__),
            keys,
            code_options,
        )
        new_inst_str = "\n".join(list(map(str, result[0])))
        self.assertIn("EXTENDED_ARG", new_inst_str)
        self.assertIn(load_method_str, new_inst_str)
        # Verify positions by checking the reassembled code's co_positions()
        # matches the positions we set on each instruction. We compare against
        # the instruction list rather than the original code because
        # cleaned_instructions may normalize the instruction set (e.g.,
        # LOAD_ATTR method variant -> LOAD_ATTR + PUSH_NULL on 3.12+).
        expected_positions = []
        for inst in result[0]:
            if inst.opname == "EXTENDED_ARG":
                expected_positions.append(inst.positions)
            else:
                n = bytecode_transformation.instruction_size(inst) // 2
                expected_positions.extend([inst.positions] * n)
        actual_positions = list(result[1].co_positions())
        self.assertEqual(len(expected_positions), len(actual_positions))
        for ep, ap in zip(expected_positions, actual_positions):
            self.assertEqual(ep, ap)

    @unittest.skipIf(
        sys.version_info >= (3, 11),
        "linetable test for Python 3.10",
    )
    def test_linetable_310_writer(self):
        def fn():
            a = 10
            b = 20
            c = a + b
            f = "linetable_writer"
            return f"Test if {f} generates correct co_linetable: {c}"

        inst = dis.get_instructions(fn)
        result = bytecode_transformation.assemble(inst, fn.__code__.co_firstlineno)
        self.assertTrue(result[1] == fn.__code__.co_linetable)

    def test_if_tensor_is_none(self):
        """
        Python 3.11 adds new jump instructions that check if
        TOS is None. We do not support these instructions.
        """

        def f(x, y):
            z = 1
            if x is None:
                z *= 2
            if y is not None:
                z *= 3
            return z

        opt_f = torch.compile(f, backend="eager", fullgraph=True)
        self.assertEqual(opt_f(None, torch.ones(2)), 6)

        insts = bytecode_transformation.cleaned_instructions(f.__code__)
        for inst in insts:
            self.assertNotIn("_NONE", inst.opname)

    @skipIfNotPy311
    def test_py311_jump_offset(self):
        new_inst = bytecode_transformation.create_instruction
        consts = (None, 1, 2, 3, 4)

        def create_test_code(jump_opname, target_idx):
            targets = [
                new_inst("LOAD_CONST", argval=1),
                new_inst("LOAD_CONST", argval=3),
            ]
            jump_to_target_inst = new_inst(jump_opname, target=targets[target_idx])
            """
            pseudocode of generated bytecode:
            def test_py311_fn():
                goto target1
            target0:
                return 1
            target1:
                goto [target0/target2] (via fwd or bwd jump)
                return 2
            target2:
                return 3
                return 4
            """
            # test with LOAD_GLOBAL since it has a different instruction size
            insts = [
                new_inst("RESUME", arg=0),
                new_inst("JUMP_FORWARD", target=jump_to_target_inst),
                targets[0],
                new_inst("LOAD_GLOBAL", arg=0, argval="print"),
                new_inst("POP_TOP"),
                new_inst("RETURN_VALUE"),
                jump_to_target_inst,
                new_inst("LOAD_CONST", argval=2),
                new_inst("LOAD_GLOBAL", arg=0, argval="print"),
                new_inst("POP_TOP"),
                new_inst("RETURN_VALUE"),
                targets[1],
                new_inst("RETURN_VALUE"),
                new_inst("LOAD_CONST", argval=4),
                new_inst("RETURN_VALUE"),
            ]
            code_options = collections.OrderedDict(
                [
                    ("co_argcount", 0),
                    ("co_posonlyargcount", 0),
                    ("co_kwonlyargcount", 0),
                    ("co_nlocals", 0),
                    ("co_stacksize", 2),
                    ("co_flags", 3),
                    ("co_code", b""),
                    ("co_consts", consts),
                    ("co_names", ("print",)),
                    ("co_varnames", ()),
                    ("co_filename", __file__),
                    ("co_name", "test_py311_fn"),
                    ("co_qualname", "test_py311_fn"),
                    ("co_firstlineno", 1),
                    ("co_linetable", b""),
                    ("co_exceptiontable", b""),
                    ("co_freevars", ()),
                    ("co_cellvars", ()),
                ]
            )
            return bytecode_transformation.clean_and_assemble_instructions(
                insts,
                list(code_options.keys()),
                code_options,
            )

        # format: jump_opname, target_idx, expected forward jump, expected return value
        test_args = (
            ("JUMP_FORWARD", 0, False, 1),
            ("JUMP_FORWARD", 1, True, 3),
            ("JUMP_BACKWARD", 0, False, 1),
            ("JUMP_BACKWARD", 1, True, 3),
        )

        for test in test_args:
            insts, code = create_test_code(test[0], test[1])
            # check if offset of latest jump instruction is forward/backward
            for inst in reversed(insts):
                if inst.opname.startswith("JUMP"):
                    if test[2]:
                        self.assertIn("FORWARD", inst.opname)
                    else:
                        self.assertIn("BACKWARD", inst.opname)
                    break
            # run the code and check result

            def dummy_fn():
                pass

            dummy_fn.__code__ = code
            self.assertEqual(dummy_fn(), test[3])

            dummy_opt = torch.compile(dummy_fn, backend="eager")
            self.assertEqual(dummy_opt(), test[3])

    def test_exception_table_encode_varint(self):
        # these numbers have no real meaning to them
        nums = [
            0b111_101010_000000,
            0b1100_111000_010101_101010,
        ]
        b = bytecode_transformation.encode_exception_table_varint(
            nums[0]
        ) + bytecode_transformation.encode_exception_table_varint(nums[1])
        nums_new = []
        b_iter = iter(bytes(b))
        while True:
            try:
                nums_new.append(
                    bytecode_transformation.decode_exception_table_varint(b_iter)
                )
            except StopIteration:
                break
        self.assertEqual(nums, nums_new)

    @skipIfNotPy311
    def test_exception_table_parsing(self):
        def fn():
            try:
                with a():
                    b()
                c()
            except Exception:
                d()
            finally:
                e()
            f()

        tab = bytecode_transformation.parse_exception_table(
            fn.__code__.co_exceptiontable
        )
        b = bytecode_transformation.assemble_exception_table(tab)
        self.assertEqual(b, fn.__code__.co_exceptiontable)

    @skipIfNotPy311
    def test_exception_table_e2e(self):
        def fn():
            try:
                with a():
                    b()
                c()
            except Exception:
                d()
            finally:
                e()
            f()

        def nothing(*args):
            pass

        code, _ = bytecode_transformation.transform_code_object(fn.__code__, nothing)
        self.assertEqual(code.co_exceptiontable, fn.__code__.co_exceptiontable)

    @skipIfNotPy311
    def test_exception_table_e2e_2(self):
        # last instructions of an exn_table entry is a large instruction
        # i.e., LOAD_GLOBAL a
        def fn():
            try:
                return a
            except Exception:
                pass

        def nothing(*args):
            pass

        code, _ = bytecode_transformation.transform_code_object(fn.__code__, nothing)
        self.assertEqual(code.co_exceptiontable, fn.__code__.co_exceptiontable)

    @skipIfNotPy311
    def test_exception_table_entry_propagation(self):
        insts = []
        for _ in range(10):
            insts.append(bytecode_transformation.create_instruction("NOP"))
        insts[8].exn_tab_entry = bytecode_transformation.InstructionExnTabEntry(
            insts[0], insts[9], insts[0], 0, True
        )
        insts[0].exn_tab_entry = bytecode_transformation.InstructionExnTabEntry(
            insts[0], insts[0], insts[1], 0, True
        )
        insts[1].exn_tab_entry = bytecode_transformation.InstructionExnTabEntry(
            insts[0], insts[2], insts[2], 0, True
        )
        insts[5].exn_tab_entry = bytecode_transformation.InstructionExnTabEntry(
            insts[4], insts[6], insts[3], 0, True
        )
        insts[9].exn_tab_entry = bytecode_transformation.InstructionExnTabEntry(
            insts[9], insts[9], insts[4], 0, True
        )
        insts[7].exn_tab_entry = bytecode_transformation.InstructionExnTabEntry(
            insts[7], insts[9], insts[5], 0, True
        )
        bytecode_transformation.propagate_inst_exn_table_entries(insts)
        expected = [1, 2, 2, 0, 3, 3, 3, 5, 5, 4]
        for inst, exp in zip(insts, expected):
            self.assertIsNotNone(inst.exn_tab_entry)
            self.assertIs(inst.exn_tab_entry.target, insts[exp])

    @skipIfNotPy312
    def test_restore_conditional_jump_exception_entries(self):
        create_instruction = bytecode_transformation.create_instruction
        Entry = bytecode_transformation.InstructionExnTabEntry
        handler = create_instruction("NOP")
        # On 3.14, CPython emits NOT_TAKEN after each uncovered filter jump.
        not_taken = ["NOT_TAKEN"] if sys.version_info >= (3, 14) else []

        def covered_nop(target, depth=0, lasti=False):
            inst = create_instruction("NOP")
            inst.exn_tab_entry = Entry(inst, inst, target, depth, lasti)
            return inst

        def restore(
            gap_opnames,
            left=True,
            right=True,
            right_target=handler,
            depth=0,
            lasti=False,
        ):
            gap = [
                create_instruction(name, target=handler)
                if "JUMP" in name
                else create_instruction(name)
                for name in gap_opnames
            ]
            insts = list(gap)
            if left:
                insts.insert(0, covered_nop(handler))
            if right:
                insts.append(covered_nop(right_target, depth, lasti))
            bytecode_transformation.restore_conditional_jump_exception_entries(
                [*insts, handler]
            )
            return gap

        for name in (
            "POP_JUMP_IF_TRUE",
            "POP_JUMP_IF_FALSE",
            "POP_JUMP_IF_NONE",
            "POP_JUMP_IF_NOT_NONE",
        ):
            with self.subTest(name):
                gap = restore([name, *not_taken, "NOP", "JUMP_BACKWARD"])
                self.assertEqual(
                    gap[0].exn_tab_entry, Entry(gap[0], gap[0], handler, 0, False)
                )
                self.assertTrue(all(inst.exn_tab_entry is None for inst in gap[1:]))

        gap = restore(["POP_JUMP_IF_FALSE", *not_taken, "POP_JUMP_IF_NONE"])
        for inst in (gap[0], gap[-1]):
            self.assertEqual(inst.exn_tab_entry, Entry(inst, inst, handler, 0, False))

        jump = create_instruction("POP_JUMP_IF_FALSE", target=handler)
        bytecode_transformation.restore_conditional_jump_exception_entries(
            [covered_nop(handler, 1, True), jump, covered_nop(handler, 1, True)]
        )
        self.assertEqual(jump.exn_tab_entry, Entry(jump, jump, handler, 1, True))

        # Only the gap between two covered instructions for the same handler
        # is restored; a gap between different handlers is not.
        other = create_instruction("NOP")
        first = create_instruction("POP_JUMP_IF_FALSE", target=handler)
        second = create_instruction("POP_JUMP_IF_FALSE", target=handler)
        bytecode_transformation.restore_conditional_jump_exception_entries(
            [
                covered_nop(other),
                first,
                covered_nop(handler),
                second,
                covered_nop(handler),
                handler,
                other,
            ]
        )
        self.assertIsNone(first.exn_tab_entry)
        self.assertEqual(second.exn_tab_entry, Entry(second, second, handler, 0, False))

        jump_and_nop = ["POP_JUMP_IF_FALSE", "NOP"]
        for name, gap in [
            (
                "other target",
                restore(jump_and_nop, right_target=create_instruction("NOP")),
            ),
            ("other depth", restore(jump_and_nop, depth=1)),
            ("other lasti", restore(jump_and_nop, lasti=True)),
            ("other opcode in gap", restore(["POP_JUMP_IF_FALSE", "POP_TOP"])),
            ("leading gap", restore(jump_and_nop, left=False)),
            ("trailing gap", restore(jump_and_nop, right=False)),
        ]:
            with self.subTest(name):
                self.assertTrue(all(inst.exn_tab_entry is None for inst in gap))

    @unittest.skipIf(sys.version_info[:2] != (3, 14), "requires Python 3.14")
    def test_restore_conditional_jump_exception_entries_e2e(self):
        def fn(ctx, xs, ys):
            with ctx:
                a = [x for x in xs if x >= 1]
                b = [y for y in ys if y is not None]
                c = [x for x in xs if not x]
                d = [y for y in ys if y is None]
            return a, b, c, d

        def entry_at(tab, offset):
            entry = next((e for e in tab if e.start <= offset <= e.end), None)
            return entry and (entry.target, entry.depth, entry.lasti)

        def filter_insts(code):
            tab = bytecode_transformation.parse_exception_table(code.co_exceptiontable)
            first_handler = min(entry.target for entry in tab)
            insts = list(dis.get_instructions(code))
            # The conditional jumps, plus remove_jump_if_none's LOAD_CONST/IS_OP.
            indices = [
                k
                for k, inst in enumerate(insts)
                if inst.offset < first_handler
                and (
                    inst.opname.startswith("POP_JUMP_IF_")
                    or inst.opname == "IS_OP"
                    or insts[k + 1].opname == "IS_OP"
                )
            ]
            return tab, insts, indices

        tab, insts, indices = filter_insts(fn.__code__)
        uncovered = [
            insts[k].opname for k in indices if entry_at(tab, insts[k].offset) is None
        ]
        # The None tests must be among them, so the IS_OP/POP_JUMP_IF_TRUE
        # lowering's inheritance of the entries is checked below.
        self.assertEqual(
            sorted(uncovered),
            [
                "POP_JUMP_IF_FALSE",
                "POP_JUMP_IF_NONE",
                "POP_JUMP_IF_NOT_NONE",
                "POP_JUMP_IF_TRUE",
            ],
            "CPython's exception table coverage of comprehension filter jumps "
            "changed; check whether restore_conditional_jump_exception_entries "
            "is still needed",
        )

        def nothing(*args):
            pass

        # Runs the pass, then remove_jump_if_none (whose IS_OP/POP_JUMP_IF_TRUE
        # must inherit the entries), then compute_exception_table.
        code, _ = bytecode_transformation.transform_code_object(fn.__code__, nothing)
        tab, insts, indices = filter_insts(code)
        self.assertEqual(len(indices), 8)
        restored = set(indices)
        neighbors = [
            k
            for k, inst in enumerate(insts)
            if k not in restored
            and inst.opname not in bytecode_transformation.UNCOVERED_IN_BLOCK_OPNAMES
        ]
        for k in indices:
            with self.subTest(insts[k].opname, offset=insts[k].offset):
                prev = max(j for j in neighbors if j < k)
                next_ = min(j for j in neighbors if j > k)
                entry = entry_at(tab, insts[k].offset)
                self.assertIsNotNone(entry)
                self.assertEqual(entry, entry_at(tab, insts[prev].offset))
                self.assertEqual(entry, entry_at(tab, insts[next_].offset))
        transformed = types.FunctionType(code, fn.__globals__)
        args = ([0, 1, 2], [None, 1])
        self.assertEqual(
            transformed(contextlib.nullcontext(), *args),
            fn(contextlib.nullcontext(), *args),
        )

    @skipIfNotPy311
    def test_compute_exception_table_nested(self):
        insts = []
        for _ in range(20):
            insts.append(bytecode_transformation.create_instruction("NOP"))
        insts[10].exn_tab_entry = bytecode_transformation.InstructionExnTabEntry(
            insts[1], insts[10], insts[0], 0, True
        )
        insts[0].exn_tab_entry = bytecode_transformation.InstructionExnTabEntry(
            insts[1], insts[1], insts[1], 0, True
        )
        insts[1].exn_tab_entry = bytecode_transformation.InstructionExnTabEntry(
            insts[1], insts[3], insts[2], 0, True
        )
        insts[5].exn_tab_entry = bytecode_transformation.InstructionExnTabEntry(
            insts[5], insts[7], insts[3], 0, True
        )
        insts[9].exn_tab_entry = bytecode_transformation.InstructionExnTabEntry(
            insts[10], insts[10], insts[4], 0, True
        )
        insts[7].exn_tab_entry = bytecode_transformation.InstructionExnTabEntry(
            insts[8], insts[10], insts[5], 0, True
        )
        insts[14].exn_tab_entry = bytecode_transformation.InstructionExnTabEntry(
            insts[13], insts[17], insts[6], 0, True
        )
        insts[16].exn_tab_entry = bytecode_transformation.InstructionExnTabEntry(
            insts[15], insts[16], insts[7], 0, True
        )
        bytecode_transformation.update_offsets(insts)
        tab = bytecode_transformation.compute_exception_table(insts)
        expected = [
            (1, 1, 1),
            (2, 3, 2),
            (4, 4, 0),
            (5, 7, 3),
            (8, 9, 5),
            (10, 10, 4),
            (13, 14, 6),
            (15, 16, 7),
            (17, 17, 6),
        ]
        self.assertEqual(len(tab), len(expected))
        for entry, exp in zip(tab, expected):
            self.assertEqual(entry.start, exp[0] * 2)
            self.assertEqual(entry.end, exp[1] * 2)
            self.assertEqual(entry.target, exp[2] * 2)

    @skipIfNotPy311
    def test_remove_dead_code_with_exn_table_entries(self):
        create_instruction = bytecode_transformation.create_instruction
        target1 = create_instruction("NOP")
        target2 = create_instruction("NOP")
        target3 = create_instruction("NOP")
        exn_start = create_instruction("NOP")
        exn_end = create_instruction("NOP")
        insts = [
            create_instruction("JUMP_FORWARD", target=target1),
            exn_start,  # dead
            target1,
            create_instruction("JUMP_FORWARD", target=target3),
            exn_end,  # dead
            target2,
            target3,
        ]
        exn_start.exn_tab_entry = bytecode_transformation.InstructionExnTabEntry(
            exn_start, exn_end, target2, 0, True
        )
        bytecode_transformation.propagate_inst_exn_table_entries(insts)
        insts = bytecode_analysis.remove_dead_code(insts)
        self.assertEqual(len(insts), 5)
        self.assertNotIn(exn_start, insts)
        self.assertNotIn(exn_end, insts)
        self.assertIn(target2, insts)
        self.assertIn(target3, insts)
        bytecode_transformation.update_offsets(insts)
        tab = bytecode_transformation.compute_exception_table(insts)
        self.assertEqual(len(tab), 1)
        self.assertEqual(tab[0].start, 2)
        self.assertEqual(tab[0].end, 4)
        self.assertEqual(tab[0].target, 6)

    def test_remove_dead_code_many_branches(self):
        branches = [f"    if n == {i}:\n        x = x + {i}" for i in range(3000)]
        namespace = {}
        exec("\n".join(["def fn(x, n):", *branches, "    return x"]), namespace)
        insts = bytecode_transformation.cleaned_instructions(namespace["fn"].__code__)
        self.assertEqual(bytecode_analysis.remove_dead_code(insts), insts)

    def test_livevars_analysis_walks_instructions_once(self):
        class CountingList(list):
            reads = 0

            def __getitem__(self, i):
                self.reads += 1
                return super().__getitem__(i)

        branches = "".join(f"    if k == {i}: x = x * {i} + k\n" for i in range(100))
        namespace = {}
        exec(f"def fn(x, k, unused):\n{branches}    return x\n", namespace)
        insts = CountingList(
            bytecode_transformation.cleaned_instructions(namespace["fn"].__code__)
        )
        live = bytecode_analysis.livevars_analysis(insts, insts[0])
        self.assertEqual(live, {"x", "k"})
        # At most once for the code before the first jump and once for the rest.
        self.assertLessEqual(insts.reads, 2 * len(insts))

    def test_livevars_analysis_exception_table(self):
        def fn(a, b, c, d, unused):
            e = a
            try:
                f = e + b
            except ValueError:
                return e + c
            return f + d

        insts = bytecode_transformation.cleaned_instructions(fn.__code__)
        live = bytecode_analysis.livevars_analysis(insts, insts[0])
        self.assertEqual(live - {"e", "f"}, {"a", "b", "c", "d"})

    def test_bytecode_from_template(self):
        def fn(d1):
            for k, v in d1.items():
                d2[k] = v

        varname_map = {"d1": "var1", "d2": "var2", "k": "var3", "v": "var4"}
        insts = bytecode_transformation.bytecode_from_template(fn, varname_map)
        for inst in insts:
            self.assertIsNone(inst.starts_line)
            if inst.opname.startswith("LOAD"):
                self.assertNotIn(inst.argval, varname_map)
                if inst.opname not in (
                    "LOAD_GLOBAL",
                    "LOAD_ATTR",
                    "LOAD_COMMON_CONSTANT",
                ):
                    self.assertIsNone(inst.arg)
            self.assertFalse(inst.opname.startswith("RETURN"))

    @skipIfNotPy311
    def test_bytecode_from_template_noprefix(self):
        # Test that 3.11+ prefix instructions are removed
        def gen_fn():
            cl = None

            def fn():
                return cl

            return fn

        fn = gen_fn()

        dis_insts = list(dis.get_instructions(fn))
        names = {inst.opname for inst in dis_insts}
        self.assertIn("RESUME", names)
        self.assertIn("COPY_FREE_VARS", names)

        insts = bytecode_transformation.bytecode_from_template(fn)
        names = {inst.opname for inst in insts}
        self.assertNotIn("RESUME", names)
        self.assertNotIn("COPY_FREE_VARS", names)

    def test_bytecode_from_template_noreturn1(self):
        # Test that functions with multiple returns will have their
        # returns replaced with jumps to the end
        def fn():
            if x:
                return y
            z = 3
            return z

        dis_insts = list(dis.get_instructions(fn))
        dis_returns = list(filter(lambda x: x.opname.startswith("RETURN"), dis_insts))
        self.assertGreater(len(dis_returns), 1)
        self.assertTrue(dis_insts[-1].opname.startswith("RETURN"))

        insts = bytecode_transformation.bytecode_from_template(fn, noprefix=False)
        self.assertEqual(insts[-1].opname, "NOP")
        self.assertEqual(len(dis_insts), len(insts))
        for i0, i1 in zip(dis_insts, insts):
            if i0.opname.startswith("RETURN"):
                if i1 is insts[-1]:
                    continue
                self.assertIn("JUMP", i1.opname)
                self.assertIs(i1.target, insts[-1])

    # Should work with 3.10, but testing with 3.11+ is sufficient.
    # In 3.8, `fn` ends with a RETURN_VALUE.
    @skipIfNotPy311
    def test_bytecode_from_template_noreturn2(self):
        # Test function that doesn't end with RETURN_VALUE
        def fn():
            if x:
                return x
            if x:
                return x
            raise RuntimeError

        dis_insts = list(dis.get_instructions(fn))
        self.assertFalse(dis_insts[-1].opname.startswith("RETURN"))

        insts = bytecode_transformation.bytecode_from_template(fn, noprefix=False)
        self.assertEqual(insts[-1].opname, "NOP")
        self.assertEqual(insts[-2].opname, dis_insts[-1].opname)
        self.assertEqual(len(dis_insts) + 1, len(insts))
        for i0, i1 in zip(dis_insts, insts):
            if i0.opname.startswith("RETURN"):
                self.assertIn("JUMP", i1.opname)
                self.assertIs(i1.target, insts[-1])

    @unittest.skipIf(sys.version_info >= (3, 14), "3.14+ removed RETURN_CONST")
    @skipIfNotPy312
    def test_bytecode_from_template_noreturn_const(self):
        # Test 3.12+ RETURN_CONST
        def fn():
            if x:
                return 1
            return 0

        dis_insts = list(dis.get_instructions(fn))
        dis_return_consts = list(
            filter(lambda x: x.opname == "RETURN_CONST", dis_insts)
        )
        self.assertGreater(len(dis_return_consts), 1)
        self.assertTrue(dis_insts[-1].opname == "RETURN_CONST")

        insts = bytecode_transformation.bytecode_from_template(fn, noprefix=False)
        self.assertEqual(insts[-1].opname, "NOP")
        insts_i = 0
        for inst in dis_insts:
            if inst.opname == "RETURN_CONST":
                self.assertEqual(insts[insts_i].opname, "LOAD_CONST")
                insts_i += 1
                if insts_i != len(insts) - 1:
                    self.assertIn("JUMP", insts[insts_i].opname)
                    self.assertIs(insts[insts_i].target, insts[-1])
            insts_i += 1

    def test_bytecode_analysis_jump_backward_no_interrupt(self):
        # bytecode_analysis fails if JUMP_BACKWARD_NO_INTERRUPT is not terminal in 3.13+
        @torch.compile(backend="eager")
        def fn(x):
            # graph break causes bytecode_analysis to analyze the rest of this function
            torch._dynamo.graph_break()
            with torch.no_grad():
                try:
                    x = x + 1
                except NotImplementedError:
                    x = x + 1
                except Exception:
                    x = x + 1
            return x

        self.assertEqual(fn(torch.ones(3)), torch.ones(3) + 1)

    @parametrize("arg, added", [(0x123456, 1), (0x12345678, 2)])
    def test_fix_extended_args_partial_reuse(self, arg, added):
        create_instruction = bytecode_transformation.create_instruction
        prefix = create_instruction("EXTENDED_ARG", arg=0)
        insts = [prefix, create_instruction("LOAD_CONST", arg=arg)]

        self.assertEqual(bytecode_transformation.fix_extended_args(insts), added)
        self.assertIs(insts[0], prefix)

        # The final pass must keep the offsets assigned after the layout grew.
        bytecode_transformation.update_offsets(insts)
        self.assertEqual(bytecode_transformation.fix_extended_args(insts), 0)
        bytecode_transformation.check_offsets(insts)
        code, _ = bytecode_transformation.assemble(insts, firstlineno=1)
        self.assertEqual(int.from_bytes(code[1::2], "big"), arg)

    # https://github.com/pytorch/pytorch/issues/160471
    def test_extended_args_starts_line(self):
        # NOTE: need to LOAD_CONST i before LOAD_FAST x
        # in order to get an EXTENDED_ARG with starts_line set
        # NOTE: 3.14+ introduced LOAD_SMALL_INT, so integers need to be >= 256
        # in order for LOAD_CONST to be generated
        lines = "\n".join(f"    x = {i + 1000} + x" for i in range(300))
        fn_str = f"def fn(x):\n{lines}"
        locals = {}
        exec(fn_str, {}, locals)
        fn = locals["fn"]

        for inst in dis.get_instructions(fn):
            if inst.opname == "EXTENDED_ARG" and inst.starts_line:
                break
        else:
            self.assertTrue(
                False, "bad test case: no EXTENDED_ARG with starts_line found"
            )

        def transformations(instructions, _):
            for inst in instructions:
                if inst.starts_line == 301:
                    break
            else:
                self.assertTrue(False, "test failure: 301 starts_line not found")
            return instructions

        bytecode_transformation.transform_code_object(fn.__code__, transformations)


class BytecodeHookTests(torch._dynamo.test_case.TestCase):
    def test_bytecode_hook(self):
        def fn(a, b):
            return a - b * 10

        def hook(code, out_code):
            print(code)
            print(out_code)
            return code

        torch._dynamo.reset()
        handle = torch._dynamo.convert_frame.register_bytecode_hook(hook)
        try:
            opt_fn = torch.compile(fn, backend="eager")
            for i in range(2, 12):
                opt_fn(torch.randn(i), torch.randn(i))
        finally:
            handle.remove()


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
