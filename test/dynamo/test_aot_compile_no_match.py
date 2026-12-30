# Owner(s): ["module: dynamo"]

import importlib
import os
import sys
import tempfile
import types
from unittest.mock import Mock, patch

import torch
from torch._dynamo.aot_compile import AOTCompiledModel, ModelInput
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
)
from torch.testing._internal.two_tensor import TwoTensor


try:
    from .utils import (
        _ACCEPTED_IN_THE_REPORT,
        aot_compile_forward,
        AOTCompileTestCase,
        DictBranchModule,
        make_scaling_forward,
        NeverReChecked,
        RaisesOnCompare,
        ScaleModule,
    )
except ImportError:
    from utils import (
        _ACCEPTED_IN_THE_REPORT,
        aot_compile_forward,
        AOTCompileTestCase,
        DictBranchModule,
        make_scaling_forward,
        NeverReChecked,
        RaisesOnCompare,
        ScaleModule,
    )


class HitsThenRaises:
    # Collides with "foo" as RaisesOnCompare in utils.py does, but the first `hits`
    # compares answer: a dict lookup of "foo" hits that many times and raises on
    # every later probe, so a guard tree that rejects the call cleanly in both
    # dispatch passes still raises while the report re-checks it. The message names
    # the compare so a test can pin which evaluation raised.
    def __init__(self, hits):
        self.hits = hits
        self.compares = 0

    def __hash__(self):
        return hash("foo")

    def __eq__(self, other):
        self.compares += 1
        if self.compares > self.hits:
            raise ValueError(f"boom on compare {self.compares}")
        return True


class RaisesPerPass(NeverReChecked):
    # A stub guard manager whose every check raises a message naming the pass it
    # is on: dispatch evaluates an enabled tree once per pass, so the text says
    # which of two raises a report quotes.
    def __init__(self):
        self.checks = 0

    def check(self, f_locals):
        self.checks += 1
        raise RuntimeError(f"pass {self.checks} unhappy")


class SetIterModule(torch.nn.Module):
    # Iterating a set guards each element through a set-index accessor, which
    # reports a failure with NO verbose code parts when the set it is asked about
    # is shorter than the index it recorded.
    def forward(self, x, tags):
        total = 0
        for _ in tags:
            total += 1
        return x * total


def drop_sequence_length_guards(guard_entries):
    # SEQUENCE_LENGTH is the guard that would otherwise name a set of the wrong
    # size before the per-element accessors are reached.
    return [g.guard_type != "SEQUENCE_LENGTH" for g in guard_entries]


class FlakyTwoTensor(TwoTensor):
    # TENSOR_SUBCLASS_METADATA_MATCH installs a LAMBDA_GUARD that calls this on
    # every check. A raise answers false, and check_verbose quotes str(exc) as
    # the entry's only verbose code part.
    metadata_error: Exception | None = None

    @classmethod
    def __metadata_guard__(cls, saved, current):
        if cls.metadata_error is not None:
            raise cls.metadata_error
        return saved == current


@torch._dynamo.config.patch("enable_aot_compile", True)
@instantiate_parametrized_tests
class TestAOTCompileNoMatch(AOTCompileTestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_aot_compile_module_no_match_error(self):
        # Two inputs, so the message has to account for both rather than
        # reporting only the first one's guard failure. Vary dtype rather than
        # shape: aot_compile_module does not forward `dynamic`, so a second
        # shape goes automatic-dynamic and would subsume the unmatched input.
        # No graph runs on this path, so eager keeps the report identical.
        model = torch.compile(ScaleModule(), fullgraph=True, backend="eager")
        model._aot_compile(
            [
                ModelInput(
                    args=(torch.randn(3, 3, dtype=torch.float32),),
                    kwargs={},
                    contexts=[],
                ),
                ModelInput(
                    args=(torch.randn(3, 3, dtype=torch.float64),),
                    kwargs={},
                    contexts=[],
                ),
            ]
        )
        with self.assertRaises(RuntimeError) as ctx:
            model(torch.randn(3, 3, dtype=torch.float16))
        message = str(ctx.exception)
        self.assertIn("No AOT compiled graph matched this call", message)
        self.assertIn("Tried 2 compiled input(s)", message)
        # One line per input, not a multi-line GuardDebugInfo repr per input: the
        # two entries are the two lines after the header, each says something
        # after its index, and the advice that follows is not indented, so it
        # is not a continuation of the second.
        lines = message.splitlines()
        self.assertEqual([line[:6] for line in lines[1:3]], ["  [0] ", "  [1] "])
        for line in lines[1:3]:
            self.assertTrue(line[6:].strip(), f"entry says nothing: {line!r}")
        self.assertFalse(lines[3].startswith(" "), lines[3])
        self.assertIn("Add a ModelInput", message)

    def test_no_match_report_keeps_an_entry_on_one_line_past_odd_separators(self):
        # A verbose code part embeds the guard's own source line, which the read
        # producing it ends only at \n, so every other separator splitlines()
        # breaks on -- a comment can carry the three below -- survives into the
        # report, where splitlines() reads the entry-per-line format back.
        src = (
            "import torch\n"
            "\n"
            "\n"
            "class OddSepModule(torch.nn.Module):\n"
            "    def forward(self, x, mode):\n"
            "        if mode == 1:  # page\x0cbreak\x1erec\u2028sep\n"
            "            return x * 2\n"
            "        return x * 3\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "aot_odd_sep_mod.py")
            with open(path, "w", encoding="utf-8") as f:
                f.write(src)
            sys.path.insert(0, tmp)
            self.addCleanup(sys.path.remove, tmp)
            self.addCleanup(sys.modules.pop, "aot_odd_sep_mod", None)
            mod = importlib.import_module("aot_odd_sep_mod")
            x = torch.randn(3, 3)
            model = torch.compile(mod.OddSepModule(), fullgraph=True, backend="eager")
            model._aot_compile([ModelInput(args=(x, 1), kwargs={}, contexts=[])])
            with self.assertRaises(RuntimeError) as ctx:
                model(x, 2)
        message = str(ctx.exception)
        lines = message.splitlines()
        self.assertEqual(len(lines), 3, message)
        self.assertTrue(lines[1].startswith("  [0] L['mode'] == 1"), lines[1])
        self.assertIn("Add a ModelInput", lines[2])
        # The source has no spaces there, so this says all three separators
        # arrived in the part and were collapsed -- without which the test is
        # vacuous, and the last two a form-feed replace would not cover.
        self.assertIn("page break rec sep", message)

    def test_no_match_report_keeps_a_raise_on_one_line_past_odd_separators(self):
        # The raise line is the report's other entry carrying arbitrary user
        # text, so it needs the collapse a verbose part gets: a separator
        # splitlines() breaks on splits an entry over lines, which the count and
        # whole-line read below fail on. None of the five is \n and the text
        # holds no space, so that read says all five arrived and were collapsed.
        # The kind is user text too -- a class built with type() names itself
        # whatever it likes -- so it is collapsed with the reason, not
        # interpolated raw.
        model, x = self._aot_compile_dict_branches({})
        text = "page\x0cbreak\rrec\x1esep\u2028line\u2029"
        with self.assertRaises(RuntimeError) as ctx:
            model(x, {RaisesOnCompare(text, type("Odd\nKind", (ValueError,), {})): 1})
        message = str(ctx.exception)
        lines = message.splitlines()
        # Header, entry, fix-or-drop advice: one raiser and no answer, so neither
        # the ModelInput advice nor the every-tree-raised footer. A split entry
        # adds lines here; a count of entries starting with "  [" would still
        # read 1, the first fragment being the only one that does.
        self.assertEqual(len(lines), 3, message)
        # The raised text holds no spaces, so the whole line says all five
        # separators arrived and were collapsed -- without which the test is
        # vacuous; none of the five is \n, so a \n replace would cover none of
        # them. The last ends the text: collapsed before the boundary clause is
        # appended, it leaves no stray space before it.
        raised = "  [0] <guard check raised Odd Kind: page break rec sep line (through the guard tree's pybind boundary)>"
        self.assertEqual(lines[1], raised)

    def test_no_match_message_survives_a_raising_guard(self):
        # Dispatch recorded [0]'s raise as no answer, and the report quotes that
        # record for [0] and still describes [1]; at the parent the scan's raise
        # left __call__ with no report at all. A DICT_NOT_CONTAINS guard is a
        # real way in: RaisesOnCompare in utils.py says how its leaf raises.
        model, x = self._aot_compile_dict_branches({}, None)
        with self.assertRaises(RuntimeError) as ctx:
            model(x, {RaisesOnCompare(): 1})
        message = str(ctx.exception)
        self.assertIn("No AOT compiled graph matched this call", message)
        # The SystemError names only a bound method, so the line quotes its cause.
        raised = "  [0] <guard check raised ValueError: boom from __eq__ (through the guard tree's pybind boundary)>"
        self.assertIn(raised, message.splitlines())
        # [1] was traced with d=None, so its guards never look inside the evil dict.
        self.assertIn("[1] L['d'] is None", message)
        # Two independent things to do: fix or drop [0], cover [1] with an input.
        self.assertIn("[0]'s guard check raised while checking this call", message)
        self.assertIn("Add a ModelInput", message)
        # [1]'s rejection followed no raise, so the advice rests on a trusted
        # answer and carries no post-throw caveat.
        self.assertNotIn("every rejection this advice rests on", message)
        # One line per input, not a multi-line GuardDebugInfo repr per input.
        # Counted rather than read off the report's total, which an advice line
        # moves without changing what an entry looks like.
        self.assertEqual(sum(ln.startswith("  [") for ln in message.splitlines()), 2)

    def test_no_match_message_names_the_first_raise_recorded(self):
        # `raised` is in recording order, so the raiser the report names and the
        # raise it chains are the first RECORDED, not the lowest index: [0] was
        # traced with d=None and rejects the dict inline, then raises on the
        # second pass, after [1] raised through the leaf in the scan. Both lines
        # are raise lines, and the footer and the chain are [1]'s.
        model, x = self._aot_compile_dict_branches(None, {})
        manager = model.forward.compiled_results[0]._live_guard_manager()
        answers = [False, RuntimeError("zero boom")]
        with patch.object(manager, "check", side_effect=answers):
            with self.assertRaises(RuntimeError) as ctx:
                model(x, {RaisesOnCompare(): 1})
        message = str(ctx.exception)
        lines = message.splitlines()
        self.assertIn("  [0] <guard check raised RuntimeError: zero boom>", lines)
        raised = "  [1] <guard check raised ValueError: boom from __eq__ (through the guard tree's pybind boundary)>"
        self.assertIn(raised, lines)
        self.assertIn("[1]'s guard check raised while checking this call", message)
        self.assertIsInstance(ctx.exception.__cause__, SystemError)
        self.assertEqual(str(ctx.exception.__cause__.__cause__), "boom from __eq__")

    def test_no_match_message_quotes_a_raise_whose_str_raises(self):
        # The exception is the tree's down to its __str__, so quoting it is the
        # last place a raise can still take the report with it; what __str__
        # raises is caught as the handlers catch, so an interrupt out of it
        # propagates as itself, as one out of the tree does. Not a RuntimeError,
        # so a Boom that escapes the call fails assertRaises rather than the pin.
        class Boom(Exception):
            def __init__(self, exc):
                self.exc = exc

            def __str__(self):
                raise self.exc

        model, x = self._aot_compile_dict_branches({})
        manager = model.forward.compiled_results[0]._live_guard_manager()
        boom = Boom(ValueError("unread"))
        with patch.object(manager, "check", side_effect=boom):
            with self.assertRaises(RuntimeError) as ctx:
                model(x, {})
        raised = "  [0] <guard check raised Boom: <str() raised ValueError>>"
        self.assertIn(raised, str(ctx.exception).splitlines())
        self.assertIs(ctx.exception.__cause__, boom)
        for exc in (KeyboardInterrupt, SystemExit):
            interrupt = exc("inside __str__")
            with self.subTest(exc=exc.__name__):
                with patch.object(manager, "check", side_effect=Boom(interrupt)):
                    with self.assertRaises(exc) as ctx:
                        model(x, {})
                self.assertIs(ctx.exception, interrupt)

    def test_aot_compile_module_report_replaces_the_systemerror_a_caller_caught(self):
        # At the parent the boundary's SystemError left __call__ as itself, so a
        # caller who saw it and wrote `except SystemError` catches nothing now:
        # the call raises the report, that SystemError one hop down its chain
        # and the ValueError from __eq__ one further.
        model, x = self._aot_compile_dict_branches({})
        caught: BaseException | None = None
        try:
            model(x, {RaisesOnCompare(): 1})
        except SystemError as e:
            caught = e
        except RuntimeError as e:
            caught = e
        self.assertIsInstance(caught, RuntimeError)
        self.assertIn("No AOT compiled graph matched this call", str(caught))
        self.assertIsInstance(caught.__cause__, SystemError)
        self.assertEqual(str(caught.__cause__.__cause__), "boom from __eq__")

    def test_no_match_message_drops_the_input_advice_when_the_one_tree_raised(self):
        # Nothing here rejected the call, so the usual "add a ModelInput" advice
        # is wrong: an input covering this call would guard the same dict and
        # raise the same way. The one raiser's fix-or-drop line is the report's
        # last word: an every-tree-raised footer under it would say "[0] raised"
        # a third time.
        model = torch.compile(DictBranchModule(), fullgraph=True, backend="eager")
        x = torch.randn(3, 3)
        model._aot_compile([ModelInput(args=(x, {}), kwargs={}, contexts=[])])
        with self.assertRaises(RuntimeError) as ctx:
            model(x, {RaisesOnCompare(): 1})
        lines = str(ctx.exception).splitlines()
        self.assertEqual(sum(ln.startswith("  [") for ln in lines), 1, lines)
        advice = "[0]'s guard check raised while checking this call; fix or drop that artifact."
        self.assertEqual(lines[-1], advice)
        self.assertNotIn("Add a ModelInput", str(ctx.exception))
        self.assertNotIn("Every guard tree raised", str(ctx.exception))

    def test_no_match_message_when_every_guard_tree_raised(self):
        # Two enabled trees, both raising in dispatch, and no opt-out: the shape
        # that earns the footer. The fix-or-drop line names only the FIRST
        # raiser, so without the footer [1]'s line would be the only word on [1],
        # and nothing would say that no guard rejected this call.
        self._hide_leaked_dynamo_globals()
        model = torch.compile(ScaleModule(), fullgraph=True, backend="eager")
        x = torch.randn(3, 3)
        inputs = [ModelInput(args=(x,), kwargs={}, contexts=[]) for _ in range(2)]
        model._aot_compile(inputs)

        class Raises(NeverReChecked):
            def __init__(self, message):
                self.message = message

            def check(self, f_locals):
                raise RuntimeError(self.message)

        results = model.forward.compiled_results
        results[0]._artifacts.guard_manager = Raises("the first tree is unhappy")
        results[1]._artifacts.guard_manager = Raises("the second tree is unhappy")
        with self.assertRaises(RuntimeError) as ctx:
            model(x)
        self.assertEqual(
            str(ctx.exception).splitlines(),
            [
                "No AOT compiled graph matched this call. Tried 2 compiled input(s):",
                "  [0] <guard check raised RuntimeError: the first tree is unhappy>",
                "  [1] <guard check raised RuntimeError: the second tree is unhappy>",
                "[0]'s guard check raised while checking this call; fix or drop that artifact.",
                "Every guard tree raised while checking this call; the reasons above are those raises, not guards this call failed.",
            ],
        )
        self.assertEqual(str(ctx.exception.__cause__), "the first tree is unhappy")

    def test_no_match_message_when_only_the_report_raises(self):
        # The other of _raised_line's two call sites: the report's own handler
        # around check_verbose, not the branch that quotes what dispatch's
        # handler recorded. Here both dispatch passes got a clean answer out of
        # the tree -- the DICT_NOT_CONTAINS guard found the key and rejected the
        # call -- and only the re-check that explains why raised. That is an
        # ordinary mismatch missing its reason, so the advice a new ModelInput
        # would satisfy still applies and "every guard tree raised" would be the
        # opposite of what happened. It is the only report-side raise here that
        # crosses the pybind boundary, so the clause on this line is the report
        # caller's own unwrap.
        model, x = self._aot_compile_dict_branches({})
        key = HitsThenRaises(hits=2)
        with self.assertRaises(RuntimeError) as ctx:
            model(x, {key: 1})
        message = str(ctx.exception)
        # Compare 3 is the report asking rather than reusing a dispatch answer,
        # and only a raise from dispatch is chained onto the report, so a report
        # raise has to carry what it was raised from in the line itself. hits=2
        # rests on codegen probing the key once per evaluation: codegen that
        # probed it twice per check() would move the raise into dispatch pass 2
        # with this entry line reading the same, and only the last two
        # assertions tell that apart (measured with a wrapper that calls check()
        # twice).
        raised = "[0] <guard check raised ValueError: boom on compare 3 (through the guard tree's pybind boundary)>"
        self.assertIn(f"  {raised}", message.splitlines())
        self.assertNotIn("Every guard tree raised", message)
        self.assertIn("Add a ModelInput", message)
        # Nothing raised in dispatch, so nothing is chained and no artifact is
        # named for fixing: the two readings a dispatch raise would change.
        self.assertIsNone(ctx.exception.__cause__)
        self.assertNotIn("fix or drop that artifact", message)

    def test_no_match_message_reads_the_cause_not_the_handled_exception(self):
        # The SystemError CPython raises for a tree that returned with an
        # exception set carries that exception as its __cause__:
        # _PyErr_FormatFromCause sets __cause__ and __context__ alike. Only
        # __cause__ is evidence of that boundary, though -- PEP 3134 sets
        # __context__ for ANY exception raised while another is being handled --
        # so reading __context__ quotes what the CALLER was handling and
        # decorates it as the guard's reason.
        self._hide_leaked_dynamo_globals()

        class Boom(Exception):
            pass

        model = torch.compile(ScaleModule(), fullgraph=True, backend="eager")
        model._aot_compile(
            [ModelInput(args=(torch.randn(3, 3),), kwargs={}, contexts=[])]
        )

        class RaisingGuardManager(NeverReChecked):
            def check(self, f_locals):
                raise SystemError("stub tree is unhappy")

        artifacts = model.forward.compiled_results[0]._artifacts
        artifacts.guard_manager = RaisingGuardManager()
        try:
            raise Boom("the caller was handling this")
        except Boom:
            with self.assertRaises(RuntimeError) as ctx:
                model(torch.randn(3, 3))
        message = str(ctx.exception)
        raised = "[0] <guard check raised SystemError: stub tree is unhappy>"
        self.assertIn(f"  {raised}", message.splitlines())
        self.assertNotIn("the caller was handling this", message)
        self.assertNotIn("pybind boundary", message)

    def test_no_match_report_reads_the_opt_out_flags_the_veto_read(self):
        # disable_guard_check() is a store any thread can make, and the report
        # runs user code -- [0]'s check_verbose here -- between the veto's read
        # and its own entry lines, so a fresh read would report an opt-out
        # dispatch never acted on, [1] withheld by a raise that is its own.
        model, x = self._aot_compile_dict_branches(None, {})
        results = model.forward.compiled_results
        manager = results[0]._live_guard_manager()
        check_verbose = manager.check_verbose

        def opt_out_then_check(f_locals):
            results[1].disable_guard_check()
            return check_verbose(f_locals)

        with patch.object(manager, "check_verbose", side_effect=opt_out_then_check):
            with self.assertRaises(RuntimeError) as ctx:
                model(x, {RaisesOnCompare(): 1})
        message = str(ctx.exception)
        raised = "  [1] <guard check raised ValueError: boom from __eq__ (through the guard tree's pybind boundary)>"
        self.assertIn(raised, message.splitlines())
        self.assertNotIn("opted out of guard checks", message)
        self.assertNotIn("[None]", message)

    def test_no_match_message_when_a_failure_names_no_guard(self):
        # A set index past the end of a shorter set answers
        # GuardDebugInfo(false, 0): the call did NOT match, yet there is no
        # verbose code part to quote, so an empty list cannot stand for "this tree
        # passed" -- reason.result is what says that. Read as a pass, this call
        # gets served a graph compiled for a set of another size.
        model = torch.compile(
            SetIterModule(),
            fullgraph=True,
            backend="eager",
            options={"guard_filter_fn": drop_sequence_length_guards},
        )
        x = torch.randn(3, 3)
        one, two = object(), object()
        model._aot_compile([ModelInput(args=(x, {one, two}), kwargs={}, contexts=[])])
        with self.assertRaises(RuntimeError) as ctx:
            model(x, {one})
        message = str(ctx.exception)
        self.assertIn("[0] <guard check failed without naming a guard>", message)
        self.assertIn("Add a ModelInput", message)

    def test_no_match_message_when_a_failure_quotes_a_blank_message(self):
        # A guard that raises answers false with str(exc) as its ONE verbose code
        # part (GuardDebugInfo(false, get_exception_message(), 0) in guards.cpp),
        # so [""] is a non-empty part list whose entry still says nothing; a
        # whitespace message collapses to a blank tail the same way. The subclass
        # metadata guard is user code on that path and the default guard filter
        # keeps it.
        model = torch.compile(ScaleModule(), fullgraph=True, backend="eager")
        x = torch.randn(3, 3)
        t = FlakyTwoTensor(x, x.clone())
        model._aot_compile([ModelInput(args=(t,), kwargs={}, contexts=[])])
        self.addCleanup(setattr, FlakyTwoTensor, "metadata_error", None)
        want = ["  [0] <guard check failed without naming a guard>"]
        for text in ("", " "):
            with self.subTest(text=text):
                FlakyTwoTensor.metadata_error = ValueError(text)
                with self.assertRaises(RuntimeError) as ctx:
                    model(t)
                message = str(ctx.exception)
                entries = [ln for ln in message.splitlines() if ln.startswith("  [")]
                self.assertEqual(entries, want, message)
                self.assertIn("Add a ModelInput", message)

    def test_no_match_report_names_the_results_the_dispatch_judged(self):
        # compiled_results is public, and the report indexes the binding the
        # dispatch built, one per result the call began with. [0]'s check()
        # splices a result in AHEAD of it mid-call: a report that re-read the
        # list by index would ask for a binding the dispatch never made, and an
        # IndexError would take its place; one that re-read it and zipped would
        # describe the spliced result against [0]'s binding under the same
        # header, so the spliced result's describer is watched as well. It is
        # the next call's to judge.
        mod, x = ScaleModule(), torch.randn(3, 3)
        first = aot_compile_forward(mod, make_scaling_forward(2), x)
        later = aot_compile_forward(mod, make_scaling_forward(3), x)
        combined = AOTCompiledModel(mod, [first])
        manager = first._live_guard_manager()
        check = manager.check

        def splicing_check(f_locals):
            # Idempotent: the re-check pass runs this check a second time.
            combined.compiled_results[:] = [later, first]
            return check(f_locals)

        later_manager = later._live_guard_manager()
        describers = Mock()
        describe, later_describe = manager.check_verbose, later_manager.check_verbose
        watch_first = patch.object(manager, "check_verbose", wraps=describe)
        watch_later = patch.object(later_manager, "check_verbose", wraps=later_describe)
        with watch_first as first_described, watch_later as later_described:
            describers.attach_mock(first_described, "first")
            describers.attach_mock(later_described, "later")
            with patch.object(manager, "check", splicing_check):
                with self.assertRaises(RuntimeError) as ctx:
                    combined(x.double())
                lines = str(ctx.exception).splitlines()
                self.assertIn("Tried 1 compiled input(s)", lines[0])
                self.assertEqual(sum(line.startswith("  [") for line in lines), 1)
                self.assertEqual([c[0] for c in describers.mock_calls], ["first"])
                # The next call judges the spliced list: two entries, in the
                # list's order, each described by its own tree.
                with self.assertRaises(RuntimeError) as ctx:
                    combined(x.double())
                lines = str(ctx.exception).splitlines()
                self.assertIn("Tried 2 compiled input(s)", lines[0])
                heads = [line[:6] for line in lines[1:3]]
                self.assertEqual(heads, ["  [0] ", "  [1] "])
                self.assertEqual(sum(line.startswith("  [") for line in lines), 2)
                order = [c[0] for c in describers.mock_calls]
                self.assertEqual(order, ["first", "later", "first"])

    def test_no_match_report_describes_the_other_entries_when_one_raises(self):
        # check_verbose runs paths check() does not -- the repr of a user object
        # inside a DIMENSION_DYNAMIC_MARKING_GUARD, for one -- so an entry's
        # describer can raise where dispatch's rejection was clean, and it must
        # not take the other entries' usable lines with it.
        mod, x = ScaleModule(), torch.randn(3, 3)
        first = aot_compile_forward(mod, make_scaling_forward(2), x)
        second = aot_compile_forward(mod, make_scaling_forward(3), x)
        combined = AOTCompiledModel(mod, [first, second])

        def raising_check_verbose(f_locals):
            # User code under the report: an opt-out flipped here must not turn
            # [1] into a withheld entry; the report judges the read it began with.
            second.disable_guard_check()
            raise ValueError("boom")

        manager = first._live_guard_manager()
        with patch.object(manager, "check_verbose", raising_check_verbose):
            with self.assertRaises(RuntimeError) as ctx:
                combined(x.double())
        lines = str(ctx.exception).splitlines()
        self.assertIn("Tried 2 compiled input(s)", lines[0])
        self.assertEqual(lines[1], "  [0] <guard check raised ValueError: boom>")
        self.assertTrue(lines[2].startswith("  [1] "), lines[2])
        self.assertNotIn("guard check raised", lines[2])
        self.assertIn("Add a ModelInput", lines[3])
        # Only a dispatch raise is chained, and only a dispatch raise names an
        # artifact to fix, so a raise this far in leaves both unread: the two
        # readings that tell a report raise from one in dispatch, which prints
        # the same line. The fix-or-drop line is emitted immediately above the
        # ModelInput one, so the assertion above reads its absence already.
        self.assertIsNone(ctx.exception.__cause__)

    def test_no_match_report_reads_the_dispatch_record_after_a_raise(self):
        # [0] raised in the scan and rejected on the second pass, so its line is
        # the accept line its check_verbose produces, not its raise line; [1]
        # raised in both passes with two texts and is quoted for the last, the
        # one that left it unanswered. The chain carries [0]'s raise: the FIRST
        # index that raised.
        self._hide_leaked_dynamo_globals()

        class RaisesThenRejects:
            def __init__(self):
                self.checks = 0

            def check(self, f_locals):
                self.checks += 1
                if self.checks == 1:
                    raise RuntimeError("the first pass is unhappy")
                return False

            def check_verbose(self, f_locals):
                return types.SimpleNamespace(result=True, verbose_code_parts=[])

        class RaisesTwice(RaisesThenRejects):
            def check(self, f_locals):
                self.checks += 1
                # Chained on purpose: only a SystemError is unwrapped to its cause.
                raise RuntimeError(f"pass {self.checks} unhappy") from ValueError("x")

        stubs = [RaisesThenRejects(), RaisesTwice()]
        model = self._model_with_stub_trees(*stubs)
        with self.assertRaises(RuntimeError) as ctx:
            model(torch.randn(3, 3))
        message = str(ctx.exception)
        lines = message.splitlines()
        self.assertEqual([stub.checks for stub in stubs], [2, 2])
        accepted = f"  [0] {_ACCEPTED_IN_THE_REPORT}"
        self.assertIn(accepted, lines)
        self.assertNotIn("ValueError", message)
        self.assertIn("  [1] <guard check raised RuntimeError: pass 2 unhappy>", lines)
        self.assertNotIn("pass 1 unhappy", message)
        self.assertEqual(str(ctx.exception.__cause__), "the first pass is unhappy")
        # The entry line quotes none of [0]'s raise; the caveat names and quotes it.
        quoted = "[0] <RuntimeError: the first pass is unhappy>"
        self.assertIn(f"Fix the raise out of {quoted} first", message)
        self.assertEqual(message.count("the first pass is unhappy"), 1, message)
        self.assertIn("[0]'s guard check raised while checking this call", message)
        self.assertEqual(sum(ln.startswith("  [") for ln in lines), 2, lines)

    def test_no_match_message_quotes_the_last_raise_at_one_index(self):
        # Both dispatch passes evaluate an enabled tree, so one index can raise
        # twice with two different exceptions. The report quotes the later one:
        # `raised[i]` is overwritten in place, which the test above pins on its
        # entry line at [1]. What this one-input twin adds is the chain: it
        # carries the first index that raised, so with a single input that is
        # the overwritten exception and `__cause__` reads pass 2 too -- a reading
        # the two-input test cannot make, its chain being [0]'s only raise. The
        # pass the line names is the count: every check() here is inside a
        # handler that overwrites the record or re-raises, so a pass too few or
        # too many moves the text below.
        self._hide_leaked_dynamo_globals()
        model = self._model_with_stub_trees(RaisesPerPass())
        with self.assertRaises(RuntimeError) as ctx:
            model(torch.randn(3, 3))
        lines = str(ctx.exception).splitlines()
        raised = "  [0] <guard check raised RuntimeError: pass 2 unhappy>"
        self.assertEqual(lines[1], raised)
        self.assertEqual(str(ctx.exception.__cause__), "pass 2 unhappy")

    def test_no_match_report_quotes_a_tree_that_raised_and_then_rejected(self):
        # A tree that raised in the scan and rejected cleanly on the second pass
        # has a guard to quote, so the discard takes it out of the raise branch and
        # the report evaluates it like any other rejection; without the discard the
        # line reads back the stale raise instead. The raise stays the report's
        # cause either way: only `unanswered` drops the index.
        model, x = self._aot_compile_dict_branches(None)
        manager = model.forward.compiled_results[0]._live_guard_manager()
        answers = [ValueError("boom in the scan"), False]
        with patch.object(manager, "check", side_effect=answers) as check:
            with self.assertRaises(RuntimeError) as ctx:
                model(x, {})
        # The scan raised, the second pass rejected; the report ran check_verbose.
        self.assertEqual(check.call_count, 2)
        message = str(ctx.exception)
        entry = next(ln for ln in message.splitlines() if ln.startswith("  ["))
        # The real guard traced on d=None, quoted as any other rejection is.
        self.assertIn("L['d'] is None", entry)
        self.assertNotIn("guard check raised", entry)
        self.assertIn("[0]'s guard check raised while checking this call", message)
        self.assertEqual(str(ctx.exception.__cause__), "boom in the scan")

    def test_no_match_report_reads_an_opted_out_tree_that_raised_as_opted_out(self):
        # check() ignores the flag, so an opted-out result whose tree raises is
        # recorded like any other: [1] is in `unanswered` here as well as opted
        # out. The opt-out is decided first, so [1] is reported once, as the
        # opt-out it is, and the raise line belongs to the enabled raiser its
        # withholding names -- swap the two branches and [1] reads as a raise.
        model, x = self._aot_compile_dict_branches({}, {})
        model.forward.compiled_results[1].disable_guard_check()
        with self.assertRaises(RuntimeError) as ctx:
            model(x, {RaisesOnCompare(): 1})
        lines = str(ctx.exception).splitlines()
        raised = "  [0] <guard check raised ValueError: boom from __eq__ (through the guard tree's pybind boundary)>"
        withheld = "  [1] <opted out of guard checks; withheld because [0]'s guard check raised>"
        entries = [ln for ln in lines if ln.startswith("  [")]
        self.assertEqual(entries, [raised, withheld])


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
