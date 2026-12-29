# Owner(s): ["module: dynamo"]

import importlib
import os
import pickle
import sys
import tempfile
import types
from unittest.mock import Mock, patch

import torch
from torch._dynamo.aot_compile import AOTCompiledModel, ModelInput
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    skipIfCppFakeTensor,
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
        RaisesUnprintable,
        RaisingTree,
        Rejects,
        ScaleModule,
        UnprintableError,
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
        RaisesUnprintable,
        RaisingTree,
        Rejects,
        ScaleModule,
        UnprintableError,
    )


class PairModule(torch.nn.Module):
    def forward(self, x, y):
        return x + y


class RaisesThenHits:
    # The mirror of HitsThenRaises: the first `raises` compares raise and every
    # later one answers, so a tree that raises in the dispatch scan rejects the
    # call cleanly on the second pass and can explain itself in the report.
    def __init__(self, raises):
        self.raises = raises
        self.compares = 0

    def __hash__(self):
        return hash("foo")

    def __eq__(self, other):
        self.compares += 1
        if self.compares <= self.raises:
            raise ValueError(f"boom on compare {self.compares}")
        return True


class RaisesOnceThenRejects:
    """Stub guard manager that raises `message` on its first check() and rejects
    on every later one: raised in the scan, rejected on the second pass, so the
    report quotes the rejection and the advice standing on it is qualified."""

    def __init__(self, message):
        self.checks = 0
        self.message = message

    def check(self, f_locals):
        self.checks += 1
        if self.checks == 1:
            raise RuntimeError(self.message)
        return False

    def check_verbose(self, f_locals):
        return types.SimpleNamespace(
            result=False, verbose_code_parts=["stub guard rejected"]
        )


class RejectsOnceThenRaises(NeverReChecked):
    """The mirror: rejects on its first check() and raises `message` on every
    later one, so its last evaluation raised and the report must not re-check
    it, while the rejection it did give came before any raise."""

    def __init__(self, message):
        self.checks = 0
        self.message = message

    def check(self, f_locals):
        self.checks += 1
        if self.checks == 1:
            return False
        raise RuntimeError(self.message)


# The tail of the no-match report's ModelInput advice, from the advice's own last
# clause through the caveat appended after it when every rejection the advice
# rests on followed a raise from its own tree: spliced together so an endswith()
# over it pins the junction of the two, which a caveat-only golden would not. The
# placeholders are the plural of `raise` and the trees it names, each as
# `[i] <Kind: reason>`, joined with `; `.
CAVEAT_AFTER_A_RAISE = "which need not be the one that loaded them. Fix the raise{} out of {} first: every rejection this advice rests on followed a raise from its own tree, and a C++ throw out of a tree can leave that tree's relational guard state stale, so its next check can reject a call it fits or accept one it does not."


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

    def test_no_match_report_joins_every_verbose_part_of_an_entry(self):
        # A symbolic-shape refusal is the ordinary multi-part entry: the SHAPE_ENV
        # guard is one lambda over every relation the tree holds, and a failure
        # quotes all of its exprs, satisfied ones included, so the line has to
        # carry each of them joined with "; " for the reader to find the one
        # this call broke.
        class TwoDynamicModule(torch.nn.Module):
            def forward(self, x, y):
                return x[: y.size(0)] + y

        x, y = torch.randn(4, 3), torch.randn(2, 3)
        torch._dynamo.mark_dynamic(x, 0)
        torch._dynamo.mark_dynamic(y, 0)
        model = torch.compile(TwoDynamicModule(), fullgraph=True, backend="eager")
        model._aot_compile([ModelInput(args=(x, y), kwargs={}, contexts=[])])
        with self.assertRaises(RuntimeError) as ctx:
            model(torch.randn(2, 3), torch.randn(4, 3))
        lines = str(ctx.exception).splitlines()
        self.assertEqual(len(lines), 3, lines)
        self.assertTrue(lines[1].startswith("  [0] "), lines[1])
        # The relation this call broke and the two bounds it satisfies, on the
        # one entry line.
        self.assertIn("L['y'].size()[0] <= L['x'].size()[0]", lines[1])
        self.assertIn("2 <= L['y'].size()[0]", lines[1])
        self.assertIn("2 <= L['x'].size()[0]", lines[1])
        # At least the two separators the join adds; a part's own free text (the
        # 0/1-specialization note) carries a "; " of its own, so not exactly two.
        self.assertGreaterEqual(lines[1].count("; "), 2, lines[1])

    def test_no_match_message_advises_an_input_when_one_of_two_raisers_answered(self):
        # Two raisers again, but [1] rejected on the second pass: a ModelInput
        # could cover that rejection, so the advice stays and the footer, which
        # would call the reasons above nothing but raises, stays off.
        self._hide_leaked_dynamo_globals()
        model = torch.compile(ScaleModule(), fullgraph=True, backend="eager")
        x = torch.randn(3, 3)
        inputs = [ModelInput(args=(x,), kwargs={}, contexts=[]) for _ in range(2)]
        model._aot_compile(inputs)

        class Raises(NeverReChecked):
            def check(self, f_locals):
                raise RuntimeError("the first tree is unhappy")

        results = model.forward.compiled_results
        results[0]._artifacts.guard_manager = Raises()
        stub = RaisesOnceThenRejects("the second tree's first pass is unhappy")
        results[1]._artifacts.guard_manager = stub
        with self.assertRaises(RuntimeError) as ctx:
            model(x)
        message = str(ctx.exception)
        lines = message.splitlines()
        self.assertEqual(stub.checks, 2)
        raised = "  [0] <guard check raised RuntimeError: the first tree is unhappy>"
        self.assertIn(raised, lines)
        self.assertIn("  [1] stub guard rejected", lines)
        self.assertIn("[0]'s guard check raised while checking this call", message)
        self.assertIn("Add a ModelInput", message)
        # [1]'s rejection followed its own raise, so the advice is qualified.
        self.assertIn("followed a raise from its own tree", message)
        self.assertNotIn("Every guard tree raised", message)

    def test_no_match_report_claims_no_raise_for_an_artifact_with_no_inputs(self):
        # deserialize() accepts the empty list aot_compile_module refuses: no
        # entry raised and no entry answered, and the one advice that fits is to
        # add an input.
        model = ScaleModule()
        compiled = AOTCompiledModel.deserialize(model, pickle.dumps([]))
        self.assertEqual(compiled.compiled_results, [])
        with self.assertRaises(RuntimeError) as ctx:
            compiled(torch.randn(3, 3))
        message = str(ctx.exception)
        self.assertIn("Tried 0 compiled input(s):", message)
        self.assertNotIn("Every guard tree raised", message)
        self.assertIn("Add a ModelInput", message)
        # No entry answered, so there is no rejection for the advice to rest on:
        # the caveat's `coverable` term is what keeps it off this report, where
        # the advice itself is printed by the no-results disjunct beside it.
        self.assertNotIn("every rejection this advice rests on", message)

    def test_no_match_message_when_a_raise_did_not_cross_the_pybind_boundary(self):
        # Not every raise arrives as a SystemError with the real exception
        # chained behind it: a TORCH_CHECK inside the tree surfaces as a plain
        # RuntimeError with nothing to unwrap, pybind having translated it there,
        # and this stub's raise never reaches pybind at all. Either way the line
        # reports the exception itself and leaves the boundary clause off.
        self._hide_leaked_dynamo_globals()
        model = torch.compile(ScaleModule(), fullgraph=True, backend="eager")
        model._aot_compile(
            [ModelInput(args=(torch.randn(3, 3),), kwargs={}, contexts=[])]
        )

        class RaisingGuardManager(NeverReChecked):
            def check(self, f_locals):
                raise RuntimeError("guard tree is unhappy")

        artifacts = model.forward.compiled_results[0]._artifacts
        artifacts.guard_manager = RaisingGuardManager()
        with self.assertRaises(RuntimeError) as ctx:
            model(torch.randn(3, 3))
        message = str(ctx.exception)
        raised = "[0] <guard check raised RuntimeError: guard tree is unhappy>"
        self.assertIn(f"  {raised}", message.splitlines())
        self.assertNotIn("pybind boundary", message)
        # One raiser, whose fix-or-drop line closes the report on its own.
        self.assertIn("[0]'s guard check raised while checking this call", message)
        self.assertNotIn("Every guard tree raised", message)

    def test_aot_compile_module_no_match_does_not_suppress_a_handled_exception(self):
        # An ordinary no-match, with no raise to chain, has to raise bare rather
        # than `from None`: `from None` sets __suppress_context__, which erases
        # the exception a call made inside an `except` block was handling from the
        # traceback the user reads.
        class Boom(Exception):
            pass

        self._hide_leaked_dynamo_globals()
        model = self._model_with_stub_trees(Rejects())
        try:
            raise Boom("the caller was handling this")
        except Boom:
            with self.assertRaises(RuntimeError) as ctx:
                model(torch.randn(3, 3))
        self.assertIn("No AOT compiled graph matched this call", str(ctx.exception))
        self.assertIs(ctx.exception.__suppress_context__, False)
        self.assertIsInstance(ctx.exception.__context__, Boom)

    def test_no_match_message_qualifies_the_advice_when_the_re_check_raises(self):
        # The re-check raised where dispatch saw a rejection: the only entry line
        # is the re-check's raise, and the ModelInput advice is still qualified.
        self._hide_leaked_dynamo_globals()
        model = torch.compile(ScaleModule(), fullgraph=True, backend="eager")
        model._aot_compile(
            [ModelInput(args=(torch.randn(3, 3),), kwargs={}, contexts=[])]
        )

        class RaisesThenRejectsThenRaises(RaisesOnceThenRejects):
            def check_verbose(self, f_locals):
                raise RuntimeError("the re-check is unhappy")

        stub = RaisesThenRejectsThenRaises("the first pass is unhappy")
        model.forward.compiled_results[0]._artifacts.guard_manager = stub
        with self.assertRaises(RuntimeError) as ctx:
            served = model(torch.randn(3, 3))
            self.fail(f"dispatch served {served[0, 0].item()}, not a raise")
        message = str(ctx.exception)
        lines = message.splitlines()
        self.assertEqual(stub.checks, 2)
        self.assertEqual(sum(ln.startswith("  [") for ln in lines), 1, message)
        raised = "  [0] <guard check raised RuntimeError: the re-check is unhappy>"
        self.assertIn(raised, lines)
        self.assertIn("[0]'s guard check raised while checking this call", message)
        advice = next(ln for ln in lines if ln.startswith("Add a ModelInput"))
        # Two raises out of one tree, in two bracketed forms: the entry line is
        # the re-check's, and the caveat quotes the raise dispatch recorded, the
        # one the rejection this advice rests on followed.
        quoted = "[0] <RuntimeError: the first pass is unhappy>"
        caveat = CAVEAT_AFTER_A_RAISE.format("", quoted)
        self.assertTrue(advice.endswith(caveat), advice)
        self.assertEqual(message.count("the first pass is unhappy"), 1, message)
        self.assertNotIn("Every guard tree raised", message)
        self.assertEqual(str(ctx.exception.__cause__), "the first pass is unhappy")

    def test_no_match_message_reads_a_systemerror_cause_not_the_handled_exception(self):
        # _PyErr_FormatFromCause sets __cause__ and __context__ alike, so only a
        # SystemError whose two differ tells the reads apart: raised inside an
        # `except ValueError:` block, its __context__ is what the CALLER was handling.
        self._hide_leaked_dynamo_globals()

        class Raises:
            def check(self, f_locals):
                raise SystemError("stub tree is unhappy")

        model = self._model_with_stub_trees(Raises())
        try:
            raise ValueError("the caller was handling this")
        except ValueError:
            with self.assertRaises(RuntimeError) as ctx:
                model(torch.randn(3, 3))
        message = str(ctx.exception)
        raised = "  [0] <guard check raised SystemError: stub tree is unhappy>"
        self.assertIn(raised, message.splitlines())
        self.assertNotIn("the caller was handling this", message)

    def test_no_match_message_survives_a_raise_whose_str_raises(self):
        # The exception is the tree's down to its __str__, so quoting it is the
        # last place a raise can still take the whole report with it.
        self._hide_leaked_dynamo_globals()
        model = self._model_with_stub_trees(RaisesUnprintable())
        with self.assertRaises(RuntimeError) as ctx:
            model(torch.randn(3, 3))
        lines = str(ctx.exception).splitlines()
        raised = "  [0] <guard check raised UnprintableError: <str() raised TypeError>>"
        self.assertIn(raised, lines)
        self.assertIsInstance(ctx.exception.__cause__, UnprintableError)

    def test_aot_compile_module_with_no_results_raises_the_no_match_report(self):
        # aot_compile_module refuses an empty list, but the constructor and
        # deserialize() take one, and the parent indexed results[0]: IndexError.
        # Both passes and the last resort are no-ops over nothing, so the call
        # ends in the report, with the one advice that fits it.
        compiled = AOTCompiledModel(ScaleModule(), [])
        with self.assertRaises(RuntimeError) as ctx:
            compiled(torch.randn(3, 3))
        lines = str(ctx.exception).splitlines()
        header = "No AOT compiled graph matched this call. Tried 0 compiled input(s):"
        self.assertEqual(lines[0], header)
        self.assertEqual(sum(ln.startswith("  [") for ln in lines), 0, lines)
        self.assertIn("Add a ModelInput", lines[-1])
        self.assertIsNone(ctx.exception.__cause__)

    def test_no_match_message_quotes_a_tree_that_raised_then_answered(self):
        # A raise still withholds the opted-out last resort: dispatch cannot tell
        # this flavour, which returns with an exception merely set and leaves
        # nothing stale, from a C++ throw that skips the
        # _reset_relational_guard_state() call on check_nopybind_template's normal
        # exits -- RelationalGuard::reset_state has no Python binding, so nothing
        # here can clear that residue -- and lets a later rejection from the same
        # tree stand on the residue rather than on this call, so it holds the
        # opt-out back on any raise. But the raise is no longer all the report can
        # say about that entry -- the tree did reject this call on the second
        # pass, and that rejection is a real answer, so the report quotes the
        # guard it rejected on and the advice that rejection earns, and names the
        # raise as what withheld the opt-out and what to fix.
        x = torch.ones(3, 3)
        model = torch.compile(DictBranchModule(), fullgraph=True, backend="eager")
        model._aot_compile(
            [
                ModelInput(args=(x, {}), kwargs={}, contexts=[]),
                ModelInput(args=(x, None), kwargs={}, contexts=[]),
            ]
        )
        # Opting [1] out arms x * 5 for a call no artifact guards.
        model.forward.compiled_results[1].disable_guard_check()
        key = RaisesThenHits(raises=1)
        with self.assertRaises(RuntimeError) as ctx:
            served = model(x, {key: 1})
            self.fail(f"dispatch served {served[0, 0].item()}, not a raise")
        message = str(ctx.exception)
        # The scan raised, the second pass rejected the call, and the report
        # asked a third time; treating the raise as this entry's last word stops
        # at two. The count and raises=1 both rest on one probe per evaluation:
        # codegen that probed twice per check() would leave the raise inside
        # dispatch pass 1 and fail the assertions below on a probe count rather
        # than on report logic.
        self.assertGreaterEqual(key.compares, 3)
        self.assertIn("[0] not ___dict_contains('foo', L['d'])", message)
        self.assertNotIn("[0] <guard check raised", message)
        withheld = (
            "[1] <opted out of guard checks; withheld because [0]'s guard check raised>"
        )
        self.assertIn(withheld, message)
        self.assertIn("[0]'s raise, not a guard failure, is what withheld", message)
        self.assertIn("Add a ModelInput", message)
        # The withheld line says why [1] was withheld, not that [0]'s rejection
        # followed its raise; the advice standing on that rejection says so.
        self.assertIn("every rejection this advice rests on", message)
        # One line per input: the withheld opt-out is described once, and
        # reaching the re-check for it would add a second line about the guards
        # nobody asked about.
        self.assertEqual(
            sum(ln.startswith("  [") for ln in message.splitlines()), 2, message
        )
        chained = []
        # Start at the cause: a walk from ctx.exception would pass on a report
        # that quoted the raise itself and chained nothing.
        cause: BaseException | None = ctx.exception.__cause__
        while cause is not None:
            chained.append(str(cause))
            cause = cause.__cause__ or cause.__context__
        # [0]'s entry line is its rejection now, so only the advice's caveat and
        # the chain still name the raise.
        self.assertTrue(any("boom on compare 1" in c for c in chained), chained)

    def test_no_match_message_advises_an_input_after_an_answer_then_a_raise(self):
        # The tree rejected on the scan and raised on the second pass: its line is
        # the raise, but a ModelInput could still cover the call, unqualified.
        self._hide_leaked_dynamo_globals()
        model = torch.compile(ScaleModule(), fullgraph=True, backend="eager")
        model._aot_compile(
            [ModelInput(args=(torch.randn(3, 3),), kwargs={}, contexts=[])]
        )

        stub = RejectsOnceThenRaises("the second pass is unhappy")
        model.forward.compiled_results[0]._artifacts.guard_manager = stub
        with self.assertRaises(RuntimeError) as ctx:
            model(torch.randn(3, 3))
        message = str(ctx.exception)
        lines = message.splitlines()
        self.assertEqual(stub.checks, 2)
        raised = "[0] <guard check raised RuntimeError: the second pass is unhappy>"
        self.assertIn(f"  {raised}", lines)
        # One entry line: this tree's last evaluation raised, so the report must
        # not re-check it, and NeverReChecked's line is what a re-check adds.
        self.assertEqual(sum(ln.startswith("  [") for ln in lines), 1, message)
        self.assertIn("Add a ModelInput", message)
        # The rejection came BEFORE the raise, so the advice carries no caveat.
        self.assertNotIn("every rejection this advice rests on", message)
        self.assertNotIn("Every guard tree raised", message)

    def test_no_match_message_qualifies_a_rejection_that_followed_a_raise(self):
        # The mirror image: raised on the scan, rejected on the second pass. The
        # ModelInput line stays and says the rejection it rests on followed a raise.
        self._hide_leaked_dynamo_globals()
        model = torch.compile(ScaleModule(), fullgraph=True, backend="eager")
        model._aot_compile(
            [ModelInput(args=(torch.randn(3, 3),), kwargs={}, contexts=[])]
        )

        stub = RaisesOnceThenRejects("the scan is unhappy")
        model.forward.compiled_results[0]._artifacts.guard_manager = stub
        with self.assertRaises(RuntimeError) as ctx:
            model(torch.randn(3, 3))
        message = str(ctx.exception)
        lines = message.splitlines()
        self.assertEqual(stub.checks, 2)
        self.assertIn("  [0] stub guard rejected", lines)
        self.assertIn("[0]'s guard check raised while checking this call", message)
        advice = next(ln for ln in lines if ln.startswith("Add a ModelInput"))
        # One paragraph: the caveat qualifies the advice, not a line of its own,
        # and it names and quotes the raise it means: the entry line is the
        # rejection, so nothing else on the report carries that raise.
        quoted = "[0] <RuntimeError: the scan is unhappy>"
        caveat = CAVEAT_AFTER_A_RAISE.format("", quoted)
        self.assertTrue(advice.endswith(caveat), advice)
        self.assertNotIn("Every guard tree raised", message)

    @skipIfCppFakeTensor("no nested tensor support")
    def test_no_match_message_qualifies_a_rejection_that_followed_a_cpp_throw(self):
        # The stub above raises from Python; this is the raise the caveat's clause
        # is about, out of a real tree. TENSOR_MATCH on a strided nested tensor
        # fires a TORCH_CHECK, and that throw skips the reset on
        # check_nopybind_template's exits, so NO_TENSOR_ALIASING still holds
        # L['x'] from the scan when the second pass visits x's manager -- before
        # y's, whose leaf threw -- and rejects the call there. That stale
        # rejection is the one the advice rests on; the report's re-check runs on
        # the state that rejection reset and quotes y's mismatch instead. Two
        # orderings besides the reset carry this: root accessors stay in
        # Guard.sort_key order (L['x'] before L['y']; the throw leaves before the
        # fail-count bump and sort in check_accessors_nopybind), and
        # TensorCheck::check_verbose compares dispatch key sets before it reads
        # strides, so the re-check names L['y'] rather than throwing again.
        self._hide_leaked_dynamo_globals()
        model = torch.compile(PairModule(), fullgraph=True, backend="eager")
        model._aot_compile(
            [
                ModelInput(
                    args=(torch.randn(3, 3), torch.randn(3, 3)), kwargs={}, contexts=[]
                )
            ]
        )
        x = torch.randn(3, 3)
        nested = torch.nested.nested_tensor(
            [torch.randn(2, 3), torch.randn(3, 3)], layout=torch.strided
        )
        with self.assertRaises(RuntimeError) as ctx:
            model(x, nested)
        message = str(ctx.exception)
        lines = message.splitlines()
        cause = ctx.exception.__cause__
        self.assertIn("doesn't support strides", str(cause))
        # pybind translated a throw; no tree returned with an error set.
        self.assertIsNone(cause.__cause__)
        self.assertEqual(sum(ln.startswith("  [") for ln in lines), 1, message)
        entry = next(ln for ln in lines if ln.startswith("  ["))
        self.assertNotIn("<guard check raised", entry)
        self.assertIn("L['y']", entry)
        self.assertIn("[0]'s guard check raised while checking this call", message)
        advice = next(ln for ln in lines if ln.startswith("Add a ModelInput"))
        # Collapsed as _raise_text collapses it: under TORCH_SHOW_CPP_STACKTRACES=1,
        # which run_test.py sets on a retry, str(cause) carries the multi-line C++
        # backtrace, and the report is one line per paragraph.
        collapsed = " ".join(str(cause).splitlines())
        caveat = CAVEAT_AFTER_A_RAISE.format("", f"[0] <RuntimeError: {collapsed}>")
        self.assertTrue(advice.endswith(caveat), advice)
        self.assertNotIn("Every guard tree raised", message)
        # The residue itself, probed after the dispatch under test so that
        # dispatch ran on a tree nothing here had touched: the evaluation right
        # after the throw fails on x as a duplicate.
        result = model.forward.compiled_results[0]
        tree = result._live_guard_manager()
        f_locals = result.prepare_f_locals(model.forward.model, x, nested)
        with self.assertRaisesRegex(RuntimeError, "doesn't support strides"):
            tree.check(f_locals)
        stale = tree.check_verbose(f_locals).verbose_code_parts
        self.assertEqual(stale, ["Duplicate tensor found where not expected!"])

    def test_no_match_message_trusts_one_rejection_taken_before_a_raise(self):
        # One trusted rejection is enough to leave the advice unqualified: [0]
        # rejected and then raised, [1] raised and then rejected. Requiring every
        # rejection on record to be trusted would qualify this report on [1]'s.
        self._hide_leaked_dynamo_globals()
        model = torch.compile(ScaleModule(), fullgraph=True, backend="eager")
        model._aot_compile(
            [
                ModelInput(args=(torch.randn(3, 3),), kwargs={}, contexts=[]),
                ModelInput(args=(torch.randn(3, 3),), kwargs={}, contexts=[]),
            ]
        )

        results = model.forward.compiled_results
        first = RejectsOnceThenRaises("the second pass is unhappy")
        second = RaisesOnceThenRejects("the scan is unhappy")
        results[0]._artifacts.guard_manager = first
        results[1]._artifacts.guard_manager = second
        with self.assertRaises(RuntimeError) as ctx:
            served = model(torch.randn(3, 3))
            self.fail(f"dispatch served {served[0, 0].item()}, not a raise")
        message = str(ctx.exception)
        lines = message.splitlines()
        self.assertEqual((first.checks, second.checks), (2, 2))
        raised = "[0] <guard check raised RuntimeError: the second pass is unhappy>"
        self.assertIn(f"  {raised}", lines)
        self.assertIn("  [1] stub guard rejected", lines)
        self.assertEqual(sum(ln.startswith("  [") for ln in lines), 2, message)
        # `raised` is in recording order, and [1]'s scan raise came first.
        self.assertIn("[1]'s guard check raised while checking this call", message)
        self.assertEqual(str(ctx.exception.__cause__), "the scan is unhappy")
        self.assertIn("Add a ModelInput", message)
        self.assertNotIn("every rejection this advice rests on", message)
        self.assertNotIn("Every guard tree raised", message)

    def test_no_match_message_names_the_tree_whose_raise_qualifies_the_advice(self):
        # The raiser line names the first enabled tree that raised, which need
        # not be a tree the advice rests on: [0] raised on both passes and gave
        # no rejection, [1] raised and then rejected. The caveat has to name and
        # quote [1]'s raise itself: [1]'s line is its rejection, and the raiser
        # line and the chain are both [0]'s, so nothing else carries it.
        self._hide_leaked_dynamo_globals()
        model = torch.compile(ScaleModule(), fullgraph=True, backend="eager")
        model._aot_compile(
            [
                ModelInput(args=(torch.randn(3, 3),), kwargs={}, contexts=[]),
                ModelInput(args=(torch.randn(3, 3),), kwargs={}, contexts=[]),
            ]
        )

        class AlwaysRaises(NeverReChecked):
            def check(self, f_locals):
                raise RuntimeError("every pass is unhappy")

        results = model.forward.compiled_results
        second = RaisesOnceThenRejects("the scan is unhappy")
        results[0]._artifacts.guard_manager = AlwaysRaises()
        results[1]._artifacts.guard_manager = second
        with self.assertRaises(RuntimeError) as ctx:
            served = model(torch.randn(3, 3))
            self.fail(f"dispatch served {served[0, 0].item()}, not a raise")
        message = str(ctx.exception)
        lines = message.splitlines()
        self.assertEqual(second.checks, 2)
        raised = "  [0] <guard check raised RuntimeError: every pass is unhappy>"
        self.assertIn(raised, lines)
        self.assertIn("  [1] stub guard rejected", lines)
        self.assertEqual(sum(ln.startswith("  [") for ln in lines), 2, message)
        self.assertIn("[0]'s guard check raised while checking this call", message)
        self.assertEqual(str(ctx.exception.__cause__), "every pass is unhappy")
        advice = next(ln for ln in lines if ln.startswith("Add a ModelInput"))
        quoted = "[1] <RuntimeError: the scan is unhappy>"
        caveat = CAVEAT_AFTER_A_RAISE.format("", quoted)
        self.assertTrue(advice.endswith(caveat), advice)
        self.assertNotIn("[0]", advice)
        # The caveat is the one place on the report that raise appears.
        self.assertEqual(message.count("the scan is unhappy"), 1, message)
        self.assertNotIn("Every guard tree raised", message)

    def test_no_match_message_names_every_tree_whose_raise_qualifies_the_advice(self):
        # Both trees raised on the scan and rejected on the second pass, so the
        # advice rests on two untrusted rejections and the caveat names and
        # quotes both raises, one entry per tree; the raiser line and the chain
        # carry only [0]'s, the first recorded, so [1]'s appears nowhere else.
        # [0]'s message holds a comma: the entries are bracketed and joined with
        # a semicolon so that comma does not read as a boundary between them.
        self._hide_leaked_dynamo_globals()
        model = torch.compile(ScaleModule(), fullgraph=True, backend="eager")
        model._aot_compile(
            [
                ModelInput(args=(torch.randn(3, 3),), kwargs={}, contexts=[]),
                ModelInput(args=(torch.randn(3, 3),), kwargs={}, contexts=[]),
            ]
        )

        results = model.forward.compiled_results
        one = "the first scan is unhappy, and says so"
        two = "the second scan is unhappy"
        first = RaisesOnceThenRejects(one)
        second = RaisesOnceThenRejects(two)
        results[0]._artifacts.guard_manager = first
        results[1]._artifacts.guard_manager = second
        with self.assertRaises(RuntimeError) as ctx:
            served = model(torch.randn(3, 3))
            self.fail(f"dispatch served {served[0, 0].item()}, not a raise")
        message = str(ctx.exception)
        lines = message.splitlines()
        self.assertEqual((first.checks, second.checks), (2, 2))
        self.assertIn("  [0] stub guard rejected", lines)
        self.assertIn("  [1] stub guard rejected", lines)
        self.assertEqual(sum(ln.startswith("  [") for ln in lines), 2, message)
        self.assertIn("[0]'s guard check raised while checking this call", message)
        self.assertEqual(str(ctx.exception.__cause__), one)
        advice = next(ln for ln in lines if ln.startswith("Add a ModelInput"))
        named = f"[0] <RuntimeError: {one}>; [1] <RuntimeError: {two}>"
        caveat = CAVEAT_AFTER_A_RAISE.format("s", named)
        self.assertTrue(advice.endswith(caveat), advice)
        # The caveat is the one place on the report either raise appears.
        self.assertEqual(message.count(one), 1, message)
        self.assertEqual(message.count(two), 1, message)
        self.assertNotIn("Every guard tree raised", message)

    def test_no_match_message_caveat_quotes_a_raise_through_the_pybind_boundary(self):
        # The caveat quotes a raise through _raise_text, so a tree that returned
        # to pybind with an error set -- the SystemError whose chained ValueError
        # an entry line would quote -- carries the same boundary clause here,
        # its parentheses inside the entry's angle brackets rather than inside a
        # second pair. RaisesThenHits(raises=1) is the colliding key that raises
        # on the scan and answers after it, so the tree rejects on the second
        # pass and the report's re-check quotes that rejection.
        model, x = self._aot_compile_dict_branches({})
        key = RaisesThenHits(raises=1)
        with self.assertRaises(RuntimeError) as ctx:
            model(x, {key: 1})
        message = str(ctx.exception)
        lines = message.splitlines()
        # A lower bound, as in the sibling tests: one probe per evaluation.
        self.assertGreaterEqual(key.compares, 3)
        self.assertIsInstance(ctx.exception.__cause__, SystemError)
        self.assertEqual(str(ctx.exception.__cause__.__cause__), "boom on compare 1")
        self.assertIn("[0] not ___dict_contains('foo', L['d'])", message)
        self.assertNotIn("<guard check raised", message)
        self.assertIn("[0]'s guard check raised while checking this call", message)
        advice = next(ln for ln in lines if ln.startswith("Add a ModelInput"))
        quoted = "[0] <ValueError: boom on compare 1 (through the guard tree's pybind boundary)>"
        caveat = CAVEAT_AFTER_A_RAISE.format("", quoted)
        self.assertTrue(advice.endswith(caveat), advice)
        self.assertEqual(message.count("boom on compare 1"), 1, message)
        self.assertNotIn("Every guard tree raised", message)

    def test_no_match_message_caveat_reads_the_opt_out_snapshot(self):
        # The caveat names the entries enabled in the `enabled` snapshot, and this
        # is the read in the report a fresh one can be told apart from: the gates
        # above run before any user code, while [1]'s check_verbose -- user code
        # under the entry loop -- opts [1] out before returning the rejection the
        # advice rests on. [1] is the only untrusted answered entry, so a fresh
        # read drops it and leaves the sentence naming no tree at all.
        self._hide_leaked_dynamo_globals()
        one = "the scan is unhappy"

        class OptsOutUnderTheReport(RaisesOnceThenRejects):
            def check_verbose(self, f_locals):
                results[1].disable_guard_check()
                return super().check_verbose(f_locals)

        raiser = RaisingTree("every pass is unhappy")
        model = self._model_with_stub_trees(raiser, OptsOutUnderTheReport(one))
        results = model.forward.compiled_results
        with self.assertRaises(RuntimeError) as ctx:
            model(torch.randn(3, 3))
        message = str(ctx.exception)
        lines = message.splitlines()
        self.assertFalse(results[1]._guard_check_enabled)
        self.assertIn("  [1] stub guard rejected", lines)
        # The entry line and the footer read the same snapshot as the caveat.
        self.assertNotIn("opted out of guard checks", message)
        advice = next(ln for ln in lines if ln.startswith("Add a ModelInput"))
        caveat = CAVEAT_AFTER_A_RAISE.format("", f"[1] <RuntimeError: {one}>")
        self.assertTrue(advice.endswith(caveat), advice)

    def test_no_match_message_caveat_skips_an_opted_out_raise_then_rejection(self):
        # [0] enabled and [1] opted out both raised on the scan and rejected on
        # the second pass, so both are in `answered` and neither in `trusted`
        # (recording never reads the flag); the caveat names and quotes only
        # [0]'s raise, through the enabled filter on its entries. Quoting [1]'s
        # would blame a tree whose guards nobody asked about and contradict
        # [1]'s own withheld line, which says [0]'s raise is what withheld it.
        # Under the caveat's gate every trusted entry is opted out, so that
        # filter also subsumes the `- trusted` term.
        self._hide_leaked_dynamo_globals()
        model = torch.compile(ScaleModule(), fullgraph=True, backend="eager")
        model._aot_compile(
            [
                ModelInput(args=(torch.randn(3, 3),), kwargs={}, contexts=[]),
                ModelInput(args=(torch.randn(3, 3),), kwargs={}, contexts=[]),
            ]
        )

        results = model.forward.compiled_results
        one = "the checked scan is unhappy"
        two = "the opted-out scan is unhappy"
        first = RaisesOnceThenRejects(one)
        second = RaisesOnceThenRejects(two)
        results[0]._artifacts.guard_manager = first
        results[1]._artifacts.guard_manager = second
        results[1].disable_guard_check()
        with self.assertRaises(RuntimeError) as ctx:
            served = model(torch.randn(3, 3))
            self.fail(f"dispatch served {served[0, 0].item()}, not a raise")
        message = str(ctx.exception)
        lines = message.splitlines()
        self.assertEqual((first.checks, second.checks), (2, 2))
        self.assertIn("  [0] stub guard rejected", lines)
        withheld = "withheld because [0]'s guard check raised>"
        self.assertIn(f"  [1] <opted out of guard checks; {withheld}", lines)
        self.assertEqual(sum(ln.startswith("  [") for ln in lines), 2, message)
        self.assertIn("[0]'s raise, not a guard failure, is what withheld", message)
        self.assertEqual(str(ctx.exception.__cause__), one)
        advice = next(ln for ln in lines if ln.startswith("Add a ModelInput"))
        caveat = CAVEAT_AFTER_A_RAISE.format("", f"[0] <RuntimeError: {one}>")
        self.assertTrue(advice.endswith(caveat), advice)
        self.assertEqual(message.count(one), 1, message)
        self.assertNotIn(two, message)
        self.assertNotIn("Every guard tree raised", message)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
