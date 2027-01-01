# Owner(s): ["module: dynamo"]

import inspect
from unittest.mock import patch

import torch
from torch._dynamo.aot_compile import AOTCompiledModel, ModelInput
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


try:
    from .utils import (
        Accepts,
        AOTCompileTestCase,
        RaisesOnCompare,
        RaisesUnprintable,
        RaisingTree,
        Rejects,
        ScaleModule,
    )
except ImportError:
    from utils import (
        Accepts,
        AOTCompileTestCase,
        RaisesOnCompare,
        RaisesUnprintable,
        RaisingTree,
        Rejects,
        ScaleModule,
    )


class RaisesThenAccepts:
    # A stub guard manager that raises in the scan and accepts on the second pass.
    def __init__(self):
        self.checks = 0

    def check(self, f_locals):
        self.checks += 1
        if self.checks == 1:
            raise RuntimeError("the scan is unhappy")
        return True


@torch._dynamo.config.patch("enable_aot_compile", True)
@instantiate_parametrized_tests
class TestAOTCompileGuardRaises(AOTCompileTestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_aot_compile_module_two_raisers_in_the_report_and_then_the_warning(self):
        # [0] opted out and [1] enabled both raise, so the two records of a raise
        # part: the chain carries the FIRST index that raised, whose opt-out line
        # quotes no exception text, while the advice names the first ENABLED one.
        # [1]'s text holds two separators splitlines() breaks on, so its line
        # asserted whole pins the raise line's collapse.
        self._hide_leaked_dynamo_globals()
        x = torch.randn(3, 3)
        model = self._model_with_stub_trees(
            RaisingTree("the opted-out tree is unhappy"),
            RaisingTree("checked\x0ctree\x1eis unhappy"),
        )
        results = model.forward.compiled_results
        results[0].disable_guard_check()
        # The report chains the raise, so that path logs nothing about it.
        with self.assertNoLogs("torch._dynamo.aot_compile", level="WARNING"):
            with self.assertRaises(RuntimeError) as ctx:
                model(x)
        lines = str(ctx.exception).splitlines()
        self.assertEqual(sum(ln.startswith("  [") for ln in lines), 2, lines)
        withheld = "  [0] <opted out of guard checks; withheld because [1]'s guard check raised>"
        self.assertIn(withheld, lines)
        checked = "  [1] <guard check raised RuntimeError: checked tree is unhappy>"
        self.assertIn(checked, lines)
        self.assertIn("[1]'s raise, not a guard failure, is what withheld", lines[3])
        # Two raisers and no answer, the shape the every-tree-raised footer is
        # for, but the withheld line has already said what [1]'s raise cost:
        # with `not withheld` dropped from the footer's gate it lands here too.
        self.assertEqual(len(lines), 4, lines)
        self.assertNotIn("the opted-out tree is unhappy", str(ctx.exception))
        self.assertEqual(str(ctx.exception.__cause__), "the opted-out tree is unhappy")
        # Opted out as well, [1] withholds the last resort no longer, which serves
        # the first opted-out result: one warning per raise, each naming that
        # index as served and not the raiser it is about.
        results[1].disable_guard_check()
        with self.assertLogs("torch._dynamo.aot_compile", level="WARNING") as logs:
            self.assertEqual(model(x), x * 2)
        warned = "\n".join(logs.output)
        self.assertEqual(len(logs.output), 2, warned)
        first = "[0]'s guard check raised RuntimeError: the opted-out tree is unhappy"
        self.assertIn(first, warned)
        # Raw, unlike the report line: only _raised_line collapses separators.
        raw = "[1]'s guard check raised RuntimeError: checked\x0ctree\x1eis unhappy"
        self.assertIn(raw, warned)
        self.assertEqual(warned.count("dispatch served [0]"), 2)

    @parametrize(
        "site", ("scan", "second_pass", "last_resort"), name_fn=lambda site: site
    )
    def test_aot_compile_module_warns_before_the_served_graph_runs(self, site):
        # The warning describes the dispatch decision, so it is logged before
        # _serve runs the graph: a served graph that raises leaves with the
        # warning logged, not swallowed along with the decision it was about.
        # One case per serving site, each the only detector of the ordering at
        # its own site: a match in the scan; the raiser's own second-pass accept
        # serving it with its scan raise on record; and an enabled [0] that
        # rejects in both passes beside an opted-out [1] that raises in both, so
        # the last resort serves [1].
        self._hide_leaked_dynamo_globals()
        stubs, raiser, served_index, text, opted_out = {
            "scan": ((RaisingTree("unhappy"), Accepts()), 0, 1, "unhappy", False),
            "second_pass": ((RaisesThenAccepts(),), 0, 0, "the scan is unhappy", False),
            "last_resort": ((Rejects(), RaisingTree("unhappy")), 1, 1, "unhappy", True),
        }[site]
        x = torch.randn(3, 3)
        model = self._model_with_stub_trees(*stubs)
        served = model.forward.compiled_results[served_index]
        if opted_out:
            served.disable_guard_check()
        graph_raise = RuntimeError("the graph raised")
        with self.assertLogs("torch._dynamo.aot_compile", level="WARNING") as logs:
            with patch.object(served, "_serve", side_effect=graph_raise):
                with self.assertRaisesRegex(RuntimeError, "the graph raised"):
                    model(x)
        self.assertEqual(len(logs.output), 1, "\n".join(logs.output))
        raised = f"[{raiser}]'s guard check raised RuntimeError: {text}"
        self.assertIn(raised, logs.output[0])
        self.assertIn(f"dispatch served [{served_index}]", logs.output[0])
        if opted_out:
            self.assertIn("opted out of guard checks, but", logs.output[0])
            # The raiser is the last of the two results here, so the stale accept
            # has no later match to displace and the advice states the remedy alone.
            remedy = "accept a call it does not fit; fix or drop it."
            self.assertIn(remedy, logs.output[0])
            self.assertNotIn("ahead of a later match", logs.output[0])

    def test_aot_compile_module_warning_unwraps_a_pybind_boundary_raise(self):
        # This warning is the only record of a swallowed raise on the serving
        # paths, and a tree that returns to pybind with an exception merely set
        # arrives as a SystemError whose own str() is the bound method's repr:
        # naming that says nothing about what raised, and keying the per-index
        # dedup on it collapses every such raise at one index into one line.
        # This is raise_from_an_opted_out_result_withholds_nothing's model and
        # setup -- [0] raises through its DICT_NOT_CONTAINS leaf, [1] rejects the
        # dict without probing it, so opting [0] out arms the last resort and its
        # own raise vetoes nothing -- extended with the warning that call logs.
        model, x = self._aot_compile_dict_branches({}, None)
        model.forward.compiled_results[0].disable_guard_check()
        # Two defects at one index, told apart only once the SystemError is
        # unwrapped.
        with self.assertLogs("torch._dynamo.aot_compile", level="WARNING") as logs:
            self.assertEqual(model(x, {RaisesOnCompare(): 1}), x * 2)
            self.assertEqual(model(x, {RaisesOnCompare(exc=TypeError): 1}), x * 2)
        warned = "\n".join(logs.output)
        self.assertIn("[0]'s guard check raised ValueError: boom from __eq__", warned)
        self.assertIn("[0]'s guard check raised TypeError: boom from __eq__", warned)
        self.assertNotIn("SystemError", warned)
        self.assertEqual(len(logs.output), 2, warned)

    def test_aot_compile_module_second_pass_warns_that_it_served_over_a_raise(self):
        # The second serving path that has to record a swallowed raise: nothing
        # matched in the scan, and the second pass found a match. Only the second
        # pass reaches [1]'s accept, so this warning is that call site's.
        # second_pass_warning_names_the_index_served below serves [1] over [0]'s
        # raise too, but with [1] raising in the scan as well; here it rejected
        # there, so the second pass logs one line, about [0] alone.
        self._hide_leaked_dynamo_globals()

        class RefusesThenAccepts:
            # RaisesThenAccepts with a rejection where its scan raise is.
            def __init__(self):
                self.checks = 0

            def check(self, f_locals):
                self.checks += 1
                return self.checks > 1

        x = torch.randn(3, 3)
        stub = RefusesThenAccepts()
        unhappy = RaisingTree("both passes are unhappy")
        model = self._model_with_stub_trees(unhappy, stub)
        with self.assertLogs("torch._dynamo.aot_compile", level="WARNING") as logs:
            self.assertEqual(model(x), x * 2)
        # Rejected in the scan and accepted on the second pass, so the serve --
        # and the warning with it -- is the second pass's.
        self.assertEqual(stub.checks, 2)
        warned = "\n".join(logs.output)
        self.assertEqual(len(logs.output), 1, warned)
        self.assertIn(
            "[0]'s guard check raised RuntimeError: both passes are unhappy", warned
        )
        self.assertIn("dispatch served [1]", warned)

    def test_aot_compile_module_last_resort_warns_about_another_index(self):
        # The last resort serves the FIRST opted-out result, which need not be
        # the one that raised, so the warning reads the raiser off `raised` and
        # the served index off the loop rather than assuming they coincide.
        # opt_out=True opts out BOTH results, so [1]'s raise vetoes nothing and
        # the first opted-out result, [0], is what the last resort serves; with
        # [1] enabled that raise would veto the last resort and this call would
        # raise the no-match report instead of reaching a serve.
        # The two-raisers test above pins that reading too, with both results
        # raising; here [0] never raised, so the closing assertNotIn catches a
        # warning made up for the served index, which that test cannot check.
        self._hide_leaked_dynamo_globals()
        x = torch.randn(3, 3)
        unhappy = RaisingTree("the second tree is unhappy")
        model = self._model_with_stub_trees(Rejects(), unhappy, opt_out=True)
        with self.assertLogs("torch._dynamo.aot_compile", level="WARNING") as logs:
            self.assertEqual(model(x), x * 2)
        # [1] raised in the scan and again on the second pass: one line about it.
        self.assertEqual(unhappy.checks, 2)
        warned = "\n".join(logs.output)
        self.assertEqual(len(logs.output), 1, warned)
        self.assertIn(
            "[1]'s guard check raised RuntimeError: the second tree is unhappy",
            warned,
        )
        self.assertIn("dispatch served [0]", warned)
        self.assertNotIn("[0]'s guard check raised", warned)

    def test_aot_compile_module_serves_a_tree_that_raised_and_then_accepted(self):
        # The one direction the veto is NOT applied to: [0] raised in the scan
        # and its own accept on the second pass is what serves. The veto holds
        # the last resort back because a raise rejected nothing and an unguarded
        # graph needs real rejections; an accept is that tree's own answer, and
        # vetoing it would not contain the stale relational state either (below),
        # so the warning names both directions a stale tree can bend an answer.
        self._hide_leaked_dynamo_globals()
        stub = RaisesThenAccepts()
        model = self._model_with_stub_trees(stub)
        x = torch.randn(3, 3)
        with self.assertLogs("torch._dynamo.aot_compile", level="WARNING") as logs:
            served = model(x)
        self.assertEqual(served, x * 2)
        # Two checks: the serve is the second pass's, the raiser the index served.
        self.assertEqual(stub.checks, 2)
        warned = "\n".join(logs.output)
        raised = "[0]'s guard check raised RuntimeError: the scan is unhappy"
        self.assertIn(raised, warned)
        self.assertIn("dispatch served [0]", warned)
        self.assertIn("reject a call it fits or accept one it does not", warned)
        # The same tree's next answer is acted on with no raise on record at all,
        # which is why a per-call veto is not what keeps a stale tree honest.
        with self.assertNoLogs("torch._dynamo.aot_compile", level="WARNING"):
            self.assertEqual(model(x), x * 2)

    def test_aot_compile_module_opted_out_advice_allows_the_raisers_own_accept(self):
        # Opted out, the same tree is served by its own second-pass accept, not
        # by the last resort, and the raise on record is its first pass's: the
        # advice reads the raiser's opt-out and names only the stale accept a
        # C++ throw can leave, since check() ignores the opt-out and would act
        # on it in index order, not the stale rejection the last resort absorbs.
        # The one result is the last one, so the advice names no later match to
        # displace: the whole line pins that too.
        self._hide_leaked_dynamo_globals()
        stub = RaisesThenAccepts()
        model = self._model_with_stub_trees(stub, opt_out=True)
        x = torch.randn(3, 3)
        with self.assertLogs("torch._dynamo.aot_compile", level="WARNING") as logs:
            self.assertEqual(model(x), x * 2)
        self.assertEqual(stub.checks, 2)
        self.assertEqual(
            logs.output,
            [
                "WARNING:torch._dynamo.aot_compile:AOT compiled input [0]'s guard check raised RuntimeError: the scan is unhappy; dispatch served [0] rather than propagating it. Input [0] opted out of guard checks, but its next check can accept a call it does not fit; fix or drop it."
            ],
        )

    def test_aot_compile_module_warning_advice_follows_the_raiser_not_the_served(self):
        # The advice is about the tree that raised, so it reads the RAISER's
        # opt-out: an enabled raiser served over by an opted-out match is told to
        # fix its tree, not given the opted-out tree's last-resort advice.
        self._hide_leaked_dynamo_globals()
        x = torch.randn(3, 3)
        unhappy = RaisingTree("guard tree is unhappy")
        model = self._model_with_stub_trees(unhappy, Accepts())
        # check() ignores the opt-out, so [1] matches in the scan and is served.
        model.forward.compiled_results[1].disable_guard_check()
        with self.assertLogs("torch._dynamo.aot_compile", level="WARNING") as logs:
            self.assertEqual(model(x), x * 2)
        self.assertEqual(len(logs.output), 1, "\n".join(logs.output))
        self.assertIn("dispatch served [1]", logs.output[0])
        self.assertIn("Fix or drop input [0]", logs.output[0])
        self.assertNotIn("opted out of guard checks, but", logs.output[0])

    def test_aot_compile_module_second_pass_warning_names_the_index_served(self):
        # [0] raises in both passes and [1] raises in the scan, then accepts on
        # the second pass: both warnings name [1] as served, the index the second
        # pass's site logs, and not [0], the first raiser or the first result.
        self._hide_leaked_dynamo_globals()
        x = torch.randn(3, 3)
        stub = RaisesThenAccepts()
        model = self._model_with_stub_trees(RaisingTree("first tree unhappy"), stub)
        with self.assertLogs("torch._dynamo.aot_compile", level="WARNING") as logs:
            self.assertEqual(model(x), x * 2)
        self.assertEqual(stub.checks, 2)
        warned = "\n".join(logs.output)
        self.assertEqual(len(logs.output), 2, warned)
        first = "[0]'s guard check raised RuntimeError: first tree unhappy"
        second = "[1]'s guard check raised RuntimeError: the scan is unhappy"
        self.assertIn(first, warned)
        self.assertIn(second, warned)
        self.assertEqual(warned.count("dispatch served [1]"), 2, warned)

    def test_aot_compile_module_scan_warning_names_the_index_served(self):
        # [0] raises inline, [1] rejects and [2] matches in the scan: the scan's
        # site logs the index it served, [2], not the first result it scanned.
        self._hide_leaked_dynamo_globals()
        x = torch.randn(3, 3)
        unhappy = RaisingTree("unhappy")
        model = self._model_with_stub_trees(unhappy, Rejects(), Accepts())
        with self.assertLogs("torch._dynamo.aot_compile", level="WARNING") as logs:
            self.assertEqual(model(x), x * 2)
        self.assertEqual(len(logs.output), 1, "\n".join(logs.output))
        self.assertIn("dispatch served [2]", logs.output[0])
        self.assertIn("Fix or drop input [0]", logs.output[0])

    def test_aot_compile_module_warns_once_per_model_not_per_process(self):
        # The dedup set is a field on the model, which is the whole reason it is
        # not torch._logging.warning_once: that cache is process-global, so the
        # first model to log would silence every later one with the same defect.
        # Nor is it the caller's to hand in, for the same reason: a set shared
        # across models would silence the second model the same way.
        self.assertNotIn("_warned", inspect.signature(AOTCompiledModel).parameters)
        self._hide_leaked_dynamo_globals()
        x = torch.randn(3, 3)
        unhappy = RaisingTree("guard tree is unhappy")
        first = self._model_with_stub_trees(unhappy, opt_out=True)
        second = self._model_with_stub_trees(unhappy, opt_out=True)
        with self.assertLogs("torch._dynamo.aot_compile", level="WARNING") as logs:
            self.assertEqual(first(x), x * 2)
        self.assertEqual(len(logs.output), 1, "\n".join(logs.output))
        with self.assertNoLogs("torch._dynamo.aot_compile", level="WARNING"):
            first(x)
        with self.assertLogs("torch._dynamo.aot_compile", level="WARNING") as logs:
            self.assertEqual(second(x), x * 2)
        self.assertEqual(len(logs.output), 1, "\n".join(logs.output))
        self.assertIn("[0]'s guard check raised RuntimeError", logs.output[0])
        # Its raise vetoes nothing -- nobody asked about its guards -- so the
        # opted-out result itself is what the last resort serves.
        self.assertIn("dispatch served [0]", logs.output[0])
        # The helper's result opted out, so the advice is the opted-out tree's.
        self.assertIn("opted out of guard checks, but", logs.output[0])
        self.assertIn("does not fit; fix or drop it.", logs.output[0])
        self.assertNotIn("Fix or drop input", logs.output[0])

    def test_aot_compile_module_warns_once_per_exception_type_at_one_index(self):
        # The dedup key is (index, exception type name, opt-out state), not the
        # index: two defects at one index told apart by type alone warn twice; a
        # repeat of one is silent.
        self._hide_leaked_dynamo_globals()
        x = torch.randn(3, 3)

        class Raises:
            error = ValueError

            def check(self, f_locals):
                raise self.error("guard tree is unhappy")

        model = self._model_with_stub_trees(Raises(), opt_out=True)
        with self.assertLogs("torch._dynamo.aot_compile", level="WARNING") as logs:
            self.assertEqual(model(x), x * 2)
            Raises.error = TypeError
            self.assertEqual(model(x), x * 2)
            self.assertEqual(model(x), x * 2)
        self.assertEqual(len(logs.output), 2, "\n".join(logs.output))
        self.assertIn("[0]'s guard check raised ValueError: guard tree", logs.output[0])
        self.assertIn("[0]'s guard check raised TypeError: guard tree", logs.output[1])

    def test_aot_compile_module_warning_survives_a_raise_whose_str_raises(self):
        # logging formats a record lazily, so an exception object handed to
        # log.warning whose __str__ raises never reaches the log; the warning
        # quotes the text the report line quotes, produced up front.
        self._hide_leaked_dynamo_globals()
        x = torch.randn(3, 3)
        model = self._model_with_stub_trees(RaisesUnprintable(), opt_out=True)
        with self.assertLogs("torch._dynamo.aot_compile", level="WARNING") as logs:
            self.assertEqual(model(x), x * 2)
        self.assertEqual(len(logs.output), 1, "\n".join(logs.output))
        raised = "[0]'s guard check raised UnprintableError: <str() raised TypeError>"
        self.assertIn(raised, logs.output[0])

    def test_aot_compile_module_warns_again_about_a_replaced_index(self):
        # Two broken artifacts are two things to fix, so the warning walks every
        # raise on record rather than the first, and a raising tree raises on
        # every call, so the second call is silent: once per defect, not once
        # per call. The dedup key is (index, exception type name,
        # _guard_check_enabled) and compiled_results is public, so after a pop
        # the artifact at a warned-about index is a different one: the
        # (0, "RuntimeError", True) on record described zero's raise -- nothing
        # here opted out -- not the raise of the artifact now at [0]. The
        # warning compares the results to the ones it last logged about and
        # starts over when they differ. Two results are left after the pop,
        # so a reset hung off the binding verdict would fire here too: the
        # one-result twin below is what tells the two apart.
        self._hide_leaked_dynamo_globals()
        x = torch.randn(3, 3)
        zero = RaisingTree("zero is unhappy")
        one = RaisingTree("one is unhappy")
        model = self._model_with_stub_trees(zero, one, Accepts())
        results = model.forward.compiled_results
        with self.assertLogs("torch._dynamo.aot_compile", level="WARNING") as logs:
            self.assertEqual(model(x), x * 2)
        warned = "\n".join(logs.output)
        self.assertEqual(len(logs.output), 2, warned)
        self.assertIn("[0]'s guard check raised RuntimeError: zero is unhappy", warned)
        self.assertIn("[1]'s guard check raised RuntimeError: one is unhappy", warned)
        self.assertEqual(warned.count("dispatch served [2]"), 2, warned)
        with self.assertNoLogs("torch._dynamo.aot_compile", level="WARNING"):
            model(x)
        results.pop(0)
        with self.assertLogs("torch._dynamo.aot_compile", level="WARNING") as logs:
            self.assertEqual(model(x), x * 2)
        self.assertEqual(len(logs.output), 1, "\n".join(logs.output))
        replaced = logs.output[0]
        self.assertIn("[0]'s guard check raised RuntimeError: one is unhappy", replaced)
        self.assertIn("dispatch served [1]", replaced)
        with self.assertNoLogs("torch._dynamo.aot_compile", level="WARNING"):
            model(x)

    def test_aot_compile_module_warns_again_about_a_replaced_single_result(self):
        # A one-result model binds nothing a second time, so a dedup reset tied
        # to the binding verdict never runs for it and the (0, "RuntimeError",
        # False) its first call logged would silence every artifact later put at
        # [0].
        # The displaced result is held across the swap, so only the identity
        # test in _same_results, not a dead weak reference, explains the reset.
        self._hide_leaked_dynamo_globals()
        x = torch.randn(3, 3)
        first = RaisingTree("the first artifact is unhappy")
        model = self._model_with_stub_trees(first, opt_out=True)
        with self.assertLogs("torch._dynamo.aot_compile", level="WARNING") as logs:
            self.assertEqual(model(x), x * 2)
        self.assertEqual(len(logs.output), 1, "\n".join(logs.output))
        self.assertIn("RuntimeError: the first artifact is unhappy", logs.output[0])
        with self.assertNoLogs("torch._dynamo.aot_compile", level="WARNING"):
            model(x)
        second = RaisingTree("the second artifact is unhappy")
        replacement = self._model_with_stub_trees(second, opt_out=True)
        displaced = model.forward.compiled_results[0]
        model.forward.compiled_results[0] = replacement.forward.compiled_results[0]
        with self.assertLogs("torch._dynamo.aot_compile", level="WARNING") as logs:
            self.assertEqual(model(x), x * 2)
        self.assertEqual(len(logs.output), 1, "\n".join(logs.output))
        self.assertIn("RuntimeError: the second artifact is unhappy", logs.output[0])
        with self.assertNoLogs("torch._dynamo.aot_compile", level="WARNING"):
            model(x)
        self.assertIsNot(model.forward.compiled_results[0], displaced)

    def test_aot_compile_module_warns_again_after_the_raiser_opts_out(self):
        # disable_guard_check() flips a field on the same result, so the results
        # are still the ones last warned about and no reset runs; the opt-out
        # state is in the dedup key instead, since the advice it selects differs
        # and the opted-out one names a cost the enabled one does not.
        self._hide_leaked_dynamo_globals()
        x = torch.randn(3, 3)
        model = self._model_with_stub_trees(RaisingTree("unhappy"), Accepts())
        with self.assertLogs("torch._dynamo.aot_compile", level="WARNING") as logs:
            self.assertEqual(model(x), x * 2)
        self.assertEqual(len(logs.output), 1, "\n".join(logs.output))
        self.assertIn("Fix or drop input [0]", logs.output[0])
        # check() ignores the flag, so [0] raises again and [1] is served again.
        model.forward.compiled_results[0].disable_guard_check()
        with self.assertLogs("torch._dynamo.aot_compile", level="WARNING") as logs:
            self.assertEqual(model(x), x * 2)
        self.assertEqual(len(logs.output), 1, "\n".join(logs.output))
        self.assertIn("dispatch served [1]", logs.output[0])
        self.assertIn("Input [0] opted out of guard checks, but", logs.output[0])
        # A later result exists here, so the stale accept's cost names it.
        self.assertIn("does not fit ahead of a later match", logs.output[0])
        with self.assertNoLogs("torch._dynamo.aot_compile", level="WARNING"):
            self.assertEqual(model(x), x * 2)

    def test_aot_compile_module_does_not_warn_again_when_the_serve_moves(self):
        # The served index is in every warning but not in the key: the remedy is
        # the raiser whichever result answered, so a defect whose serve moves is
        # reported once. [0] raises in both passes, [1] matches in the scan; with
        # [1] refusing afterwards the same defect is served by [2] and is silent.
        self._hide_leaked_dynamo_globals()
        x = torch.randn(3, 3)
        stubs = (RaisingTree("unhappy"), Accepts(), Accepts())
        model = self._model_with_stub_trees(*stubs)
        with self.assertLogs("torch._dynamo.aot_compile", level="WARNING") as logs:
            self.assertEqual(model(x), x * 2)
        self.assertEqual(len(logs.output), 1, "\n".join(logs.output))
        self.assertIn("dispatch served [1]", logs.output[0])
        second = model.forward.compiled_results[1]._live_guard_manager()
        with patch.object(second, "check", return_value=False):
            with self.assertNoLogs("torch._dynamo.aot_compile", level="WARNING"):
                self.assertEqual(model(x), x * 2)

    def test_aot_compile_module_warning_not_spent_by_an_interrupt_from_str(self):
        # _quoted catches Exception as the handlers do, so an interrupt out of the
        # recorded exception's __str__ leaves the warning call and discards the
        # graph whose guards passed. A key added before that call would spend the
        # one-shot on a warning the log never saw, so the defect is reported on
        # the next call instead: __str__ raises the interrupt once, and the call
        # after it warns. Boom, not RuntimeError, so an interrupt read as an
        # answer would fail assertRaises rather than the pin below.
        self._hide_leaked_dynamo_globals()
        x = torch.randn(3, 3)
        interrupt = KeyboardInterrupt("interrupt from __str__")

        class Boom(RuntimeError):
            printed = 0

            def __str__(self):
                Boom.printed += 1
                if Boom.printed == 1:
                    raise interrupt
                return "boom from __str__"

        class RaisesBoom:
            def check(self, f_locals):
                raise Boom

        model = self._model_with_stub_trees(RaisesBoom(), Accepts())
        with self.assertRaises(KeyboardInterrupt) as ctx:
            model(x)
        self.assertIs(ctx.exception, interrupt)
        with self.assertLogs("torch._dynamo.aot_compile", level="WARNING") as logs:
            self.assertEqual(model(x), x * 2)
        self.assertEqual(len(logs.output), 1, "\n".join(logs.output))
        raised = "[0]'s guard check raised Boom: boom from __str__"
        self.assertIn(raised, logs.output[0])
        self.assertIn("dispatch served [1]", logs.output[0])

    def test_aot_compile_module_warning_survives_a_serve_that_does_not_warn(self):
        # The three call sites gate _warn_swallowed on `if raised:`, and that
        # gate is what makes a list changed and changed back keep the old keys
        # in force: a serve with nothing on record never reaches the reset, so
        # it cannot install a fresh set over another results list. The
        # intermediate list rejects at [0] so its serve goes through the scan
        # site, the one the first call warned from; a lone Accepts() would be
        # served by the inline first-result path, which calls nothing here.
        self._hide_leaked_dynamo_globals()
        x = torch.randn(3, 3)
        model = self._model_with_stub_trees(RaisingTree("unhappy"), Accepts())
        with self.assertLogs("torch._dynamo.aot_compile", level="WARNING") as logs:
            self.assertEqual(model(x), x * 2)
        self.assertEqual(len(logs.output), 1, "\n".join(logs.output))
        self.assertIn("dispatch served [1]", logs.output[0])
        warned_about = tuple(model.forward.compiled_results)
        healthy = self._model_with_stub_trees(Rejects(), Accepts())
        model.forward.compiled_results[:] = healthy.forward.compiled_results
        with self.assertNoLogs("torch._dynamo.aot_compile", level="WARNING"):
            self.assertEqual(model(x), x * 2)
        model.forward.compiled_results[:] = warned_about
        with self.assertNoLogs("torch._dynamo.aot_compile", level="WARNING"):
            self.assertEqual(model(x), x * 2)

    def test_aot_compile_module_warning_is_not_spent_while_the_logger_drops_it(self):
        # The one-shot is spent only by a warning the logger would emit: a serve
        # while the logger's level is above WARNING records nothing, so the
        # defect surfaces once the level comes down. assertNoLogs sets the
        # logger's level to the one given for its block.
        self._hide_leaked_dynamo_globals()
        x = torch.randn(3, 3)
        model = self._model_with_stub_trees(RaisingTree("unhappy"), Accepts())
        with self.assertNoLogs("torch._dynamo.aot_compile", level="ERROR"):
            self.assertEqual(model(x), x * 2)
        with self.assertLogs("torch._dynamo.aot_compile", level="WARNING") as logs:
            self.assertEqual(model(x), x * 2)
        self.assertEqual(len(logs.output), 1, "\n".join(logs.output))
        self.assertIn("[0]'s guard check raised RuntimeError: unhappy", logs.output[0])
        with self.assertNoLogs("torch._dynamo.aot_compile", level="WARNING"):
            self.assertEqual(model(x), x * 2)

    def test_aot_compile_module_ordinary_dispatch_warns_about_nothing(self):
        # The swallowed-raise warning is about a raise, so an ordinary dispatch
        # that walks past a non-matching input to a matching one is silent.
        # Both graphs compute x * 2, so the check counts are what say the walk
        # happened: [0]'s real tree rejected a float32 call its float64 capture
        # does not fit, and [1]'s accepted it.
        self._hide_leaked_dynamo_globals()
        model = torch.compile(ScaleModule(), fullgraph=True, backend="eager")
        model._aot_compile(
            [
                ModelInput(
                    args=(torch.randn(3, 3, dtype=torch.float64),),
                    kwargs={},
                    contexts=[],
                ),
                ModelInput(args=(torch.randn(3, 3),), kwargs={}, contexts=[]),
            ]
        )
        results = model.forward.compiled_results
        first, later = (result._artifacts.guard_manager for result in results)
        x = torch.randn(3, 3)
        with (
            patch.object(first, "check", wraps=first.check) as first_check,
            patch.object(later, "check", wraps=later.check) as later_check,
            self.assertNoLogs("torch._dynamo.aot_compile", level="WARNING"),
        ):
            served = model(x)
        self.assertEqual(served, x * 2)
        self.assertEqual(first_check.call_count, 1)
        self.assertEqual(later_check.call_count, 1)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
