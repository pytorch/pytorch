# Owner(s): ["module: dynamo"]

import gc
import threading
import types
import weakref
from unittest.mock import patch

import torch
from torch._dynamo.aot_compile import AOTCompiledFunction, AOTCompiledModel, ModelInput
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


try:
    from .utils import (
        _ACCEPTED_IN_THE_REPORT,
        aot_compile_forward,
        AOTCompileTestCase,
        keep_global_guards,
        make_scaling_forward,
        RaisingTree,
        ScaleModule,
    )
except ImportError:
    from utils import (
        _ACCEPTED_IN_THE_REPORT,
        aot_compile_forward,
        AOTCompileTestCase,
        keep_global_guards,
        make_scaling_forward,
        RaisingTree,
        ScaleModule,
    )


AOT_BRANCH_SCALE = 3.0


def make_masked_forward():
    # A tensor default makes inspect.Signature equality raise (Parameter.__eq__
    # takes bool() of `default == default`), whether or not the body reads it.
    def forward(self, x, mask=torch.ones(3)):
        return x * 2

    return forward


class ModeBranchGlobalModule(torch.nn.Module):
    # Only the mode == 1 branch reads a global, so one ModelInput's guards name
    # it and the other's do not.
    def forward(self, x, mode):
        if mode == 1:
            return x * AOT_BRANCH_SCALE
        return x * 2


def make_mode_default_forward(default):
    # Signatures that differ only in the default they bind for `mode`.
    def forward(self, x, mode=default):
        return x * 3 if mode == 1 else x * 2

    return forward


def compile_mode_defaults(x, *doubles_call):
    # Two results of one module whose signatures differ only in the default
    # for `mode`: [0] defaults it to 1 and is compiled for `x`, [1] defaults it
    # to 0 and is compiled for `doubles_call`.
    mod = ScaleModule()
    triples = aot_compile_forward(mod, make_mode_default_forward(1), x)
    doubles = aot_compile_forward(mod, make_mode_default_forward(0), *doubles_call)
    return mod, triples, doubles


def compile_two_signatures(x, second_forward, *second_call):
    # One module, two results: [0] is ScaleModule's own forward compiled for `x`,
    # [1] is `second_forward` compiled for `second_call`. They bind alike iff
    # `second_forward`'s parameters (names, kinds, defaults) and closure cells
    # match forward's, so a caller wanting a non-shared binding varies one.
    mod = ScaleModule()
    doubled = aot_compile_forward(mod, ScaleModule.forward, x)
    second = aot_compile_forward(mod, second_forward, *second_call)
    return AOTCompiledModel(mod, [doubled, second])


class RecordedThread(threading.Thread):
    # Keeps what its target raised, which threading would only print to stderr,
    # so the test that joins it can fail on it.
    failure: Exception | None = None

    def run(self):
        try:
            super().run()
        except Exception as e:
            self.failure = e


@torch._dynamo.config.patch("enable_aot_compile", True)
@instantiate_parametrized_tests
class TestAOTCompileDispatch(AOTCompileTestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_no_match_message_hints_only_the_entry_that_named_a_missing_global(self):
        # One entry names a missing global and the other is a plain mismatch, and
        # neither advice covers the other's entry: defining AOT_BRANCH_SCALE
        # cannot make mode=2 satisfy [1]'s L['mode'] == 1, and a new ModelInput
        # for mode=2 would not resolve the global [1] failed on. Both entries
        # keep the name they failed on, and the one hint is addressed to [1].
        model, x = self._aot_compile_mode_branches()
        g = globals()
        self.addCleanup(g.__setitem__, "AOT_BRANCH_SCALE", g["AOT_BRANCH_SCALE"])
        del g["AOT_BRANCH_SCALE"]
        with self.assertRaises(RuntimeError) as ctx:
            model(x, 2)
        message = str(ctx.exception)
        self.assertIn("[0] L['mode'] == 0", message)
        self.assertIn("[1] KeyError on G['AOT_BRANCH_SCALE']", message)
        self.assertIn("For [1]: a guarded global is missing", message)
        self.assertEqual(message.count("a guarded global is missing"), 1)
        self.assertIn("the module the compiled function was traced in", message)
        self.assertIn("Add a ModelInput", message)
        # The hint is [1]'s: neither the plain mismatch nor the advice carries it.
        lines = message.splitlines()
        self.assertEqual(lines[1][:6], "  [0] ")
        self.assertNotIn("a guarded global is missing", lines[1])
        self.assertNotIn("a guarded global is missing", lines[-1])
        self.assertTrue(lines[-1].startswith("Add a ModelInput"), lines[-1])

    def test_no_match_message_keeps_the_advice_beside_a_raise(self):
        # The independence pinned two tests up by
        # test_no_match_message_hints_only_the_entry_that_named_a_missing_global,
        # now with a raise in play: [0] raised and has to be
        # fixed or dropped, and [1] names a global missing from the module this
        # captured artifact's guards resolve against. Those two lines stand on
        # their own entries; the ModelInput line, appended to every report,
        # stands on none -- it is about the uncovered mode=2 call itself. Read at
        # fixed indices, which pins that the three are adjacent and last as well,
        # and reads a dropped advice line as a message diff.
        model, x = self._aot_compile_mode_branches()
        tree = RaisingTree("the scanned tree is unhappy")
        model.forward.compiled_results[0]._artifacts.guard_manager = tree
        g = globals()
        self.addCleanup(g.__setitem__, "AOT_BRANCH_SCALE", g["AOT_BRANCH_SCALE"])
        del g["AOT_BRANCH_SCALE"]
        with self.assertRaises(RuntimeError) as ctx:
            model(x, 2)
        message = str(ctx.exception)
        lines = message.splitlines()
        raised = "  [0] <guard check raised RuntimeError: the scanned tree is unhappy>"
        self.assertIn(raised, lines)
        self.assertIn("[1] KeyError on G['AOT_BRANCH_SCALE']", message)
        # Header, the two entries, then the hint, the fix-or-drop line and the
        # ModelInput line.
        self.assertEqual(len(lines), 6, message)
        self.assertIn("For [1]: a guarded global is missing", lines[3])
        self.assertIn("[0]'s guard check raised while checking this call", lines[4])
        self.assertIn("Add a ModelInput covering this call", lines[5])

    def test_module_dispatch_evaluates_a_matching_tree_once(self):
        # The scan calls the matching result's _serve rather than the result,
        # whose __call__ would evaluate the guards that just passed a second time.
        mod = ScaleModule()
        model = torch.compile(mod, fullgraph=True, backend="eager")
        x = torch.randn(4, 8)
        model._aot_compile([ModelInput(args=(x,), kwargs={}, contexts=[])])
        manager = model.forward.compiled_results[0]._artifacts.guard_manager
        with patch.object(manager, "check", wraps=manager.check) as check:
            out = model(x)
        self.assertEqual(out, mod(x))
        self.assertEqual(check.call_count, 1)

    def test_module_dispatch_binds_a_call_once_for_results_sharing_a_signature(self):
        # Every result aot_compile_module produces carries an equal signature and
        # the same closure cells, so one bind serves them all: a call that scans
        # every result, matched or not, binds once rather than once per result.
        mod = ScaleModule()
        model = torch.compile(mod, fullgraph=True, backend="eager")
        dtypes = (torch.float32, torch.float64, torch.int64, torch.bfloat16)
        xs = [torch.ones(3, 3, dtype=dtype) for dtype in dtypes]
        model._aot_compile([ModelInput(args=(x,), kwargs={}, contexts=[]) for x in xs])
        results = model.forward.compiled_results
        self.assertEqual(len(results), 4)
        self.assertTrue(model.forward._binds_alike(tuple(results)))
        binds = []
        bind = AOTCompiledFunction.prepare_f_locals

        def counted(result, *args, **kwargs):
            binds.append(result)
            return bind(result, *args, **kwargs)

        counting = patch.object(AOTCompiledFunction, "prepare_f_locals", counted)
        with counting, patch.object(results[3], "fn", wraps=results[3].fn) as served:
            self.assertEqual(model(xs[3]), mod(xs[3]))
            self.assertEqual(binds, [results[0]])
            binds.clear()
            with self.assertRaises(RuntimeError) as ctx:
                model(torch.ones(3, 3, dtype=torch.float16))
        message = str(ctx.exception)
        served.assert_called_once()
        # One bind for the call nothing matched as well, counted apart from the
        # matched call's, and one entry per result off that bind, whatever else
        # the report carries.
        self.assertEqual(binds, [results[0]])
        lines = message.splitlines()
        self.assertEqual(sum(line.startswith("  [") for line in lines), len(xs))
        self.assertIn("Add a ModelInput", message)

    def test_module_dispatch_decides_a_shared_binding_past_the_first_result(self):
        # Whether results bind alike is asked only once the first result has
        # refused a call, so a call it serves pays nothing for the shared
        # binding, and a single-result model never asks, served or not.
        mod, xs = ScaleModule(), (torch.randn(3, 3), torch.randn(3, 3).double())
        results = [aot_compile_forward(mod, ScaleModule.forward, x) for x in xs]
        combined = AOTCompiledModel(mod, results)
        patched = patch.object(AOTCompiledModel, "_binds_alike", return_value=True)
        with patched as verdict:
            self.assertEqual(combined(xs[0]), xs[0] * 2)
            verdict.assert_not_called()
            self.assertEqual(combined(xs[1]), xs[1] * 2)
            verdict.assert_called_once()
        single = AOTCompiledModel(mod, results[:1])
        with patched as verdict:
            self.assertEqual(single(xs[0]), xs[0] * 2)
            with self.assertRaisesRegex(RuntimeError, "No AOT compiled graph matched"):
                single(xs[1])
            verdict.assert_not_called()

    def test_module_dispatch_binds_per_result_when_signatures_differ(self):
        # Results assembled by hand need not agree on a signature, and the guards
        # of each read the names ITS signature bound (L['y'] here), so such a
        # model binds each result on its own -- and still only once: both
        # dispatch passes and the report ask about the same call, so a rebind
        # per pass would leave the rest of this file green and pay for itself
        # on every no-match.
        x = torch.randn(3, 3)

        def triple(self, y):
            return y * 3

        combined = compile_two_signatures(x, triple, x.double())
        results = combined.compiled_results
        self.assertFalse(combined._binds_alike(tuple(results)))
        self.assertEqual(combined(x.double()), x.double() * 3)
        self.assertEqual(combined(x), x * 2)
        binds = []
        bind = AOTCompiledFunction.prepare_f_locals

        def counted(result, *args, **kwargs):
            binds.append(result)
            return bind(result, *args, **kwargs)

        managers = [result._artifacts.guard_manager for result in results]
        checks = [patch.object(m, "check", wraps=m.check) for m in managers]
        no_match = self.assertRaisesRegex(RuntimeError, "No AOT compiled graph matched")
        with patch.object(AOTCompiledFunction, "prepare_f_locals", counted):
            with checks[0] as check0, checks[1] as check1, no_match:
                combined(x.half())
        # Both passes checked both results off one binding per result, in index
        # order, the same objects.
        self.assertEqual((check0.call_count, check1.call_count), (2, 2))
        self.assertEqual(len(binds), len(results))
        for i, (bind_of, result) in enumerate(zip(binds, results)):
            self.assertIs(bind_of, result, f"bind {i} is not of result [{i}]")

    def test_module_dispatch_wrong_arity_raises_type_error(self):
        # A call the one signature cannot bind is a caller error, not a guard
        # miss: prepare_f_locals is outside accepts()' try, so the TypeError a
        # plain module call raises leaves as itself; folded into the no-match
        # report it would arrive as that report's RuntimeError instead.
        model = torch.compile(ScaleModule(), fullgraph=True, backend="eager")
        model._aot_compile(
            [ModelInput(args=(torch.randn(3, 3),), kwargs={}, contexts=[])]
        )
        x = torch.randn(3, 3)
        with self.assertRaisesRegex(TypeError, "too many positional arguments"):
            model(x, x)
        with self.assertRaisesRegex(TypeError, "missing a required argument: 'x'"):
            model()

    def test_module_dispatch_later_result_that_cannot_bind_raises_type_error(self):
        # prepare_f_locals is outside accepts()' try for every result, not only
        # the first: [1]'s signature cannot take the call, so its bind's TypeError
        # leaves as a plain module call's would, [0]'s raise on record unlogged.
        # Both premises are pinned first: [1] binds on its own, and [0] raises.
        # assertNoLogs outermost: nested inside the raise it would check nothing.
        x = torch.randn(3, 3)

        def needs_z(self, y, z):
            return y * z

        combined = compile_two_signatures(x, needs_z, x, x)
        results = combined.compiled_results
        results[0]._artifacts.guard_manager = RaisingTree("zero is unhappy")
        self.assertFalse(combined._binds_alike(tuple(results)))
        with self.assertRaisesRegex(RuntimeError, "zero is unhappy"):
            results[0].guard_check(combined.model, x)
        with self.assertNoLogs("torch._dynamo.aot_compile", level="WARNING"):
            with self.assertRaisesRegex(TypeError, "missing a required argument: 'z'"):
                combined(x)

    def test_module_dispatch_rebinds_after_a_result_is_appended(self):
        # compiled_results is a public list, so the one-bind-per-call decision is
        # made again when its contents change: a result appended with its own
        # default for `mode` is bound from that default, not from [0]'s.
        x = torch.randn(3, 3)
        mod, triples, doubles = compile_mode_defaults(x, x.double())
        combined = AOTCompiledModel(mod, [triples])
        self.assertTrue(combined._binds_alike(tuple(combined.compiled_results)))
        combined.compiled_results.append(doubles)
        # Without the re-decision this call would be bound from [0], where mode
        # reads 1, and [1]'s `mode == 0` guard would reject it.
        self.assertEqual(combined(x.double()), x.double() * 2)
        self.assertFalse(combined._binds_alike(tuple(combined.compiled_results)))

    def test_module_dispatch_judges_a_replaced_result_on_its_own_binding(self):
        # [1] is compiled for mode=1 but defaults mode to 0, so a call leaving
        # mode out has no graph: bound from [0], where mode defaults to 1, its
        # guards would pass and serve x * 3 for a call eager answers x * 2.
        x = torch.randn(3, 3)
        mod, triples, doubles = compile_mode_defaults(x, x.double(), 1)
        alike = aot_compile_forward(mod, make_mode_default_forward(1), x.double())
        combined = AOTCompiledModel(mod, [triples, alike])
        self.assertTrue(combined._binds_alike(tuple(combined.compiled_results)))
        combined.compiled_results[1] = doubles
        self.assertEqual(combined(x.double(), 1), x.double() * 3)
        with self.assertRaisesRegex(RuntimeError, "No AOT compiled graph matched"):
            combined(x.double())
        self.assertFalse(combined._binds_alike(tuple(combined.compiled_results)))

    def test_module_dispatch_does_not_keep_a_dropped_result_alive(self):
        # The verdict remembers the results it was reached over by weak
        # reference, so a result the caller drops from compiled_results is not
        # kept alive by the model until a later call decides again.
        mod, xs = ScaleModule(), (torch.randn(3, 3), torch.randn(3, 3).double())
        results = [aot_compile_forward(mod, ScaleModule.forward, x) for x in xs]
        combined = AOTCompiledModel(mod, results)
        self.assertEqual(combined(xs[1]), xs[1] * 2)
        self.assertTrue(combined._binds_alike(tuple(combined.compiled_results)))
        dropped = weakref.ref(combined.compiled_results.pop())
        del results
        gc.collect()
        self.assertIsNone(dropped())
        self.assertEqual(combined(xs[0]), xs[0] * 2)

    def test_module_dispatch_judges_only_the_results_a_call_began_with(self):
        # [0]'s check() appends [1], which matches the call. Both passes iterate
        # the results the call began with, so the re-check pairs each result with
        # the binding the scan made for it and never reaches a result the scan
        # did not bind; the appended result is judged by the next call.
        mod, x = ScaleModule(), torch.randn(3, 3)
        first = aot_compile_forward(mod, ScaleModule.forward, x)
        later = aot_compile_forward(mod, ScaleModule.forward, x.double())
        combined = AOTCompiledModel(mod, [first])
        manager = first._artifacts.guard_manager
        check = manager.check

        def appending_check(f_locals):
            combined.compiled_results[1:] = [later]
            return check(f_locals)

        with patch.object(manager, "check", appending_check):
            with self.assertRaisesRegex(RuntimeError, "No AOT compiled graph matched"):
                combined(x.double())
        self.assertIs(combined.compiled_results[1], later)
        self.assertEqual(combined(x.double()), x.double() * 2)

    def test_module_dispatch_never_pairs_new_contents_with_a_stale_verdict(self):
        # A call entering while another thread is still deciding over the
        # appended list must not find the new contents already published beside
        # the old True: the decider is held inside its first _binding_key, before
        # it publishes anything, and the call made in that window decides for
        # itself and binds [1] from its own default.
        x = torch.randn(3, 3)
        mod, triples, doubles = compile_mode_defaults(x, x.double())
        combined = AOTCompiledModel(mod, [triples])
        self.assertTrue(combined._binds_alike(tuple(combined.compiled_results)))
        combined.compiled_results.append(doubles)
        entered, release = threading.Event(), threading.Event()
        binding_key = torch._dynamo.aot_compile._binding_key

        def held(artifacts):
            if threading.current_thread() is decider:
                entered.set()
                release.wait(timeout=10)
            return binding_key(artifacts)

        decider = RecordedThread(
            target=combined._binds_alike, args=(tuple(combined.compiled_results),)
        )
        with patch("torch._dynamo.aot_compile._binding_key", held):
            decider.start()
            # LIFO, so a failure below releases the decider before joining it.
            self.addCleanup(decider.join)
            self.addCleanup(release.set)
            self.assertTrue(entered.wait(timeout=10))
            # A stale True here would bind from [0], where mode reads 1, and [1]'s
            # `mode == 0` guard would reject the call.
            self.assertEqual(combined(x.double()), x.double() * 2)
            release.set()
            decider.join()
        self.assertIsNone(decider.failure)
        self.assertFalse(combined._binds_alike(tuple(combined.compiled_results)))

    def test_module_dispatch_never_pairs_old_contents_with_a_new_verdict(self):
        # The mirror: this call snapshots [0] and [1] and, before it decides, [1]
        # is popped and another thread decides True over the one-result list. Held
        # right after its first attribute store, whatever that thread has
        # published so far must not turn this call into a shared bind. With the
        # verdict and the contents in two fields the verdict landed first, so the
        # call identity-matched the contents still published beside it, bound [1]
        # from [0]'s `mode=1` default and served x * 3 for a call eager answers
        # x * 2; judged on its own binding, [1]'s `mode == 1` guard rejects it.
        x = torch.randn(3, 3)
        mod, first, second = compile_mode_defaults(x, x.double(), 1)
        entered, release = threading.Event(), threading.Event()
        decider = RecordedThread(target=lambda: combined._binds_alike((first,)))

        class Held(AOTCompiledModel):
            def __setattr__(self, name, value):
                super().__setattr__(name, value)
                if threading.current_thread() is decider and not entered.is_set():
                    entered.set()
                    release.wait(timeout=10)

        combined = Held(mod, [first, second])
        self.assertFalse(combined._binds_alike(tuple(combined.compiled_results)))
        binds_alike = AOTCompiledModel._binds_alike

        def racing(model, results):
            if threading.current_thread() is decider:
                return binds_alike(model, results)
            self.assertIs(combined.compiled_results.pop(), second)
            decider.start()
            # LIFO, so a failure below releases the decider before joining it.
            self.addCleanup(decider.join)
            self.addCleanup(release.set)
            self.assertTrue(entered.wait(timeout=10))
            return binds_alike(model, results)

        with patch.object(AOTCompiledModel, "_binds_alike", racing):
            with self.assertRaisesRegex(RuntimeError, "No AOT compiled graph matched"):
                combined(x.double())
            # Only racing starts the decider: a dispatch that stopped consulting
            # _binds_alike would still raise above and leave the race untested.
            self.assertIsNotNone(decider.ident)
            release.set()
            decider.join()
        self.assertIsNone(decider.failure)
        self.assertTrue(combined._binds_alike(tuple(combined.compiled_results)))

    def _aot_compile_mode_branches(self):
        self._hide_leaked_dynamo_globals()
        mod = ModeBranchGlobalModule()
        model = torch.compile(
            mod,
            fullgraph=True,
            backend="eager",
            options={"guard_filter_fn": keep_global_guards},
        )
        x = torch.randn(3, 3)
        model._aot_compile(
            [
                ModelInput(args=(x, 0), kwargs={}, contexts=[]),
                ModelInput(args=(x, 1), kwargs={}, contexts=[]),
            ]
        )
        return model, x

    def _rescued_by_the_recheck(self, model, x):
        # [1]'s first check() answers False without running the tree, as the
        # dict-tag fast path does, and every later one runs the real tree, so
        # the scan rejects [1] and the re-check accepts it: the call is served
        # [1]'s graph at the cost of one more check() of its tree. Stubbed
        # rather than forced through this module's globals, where any other
        # reader of the name could absorb the forced miss before the scan.
        manager = model.forward.compiled_results[1]._artifacts.guard_manager
        real_check, answers = manager.check, []

        def rejects_the_scan(*args, **kwargs):
            answers.append(None)
            return len(answers) > 1 and real_check(*args, **kwargs)

        with patch.object(manager, "check", side_effect=rejects_the_scan) as check:
            out = model(x, 1)
        self.assertEqual(out, x * AOT_BRANCH_SCALE)
        self.assertEqual(check.call_count, 2)

    def test_module_dispatch_serves_a_call_the_guard_tree_accepts(self):
        # A first check() can reject a call the same tree accepts on its next
        # evaluation, which is what it does for real when the dict-tag fast path
        # answers false without running the tree. That rejection is not an
        # answer about the call, so a second pass has to rescue it. The
        # rescuable result is [1]; without the re-check the call would reach the
        # no-match report, where [0]'s L['mode'] == 0 is one line and [1]'s real
        # match is refused beside it.
        model, x = self._aot_compile_mode_branches()
        self._rescued_by_the_recheck(model, x)

    def test_module_dispatch_rechecks_an_opted_out_result_whose_tree_accepts(self):
        # The same false rejection of [1], with both results opted out. A
        # re-check that skipped opted-out results would leave the call to the
        # opt-out stage, which serves the FIRST opted-out result: [0], whose
        # L['mode'] == 0 guard genuinely fails this call.
        model, x = self._aot_compile_mode_branches()
        for result in model.forward.compiled_results:
            result.disable_guard_check()
        self._rescued_by_the_recheck(model, x)

    def test_module_dispatch_serves_an_opted_out_result_from_any_position(self):
        # With [0] still checked and [1] opted out, a call neither guards is
        # served by [1] rather than raising the no-match report, the stage after
        # this one. x * 3 is deliberately not eager's answer for mode=2 (x * 2):
        # serving a graph compiled for a different call is what the opt-out
        # exists to do.
        mod = ModeBranchGlobalModule()
        model = torch.compile(mod, fullgraph=True, backend="eager")
        x = torch.randn(3, 3)
        model._aot_compile(
            [
                ModelInput(args=(x, 0), kwargs={}, contexts=[]),
                ModelInput(args=(x, 1), kwargs={}, contexts=[]),
            ]
        )
        model.forward.compiled_results[1].disable_guard_check()
        self.assertEqual(model(x, 2), x * AOT_BRANCH_SCALE)
        # [0]'s real match still outranks [1]'s opt-out, so this stage cannot
        # be hoisted into the scan.
        self.assertEqual(model(x, 0), x * 2)
        # With both opted out and nothing matching, index order decides.
        model.forward.compiled_results[0].disable_guard_check()
        self.assertEqual(model(x, 2), x * 2)

    def test_module_dispatch_rechecks_before_honouring_an_opt_out(self):
        # [0] opted out, [1] checked and falsely rejected once: the re-check
        # finds [1]'s real match before the opt-out stage can hand the call to [0].
        model, x = self._aot_compile_mode_branches()
        model.forward.compiled_results[0].disable_guard_check()
        self._rescued_by_the_recheck(model, x)

    @parametrize("leading_opt_outs", [0, 1, 2])
    def test_module_dispatch_no_match_raises_unless_a_result_opted_out(
        self, leading_opt_outs
    ):
        # Nothing mocked: a call neither result guards raises the no-match
        # report, and is handed to no result; with [0] opted out its graph runs
        # instead, and opting [1] out as well changes nothing. The graphs differ
        # (x * 2 and x * 3), so the number says which result answered.
        model, x = self._aot_compile_mode_branches()
        for result in model.forward.compiled_results[:leading_opt_outs]:
            result.disable_guard_check()
        if leading_opt_outs:
            self.assertEqual(model(x, 2), x * 2)
        else:
            with self.assertRaisesRegex(RuntimeError, "No AOT compiled graph matched"):
                model(x, 2)

    def test_module_dispatch_shares_a_binding_across_closure_cells(self):
        # A forward closing over a cell shares a binding only while every
        # result holds the SAME cell, which results of one _aot_compile do and
        # results assembled from two modules -- same signature, same freevar
        # name, different cell -- do not.
        mod = torch.nn.Module()
        mod.forward = types.MethodType(make_scaling_forward(3.0), mod)
        model = torch.compile(mod, fullgraph=True, backend="eager")
        xs = [torch.randn(3, 3), torch.randn(3, 3, dtype=torch.float64)]
        model._aot_compile([ModelInput(args=(x,), kwargs={}, contexts=[]) for x in xs])
        compiled = model.forward
        self.assertTrue(compiled._binds_alike(tuple(compiled.compiled_results)))
        for x in xs:
            self.assertEqual(model(x), x * 3)
        other = torch.nn.Module()
        other.forward = types.MethodType(make_scaling_forward(5.0), other)
        model2 = torch.compile(other, fullgraph=True, backend="eager")
        model2._aot_compile([ModelInput(args=(xs[1],), kwargs={}, contexts=[])])
        results = model.forward.compiled_results[:1] + model2.forward.compiled_results
        combined = AOTCompiledModel(mod, results)
        self.assertFalse(combined._binds_alike(tuple(combined.compiled_results)))
        self.assertEqual(combined(xs[0]), xs[0] * 3)
        self.assertEqual(combined(xs[1]), xs[1] * 5)
        # Loading gives each result a cell of its own, so a round trip binds per
        # result too: the same accepted limitation, equally free to flip.
        loaded = AOTCompiledModel.deserialize(mod, model.forward.serialize())
        self.assertFalse(loaded._binds_alike(tuple(loaded.compiled_results)))
        for x in xs:
            self.assertEqual(loaded(x), x * 3)

    def test_no_match_message_when_a_guard_answers_inconsistently(self):
        # Both dispatch passes rejected [1], so an accept while the report asks
        # why contradicts them rather than correcting them. The guards the tree
        # just passed cannot be quoted as the reason the call was refused, so
        # GuardDebugInfo.result decides what the entry says. Both rejections are
        # stubbed (see _rescued_by_the_recheck); the report's check_verbose runs
        # the real tree, which accepts.
        model, x = self._aot_compile_mode_branches()
        manager = model.forward.compiled_results[1]._artifacts.guard_manager
        with patch.object(manager, "check", return_value=False) as check:
            with self.assertRaises(RuntimeError) as ctx:
                model(x, 1)
        message = str(ctx.exception)
        self.assertEqual(check.call_count, 2)
        self.assertIn(f"  [1] {_ACCEPTED_IN_THE_REPORT}", message)
        # One entry line per result: the explanation is all [1] contributes, so
        # no blank "  [1] " line follows it from an accept's empty verbose parts.
        entries = [line for line in message.splitlines() if line.startswith("  [")]
        self.assertEqual(len(entries), 2)
        # The footer is the report's, not [0]'s: a ModelInput captured for this
        # call gets a tree that matches it on the first evaluation, so it is a
        # mitigation for [1]'s entry as well as for [0]'s real mismatch.
        self.assertIn("[0] L['mode'] == 0", message)
        self.assertIn("Add a ModelInput", message)

    def test_no_match_message_when_guarded_state_changes_before_the_report(self):
        # The entry's other cause, with every guard answering consistently:
        # guards read live state on each evaluation and __call__ holds no lock
        # across the dispatch, so a global that is wrong for both passes and
        # right again by the time the report evaluates the tree gets the same
        # accept. The rebind is placed in that window from the report's own
        # check_verbose, where a concurrent writer could land it.
        model, x = self._aot_compile_mode_branches()
        g = globals()
        saved = g["AOT_BRANCH_SCALE"]
        self.addCleanup(g.__setitem__, "AOT_BRANCH_SCALE", saved)
        g["AOT_BRANCH_SCALE"] = saved + 1
        manager = model.forward.compiled_results[1]._artifacts.guard_manager
        check_verbose = manager.check_verbose

        def rebind_then_check(f_locals):
            g["AOT_BRANCH_SCALE"] = saved
            return check_verbose(f_locals)

        with (
            patch.object(manager, "check", wraps=manager.check) as check,
            patch.object(manager, "check_verbose", side_effect=rebind_then_check),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                model(x, 1)
        message = str(ctx.exception)
        # Both passes ran the tree against the wrong value and refused; the
        # accept is the report's alone, and the call is refused all the same.
        self.assertEqual(check.call_count, 2)
        self.assertIn(f"  [1] {_ACCEPTED_IN_THE_REPORT}", message)
        entries = [line for line in message.splitlines() if line.startswith("  [")]
        self.assertEqual(len(entries), 2)
        self.assertIn("[0] L['mode'] == 0", message)

    def test_module_dispatch_shares_a_binding_past_a_tensor_default(self):
        # Every result's signature carries the same default object, so the
        # results share a binding; deciding that through Signature equality
        # raised `Boolean value of Tensor with more than one value is ambiguous`
        # on the first call, for _aot_compile and deserialize alike.
        mod = torch.nn.Module()
        mod.forward = types.MethodType(make_masked_forward(), mod)
        model = torch.compile(mod, fullgraph=True, backend="eager")
        xs = [torch.randn(3, 3), torch.randn(3, 3, dtype=torch.float64)]
        model._aot_compile([ModelInput(args=(x,), kwargs={}, contexts=[]) for x in xs])
        compiled = model.forward
        self.assertTrue(compiled._binds_alike(tuple(compiled.compiled_results)))
        for x in xs:
            self.assertEqual(model(x), x * 2)
        # Each result unpickles on its own, so the loaded results hold distinct
        # default objects and bind per result: a false negative, not a false
        # share, pinned as the accepted limitation; a load that shared one memo
        # across the blobs would flip it to True and is free to.
        loaded = AOTCompiledModel.deserialize(mod, model.forward.serialize())
        self.assertFalse(loaded._binds_alike(tuple(loaded.compiled_results)))
        for x in xs:
            self.assertEqual(loaded(x), x * 2)


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
