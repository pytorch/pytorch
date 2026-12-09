# Owner(s): ["module: dynamo"]
import io
import logging
import warnings
from functools import cache
from unittest.mock import patch

import torch
import torch._dynamo
import torch._dynamo.test_case
import torch._dynamo.testing
from torch._dynamo.testing import same
from torch._dynamo.utils import counters
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)


logger = logging.getLogger(__name__)
logger_test = logging.getLogger("test")


class CustomLogger(logging.Logger):
    def warning_once(self, msg):
        self.warning(msg)


_previous_logger_class = logging.getLoggerClass()
try:
    logging.setLoggerClass(CustomLogger)
    custom_logger = logging.getLogger("test_custom_logger")
finally:
    logging.setLoggerClass(_previous_logger_class)
custom_logger.addHandler(logging.NullHandler())
custom_logger.propagate = False


def f_info(x):
    x = x + x
    logger.info("moo")
    x = x * x
    return x


def f_isEnabledFor(x):
    x = x + x
    if logger.isEnabledFor(logging.INFO):
        logger.info("moo")
    x = x * x
    return x


def f_warning_once(x):
    x = x + x
    custom_logger.warning_once("moo")
    x = x * x
    return x


@instantiate_parametrized_tests
class IgnoreLogsTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize(
        "ignore_method, fn, captured_logger, should_ignore_logger",
        [
            (None, f_info, logger, False),
            (logger_test.info, f_info, logger, False),
            (None, f_isEnabledFor, logger, False),
            (logger_test.isEnabledFor, f_isEnabledFor, logger, False),
            (logger.info, f_info, logger, True),
            (logging.Logger.info, f_info, logger, True),
            (logger.isEnabledFor, f_isEnabledFor, logger, True),
            (logging.Logger.isEnabledFor, f_isEnabledFor, logger, True),
            (custom_logger.warning_once, f_warning_once, custom_logger, True),
            (CustomLogger.warning_once, f_warning_once, custom_logger, True),
            (logging.Logger.warning, f_warning_once, custom_logger, False),
        ],
    )
    def test_ignore_logger(
        self, ignore_method, fn, captured_logger, should_ignore_logger
    ):
        counters.clear()
        x = torch.randn(3, 3)
        orig_out = fn(x)
        with torch._dynamo.config.patch(ignore_logging_functions={ignore_method}):
            opt_f = torch.compile(backend="eager")(fn)
            with self.assertLogs(captured_logger, level="INFO") as captured:
                captured_logger.info("call logger info to avoid error")
                opt_out = opt_f(x)
                printed_output = [entry.split(":", 2)[2] for entry in captured.output]

        self.assertTrue(same(orig_out, opt_out))
        if should_ignore_logger:
            self.assertNotIn("moo", printed_output)
            self.assertEqual(len(counters["graph_break"]), 0)
        else:
            self.assertIn("moo", printed_output)
            self.assertGreater(len(counters["graph_break"]), 0)

    def test_ignore_arbitrary_function_noop(self):
        counters.clear()
        calls = []

        def dbg_fn(x):
            calls.append("ran")

        def f(x):
            dbg_fn(x)  # must be no-op inside Dynamo
            return x + 1

        x = torch.randn(3, 3)

        with torch._dynamo.config.patch(ignore_logging_functions={dbg_fn}):
            opt_f = torch.compile(backend="eager", fullgraph=True)(f)
            opt_out = opt_f(x)

        # function must never run
        self.assertEqual(calls, [])

        # output must match eager
        self.assertTrue(same(opt_out, x + 1))

        # no graph breaks allowed
        self.assertEqual(len(counters["graph_break"]), 0)

    def test_ignore_function_returns_none(self):
        counters.clear()
        calls = []

        def ignore_me(x):
            calls.append("ran")
            return "should_not_run"

        with torch._dynamo.config.patch(ignore_logging_functions={ignore_me}):

            def f(x):
                y = ignore_me(x)  # Dynamo must replace with Constant(None)
                return x * 2, y

            x = torch.randn(3, 3)
            opt_f = torch.compile(backend="eager", fullgraph=True)(f)
            opt_out = opt_f(x)

        # ignored function must NOT run
        self.assertEqual(calls, [])

        # y must be None
        self.assertIs(opt_out[1], None)

        # output correct
        self.assertTrue(same(opt_out[0], x * 2))

        # no graph breaks
        self.assertEqual(len(counters["graph_break"]), 0)

    def test_ignore_function_does_not_conflict_with_reorderable(self):
        counters.clear()
        log = []

        def ignored(x):
            log.append("ignored")

        def reordered(x):
            log.append("reordered")

        def f(x):
            ignored(x)
            reordered(x)
            return x + 1

        x = torch.ones(3, 3)

        with torch._dynamo.config.patch(
            ignore_logging_functions={ignored},
            reorderable_logging_functions={reordered},
        ):
            opt_f = torch.compile(backend="eager", fullgraph=True)(f)
            opt_out = opt_f(x)

        # ignored must NOT run
        self.assertNotIn("ignored", log)

        # reordered MUST run
        self.assertIn("reordered", log)
        # output is correct
        self.assertTrue(same(opt_out, x + 1))


class ReorderLogsTests(torch._dynamo.test_case.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_dont_reorder_print(self):
        def f(x):
            x = x + x
            print("moo")
            x = x * x
            return x

        counters.clear()
        x = torch.randn(3, 3)
        opt_f = torch.compile(backend="eager")(f)
        with patch("sys.stdout", new_callable=io.StringIO) as mock_stdout:
            opt_out = opt_f(x)
            printed_output = mock_stdout.getvalue().strip()
            orig_out = f(x)

        self.assertTrue(same(orig_out, opt_out))
        self.assertEqual(printed_output, "moo")
        self.assertEqual(len(counters["graph_break"]), 1)

    @torch._dynamo.config.patch(reorderable_logging_functions={print})
    def test_reorder_print(self):
        def f(x):
            print("moo")
            x1 = x + x
            print(x1)
            x2 = x1 * x1
            print(1, 2, 3)
            x3 = x2 + x2
            return (x1, x3)

        x = torch.ones(3, 3)
        opt_f = torch.compile(backend="eager", fullgraph=True)(f)
        with patch("sys.stdout", new_callable=io.StringIO) as mock_stdout:
            opt_out = opt_f(x)
            printed_output = mock_stdout.getvalue().strip()
            orig_out = f(x)

        self.assertEqual(printed_output, f"moo\n{torch.ones(3, 3) * 2}\n1 2 3")
        self.assertTrue(same(orig_out, opt_out))

    def test_reorder_logger_method(self):
        def f(x):
            x = x + x
            logger.info("moo %s", x.sum())
            x = x * x
            return x

        x = torch.ones(3)
        for reordered in (logger.info, logging.Logger.info):
            torch._dynamo.reset()
            with torch._dynamo.config.patch(reorderable_logging_functions={reordered}):
                opt_f = torch.compile(backend="eager", fullgraph=True)(f)
                with self.assertLogs(logger, logging.INFO) as captured:
                    opt_out = opt_f(x)
            self.assertEqual(len(captured.output), 1)
            self.assertIn("moo tensor(6.)", captured.output[0])
            self.assertTrue(same(opt_out, torch.full((3,), 4.0)))

    def test_reorder_logger_warning_once(self):
        class WarningOnceLogger(logging.Logger):
            def __init__(self, name):
                super().__init__(name)
                self.cached_warning = cache(self.warning)

            def warning_once(self, message):
                self.cached_warning(message)

        previous_logger_class = logging.getLoggerClass()
        try:
            logging.setLoggerClass(WarningOnceLogger)
            warning_logger = logging.getLogger(f"{__name__}.warning_once")
        finally:
            logging.setLoggerClass(previous_logger_class)

        def workload(x):
            y = x + 1
            warning_logger.warning_once("running workload")
            print("computed")
            return y * 2

        x = torch.ones(4)
        for reordered in (
            warning_logger.warning_once,
            type(warning_logger).warning_once,
        ):
            torch._dynamo.reset()
            warning_logger.cached_warning.cache_clear()
            counter = torch._dynamo.testing.CompileCounter()
            with (
                torch.compiler.config.patch(
                    reorderable_logging_functions={print, reordered}
                ),
                self.assertLogs(warning_logger, logging.WARNING) as captured,
                patch("sys.stdout", new_callable=io.StringIO) as stdout,
            ):
                compiled = torch.compile(workload, backend=counter, fullgraph=True)
                for _ in range(2):
                    self.assertEqual(compiled(x), torch.full_like(x, 4))

            self.assertEqual(counter.frame_count, 1)
            self.assertEqual(counter.op_count, 2)
            self.assertEqual(
                [record.getMessage() for record in captured.records],
                ["running workload"],
            )
            self.assertEqual(stdout.getvalue().splitlines(), ["computed", "computed"])
            cache_info = warning_logger.cached_warning.cache_info()
            self.assertEqual(cache_info.misses, 1)
            self.assertEqual(cache_info.hits, 1)

    def test_reorder_callable_logger_method(self):
        class RegisteredLog:
            def __init__(self):
                self.reads = 0
                self.messages = []

            @property
            def __func__(self):
                self.reads += 1
                if self.reads > 1:
                    raise RuntimeError("duplicate __func__ lookup")
                return None

            def __call__(self, message):
                self.messages.append(message)

        log = RegisteredLog()
        callable_logger = logging.getLogger(f"{__name__}.reorderable_callable")
        self.addCleanup(delattr, callable_logger, "info")
        callable_logger.info = log

        def f(x, logger):
            logger.info("moo")
            x.clone()
            return x

        counter = torch._dynamo.testing.CompileCounter()
        x = torch.ones(3)
        with torch._dynamo.config.patch(
            reorderable_logging_functions={log}, ignore_logging_functions=set()
        ):
            opt_f = torch.compile(f, backend=counter, fullgraph=True)
            self.assertIs(opt_f(x, callable_logger), x)
            self.assertEqual(log.reads, 1)
            self.assertEqual(log.messages, ["moo"])
            self.assertIs(opt_f(x, callable_logger), x)
            self.assertEqual(log.reads, 1)
            self.assertEqual(log.messages, ["moo", "moo"])
        self.assertEqual(counter.frame_count, 1)
        self.assertEqual(counter.op_count, 1)

    @torch._dynamo.config.patch(reorderable_logging_functions={logging.Logger.info})
    def test_dont_reorder_logger_method_kwargs(self):
        # kwargs must graph break rather than be silently dropped at replay
        def f(x):
            x = x + x
            logger.info("moo %s", x.sum(), stacklevel=2)
            return x * x

        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported,
            "attempted to reorder a debugging function that can't actually be reordered",
        ):
            torch.compile(backend="eager", fullgraph=True)(f)(torch.ones(3))

    @torch._dynamo.config.patch(reorderable_logging_functions={logging.Logger.info})
    def test_dont_reorder_logger_method_unsupported_arg(self):
        def f(x):
            x = x + x
            logger.info("moo %s", [x.sum()])
            return x * x

        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported,
            "attempted to reorder a debugging function that can't actually be reordered",
        ):
            torch.compile(backend="eager", fullgraph=True)(f)(torch.ones(3))

    @torch._dynamo.config.patch(reorderable_logging_functions={warnings.warn})
    def test_reorder_warnings(self):
        import warnings

        def f(x):
            x1 = x + x
            warnings.warn("moo")
            x2 = x1 * x1
            warnings.warn(f"{x2}")
            x3 = x2 + x2
            return x3

        x = torch.ones(3, 3)
        opt_f = torch.compile(backend="eager", fullgraph=True)(f)
        with warnings.catch_warnings(record=True) as w:
            opt_out = opt_f(x)
            warning_messages = [str(i.message) for i in w]
            orig_out = f(x)

        self.assertTrue(same(orig_out, opt_out))
        self.assertIn("moo", warning_messages)

    @torch._dynamo.config.patch(reorderable_logging_functions={print})
    def test_reorder_print_graph_break(self):
        def f(x):
            x1 = x + x
            print(f"res: {x1}")
            x2 = x1 * x1
            torch._dynamo.graph_break()
            x3 = x2 + x2
            print(1, 2, 3)
            return x3

        x = torch.ones(3, 3)
        opt_f = torch.compile(backend="eager")(f)
        with patch("sys.stdout", new_callable=io.StringIO) as mock_stdout:
            opt_out = opt_f(x)
            printed_output = mock_stdout.getvalue().strip()
            orig_out = f(x)

        self.assertEqual(printed_output, f"res: {torch.ones(3, 3) * 2}\n1 2 3")
        self.assertTrue(same(orig_out, opt_out))

    def test_reorder_custom_log_fn(self):
        custom_logs = []

        def custom_log(s: str):
            torch._dynamo.graph_break()
            custom_logs.append(s)

        def f(x):
            custom_log("moo")
            x1 = x + x
            custom_log(f"{x1}")
            return x + x

        x = torch.ones(3, 3)
        counters.clear()
        with torch._dynamo.config.patch(reorderable_logging_functions={custom_log}):
            opt_f = torch.compile(backend="eager")(f)
            opt_f(x)

        self.assertEqual(sum(counters["graph_break"].values()), 1)
        self.assertEqual(custom_logs[0], "moo")
        self.assertEqual(custom_logs[1], f"{torch.ones(3, 3) * 2}")

    @torch._dynamo.config.patch(reorderable_logging_functions={print})
    def test_constant_mutation(self):
        def f(x):
            alist = [x]
            alist.append(x + 1)
            print(alist[-1])
            alist[0].sum().item()  # graph break
            res = alist.pop()
            print(alist[-1])
            res.sum().item()  # graph break
            return res

        inputs = (torch.tensor([1]),)
        counters.clear()
        opt_f = torch.compile(backend="eager")(f)
        with patch("sys.stdout", new_callable=io.StringIO) as mock_stdout:
            opt_out = opt_f(*inputs)
            printed_output = mock_stdout.getvalue().strip()
            orig_out = f(*inputs)

        self.assertEqual(printed_output, "tensor([2])\ntensor([1])")
        self.assertTrue(same(orig_out, opt_out))

        graph_break_key = counters["graph_break"].keys()
        self.assertEqual(len(graph_break_key), 1)
        self.assertExpectedInline(
            next(iter(graph_break_key)),
            """\
Unsupported Tensor.item() call with capture_scalar_outputs=False
  Explanation: Dynamo does not support tracing `Tensor.item()` with config.capture_scalar_outputs=False.
  Hint: Set `torch._dynamo.config.capture_scalar_outputs = True` or `export TORCHDYNAMO_CAPTURE_SCALAR_OUTPUTS=1` to include these operations in the captured graph.

  Developer debug context: call_method TensorVariable() item () {}

 For more details about this graph break, please visit: https://meta-pytorch.github.io/compile-graph-break-site/gb/gb0124.html""",
        )

    def test_reorder_print_data_dependent_fstring(self):
        """Print with data-dependent bool in f-string should graph break on print,
        but work when print is reorderable."""

        def f(x, mask):
            make_causal = bool((mask == 0).all())
            print(f"make_causal={make_causal}")
            return x + 1

        x = torch.randn(2, 3)
        mask = torch.zeros(2, 3)

        with self.assertRaisesRegex(
            torch._dynamo.exc.Unsupported,
            "Dynamo does not know how to trace builtin operator `print`",
        ):
            torch.compile(backend="eager", fullgraph=True)(f)(x, mask)

        with torch._dynamo.config.patch(
            reorderable_logging_functions={print}, capture_scalar_outputs=True
        ):
            opt_f = torch.compile(backend="eager", fullgraph=True)(f)
            with patch("sys.stdout", new_callable=io.StringIO) as mock_stdout:
                opt_out = opt_f(x, mask)
                printed_output = mock_stdout.getvalue().strip()

        self.assertTrue(same(opt_out, x + 1))
        self.assertEqual(printed_output, "make_causal=True")


if __name__ == "__main__":
    from torch._dynamo.test_case import run_tests

    run_tests()
