# Owner(s): ["module: onnx"]

import io
import warnings

import onnxruntime as ort

import torch
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)


class TestTorchscriptExporter(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_all_casts_non_bool_input_to_bool(self):
        class M(torch.nn.Module):
            def forward(self, a):
                return torch.all(a)

        for dtype in (torch.float32, torch.int64, torch.bool):
            inp = torch.tensor([1, 0], dtype=dtype)
            buf = io.BytesIO()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                torch.onnx.export(M(), (inp,), buf, opset_version=17, dynamo=False)
            sess = ort.InferenceSession(
                buf.getvalue(), providers=["CPUExecutionProvider"]
            )
            out = sess.run(None, {sess.get_inputs()[0].name: inp.numpy()})
            self.assertEqual(out[0].item(), bool(torch.all(inp)))


if __name__ == "__main__":
    run_tests()
