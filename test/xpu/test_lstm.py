# Owner(s): ["module: intel"]

import torch
from torch.testing._internal.common_device_type import (
    dtypes,
    dtypesIfXPU,
    instantiate_device_type_tests,
    tol,
    toleranceOverride,
)
from torch.testing._internal.common_nn import NNTestCase
from torch.testing._internal.common_utils import run_tests


class TestLstmXpu(NNTestCase):
    def _test_lstm(
        self,
        device,
        dtype,
        input_size,
        hidden_size,
        num_layers,
        bidirectional,
        batch_first,
    ):
        batch = 2
        seq_len = 10
        num_directions = 2 if bidirectional else 1

        lstm = (
            torch.nn.LSTM(
                input_size,
                hidden_size,
                num_layers=num_layers,
                bidirectional=bidirectional,
                batch_first=batch_first,
            )
            .to(device, dtype)
            .eval()
        )

        if batch_first:
            x = torch.randn(batch, seq_len, input_size, device=device, dtype=dtype)
        else:
            x = torch.randn(seq_len, batch, input_size, device=device, dtype=dtype)

        h0 = torch.randn(
            num_layers * num_directions,
            batch,
            hidden_size,
            device=device,
            dtype=dtype,
        )
        c0 = torch.randn(
            num_layers * num_directions,
            batch,
            hidden_size,
            device=device,
            dtype=dtype,
        )

        with torch.no_grad():
            out, (hn, cn) = lstm(x, (h0, c0))

        expected_out_dim = (
            (batch, seq_len, hidden_size * num_directions)
            if batch_first
            else (seq_len, batch, hidden_size * num_directions)
        )
        self.assertEqual(out.shape, expected_out_dim)
        self.assertEqual(hn.shape, (num_layers * num_directions, batch, hidden_size))
        self.assertEqual(cn.shape, (num_layers * num_directions, batch, hidden_size))

        self.assertFalse(out.isnan().any())
        self.assertFalse(hn.isnan().any())
        self.assertFalse(cn.isnan().any())

    @dtypesIfXPU(torch.float32, torch.float16, torch.bfloat16)
    @dtypes(torch.float32, torch.bfloat16)
    def test_lstm_basic(self, device, dtype):
        self._test_lstm(device, dtype, 64, 32, 1, False, True)

    @dtypesIfXPU(torch.float32, torch.float16, torch.bfloat16)
    @dtypes(torch.float32, torch.bfloat16)
    def test_lstm_bidirectional(self, device, dtype):
        self._test_lstm(device, dtype, 64, 32, 1, True, True)

    @dtypesIfXPU(torch.float32, torch.float16, torch.bfloat16)
    @dtypes(torch.float32, torch.bfloat16)
    def test_lstm_multilayer(self, device, dtype):
        self._test_lstm(device, dtype, 64, 32, 2, False, True)

    @dtypesIfXPU(torch.float32, torch.float16, torch.bfloat16)
    @dtypes(torch.float32, torch.bfloat16)
    def test_lstm_multilayer_bidirectional(self, device, dtype):
        self._test_lstm(device, dtype, 64, 32, 2, True, True)

    @dtypesIfXPU(torch.float32, torch.float16, torch.bfloat16)
    @dtypes(torch.float32, torch.bfloat16)
    def test_lstm_batch_first_false(self, device, dtype):
        self._test_lstm(device, dtype, 64, 32, 1, False, False)

    @dtypesIfXPU(torch.float32, torch.float16, torch.bfloat16)
    @dtypes(torch.float32, torch.bfloat16)
    def test_lstm_large_hidden(self, device, dtype):
        self._test_lstm(device, dtype, 2048, 2048, 2, True, False)

    def test_lstm_deterministic(self, device):
        lstm = torch.nn.LSTM(64, 32, 1, bidirectional=True).to(device).eval()
        x = torch.randn(10, 2, 64, device=device)

        with torch.no_grad():
            out1, _ = lstm(x)

        torch.use_deterministic_algorithms(True)
        try:
            with torch.no_grad():
                out2, _ = lstm(x)
            self.assertEqual(out1, out2)
        finally:
            torch.use_deterministic_algorithms(False)

    @dtypes(torch.float32, torch.half)
    def test_lstm_cow_input(self, device, dtype):
        lstm = torch.nn.LSTM(16, 16).to(device, dtype).eval()
        x = torch.randn(5, 2, 16, device=device, dtype=dtype)
        h0 = torch.randn(1, 2, 16, device=device, dtype=dtype)
        c0 = torch.randn(1, 2, 16, device=device, dtype=dtype)
        xc = torch._lazy_clone(x)
        xc_copy = xc.clone()

        # In lstm_onednn_xpu, h0, c0, and weights are concatenated into
        # contiguous buffers before oneDNN sees them, so only xc directly exercises
        # the binding changed for input arguments.
        with torch.no_grad():
            torch.ops.aten.lstm.input(
                xc, [h0, c0], lstm.all_weights[0], True, 1, 0.0, False, False, False
            )

        self.assertTrue(torch._C._is_cow_tensor(xc))
        self.assertEqual(xc, xc_copy)

    @toleranceOverride({torch.half: tol(atol=1e-3, rtol=1e-3)})
    @dtypes(torch.float32, torch.half)
    def test_lstm_train_mode_no_grad(self, device, dtype):
        lstm = torch.nn.LSTM(4, 4).to(device, dtype)
        self.assertTrue(lstm.training)
        x = torch.randn(3, 2, 4, device=device, dtype=dtype)
        with torch.no_grad():
            out, (hn, cn) = lstm(x)
            packed = torch.nn.utils.rnn.pack_padded_sequence(x, [3, 3])
            pout, _ = lstm(packed)
        lstm.eval()
        with torch.no_grad():
            ref, (rhn, rcn) = lstm(x)
        self.assertEqual(out, ref)
        self.assertEqual(hn, rhn)
        self.assertEqual(cn, rcn)
        self.assertEqual(pout.data, ref.flatten(0, 1))


instantiate_device_type_tests(TestLstmXpu, globals(), only_for="xpu", allow_xpu=True)

if __name__ == "__main__":
    run_tests()
