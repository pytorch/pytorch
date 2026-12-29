# Owner(s): ["module: optimizer"]

import itertools
import pickle

import torch
from torch.optim.swa_utils import (
    AveragedModel,
    get_ema_avg_fn,
    get_ema_multi_avg_fn,
    get_swa_multi_avg_fn,
    update_bn,
)
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
    onlyAccelerator,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)


class SWATestDNN(torch.nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.n_features = 100
        self.fc1 = torch.nn.Linear(input_features, self.n_features)
        self.bn = torch.nn.BatchNorm1d(self.n_features)

    def compute_preactivation(self, x):
        return self.fc1(x)

    def forward(self, x):
        x = self.fc1(x)
        x = self.bn(x)
        return x


class SWATestCNN(torch.nn.Module):
    def __init__(self, input_channels):
        super().__init__()
        self.n_features = 10
        self.conv1 = torch.nn.Conv2d(
            input_channels, self.n_features, kernel_size=3, padding=1
        )
        self.bn = torch.nn.BatchNorm2d(self.n_features, momentum=0.3)

    def compute_preactivation(self, x):
        return self.conv1(x)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn(x)
        return x


class TestSWAUtilsGeneric(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize("avg_fn", [get_ema_avg_fn, get_ema_multi_avg_fn])
    @parametrize("decay", [-0.1, 1.5, float("nan")])
    def test_ema_invalid_decay(self, avg_fn, decay):
        with self.assertRaisesRegex(ValueError, "Invalid decay value"):
            avg_fn(decay)

    def test_averaged_model_state_dict(self):
        dnn = torch.nn.Sequential(
            torch.nn.Conv2d(1, 5, kernel_size=3), torch.nn.Linear(5, 10)
        )
        averaged_dnn = AveragedModel(dnn)
        averaged_dnn2 = AveragedModel(dnn)
        n_updates = 10
        for _ in range(n_updates):
            for p in dnn.parameters():
                p.detach().add_(torch.randn_like(p))
            averaged_dnn.update_parameters(dnn)
        averaged_dnn2.load_state_dict(averaged_dnn.state_dict())
        for p_swa, p_swa2 in zip(averaged_dnn.parameters(), averaged_dnn2.parameters()):
            self.assertEqual(p_swa, p_swa2)
        self.assertTrue(averaged_dnn.n_averaged == averaged_dnn2.n_averaged)

    def test_averaged_model_default_avg_fn_picklable(self):
        dnn = torch.nn.Sequential(
            torch.nn.Conv2d(1, 5, kernel_size=3),
            torch.nn.BatchNorm2d(5),
            torch.nn.Linear(5, 5),
        )
        averaged_dnn = AveragedModel(dnn)
        pickle.dumps(averaged_dnn)

    @parametrize("use_multi_avg_fn", [True, False])
    @parametrize("use_buffers", [True, False])
    def test_averaged_model_exponential(self, use_multi_avg_fn, use_buffers):
        dnn = torch.nn.Sequential(
            torch.nn.Conv2d(1, 5, kernel_size=3),
            torch.nn.BatchNorm2d(5, momentum=0.3),
            torch.nn.Linear(5, 10),
        )
        decay = 0.9

        if use_multi_avg_fn:
            averaged_dnn = AveragedModel(
                dnn, multi_avg_fn=get_ema_multi_avg_fn(decay), use_buffers=use_buffers
            )
        else:

            def avg_fn(p_avg, p, n_avg):
                return decay * p_avg + (1 - decay) * p

            averaged_dnn = AveragedModel(dnn, avg_fn=avg_fn, use_buffers=use_buffers)

        if use_buffers:
            dnn_params = list(itertools.chain(dnn.parameters(), dnn.buffers()))
        else:
            dnn_params = list(dnn.parameters())

        averaged_params = [
            torch.zeros_like(param)
            for param in dnn_params
            if param.size() != torch.Size([])
        ]

        n_updates = 10
        for i in range(n_updates):
            updated_averaged_params = []
            for p, p_avg in zip(dnn_params, averaged_params):
                if p.size() == torch.Size([]):
                    continue
                p.detach().add_(torch.randn_like(p))
                if i == 0:
                    updated_averaged_params.append(p.clone())
                else:
                    updated_averaged_params.append(
                        (p_avg * decay + p * (1 - decay)).clone()
                    )
            averaged_dnn.update_parameters(dnn)
            averaged_params = updated_averaged_params

        if use_buffers:
            for p_avg, p_swa in zip(
                averaged_params,
                itertools.chain(
                    averaged_dnn.module.parameters(), averaged_dnn.module.buffers()
                ),
            ):
                self.assertEqual(p_avg, p_swa)
        else:
            for p_avg, p_swa in zip(averaged_params, averaged_dnn.parameters()):
                self.assertEqual(p_avg, p_swa)
            for b_avg, b_swa in zip(dnn.buffers(), averaged_dnn.module.buffers()):
                self.assertEqual(b_avg, b_swa)

    def test_bn_update_eval_momentum(self):
        objects = 100
        input_channels = 3
        height, width = 5, 5
        x = torch.rand(objects, input_channels, height, width)
        ds_x = torch.utils.data.TensorDataset(x)
        dl_x = torch.utils.data.DataLoader(ds_x, batch_size=5, shuffle=True)
        cnn = SWATestCNN(input_channels=input_channels)
        cnn.eval()
        update_bn(dl_x, cnn)
        self.assertFalse(cnn.training)

        self.assertEqual(cnn.bn.momentum, 0.3)

    def test_bn_update_restores_submodule_modes(self):
        # Submodules in eval mode stay in eval mode
        x = torch.rand(20, 4)
        dl_x = torch.utils.data.DataLoader(x, batch_size=5)
        model = torch.nn.Sequential(
            torch.nn.Linear(4, 4),
            torch.nn.BatchNorm1d(4),
            torch.nn.Dropout(0.5),
            torch.nn.BatchNorm1d(4),
        )
        model.train()
        model[2].eval()
        model[3].eval()
        update_bn(dl_x, model)
        self.assertEqual(
            [m.training for m in model.modules()], [True, True, True, False, False]
        )

    def test_bn_update_calls_overridden_train(self):
        # A module that overrides train() gets train(False) called on it
        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.bn = torch.nn.BatchNorm1d(4)
                self.modes = []

            def forward(self, x):
                return self.bn(x)

            def train(self, mode=True):
                self.modes.append(mode)
                return super().train(mode)

        dl_x = torch.utils.data.DataLoader(torch.rand(20, 4), batch_size=5)
        model = torch.nn.Sequential(Net())
        model.train()
        model[0].eval()
        model[0].modes.clear()
        update_bn(dl_x, model)
        self.assertFalse(model[0].modes[-1])
        self.assertFalse(model[0].training)
        self.assertTrue(model.training)

    def test_bn_update_restores_shared_submodule_mode(self):
        # A module with two parents keeps its own mode
        dl_x = torch.utils.data.DataLoader(torch.rand(20, 4), batch_size=5)
        shared = torch.nn.Dropout()
        a = torch.nn.Sequential(shared)
        b = torch.nn.Sequential(shared)
        model = torch.nn.Sequential(torch.nn.BatchNorm1d(4), a, b)
        model.train()
        b.eval()
        shared.train()
        update_bn(dl_x, model)
        self.assertFalse(b.training)
        self.assertTrue(shared.training)

    def test_bn_update_submodule_created_in_forward(self):
        # A module created in forward() takes its parent's mode
        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.bn = torch.nn.BatchNorm1d(4)

            def forward(self, x):
                if not hasattr(self, "head"):
                    self.head = torch.nn.Linear(4, 4)
                return self.head(self.bn(x))

        dl_x = torch.utils.data.DataLoader(torch.rand(20, 4), batch_size=5)
        model = Net()
        model.eval()
        update_bn(dl_x, model)
        self.assertFalse(model.training)
        self.assertFalse(model.head.training)

    def test_bn_update_restores_train_submodule_in_eval_model(self):
        # Dropout left in train mode in an eval model (MC dropout) stays on
        dl_x = torch.utils.data.DataLoader(torch.rand(20, 4), batch_size=5)
        model = torch.nn.Sequential(torch.nn.BatchNorm1d(4), torch.nn.Dropout())
        model.eval()
        model[1].train()
        update_bn(dl_x, model)
        self.assertEqual([m.training for m in model.modules()], [False, False, True])


instantiate_parametrized_tests(TestSWAUtilsGeneric)


class TestSWAUtils(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def _test_averaged_model(self, net_device, swa_device, ema):
        net_device = torch.device(net_device)
        swa_device = torch.device(swa_device)
        dnn = torch.nn.Sequential(
            torch.nn.Conv2d(1, 5, kernel_size=3),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size=2),
            torch.nn.BatchNorm2d(5, momentum=0.3),
            torch.nn.Conv2d(5, 2, kernel_size=3),
            torch.nn.ReLU(),
            torch.nn.Linear(5, 5),
            torch.nn.ReLU(),
            torch.nn.Linear(5, 10),
        ).to(net_device)

        averaged_params, averaged_dnn = self._run_averaged_steps(dnn, swa_device, ema)

        for p_avg, p_swa in zip(averaged_params, averaged_dnn.parameters()):
            self.assertEqual(p_avg, p_swa)
            # Check that AveragedModel is on the correct device
            self.assertTrue(p_swa.device == swa_device)
            self.assertTrue(p_avg.device == net_device)
        self.assertTrue(averaged_dnn.n_averaged.device == swa_device)

    def _run_averaged_steps(self, dnn, swa_device, ema):
        ema_decay = 0.999
        if ema:
            averaged_dnn = AveragedModel(
                dnn, device=swa_device, multi_avg_fn=get_ema_multi_avg_fn(ema_decay)
            )
        else:
            averaged_dnn = AveragedModel(
                dnn, device=swa_device, multi_avg_fn=get_swa_multi_avg_fn()
            )

        averaged_params = [torch.zeros_like(param) for param in dnn.parameters()]

        n_updates = 10
        for i in range(n_updates):
            for p, p_avg in zip(dnn.parameters(), averaged_params):
                p.detach().add_(torch.randn_like(p))
                if ema:
                    p_avg += (
                        p.detach()
                        * ema_decay ** (n_updates - i - 1)
                        * ((1 - ema_decay) if i > 0 else 1.0)
                    )
                else:
                    p_avg += p.detach() / n_updates
            averaged_dnn.update_parameters(dnn)

        return averaged_params, averaged_dnn

    @parametrize("ema", [True, False])
    def test_averaged_model_same_device(self, device, ema):
        self._test_averaged_model(device, device, ema)

    @onlyAccelerator
    @parametrize("ema", [True, False])
    def test_averaged_model_cross_device(self, device, ema):
        cpu = torch.device("cpu")
        self._test_averaged_model(device, cpu, ema)
        self._test_averaged_model(cpu, device, ema)

    @onlyAccelerator
    @parametrize("ema", [True, False])
    def test_averaged_model_mixed_device(self, device, ema):
        dnn = torch.nn.Sequential(
            torch.nn.Conv2d(1, 5, kernel_size=3), torch.nn.Linear(5, 10)
        )
        dnn[0].to(device)
        dnn[1].cpu()

        averaged_params, averaged_dnn = self._run_averaged_steps(dnn, None, ema)

        for p_avg, p_swa in zip(averaged_params, averaged_dnn.parameters()):
            self.assertEqual(p_avg, p_swa)
            # Check that AveragedModel is on the correct device
            self.assertTrue(p_avg.device == p_swa.device)

    @dtypes(torch.float64, torch.complex128)
    def test_swa_multi_avg_fn_double_precision(self, device, dtype):
        delta = 2.0**-25
        first_real = torch.tensor([0.0, 1.0], device=device, dtype=torch.float64)
        last_real = torch.tensor(
            [1.0, -2.0 + delta], device=device, dtype=torch.float64
        )
        expected_real = torch.tensor(
            [1.0 / 3, delta / 3], device=device, dtype=torch.float64
        )
        if dtype == torch.complex128:
            first = torch.complex(first_real, first_real)
            last = torch.complex(last_real, last_real)
            expected = torch.complex(expected_real, expected_real)
        else:
            first = first_real
            last = last_real
            expected = expected_real

        swa_fn = get_swa_multi_avg_fn()
        for count in [
            2,
            torch.tensor(2, dtype=torch.int64, device=device),
            torch.tensor(2, dtype=torch.int32, device=device),
            torch.tensor(2.0, dtype=torch.float32, device=device),
        ]:
            avg = first.clone()
            swa_fn([avg], [last], count)
            self.assertEqual(avg, expected, atol=1e-15, rtol=1e-14)

        avg_f32 = torch.tensor([0.0, 1.0], device=device, dtype=torch.float32)
        cur_f32 = torch.tensor([1.0, -2.0 + delta], device=device, dtype=torch.float32)
        avg_dp = first.clone()
        swa_fn(
            [avg_f32, avg_dp],
            [cur_f32, last],
            torch.tensor(2, dtype=torch.int64, device=device),
        )
        self.assertEqual(avg_dp, expected, atol=1e-15, rtol=1e-14)

        for multi_avg_fn in [None, get_swa_multi_avg_fn()]:
            model = torch.nn.Linear(2, 1, bias=False, dtype=dtype, device=device)
            averaged = AveragedModel(model, multi_avg_fn=multi_avg_fn)
            for row in [first, first, last]:
                with torch.no_grad():
                    model.weight.copy_(row.unsqueeze(0))
                averaged.update_parameters(model)
            self.assertEqual(averaged.module.weight[0], expected, atol=1e-15, rtol=1e-14)

    @dtypes(torch.float32, torch.float64)
    def test_swa_multi_avg_fn_ignores_low_default_dtype(self, device, dtype):
        orig_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float16)
            swa_fn = get_swa_multi_avg_fn()
            first = torch.tensor([0.0, 1.0], device=device, dtype=dtype)
            last = torch.tensor([1.0, 3.0], device=device, dtype=dtype)
            atol, rtol = (1e-15, 1e-14) if dtype == torch.float64 else (1e-7, 1e-6)
            for count in [2, 65535]:
                avg_int = first.clone()
                avg_tensor = first.clone()
                swa_fn([avg_int], [last], count)
                swa_fn(
                    [avg_tensor],
                    [last],
                    torch.tensor(count, dtype=torch.int64, device=device),
                )
                self.assertTrue(torch.isfinite(avg_tensor).all())
                self.assertEqual(avg_tensor, avg_int, atol=atol, rtol=rtol)
        finally:
            torch.set_default_dtype(orig_dtype)

    def _test_update_bn(self, dnn, dl_x, dl_xy, device):
        preactivation_sum = torch.zeros(dnn.n_features, device=device)
        preactivation_squared_sum = torch.zeros(dnn.n_features, device=device)
        total_num = 0
        for x in dl_x:
            x = x[0].to(device)

            dnn.forward(x)
            preactivations = dnn.compute_preactivation(x)
            if len(preactivations.shape) == 4:
                preactivations = preactivations.transpose(1, 3)
            preactivations = preactivations.contiguous().view(-1, dnn.n_features)
            total_num += preactivations.shape[0]

            preactivation_sum += torch.sum(preactivations, dim=0)
            preactivation_squared_sum += torch.sum(preactivations**2, dim=0)

        preactivation_mean = preactivation_sum / total_num
        preactivation_var = preactivation_squared_sum / total_num
        preactivation_var = preactivation_var - preactivation_mean**2

        update_bn(dl_xy, dnn, device=device)
        self.assertEqual(preactivation_mean, dnn.bn.running_mean)
        self.assertEqual(preactivation_var, dnn.bn.running_var, atol=1e-1, rtol=0)

        def _reset_bn(module):
            if issubclass(module.__class__, torch.nn.modules.batchnorm._BatchNorm):
                module.running_mean = torch.zeros_like(module.running_mean)
                module.running_var = torch.ones_like(module.running_var)

        # reset batch norm and run update_bn again
        dnn.apply(_reset_bn)
        update_bn(dl_xy, dnn, device=device)
        self.assertEqual(preactivation_mean, dnn.bn.running_mean)
        self.assertEqual(preactivation_var, dnn.bn.running_var, atol=1e-1, rtol=0)
        # using the dl_x loader instead of dl_xy
        dnn.apply(_reset_bn)
        update_bn(dl_x, dnn, device=device)
        self.assertEqual(preactivation_mean, dnn.bn.running_mean)
        self.assertEqual(preactivation_var, dnn.bn.running_var, atol=1e-1, rtol=0)

    def test_update_bn_dnn(self, device):
        # Test update_bn for a fully-connected network with BatchNorm1d
        objects, input_features = 100, 5
        x = torch.rand(objects, input_features)
        y = torch.rand(objects)
        ds_x = torch.utils.data.TensorDataset(x)
        ds_xy = torch.utils.data.TensorDataset(x, y)
        dl_x = torch.utils.data.DataLoader(ds_x, batch_size=5, shuffle=True)
        dl_xy = torch.utils.data.DataLoader(ds_xy, batch_size=5, shuffle=True)
        dnn = SWATestDNN(input_features=input_features).to(device)
        dnn.train()
        self._test_update_bn(dnn, dl_x, dl_xy, device)
        self.assertTrue(dnn.training)

    def test_update_bn_cnn(self, device):
        # Test update_bn for convolutional network and BatchNorm2d
        objects = 100
        input_channels = 3
        height, width = 5, 5
        x = torch.rand(objects, input_channels, height, width)
        y = torch.rand(objects)
        ds_x = torch.utils.data.TensorDataset(x)
        ds_xy = torch.utils.data.TensorDataset(x, y)
        dl_x = torch.utils.data.DataLoader(ds_x, batch_size=5, shuffle=True)
        dl_xy = torch.utils.data.DataLoader(ds_xy, batch_size=5, shuffle=True)
        cnn = SWATestCNN(input_channels=input_channels).to(device)
        cnn.train()
        self._test_update_bn(cnn, dl_x, dl_xy, device)
        self.assertTrue(cnn.training)


instantiate_device_type_tests(TestSWAUtils, globals(), allow_mps=True)


if __name__ == "__main__":
    run_tests()
