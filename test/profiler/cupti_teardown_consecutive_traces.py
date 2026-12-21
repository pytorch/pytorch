import json

import torch
from torch.autograd import DeviceType
from torch.profiler import profile, ProfilerActivity, schedule


ACTIVITIES = [ProfilerActivity.CPU, ProfilerActivity.CUDA]


def run_gpu_payload() -> None:
    x = torch.randn(10, 10).to("cuda")
    y = torch.randn(10, 10).to("cuda")
    torch.mm(x, y) + y


def count_gpu_events(prof: profile) -> int:
    return sum(event.device_type == DeviceType.CUDA for event in prof.events())


if __name__ == "__main__":
    run_gpu_payload()

    # No CUDA call separates consecutive traces, so the previous trace's CUPTI
    # teardown is still pending when the next one starts.
    single: list[int] = []

    for _ in range(4):
        with profile(activities=ACTIVITIES) as prof:
            run_gpu_payload()

        single.append(count_gpu_events(prof))

    scheduled: list[int] = []

    with profile(
        activities=ACTIVITIES,
        schedule=schedule(wait=0, warmup=1, active=2, repeat=3),
        on_trace_ready=lambda p: scheduled.append(count_gpu_events(p)),
    ) as prof:
        for _ in range(9):
            run_gpu_payload()
            prof.step()

    print(json.dumps({"single": single, "scheduled": scheduled}), flush=True)
