"""The profile: TORCH_VM_PROF=PATH in the environment of whatever starts a program, and nothing else. This
example starts a program in a process of its own with the variable set and prints what the report at PATH says:
its second line (`NEXT: the largest cost -> the move`), the counts of its part 1 and, for a second report at the
same path, part 6.

Run on the CPU with one argument:
    default   `effects default` (a model whose head stores its grid on itself, called 60 times) under the profile
    move      the same, then `effects effects` (the stores pass in front: the move NEXT names) at the same path
    kernels   a step that is one region (a matrix product and four small operators, called 60 times): first the
              report as it is, whose NEXT names what the region's entry costs the host, from the executor's clock;
              then the same start with TORCH_VM_PROF_KERNELS=3 at the same path, whose NEXT names the region's
              largest kernel by its time inside the step, and whose part 6 compares the two
    step      the program `kernels` starts (it prints nothing)
Lines that begin with "~" hold times of the machine.
"""

import os
import subprocess
import sys
import tempfile


__all__: list[str] = []


def _run(module, mode, path, **variables):
    """Starts `MODULE MODE` with the profile on and returns the lines of the report it leaves."""
    command = [sys.executable, "-m", f"{__package__}.{module}", mode]
    env = dict(os.environ, TORCH_VM_PROF=path, **variables)
    done = subprocess.run(command, env=env, capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(
            f"{module} {mode} ended with {done.returncode}: {done.stderr[-400:]}"
        )
    with open(path) as f:
        return f.read().splitlines()


def _step():
    """One region: `torch.mm` of two 512 x 512 matrices is its largest kernel on any machine."""
    import torch

    vm = torch.vm
    torch.manual_seed(0)
    torch.set_num_threads(1)
    w = torch.randn(512, 512)

    def product(x):
        y = torch.mm(x, w)
        return (y.sin() * 0.5 + x).tanh().sum(1)

    g = vm(product)
    x = torch.randn(512, 512)
    with torch.no_grad():
        for _ in range(60):
            g(x)


def _timed(line):
    """A line of the report as this example prints it: with "~" in front where it holds a time."""
    return ("~ " if " us" in line else "") + line.strip()


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "default"
    if which == "step":
        _step()
        sys.exit(0)
    runs = {
        "default": [("effects", "default", {})],
        "move": [("effects", "default", {}), ("effects", "effects", {})],
        "kernels": [("profile", "step", {}), ("profile", "step", {"TORCH_VM_PROF_KERNELS": "3"})],
    }[which]  # fmt: skip
    with tempfile.TemporaryDirectory(prefix="torch_vm_profile_") as d:
        path = os.path.join(d, "prof.md")
        for module, mode, variables in runs:
            report = _run(module, mode, path, **variables)
            asked = "".join(f" and {k}={v}" for k, v in variables.items())
            print(
                f"{module} {mode} under TORCH_VM_PROF{asked}: files {sorted(os.listdir(d))}"
            )
            # (The second line whole: a line the report broke goes on with three spaces.)
            more = [x.strip() for x in report[2:4] if x.startswith("   ")]
            print(_timed(" ".join([report[1], *more])))
            for at, line in enumerate(report):
                if line.startswith("## 7."):
                    break
                if line.startswith(
                    (
                        "## 1.",
                        "per call:",
                        "operators per call:",
                        "host time inside regions:",
                        "   host: ",
                    )
                ):
                    print(_timed(line))
                elif line.startswith("   kernels ("):
                    # What the times are, then the kernels by name: the largest first.
                    head, _, rest = line.partition("): ")
                    more = report[at + 1] if report[at + 1].startswith("   ") else ""
                    # (A kernel reads "NAME TIME us SHARE% in N launches".)
                    first = (
                        (rest + more).split("; ")[0].split(" us ")[0].rsplit(" ", 1)[0]
                    )
                    print(
                        f"kernels ({head[12:].split(';')[0]}; {head.split('; ')[1]}), the largest first: {first.strip()}"
                    )
                    print(_timed(line))
            counted = next(
                line for line in report if line.startswith("operators as written:")
            )
            print(counted)
            at = next(i for i, line in enumerate(report) if line.startswith("## 6."))
            if "none at this path" in report[at]:
                print(report[at])
                continue
            print("## 6. Against the report before, at the same path")
            part = []
            for line in report[at + 1 :]:
                if line.startswith("## "):
                    break
                # (A line the report broke goes on with three spaces.)
                if line.startswith("   ") and part:
                    part[-1] += " " + line.strip()
                else:
                    part.append(line)
            for line in part:
                times = [part for part in line.split("; ") if " us" in part]
                counts = [part for part in line.split("; ") if " us" not in part]
                if times:
                    print("~ " + "; ".join(times).strip())
                if counts:
                    print("; ".join(counts).strip())
