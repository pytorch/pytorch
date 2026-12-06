"""The kit: python -m torch.vm kit NAME writes a kernel of your own as four files that run as generated.

Run on the CPU. It writes the kit of a kernel called `scale` into a temporary directory, then runs the files as
a user would: the test (the pass on a hand-built graph through the fallback, the refusing side; the accelerator
case is skipped without a CUDA device), the trial (the pass tried on a region of a small function, RIGHT, kept),
and the trial again after THE EXPRESSION of the fallback was edited to another value (the pass's check leaves
the kernel out, and the trial says so and keeps nothing).
"""

import os
import subprocess
import sys
import tempfile

import torch


__all__: list[str] = []


if __name__ == "__main__":
    from torch.vm import library

    top = os.path.dirname(os.path.dirname(os.path.abspath(torch.__file__)))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (top, env.get("PYTHONPATH")) if p)

    def run(directory, *argv):
        return subprocess.run(
            [sys.executable, *argv],
            capture_output=True,
            text=True,
            cwd=directory,
            env=env,
        )

    with tempfile.TemporaryDirectory() as directory:
        paths = library.kit("scale", directory)
        print(f"written: {', '.join(os.path.basename(p) for p in paths)}")
        try:
            library.kit("scale", directory)
        except FileExistsError:
            print("a second kit of the same name: FileExistsError, nothing overwritten")
        test = run(directory, "scale_test.py")
        said = [
            line
            for line in test.stderr.splitlines()
            if line.startswith(("Ran ", "OK", "FAILED"))
        ]
        print(f"python scale_test.py: {said[0].split(' in ')[0]}; {said[-1]}")
        trial = run(directory, "scale_trial.py")
        for line in trial.stdout.splitlines():
            if line.lstrip().startswith(
                ("candidate [", "RIGHT", "WRONG", "KEPT", "NOT ")
            ):
                print(f"python scale_trial.py: {line.strip()}")
        kernel = os.path.join(directory, "scale_kernel.py")
        with open(kernel) as f:
            text = f.read()
        was = "return x * a + b  # THE EXPRESSION, as the fallback"
        with open(kernel, "w") as f:
            f.write(
                text.replace(was, "return x * a - b  # THE EXPRESSION, as the fallback")
            )
        print(
            f"THE EXPRESSION of the fallback edited to x * a - b: {text.count(was)} place"
        )
        trial = run(directory, "scale_trial.py")
        for line in trial.stdout.splitlines():
            if line.lstrip().startswith(("candidate [", "pass:", "KEPT", "NOT ")):
                print(f"python scale_trial.py: {line.strip()}")
