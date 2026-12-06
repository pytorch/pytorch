"""python -m torch.vm.examples [--out FILE] [--jobs N] [NAME ...]: runs the examples, each in a process of its
own (one compiled function per process), N at a time (default 2), and writes what they print, in the order of
RUNS, to FILE (default: standard output). With names, only those examples.

The text this writes for a release is recorded as OUTPUT.txt beside this file; check_claims compares a fresh
one with it. Lines that begin with "~" are timings of the machine and are not compared.
"""

import concurrent.futures
import os
import subprocess
import sys


__all__: list[str] = []


def _modes(name, *modes):
    return [(name, *m.split()) for m in modes] if modes else [(name,)]


RUNS = [
    *_modes("inventory"),
    *_modes("diagnose"),
    *_modes("effects", "default", "effects", "order", "take_write"),
    *_modes("constructs", "with_no_grad", "with_no_grad grad", "with_own_manager", "decorator_no_grad", "with_autocast_off",
            "sliced_modulelist", "contextvar_set", "forward_hook", "print_between", "item", "item_split", "branch", "subscript_store",
            "list_handed_out", "dataclass_dropped", "dataclass_returned", "dict_dropped", "import_inside", "kwargs_call"),
    *_modes("loop_frames", "for_in_frame", "while_in_frame", "own_frame"),
    *_modes("steps_per_region", "1", "4", "12"),
    *_modes("rows_running", "mask", "count", "sliced"),
    *_modes("library_greedy", "mask", "buckets", "stock", "kernels masked", "kernels read", "gpt2"),
    *_modes("entry_cost", "4", "16", "64", "16 after_other_shape"),
    *_modes("schedule", "one_round", "five_rounds", "stock"),
    *_modes("two_programs"),
    *_modes("profiler"),
    *_modes("rows", "literal", "store", "iadd", "with_block"),
    *_modes("reasons", "tensor_attr", "out_range", "nonzero", "mask_index", "stand_in", "tolist", "autograd_function", "changing_int",
            "changing_size", "float_compared", "global_read", "function_mode", "backward"),
    *_modes("variants_keys", "layers", "keys", "sizes"),
    *_modes("pure_calls", "plain", "pure"),
    *_modes("fast_vs_default", "default", "fast", "inductor"),
    *_modes("block_pass"),
    *_modes("pass_helpers"),
    *_modes("pass_shared", "plain", "const", "example"),
    *_modes("guards", "held", "never", "aligned", "intermediate"),
    *_modes("unwritten", "read", "write", "data", "swap", "bump", "data_ptr", "poke"),
    *_modes("swap", "right", "wrong"),
    *_modes("checked_swap", "plain", "checked", "before_write"),
    *_modes("trial", "right", "wrong", "unseen", "bound", "judge"),
    *_modes("check", "sound", "stale_weight", "hook"),
    *_modes("lower_bind"),
    *_modes("segments"),
    *_modes("cfg_pass", "look", "blocks", "across"),
    *_modes("merge_across_limits", "object_arg", "readback", "inductor"),
    *_modes("skip_elide", "plain", "skip", "elide"),
    *_modes("rewrite_stores", "original", "rewritten", "probes"),
    *_modes("rewrites", "lru_cache before", "lru_cache after", "own_list before"),
    *_modes("append_list", "lost", "raises", "ok_literal", "ok_loop", "lost stock"),
    *_modes("unseen_code", "branch", "vmap"),
    *_modes("timeline", "original", "rewritten"),
    *_modes("autograd_stages"),
    *_modes("training", "written", "split", "grads", "split_fast", "autograd_grad", "manual", "manual_fast"),
    *_modes("opaque", "fsdp_wrapped", "fsdp_plain"),
    *_modes("hinted", "diagnose", "stores"),
    *_modes("profile", "default", "move", "kernels"),
    *_modes("library_decode", "recipe", "plain_lm", "cache_attention", "skinny_linear", "attention_step", "layer_products",
            "pair_products", "counters", "one_cuda_graph"),
    *_modes("library_catalog", "page", "as_written", "convolution_inference", "decode_step", "greedy_decode", "kernels", "suggest",
            "numbers", "host"),
    *_modes("kit"),
]  # fmt: skip


def _environment():
    """The children find this package the way this process did: the directory that holds its top package is put
    in front of PYTHONPATH (for an installed torch that is site-packages itself)."""
    top = sys.modules[__package__.split(".")[0]]
    root = os.path.dirname(os.path.abspath(next(iter(top.__path__))))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (root, env.get("PYTHONPATH")) if p)
    return env


def run_one(run, env, timeout=900):
    name, *args = run
    head = f"=== {' '.join(run)}\n"
    try:
        done = subprocess.run(
            [sys.executable, "-m", f"{__package__}.{name}", *args],
            capture_output=True,
            text=True,
            env=env,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return head + f"!! no end after {timeout} s\n"
    text = head + done.stdout
    if text and not text.endswith("\n"):
        text += "\n"
    if done.returncode not in (0,):
        last = [line for line in done.stderr.splitlines() if line.strip()][-3:]
        text += f"!! exit {done.returncode}\n" + "".join(
            f"!! {line}\n" for line in last
        )
    return text


def run_all(names=(), jobs=2):
    runs = [r for r in RUNS if not names or r[0] in names]
    env = _environment()
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        return "".join(pool.map(lambda r: run_one(r, env), runs))


def main(argv):
    out, jobs, names = None, int(os.environ.get("TORCH_VM_EXAMPLES_JOBS", "2")), []
    it = iter(argv)
    for a in it:
        if a == "--out":
            out = next(it)
        elif a == "--jobs":
            jobs = int(next(it))
        else:
            names.append(a)
    text = run_all(names, jobs)
    if out is None:
        sys.stdout.write(text)
    else:
        with open(out, "w") as f:
            f.write(text)
        print(
            f"{text.count('=== ')} runs written to {out}; {text.count('!! ')} lines of failures"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
