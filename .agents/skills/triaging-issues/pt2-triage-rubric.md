# PT2 Triage Rubric

This rubric guides labeling decisions for PT2 oncall triage.

**Every `oncall: pt2` issue MUST have at least one `module:` label.** The PT2 queue is too broad without one — the team needs to know which component is affected. Use the sections below to determine the right module label(s).

## 1. Component Isolation - Be Precise, Don't Over-Tag

### Dynamo vs Dynamic Shapes

| Signal | Label |
|--------|-------|
| `dynamic=False` fixes it | `module: dynamic shapes` only |
| Graph breaks, bytecode errors | `module: dynamo` |
| Guard failures, SymInt issues | `module: dynamic shapes` |
| Data-dependent operations (.item(), etc.) | `module: dynamic shapes` |

**Don't just slap `module: dynamo` on every torch.compile issue.**

---

## 2. Backend Isolation for Correctness Issues

When component isn't clear from the issue body:

1. **Check comments first** - often contains debugging info
2. **Look for information with backends:**
| Result | Label |
|--------|-------|
| Fails on `aot_eager`, not `eager` | `module: pt2-dispatcher` |
| Fails on `inductor`, not `aot_eager` | `module: inductor` |
| Fails during tracing (before backend) | `module: dynamo` |

---

**This is critical** when you have identified an issue as inductor, and the failing device is "cpu" ONLY, then this is a CPU inductor issue, and should be redirected to `oncall: cpu inductor`

### Silently Dropped Operations = Dynamo

If torch.compile silently drops or ignores an operation that works in eager, the bug is in Dynamo's tracing.

| Signal | Label |
|--------|-------|
| In-place mutation skipped under compile (`detach_()`, `requires_grad_()`) | `module: dynamo` |
| Side-effect not captured (global state, tensor metadata) | `module: dynamo` |

Don't apply `module: autograd` just because the dropped operation involves autograd. If eager works fine, the autograd engine is fine.

### Decomposition Bugs

If eager and traced results diverge numerically for a specific op, suspect a bad decomposition.

| Signal | Label |
|--------|-------|
| Eager vs traced diverge for a specific op | `module: decompositions` |
| Higher-order gradients wrong under tracing | `module: decompositions` |
| `make_fx` symbolic tracing diverges from eager | `module: fx` + `module: decompositions` + `oncall: pt2` |

---

## 3. Don't Over-Tag pt2-dispatcher

`module: pt2-dispatcher` is for bugs **IN** the dispatcher code, not just when it appears in a stack trace.

**Common mistake:** Seeing `_aot_autograd/` in a stack trace and assuming it's a pt2-dispatcher bug. The dispatcher code is on the call path for almost everything - that doesn't mean the bug is there.

**Only add pt2-dispatcher when:**
- The bug is clearly in AOT autograd logic (e.g., incorrect tensor metadata handling)
- The bug is in functionalization
- The bug is in FakeTensor implementation
- The bug is in custom operator registration/dispatch

When one of these applies, add `module: pt2-dispatcher` **together with** the specific
label for that layer (`module: aotdispatch`, `module: functionalization`,
`module: fakeTensor`, or `module: custom-operators`). The specific label alone is not
enough: `module: pt2-dispatcher` is the umbrella the PT2 dispatcher owners filter on.

**Don't add pt2-dispatcher when:**
- AOT autograd just happens to be on the stack trace
- The actual bug is in functorch transforms (use `module: functorch` instead)
- The actual bug is in inductor codegen (use `module: inductor` instead)
- You're not sure where the bug actually is

---

## 4. Don't Redirect When PT2 Owns the Code

**This is critical:** Don't redirect to another oncall just because their subsystem is *involved*. Only redirect when:
1. The bug is clearly **IN** their code, AND
2. PT2 code is not at fault

**Examples - DO NOT redirect:**

| Situation | Why NOT redirect |
|-----------|------------------|
| Export triggers a bug, but the bug is a leaked hook in AOT autograd | Bug is in PT2 code → PT2 owns it |
| DTensor has a bad error message under compile | Bug is in PT2's error handling → PT2 owns UX |
| Distributed training fails, but stack trace shows inductor issue | Bug is in inductor → PT2 owns it |

For PT2-D issues, keep `oncall: pt2`. Do not add `oncall: distributed infra` or `module: c10d` for bugs purely in Dynamo, Inductor, AOTAutograd, or precompile/`compile_on_one_rank`; only add a distributed sub-queue (SKILL.md Step 3.1) when distributed infra code itself is at fault or when a parallelism module (`module: fsdp`, `module: ddp`, `module: dtensor`) is involved.

**Examples - DO redirect:**

| Situation | Why redirect |
|-----------|--------------|
| MKLDNN-specific codegen bug | `oncall: cpu inductor` owns MKLDNN |
| Bug in DTensor's tensor subclass implementation | Choose the distributed sub-queue using SKILL.md Step 3.1 |

**Export issues (`oncall: export`):** Export oncall is merged into PT2 oncall, so `oncall: export` is **not** a redirect. Apply `oncall: export` (plus specific modules such as `module: aotinductor`, `module: nativert`, `module: dynamic shapes`, or `module: dynamo` when applicable) and continue through full triage.

**The test:** Ask "where would the fix need to be made?" If the fix is in PT2 code, PT2 owns it.

**Adding labels for visibility:** You CAN add domain labels (e.g., `module: dtensor`) so domain experts see the issue. Plain oncall redirects hand off ownership; shared PT2-D routing follows SKILL.md Step 3.1 instead.

**This is critical** when you have identified an issue as inductor, and the failing device is "cpu" ONLY, then this is a CPU inductor issue, and should be redirected to `oncall: cpu inductor`

---

## 5. Add Domain-Specific Labels for Visibility

Even when not redirecting, add labels so domain experts see the issue:

| Domain | Label |
|--------|-------|
| DTensor | `module: dtensor` |
| FSDP | `module: fsdp` |
| DDP | `module: ddp` |
| Flex attention | `module: flex attention` |

---

## 6. Use Feature-Specific Labels

Check for existing labels before inventing categories:

| Feature | Label |
|---------|-------|
| Caching issues | `compile-cache` |
| Determinism | `module: determinism` |
| Compile/startup time | `module: compile-time` |
| Numerical issues | `module: numerical-stability` |
| UX/error messages | `module: compile ux` |

---

## 7. Helion Kernel Issues

[Helion](https://github.com/pytorch/helion) is a high-level Python DSL for writing GPU kernels. Users write kernels with `@helion.kernel` and `helion.language` (`hl.tile()`, etc.) using standard PyTorch ops, and Helion compiles them to Triton. Helion kernels can also be fused into `torch.compile` graphs via inductor's template fusion hooks.

### Identifying Helion Issues

| Signal | Label |
|--------|-------|
| Issue mentions `helion`, `@helion.kernel`, `helion.language`, `hl.tile` | `module: helion` |
| Error traceback includes `helion/` or `helion.` frames | `module: helion` |
| Helion kernel produces wrong results (standalone, no torch.compile) | `module: helion` only |
| Helion kernel fails or miscompiles under `torch.compile` | `module: helion` + `module: inductor` |
| Inductor template fusion bug triggered by a Helion template | `module: helion` + `module: inductor` |

### Routing

- Helion issues get `oncall: pt2` — Helion is a PT2 component.
- If the bug is purely in Helion's own compilation (standalone kernel, not under torch.compile), apply `module: helion` without `module: inductor`.
- If the bug is in how inductor fuses or emits Helion templates, apply both `module: helion` and `module: inductor`.

### Common Mistakes

- **Don't confuse Helion with raw Triton**: If the user is writing Triton kernels directly (using `@triton.jit`, `tl.load`, etc.) without Helion, that's `module: inductor`, not `module: helion`.
- **Don't apply `module: helion` for general inductor codegen bugs**: Just because inductor generates Triton code doesn't make it a Helion issue. Helion is a specific DSL — look for explicit `helion` imports or mentions.

---

## 8. functorch + compile

| Situation | Labels |
|-----------|--------|
| Compiling a functorch transform (vjp, grad, vmap) | `module: functorch`, `dynamo-functorch` |
| Only add `pt2-dispatcher` if stack trace shows AOT autograd | Check stack trace first |

---

## 9. High Priority Criteria

**This is critical** You should not explicitly add `high priority` - add `triage review` instead
so that it is reviewed at the next triage meeting by the oncall.

Mark `triage review` if ANY of these apply:

| Criteria | Example |
|----------|---------|
| **Crash** (segfault, illegal memory access) | Device-side assert, SIGSEGV |
| **Silently wrong results** | Output differs from eager with no error |
| **Regression** | "This used to work in version X" |
| **Flaky test** | Usually indicates regression |
| **Important model regressed** (>10% perf) | Common model, significant slowdown |
| **Important customer** | Huggingface, common usage patterns |

---

## 10. Fuzzer Issues

For `topic: fuzzer` issues:

1. Ensure rtol/atol are at default tolerances
2. Don't compare indices of max/min (avoids tolerance issues)
3. Use `torch._dynamo.utils.same` with `fp64_ref` for comparison
4. If criteria met and bug appears easy/common → triage normally
5. If complex and rare → add `low priority`

---

## 11. Quick Label Reference

### Core Components
- `module: dynamo` - Tracing, bytecode, graph breaks
- `module: inductor` - Codegen, Triton kernels
- `module: dynamic shapes` - Symbolic shapes, guards, data-dependent
- `module: pt2-dispatcher` - AOT autograd, functionalization, FakeTensor
- `module: cuda graphs` - CUDA graph capture/replay
- `module: flex attention` - Flex attention API
- `module: helion` - Helion DSL kernel authoring, compilation, and inductor fusion
- `oncall: export` - `torch.export` and AOTInductor issues (not a redirect; part of PT2 triage — add `module: aotinductor` / `module: nativert` / other modules when applicable)

### Holistic Areas
- `module: compile ux` - Error messages, APIs, programming model
- `module: startup-compile-tracing time` - Compilation speed
- `module: performance` - Runtime performance
- `module: memory usage` - Memory issues

### Status Labels
- `triaged` - Done triaging
- `triage review` - Discuss at meeting
- `needs reproduction` - Blocked on repro
- `needs research` - Needs investigation

### Redirects
- `oncall: cpu inductor` - CPU/MKLDNN issues
- Distributed training issues - choose the sub-queue using SKILL.md Step 3.1

### CPU Inductor Routing

Route to `oncall: cpu inductor` (not generic `oncall: pt2`) when the issue is specific to CPU backend in inductor:
- Title or body mentions `[CPU]`, `cpu`, or `MKLDNN`
- CPU-specific codegen bugs (e.g., float16 handling on CPU)
- Issues that only reproduce on CPU, not CUDA
- MKLDNN-specific kernel issues

Example: "[Inductor][CPU][float16] LayerNorm outputs NaN" → `oncall: cpu inductor`, NOT `oncall: pt2`

---

## 12. Inductor Topic Labels

Once an issue gets `module: inductor`, add one inductor topic label (two at most) **only when the issue gives concrete evidence for that topic**. Topic owners subscribe to these labels, so a wrong topic pings the wrong person. When unsure, leave the issue with `module: inductor` alone; that is the general Inductor queue.

Evidence that counts:
- A feature or config the user enabled (e.g. `combo_kernels=True`, CUTLASS in `max_autotune_gemm_backends`)
- The innermost Inductor frame in the traceback (e.g. `fx_passes/split_cat.py`, `codegen/cutedsl/`)
- An API or op the issue is explicitly about (e.g. `torch._scaled_mm`, nested/jagged tensors)

A symptom alone (wrong result, slow kernel, recompiles) is not evidence of a topic. Don't guess the root cause.

Some topics have an eager counterpart (`module: reductions`, `module: complex`, `module: random`, `module: sorting and selection`, `module: nestedtensor`, `module: sdpa`, `module: padding`). Those labels page eager owners, so add them only when the bug also reproduces in eager; otherwise use the `inductor:` label alone.

Keep `module: inductor` alongside any `inductor:` label. CPU-only Inductor issues still go to `oncall: cpu inductor` without a topic label. labels.json describes what each label covers; common signals:

| Signal | Label |
|--------|-------|
| `scheduler.py` frames, missed or bad fusion between kernels | `inductor: scheduler and fusion` |
| `combo_kernels` | `inductor: combo kernels` |
| `triton.mix_order_reduction`, fused layernorm/rmsnorm backward reductions | `inductor: mix order reductions` |
| `max_autotune` Triton GEMM templates, template epilogue/prologue fusion | `inductor: templates` |
| CUTLASS GEMM backend | `inductor: cutlass` |
| NVGEMM backend | `module: nvgemm` |
| `codegen/cutedsl/`, CuTeDSL kernels | `inductor: cutedsl backend` |
| `torch._scaled_mm`, `_grouped_mm`, fp8 GEMM lowering | `inductor: scaled mm and grouped mm` |
| `fx_passes/split_cat.py` | `inductor: split cat passes` |
| `fx_passes/group_batch_fusion.py` | `inductor: group and batch fusion` |
| `fx_passes/pad_mm.py`, `shape_padding` | `inductor: pad mm` |
| Collective bucketing (`fx_passes/bucketing.py`, FSDP/DDP comm fusion) | `inductor: collective bucketing` |
| `fx_passes/overlap_scheduling.py`, compute/comm overlap | `inductor: overlap scheduler` |
| `runtime/triton_heuristics.py`, `coordinate_descent_tuning`, autotune failures | `inductor: triton autotuner` |
| Static CUDA/Triton launcher | `inductor: triton launcher` |
| FX graph cache, autotune cache, precompile/standalone compile artifacts | `compile-cache` |
| Compile worker subprocesses, `compile_threads` | `inductor: compile worker pools` |
| Missing or wrong lowering for a specific aten op (`lowering.py`) | `inductor: lowerings` |
| `assert_size_stride` failures, `as_strided`/storage offset bugs | `inductor: views and strides` |
| `rand`/`randn`/`dropout` lowerings, Philox seed and offset handling | `inductor: rng` |
| `sort`, `cumsum`, `searchsorted` and other scans | `inductor: sort and scan` |

Existing labels also cover Inductor topics: `module: cuda graphs`, `module: flex attention`, `module: user triton`, `module: nvgemm`, `inductor_pattern_match`, `module: reinplacing`, `module: compiled streams`, `module: higher order operators` (`torch.cond`, `while_loop`, ...), `module: custom-operators`, `module: dynamic shapes`, `module: rocm` (AMD-specific Inductor issues), `module: decompositions`, `module: determinism`, `module: xpu`, `module: mps`, `module: mtia`, `module: pallas`, `topic: inductor halide backend`, and `module: aotinductor` (routes to `oncall: export`).

Some topic labels have no owner yet; apply them by the same evidence rule. Issues with them are handled by the general Inductor queue until an owner subscribes.
