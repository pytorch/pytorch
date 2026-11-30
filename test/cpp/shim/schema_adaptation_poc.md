# Draft-only build-based schema adaptation PoC

This design fixture sits above the build/target plumbing in #205828; it is not
a landable API proposal. **All Build/Target/Runtime 14/16/17 labels are SIMULATED
metadata and schema fixtures.** It uses actual 2.16 headers and runtime in one
process, not real 2.14 or 2.17 releases. No ABI getter or global version macro is
overridden.

## Two schemas, one process

Local `MAKE_TORCH_LIBRARY` objects define private CPU test operators; native
registrations disappear at scope exit:

- `_test_schema_poc_v14::example(Tensor x, int n) -> Tensor`
- `_test_schema_poc_v17::example(Tensor x, int n, bool new_mode=False) -> Tensor`

Both reshape six elements to `{n, -1}`. The new schema transposes the result for
True; `n=2` and `n=3` expose forwarding mistakes. Tensor handles, int64_t and bool
use the same existing encodings at both endpoints. Only the schema argument
stack count changes, not StableIValue representation or SymInt encoding. No
real ATen schema, public wrapper generation or production type changes.

## Extension calls the dispatcher

Users set `TORCH_TARGET_VERSION` to the minimum supported runtime; when unset,
it defaults to the build version. `Example<Build, Target>` models future headers
with Build standing for `TORCH_ABI_VERSION` and Target for the internal effective
`TORCH_FEATURE_VERSION`. Build selects the public method: Build < 17 accepts
`(x,n)`; Build >= 17 accepts `(x,n,new_mode=False)`, **including Target 14**.
Target must be nonzero and <= Build; Runtime < Target fails before boxing.

Future build-17 headers know both schemas and check the runtime ABI version:

- Runtime < 17: reject True before boxing; marshal the old two slots `[x,n]`.
- Runtime >= 17: marshal three slots `[x,n,new_mode]`, preserving the actual bool.
- Build < 17 always marshals two slots. On the new runtime, the ordinary
  build-selected libtorch adapter consumes those two slots and inserts False.

`RuntimeCapabilities.version` is an injected test-only proxy for the production
check of **`aoti_torch_abi_version()`**. The fixture also injects the operator name
to represent each native runtime schema in one process. There is no default
constructor that silently substitutes a fake runtime for the actual getter.

C API selection follows #205828's compile-time helper: Target >= 16 calls
`torch_call_dispatcher_v2` directly; Target 14 calls legacy
`torch_call_dispatcher` on either runtime. All fixture calls pass simulated Build
explicitly (real headers pass `TORCH_ABI_VERSION`). The actual default target is
16, so the fixture explicitly spells out the helper's simulated Target-14 legacy
branch. No dynamic lookup, v2 availability flag or v2 registration is introduced.

The private `SchemaAdapterRegistry` retains its original build-only pair lookup
and `register_schema_adapter` API. Its sole PoC key is the new test operator,
threshold 17. The adapter validates `(Tensor,int,bool) -> Tensor`, consumes the
old two slots via existing `to_ivalue`, and inserts False. Build 17 on Runtime 17
needs no adapter, even with Target 14 and legacy target metadata zero. Zero means
unknown, not an inferred old target. Build selects schema history; Target is
forwarded to conversions and can matter for future target-sensitive encodings.
This example does not change or prove such encodings.

### Simulated call matrix

`SimulatedCallMatrix` exercises these nine valid rows with default False and,
where Build exposes it, explicit False/True. "Wrapper args" is the public C++
argument list; "slots" is the marshaled argument stack count, not its allocation
capacity or a target-defined layout.

| Build | Target | Runtime | Wrapper args | Marshaled slots | C route | new_mode |
| --- | --- | --- | --- | --- | --- | --- |
| 14 | 14 | 14 | x,n | 2: x,n | legacy v1 | not exposed |
| 14 | 14 | 17 | x,n | 2: x,n; runtime inserts False | legacy v1 | not exposed |
| 16 | 14 | 14 | x,n | 2: x,n | legacy v1 | not exposed |
| 16 | 14 | 17 | x,n | 2: x,n; runtime inserts False | legacy v1 | not exposed |
| 16 | 16 | 17 | x,n | 2: x,n; runtime inserts False | direct v2 | not exposed |
| 17 | 14 | 14 | x,n,new_mode=False | 2: x,n | legacy v1 | False only; True errors before boxing |
| 17 | 14 | 17 | x,n,new_mode=False | 3: x,n,new_mode | legacy v1 | False and True |
| 17 | 16 | 17 | x,n,new_mode=False | 3: x,n,new_mode | direct v2 | False and True |
| 17 | 17 | 17 | x,n,new_mode=False | 3: x,n,new_mode | direct v2 | False and True |

Compile-time detection checks Build-17 availability at all three targets and
Build-14/16 unavailability. Runtime < Target and old-runtime True failures leave
references and call trace untouched. The critical B17/T14 rows use two slots on
R14 and three on R17 **in the same wrapper**, both via v1. A direct legacy B17
call also preserves True without an adapter. Owning input Tensor handles transfer
to libtorch; returned handles transfer back to stable Tensor RAII.

## Dispatcher calls the registered extension kernel

This is separate from call-direction schema adaptation. #205828 records version
metadata for conversions; it does not build generic registered-kernel adapters.
`ManualRegisteredKernelBridge` illustrates the required handwritten work for
simulated Build 17 / Target 14 using **v1 registration on both runtimes**:

- R14 registers the old two-argument `old_cpp_kernel(Tensor,int64_t)` directly.
- R17 registers `bridge_new_schema(Tensor,int64_t,bool)`, matching its native
  three-argument schema. The registered extension kernel rejects True before
  entering the old two-argument body and delegates False to that body.

The existing converter passes native argument/return counts to `TORCH_BOX`; no
new function-pointer metadata or registration adapter is supplied. Consumed
Tensor arguments are owned by RAII, including rejection cleanup. The old body
uses stable `reshape` compiled against the actual headers, not a simulated
older implementation. Tests check results, old-body calls and restored refs.

## Other schema and representation changes

For removal, the conceptual reverse mapping is `(x,legacy_option,n) -> (x,n)`:
a new-runtime build adapter must consume all three old slots, map their semantics,
and release any removed owning values. It cannot blindly discard a previously
meaningful True: emulate the behavior, retain a legacy implementation, or state
an explicit compatibility limitation. New headers on an old runtime reconstruct
its three-slot schema with an appropriate legacy value (False only when that
preserves the promised semantics). An old runtime cannot anticipate future changes.

Removal, reorder and type changes each need explicit semantic mappings and old
source type knowledge. The existing registry is keyed only by operator name,
not overload identity. Return count/type/capacity changes are not covered by this
arguments-only adapter. Neither are StableIValue memory-layout or integer/handle
encoding changes: both endpoints must uphold an explicit common encoding, even
when header conversion code was copied into an already-built extension. Legacy
target zero cannot recover a future protocol choice. Some changes require an
additive entrypoint rather than this protocol. Spare trailing capacity or ignoring
an appended bool is not a generic compatibility mechanism.

## Validation scope

This retains the private, fake-version illustration style of
[165284](https://github.com/pytorch/pytorch/pull/165284), without claiming automatic
support for every future schema, registered kernel, return or encoding change.
After a normal CPU test-enabled PyTorch build, run
`build/bin/test_shim --gtest_filter='SchemaAdaptationPoc.*'`. Passing it establishes
only this simulated contract. Actual multi-release builds, public header
generation and full repository review remain separate; keep the PR draft-only.
