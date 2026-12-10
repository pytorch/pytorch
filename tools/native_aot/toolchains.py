"""Per-DSL toolchains for native-AOT kernel export and launcher codegen.

One ``Toolchain`` subclass per DSL or compiler holds everything kind-specific: how a
builder dict is validated and compiled into artifacts, what those artifacts are, and
how the generated C++ launcher marshals at::Tensor arguments into the kernel's ABI.
Adding a DSL means adding one class and registering it below.

The contract, in order of flow:

  1. An op's builder module exposes ``build(spec) -> dict``. The dict's ``kind``
     selects the toolchain, ``prefix`` names the artifacts, and the kind's
     ``REQUIRED_BUILD_KEYS`` say what else it needs.
  2. ``export(build_result, out_dir)`` compiles, writes
     ``<prefix>.<artifact_exts>``, and returns the marshalling metadata to store in
     the ``<prefix>.json`` sidecar -- the only channel from export-time knowledge to
     launcher codegen.
  3. ``gen_launcher(sidecar)`` emits C++ with one signature for every kind:

         void launch_<prefix>(const at::Tensor&..., <scalars>..., c10::Stream)

     Everything above the launcher is kind-blind, so the shared contract names no
     CUDA type; each launcher narrows the stream to the handle its own C ABI takes.

Class attributes the driver scripts read:

  * ``artifact_exts``: extensions written beside the sidecar.
  * ``link_exts``: which of those reach the linker. Empty for a kind that embeds its
    artifact in the generated source; None means not declared, refused at import.
  * ``launcher_includes``, ``kernel_includes(sidecar)``: includes for the generated
    .cpp, per kind and per kernel.
  * ``NARROWS_SHAPES_TO_INT32``: this kind's ABI takes int32 extents, so generation
    emits a gate declining dims past INT32_MAX.
  * ``ARCH_ENV_VAR``: the env var this kind reads for its arch. export refuses it
    and asks for --arch, since one kind's variable cannot answer for a tree holding
    several kinds' artifacts.

Export runs in stage 2, after torch is built, so a builder module may import torch.

CUDA images are compressed at export through cuda.bindings.nvfatbin. CuTe exposes
its raw cubin through --keep-cubin; its host ABI and other embedded images are
retained. CUDA decompresses images on first load. Triton retains its CUDA-image artifact path.
"""

from __future__ import annotations

import os
import platform
import re
import shlex
import tempfile
from typing import Any

from tools.native_aot.cuda_image import compress_cubin, compress_cute_embedded_cubin


class Toolchain:
    kind: str = ""
    artifact_exts: tuple[str, ...] = ()
    # None means not declared. () is a real value -- a kind whose launcher embeds the
    # artifact rather than linking it -- so an inherited default must not pass for it.
    link_exts: tuple[str, ...] | None = None
    launcher_includes: tuple[str, ...] = ()

    # Torch build backends this kind can emit kernels for, spelled as torch reports
    # them ("cuda", "rocm"). A build on another backend never asks for this
    # toolchain, so its runtime being absent there is expected rather than a skip
    # worth reporting.
    BACKENDS: tuple[str, ...] = ("cuda",)

    # Importable modules needed to COMPILE a kernel of this kind. Absent once a
    # declaration for this backend reaches export, they are fatal: exporting only
    # some of an op's kernels ships a wheel that silently underperforms. Build
    # without the DSL wheels with TORCH_NATIVE_AOT=0. Nothing at runtime needs
    # these -- the exported artifacts are self-contained.
    REQUIRED_RUNTIMES: tuple[str, ...] = ()

    # Distributions whose versions define this kind's compiler, recorded per sidecar
    # and compared on the next run: the DSL version appears in no file the source
    # closure hashes, so without this an upgraded wheel invalidates nothing and the
    # tree mixes compilers. Distribution names rather than module names keep the
    # lookup metadata-only, with no MLIR import on the skip path.
    RUNTIME_DISTS: tuple[str, ...] = ()

    # True when this kind's exported ABI carries int32_t shape slots. A property of
    # the ABI, hence per-kind: Triton takes its scalar widths from the kernel's own
    # signature.
    NARROWS_SHAPES_TO_INT32: bool = False

    # Env var this kind falls back to when no arch is given explicitly. The sidecar
    # records the arch it resolved to, so changing only this variable is not
    # mistaken for a tree that already exported.
    ARCH_ENV_VAR: str | None = None

    REQUIRED_BUILD_KEYS: tuple[str, ...] = ()

    @classmethod
    def missing_runtimes(cls) -> list[str]:
        import importlib.util

        missing = []
        for module in cls.REQUIRED_RUNTIMES:
            try:
                found = importlib.util.find_spec(module)
            except (ModuleNotFoundError, ValueError):
                found = None
            if found is None:
                missing.append(module)
        return missing

    @classmethod
    def serves_backend(cls, backend: str) -> bool:
        return backend in cls.BACKENDS

    def validate_build_result(self, b: dict) -> None:
        missing = [k for k in ("prefix", *self.REQUIRED_BUILD_KEYS) if k not in b]
        if missing:
            raise RuntimeError(
                f"{self.kind} builder result for "
                f"{b.get('prefix', '<unnamed>')} is missing keys: {missing}"
            )

    def export(self, b: dict, out_dir: str, arch: str | None = None) -> dict:
        """Compile one spec point; return sidecar marshalling metadata.

        ``arch`` is an sm string ("sm_90a"), or None to detect from the local
        device. Given one explicitly, no toolchain touches the CUDA driver, so
        export runs on GPU-less machines and one process can export for several
        arches."""
        raise NotImplementedError

    def gen_launcher(self, sidecar: dict) -> str:
        """Emit the launch_<prefix>() helper for one sidecar."""
        raise NotImplementedError

    def kernel_includes(self, sidecar: dict) -> list[str]:
        """Per-kernel includes for the generated .cpp, such as an ABI header export
        wrote. ``launcher_includes`` is the per-kind counterpart."""
        return []

    def validate_abi(self, sidecar: dict) -> None:
        """Refuse an exported ABI this kind's launcher would marshal wrongly.

        The launcher is a fixed template while the ABI comes from the DSL, so a
        width the template does not match is a wrong value at runtime rather than a
        compile error. Default: nothing to check."""


class CuteDslToolchain(Toolchain):
    """cute.compile + export_to_c: a .o kernel object plus a header of per-tensor
    ABI structs ({data, dynamic shape/stride slots}). Module load is explicit and
    eager across devices."""

    kind = "cutedsl"
    artifact_exts = (".o", ".h")
    # The .h feeds the compiler; only the .o reaches the linker.
    link_exts = (".o",)
    launcher_includes = ()  # per-kernel header, included by prefix below

    # export_to_c emits `int32_t dynamic_shapes[]`.
    NARROWS_SHAPES_TO_INT32 = True

    ARCH_ENV_VAR = "CUTE_DSL_ARCH"

    # tvm_ffi: the JIT wrappers pass --enable-tvm-ffi, and cutlass imports it during
    # compile even though the exported ABI does not use it.
    REQUIRED_RUNTIMES = ("cutlass", "tvm_ffi", "cuda.bindings.nvfatbin")
    RUNTIME_DISTS = ("nvidia-cutlass-dsl", "apache-tvm-ffi", "cuda-bindings")
    REQUIRED_BUILD_KEYS = ("fn", "fake_args", "tensor_args")

    # Rendered into the generated file's anonymous namespace, so the module handle,
    # the once_flag and launch_ itself all get internal linkage.
    LAUNCHER_TMPL = """\
{prefix}_Kernel_Module_t {prefix}_module;
c10::once_flag {prefix}_loaded;

void launch_{prefix}({tparams}, c10::Stream stream) {{
  c10::call_once({prefix}_loaded, [] {{ {prefix}_Kernel_Module_Load(&{prefix}_module); }});
{fills}
  int32_t rc = cute_dsl_{prefix}_wrapper(&{prefix}_module, {call_args},
                                         c10::cuda::CUDAStream(stream).stream());
  TORCH_CHECK(rc == 0, "{prefix} launch failed with code ", rc);
}}
"""

    _warmed_up = False

    @classmethod
    def _warm_up_exporter(cls) -> None:
        """Build one JIT engine in this process so export_to_c works for any
        --gpu-arch.

        export_to_c needs LLVM machinery that the DSL initializes only when it
        creates a JIT engine, which it does for a compile matching the ambient arch.
        Without this, a cross-arch export as the first compile in a process fails
        with "Failed to dump object file with PIC relocation". A kernel-free
        @cute.jit initializes the engine for any target in ~0.12s, once per process,
        with no CUDA device needed."""
        if cls._warmed_up:
            return
        # A helper module, because this file's `from __future__ import annotations`
        # would stringify the jit function's annotation past the DSL's reach.
        from tools.native_aot.cutedsl_warmup import warm_up

        warm_up()
        cls._warmed_up = True

    # Unpinned, the DSL compiles the host stubs for the BUILD machine's CPU, so an
    # AVX512 builder's module loaders SIGILL elsewhere. Host half only, not the SASS.
    _HOST_TARGETS = {
        "x86_64": "llvm -mtriple=x86_64-unknown-linux-gnu -mcpu=x86-64",
        # No -mcpu: an explicit triple alone is that triple's generic CPU.
        "aarch64": "llvm -mtriple=aarch64-unknown-linux-gnu",
    }

    @staticmethod
    def _declared_host_target(opts: str | None) -> str | None:
        """The --host-target an op's builder asked for, or None if it asked for none.

        Empty string is a real answer, not a missing one: the DSL reads an empty spec as
        the build host, so the caller has to tell the two apart."""
        tokens = shlex.split(opts or "")
        for i, tok in enumerate(tokens):
            if tok.startswith("--host-target="):
                return tok.partition("=")[2]
            if tok == "--host-target":
                return tokens[i + 1] if i + 1 < len(tokens) else ""
        return None

    def export(self, b: dict, out_dir: str, arch: str | None = None) -> dict:
        # validate_abi requires 64-bit stride fields, but the DSL declares them 64-bit
        # even for a 32-bit stride SymInt, whose kernel then wraps a pitch past 2^31.
        for arg in b["fake_args"]:
            for fake in arg if isinstance(arg, list) else (arg,):
                stride = getattr(fake, "stride", None)
                if isinstance(stride, tuple) and any(
                    getattr(s, "width", 64) != 64 for s in stride
                ):
                    raise RuntimeError(
                        f"native-AOT export: {b['prefix']} has a 32-bit dynamic stride "
                        f"in {stride}, but the launcher passes aten's int64 strides. "
                        f"Declare it with cute.sym_int64."
                    )
        import cutlass.cute as cute

        # Optional compile options (e.g. --enable-assertions). These must match what
        # the op's JIT wrapper passes, minus --enable-tvm-ffi, which would change
        # the exported ABI; otherwise the two routes' SASS diverges.
        opts = b.get("options")
        declared = self._declared_host_target(opts)
        if declared == "":
            raise RuntimeError(
                "native-AOT export: --host-target with an empty value tells the DSL to "
                "compile for the build host, so the kernels would only load on a CPU "
                "like the builder's. Name a target or leave the option out."
            )
        if declared is None:
            machine = platform.machine()
            if machine not in self._HOST_TARGETS:
                raise RuntimeError(
                    f"native-AOT export: no pinned host target for {machine!r}. "
                    "Falling back would target this builder's CPU; add an entry to "
                    "CuteDslToolchain._HOST_TARGETS."
                )
            host_opt = f"--host-target '{self._HOST_TARGETS[machine]}'"
            opts = f"{opts} {host_opt}" if opts else host_opt
        with tempfile.TemporaryDirectory() as dump_dir:
            opts = f"{opts} --keep-cubin --dump-dir {shlex.quote(dump_dir)}"
            if arch:
                # --gpu-arch outranks the CUTE_DSL_ARCH env var, so one process can
                # export for several arches.
                opts = f"{opts} --gpu-arch {arch}"
                self._warm_up_exporter()
            compiled = cute.compile(b["fn"], *b["fake_args"], options=opts)
            compress_cute_embedded_cubin(compiled, arch)
            compiled.export_to_c(
                file_path=out_dir, file_name=b["prefix"], function_prefix=b["prefix"]
            )
        sidecar = {"tensor_args": b["tensor_args"]}
        if b.get("scalar_args"):
            sidecar["scalar_args"] = b["scalar_args"]
        return sidecar

    def kernel_includes(self, sidecar: dict) -> list[str]:
        # _include_dir is the path from the generated source to this artifact's tree
        # (source at <root>/<op>/, kernels at <root>/<arch>/<op>/). Joined with "/",
        # not os.path.join: an #include takes forward slashes everywhere.
        rel = sidecar.get("_include_dir", "")
        name = f"{sidecar['prefix']}.h"
        return [f'#include "{rel + "/" + name if rel else name}"']

    # One struct per tensor argument, parsed rather than pattern-matched: comments
    # are stripped, bodies captured brace-free so one cannot run past its
    # terminator, and members matched as a whole between semicolons. A looser match
    # reads a neighbouring member's width as this one's.
    _ABI_COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.DOTALL)
    # A struct tag (`typedef struct Tag {`) and attributes before the name are both
    # ordinary C for the same declaration.
    _ABI_STRUCT = re.compile(
        r"typedef\s+struct\s+(?:\w+\s*)?\{(?P<body>[^{}]*)\}"
        r"\s*(?:__attribute__\s*\(\(.*?\)\)\s*|alignas\s*\([^)]*\)\s*)*"
        r"(?P<name>\w+)\s*;",
        re.DOTALL,
    )
    _ABI_MEMBER = re.compile(
        r"\s*(?P<type>[A-Za-z_][\w:]*(?:\s+[A-Za-z_][\w:]*)*)"
        r"\s+(?P<field>dynamic_strides|dynamic_shapes)\s*\[\s*(?P<bound>[^\]]*?)\s*\]\s*$",
        re.DOTALL,
    )
    _ABI_LIST_ELEMENTS = re.compile(
        r"\s*(?P<type>[A-Za-z_]\w*)\s+elements"
        r"\s*\[\s*(?P<bound>[^\]]*?)\s*\]\s*$",
        re.DOTALL,
    )
    _ABI_LIST_COUNT = re.compile(r"\s*int32_t\s+count\s*$")
    # An allowlist rather than "not int32_t": an unknown spelling or typedef alias is
    # refused loudly, where assuming 64-bit would restore the silent truncation.
    _ABI_INT64 = frozenset({"int64_t", "std::int64_t", "long long", "signed long long"})

    def validate_abi(self, sidecar: dict) -> None:
        """Refuse a header whose stride slots are not int64, or whose slot counts do
        not equal what the sidecar claims.

        The launcher assigns aten's int64 strides straight across, and the declared
        width is a per-argument property, so int32 slots truncate through an
        implicit conversion. Shapes are cast explicitly behind the size gate, so
        only their count is checked.

        Counts must match in both directions: the array bound and the sidecar list
        are independent statements about one number, and the launcher indexes from
        the sidecar. Claiming more stores past the end of the struct (torch builds
        with -Wno-array-bounds, so nothing warns); claiming fewer leaves slots of an
        uninitialized local unwritten. Anything this parser cannot read
        unambiguously is refused, including a tensor claiming no slots.

        Read from the header, so no schema change is needed, and skipped only when
        the header is absent; generation checks it is on disk."""
        path = os.path.join(sidecar.get("_dir") or "", f"{sidecar['prefix']}.h")
        try:
            # utf-8 with replacement rather than the ambient locale, which raises on
            # a valid non-ASCII header under LC_ALL=C.
            with open(path, encoding="utf-8", errors="replace") as f:
                header = f.read()
        except FileNotFoundError:
            # Absent, which is not unreadable: OSError is deliberately not caught, so
            # a permission error still raises, and a header that IS there but
            # unparsable is refused below. Returning is not an acceptance -- the
            # production caller is generation, which refuses a sidecar whose
            # artifacts are gone before emitting any source.
            return
        header = self._ABI_COMMENT.sub(" ", header)
        prefix = sidecar["prefix"]
        structs: dict[str, list[str]] = {}
        for m in self._ABI_STRUCT.finditer(header):
            structs.setdefault(m.group("name"), []).append(m.group("body"))

        targs = sidecar.get("tensor_args", [])
        if not isinstance(targs, list):
            raise RuntimeError(
                f"{path}: this sidecar's tensor_args is {type(targs).__name__}, not "
                f"a list, so it cannot describe the kernel's ABI. Re-export this "
                f"point."
            )
        flat_targs: list[tuple[object, str | None]] = []
        for a in targs:
            if not isinstance(a, dict) or not isinstance(a.get("name"), str):
                flat_targs.append((a, None))
                continue
            name = a["name"]
            items = a.get("items")
            if items is None:
                flat_targs.append((a, name))
                continue
            if not isinstance(items, list) or not items:
                raise RuntimeError(
                    f"{path}: tensor list {name}'s items is {items!r}, not a "
                    f"non-empty list. Re-export this point, and check the builder's "
                    f"tensor_args."
                )
            list_name = f"{prefix}_TensorList_{name}_t"
            found = structs.get(list_name, [])
            if len(found) != 1:
                raise RuntimeError(
                    f"{path}: expected exactly one `typedef struct {{...}} "
                    f"{list_name};`, found {len(found)}. Re-export this point; "
                    f"the launcher must match the DSL tensor-list ABI."
                )
            elements = None
            has_count = False
            for decl_text in found[0].split(";"):
                member = self._ABI_LIST_ELEMENTS.match(decl_text)
                if member:
                    elements = (member.group("type"), member.group("bound"))
                elif self._ABI_LIST_COUNT.match(decl_text):
                    has_count = True
            if elements is None or not has_count:
                raise RuntimeError(
                    f"{path}: {list_name} does not contain readable elements[] "
                    f"and int32_t count members. Re-export this point; if the DSL "
                    f"changed its tensor-list ABI, update validate_abi."
                )
            element_type, bound = elements
            expected_type = f"{prefix}_Tensor_{name}_t"
            if element_type != expected_type:
                raise RuntimeError(
                    f"{path}: {list_name} stores {element_type}, expected "
                    f"{expected_type}. Re-export this point; the sidecar names "
                    f"the wrong tensor list."
                )
            if re.fullmatch(r"0[0-9]+[uUlL]*", bound):
                raise RuntimeError(
                    f"{path}: {list_name}'s elements bound `{bound}` has a leading "
                    f"zero, which C reads as octal. Re-export this point."
                )
            count = re.fullmatch(r"(?P<n>[0-9]{1,6})[uUlL]*", bound)
            if count is None or int(count.group("n")) != len(items):
                raise RuntimeError(
                    f"{path}: {list_name} declares elements[{bound}], but the "
                    f"sidecar lists {len(items)} item(s). Re-export this point; "
                    f"the launcher must fill exactly the exported list."
                )
            flat_targs.extend((item, name) for item in items)

        for a, abi_name in flat_targs:
            if not isinstance(a, dict) or not isinstance(a.get("name"), str):
                raise RuntimeError(
                    f"{path}: a tensor_args entry is {a!r}, which names no tensor. "
                    f"The launcher fills one ABI struct per entry; re-export this "
                    f"point, and check the builder's tensor_args."
                )
            name = a["name"]
            tname = f"{prefix}_Tensor_{abi_name}_t"
            # Two names for one thing, both external: the DSL's C header declares
            # dynamic_shapes, the sidecar records dynamic_sizes after aten. Kept as
            # an explicit (header member, sidecar key) pair so each message below can
            # name the side it is about.
            claims = {
                "dynamic_strides": ("dynamic_strides", a.get("dynamic_strides") or []),
                "dynamic_shapes": ("dynamic_sizes", a.get("dynamic_sizes") or []),
            }
            for key, slots in claims.values():
                if not isinstance(slots, list):
                    raise RuntimeError(
                        f"{path}: {name}'s {key} is {slots!r}, not a list of "
                        f"dims. The launcher emits one assignment per element; fix "
                        f"the builder and re-export this point."
                    )
            found = structs.get(tname, [])
            if not found:
                raise RuntimeError(
                    f"{path}: no `typedef struct {{...}} {tname};` this parser can "
                    f"read, and the generated launcher declares that exact type. "
                    f"Either the header is not the one for this sidecar, or the DSL "
                    f"changed its C header shape -- re-export this point, and if "
                    f"the shape changed, update validate_abi."
                )
            if len(found) > 1:
                raise RuntimeError(
                    f"{path}: {tname} is declared {len(found)} times, so which "
                    f"widths the compiler sees depends on the preprocessor. "
                    f"Re-export this point; if the DSL now emits conditional ABI "
                    f"variants, update validate_abi to pick the right one."
                )
            # Keyed by field, each declaration parsed whole.
            declared: dict[str, tuple[str, str]] = {}
            for decl_text in found[0].split(";"):
                m = self._ABI_MEMBER.match(decl_text)
                if not m:
                    continue
                field = m.group("field")
                if field in declared:
                    raise RuntimeError(
                        f"{path}: {tname} appears to declare {field} twice, which "
                        f"is not one struct -- this parser is reading text from "
                        f"more than one declaration. Re-export this point, and if "
                        f"the DSL changed its C header shape, update validate_abi."
                    )
                declared[field] = (
                    " ".join(m.group("type").split()),
                    m.group("bound"),
                )
            for field, (key, slots) in claims.items():
                if field not in declared:
                    # Mentioned but unread is not absent: a spelling this parser
                    # cannot classify would otherwise count as zero slots and pass a
                    # sidecar claiming zero, leaving the struct's real slots
                    # unwritten. Fails closed, as the struct level does.
                    if field in found[0]:
                        raise RuntimeError(
                            f"{path}: {tname} contains text mentioning {field} that "
                            f"this parser could not read as a declaration, so its "
                            f"slot count cannot be compared with the {len(slots)} "
                            f"the sidecar claims. Re-export this point; if the DSL "
                            f"changed its C header shape, update validate_abi."
                        )
                    # The DSL omits the member at zero slots, so absent means zero --
                    # which still has to equal the sidecar's count.
                    if slots:
                        raise RuntimeError(
                            f"{path}: {name} declares no {field} this parser can "
                            f"read, but the sidecar's {key} claims {len(slots)}. "
                            f"The launcher would assign to a member that does not "
                            f"exist. Make the builder's {key!r} list match the "
                            f"dims its fake args mark dynamic, and re-export."
                        )
                    continue
                ctype, bound = declared[field]
                if field == "dynamic_strides" and ctype not in self._ABI_INT64:
                    raise RuntimeError(
                        f"{path}: the launcher assigns aten's int64 strides "
                        f"straight into {name}'s {field}, so they must be declared "
                        f"64-bit -- this header declares `{ctype}`. Mark this "
                        f"argument's strides 64-bit (cute.sym_int64, without "
                        f"use_32bit_stride=True) and re-export; if `{ctype}` is "
                        f"itself a 64-bit spelling, add it to _ABI_INT64."
                    )
                # C reads a leading-zero literal as octal -- [010] is 8, not 10 --
                # and comparing counts is this check's whole job.
                if re.fullmatch(r"0[0-9]+[uUlL]*", bound):
                    raise RuntimeError(
                        f"{path}: {name}'s {field} bound `{bound}` has a leading "
                        f"zero, which C reads as octal, so the count this parser "
                        f"would compare is not the array's size. Re-export this "
                        f"point; if the DSL now emits octal bounds, teach "
                        f"validate_abi to read them."
                    )
                # A C bound may carry u/U/l/L suffixes; length-bounded so a
                # pathological literal cannot raise out of int().
                digits = re.fullmatch(r"(?P<n>[0-9]{1,6})[uUlL]*", bound)
                if not digits:
                    raise RuntimeError(
                        f"{path}: {name}'s {field} is declared with the bound "
                        f"`{bound}`, which is not a literal count, so it cannot be "
                        f"compared with the {len(slots)} slot(s) the sidecar's "
                        f"{key} claims. Re-export this point; if the DSL now emits "
                        f"computed bounds, update validate_abi."
                    )
                if int(digits.group("n")) != len(slots):
                    raise RuntimeError(
                        f"{path}: the sidecar's {key} claims {len(slots)} slot(s) "
                        f"for {name} but the header declares {field}[{bound}]. The "
                        f"launcher fills the slots the sidecar lists into an "
                        f"uninitialized struct, so a mismatch stores past the end "
                        f"of that array or leaves it unwritten. Make the builder's "
                        f"{key!r} list match the dims its fake args mark dynamic, "
                        f"and re-export this point."
                    )

    def gen_launcher(self, sidecar: dict) -> str:
        prefix = sidecar["prefix"]
        targs = sidecar["tensor_args"]
        sargs = sidecar.get("scalar_args", [])
        fills = []
        params = []
        call_args = []

        def fill_tensor(a, target):
            n = a["name"]
            if a.get("read_only"):
                # const_data_ptr: a mutable data_ptr() would materialize
                # copy-on-write inputs. The ABI field is void*, hence the
                # const_cast; the kernel only reads through it.
                fills.append(
                    f"  {target}.data = const_cast<void*>({n}.const_data_ptr());"
                )
            else:
                fills.append(f"  {target}.data = {n}.mutable_data_ptr();")
            for slot, dim in enumerate(a.get("dynamic_sizes", [])):
                fills.append(
                    f"  {target}.dynamic_shapes[{slot}] = "
                    f"static_cast<int32_t>({n}.size({dim}));"
                )
            for slot, dim in enumerate(a.get("dynamic_strides", [])):
                fills.append(f"  {target}.dynamic_strides[{slot}] = {n}.stride({dim});")

        for a in targs:
            n = a["name"]
            items = a.get("items")
            if items is None:
                fills.append(f"  {prefix}_Tensor_{n}_t {n}_s;")
                params.append(f"const at::Tensor& {n}")
                fill_tensor(a, f"{n}_s")
            else:
                fills.append(f"  {prefix}_TensorList_{n}_t {n}_s;")
                fills.append(f"  {n}_s.count = {len(items)};")
                for i, item in enumerate(items):
                    params.append(f"const at::Tensor& {item['name']}")
                    fill_tensor(item, f"{n}_s.elements[{i}]")
            call_args.append(f"&{n}_s")
        params += [f"{a['ctype']} {a['name']}" for a in sargs]
        # Matches the exported signature: tensor structs, then scalars by value,
        # then the stream.
        call_args += [a["name"] for a in sargs]
        return self.LAUNCHER_TMPL.format(
            prefix=prefix,
            tparams=", ".join(params),
            fills="\n".join(fills),
            call_args=", ".join(call_args),
        )


class TritonToolchain(Toolchain):
    """Triton compiled to a compressed CUDA image, launched by a driver-API launcher
    rather than triton.tools.compile's C template, which would make torch_cuda
    link-depend on libcuda. Builder keys: REQUIRED_BUILD_KEYS, plus ``launch`` grid
    exprs over the named scalar args."""

    kind = "triton"
    ARCH_ENV_VAR = "TRITON_OVERRIDE_ARCH"
    artifact_exts = (".cubin",)
    # Embedded in the generated .cpp, so nothing links; declared, since None is refused.
    link_exts = ()
    # Triton compiles the cubin, so its version decides what an artifact is.
    REQUIRED_RUNTIMES = ("triton", "cuda.bindings.nvfatbin")
    RUNTIME_DISTS = ("triton", "cuda-bindings")
    # ATen's NVRTC table: dlopen'd, so torch never link-depends on libcuda. The same
    # wrapper every other cubin launcher in the tree uses (jiterator, nativert's Triton
    # kernel manager, inductor's static launcher).
    launcher_includes = (
        "#include <cuda.h>",
        "#include <ATen/Context.h>",
        "#include <ATen/cuda/Exceptions.h>",
        "#include <ATen/cuda/nvrtc_stub/ATenNVRTC.h>",
    )

    REQUIRED_BUILD_KEYS = ("fn", "signature", "launch", "args")

    @staticmethod
    def _sm_number(arch: str) -> int:
        """Arch string to the GPUTarget int: sm_90a and sm_100 give 90 and 100.

        GPUTarget carries a capability number, not a spelling, and Triton then
        compiles every capability >= 90 for the arch-conditional target regardless
        (`sm_arch_from_capability` in its nvidia backend, whose own comment reads
        "TODO: Handle non-'a' sms"). So the two spellings of one capability yield
        byte-identical cubins, and a declaration listing both exports the same code
        twice under two arch tags."""
        m = re.fullmatch(r"sm_(\d+)a?", arch)
        if not m:
            raise ValueError(f"arch must look like sm_90a, got {arch!r}")
        return int(m.group(1))

    @staticmethod
    def _const_entry(s: str) -> int | None:
        """The constexpr value of one signature entry, or None if it is a runtime arg.

        Triton spells a baked constant as its literal ("1"), so the same parse
        decides what export bakes into `constants` and what the launcher must push.
        """
        try:
            return int(s)
        except ValueError:
            return None

    # Emitted only above 48KB: the driver caps a launch there unless the function
    # opts in, and below it every device has the memory, so the query would buy
    # nothing. Sequence and message from inductor's static launcher
    # (torch/csrc/inductor/static_launcher/cuda.cpp).
    SHARED_OPTIN_TMPL = """\
    int shared_optin = 0;
    AT_CUDA_DRIVER_CHECK(nvrtc.cuDeviceGetAttribute(
        &shared_optin, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, device));
    TORCH_CHECK_WITH(OutOfMemoryError, {shared} < shared_optin,
                     "{prefix}: out of resource, required ", {shared},
                     " bytes of shared memory, hardware limit ", shared_optin,
                     ". Reducing block sizes or num_stages may help.");
    if (shared_optin > 49152) {{
      int shared_static = 0;
      AT_CUDA_DRIVER_CHECK(nvrtc.cuFuncSetCacheConfig(
          {prefix}_fn[device], CU_FUNC_CACHE_PREFER_SHARED));
      AT_CUDA_DRIVER_CHECK(nvrtc.cuFuncGetAttribute(
          &shared_static, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, {prefix}_fn[device]));
      AT_CUDA_DRIVER_CHECK(nvrtc.cuFuncSetAttribute(
          {prefix}_fn[device], CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
          shared_optin - shared_static));
    }}
"""

    LAUNCHER_TMPL = """\
namespace {{
// {prefix}: CUDA image ({cubin_len} bytes), loaded per device on first use.
const unsigned char {prefix}_cubin[] = {{{cubin_bytes}}};
CUfunction {prefix}_fn[C10_COMPILE_TIME_MAX_GPUS] = {{}};
c10::once_flag {prefix}_once[C10_COMPILE_TIME_MAX_GPUS];

CUfunction {prefix}_get(int device) {{
  TORCH_CHECK(
      device >= 0 && device < C10_COMPILE_TIME_MAX_GPUS, "device index ", device);
  c10::call_once({prefix}_once[device], [&] {{
    // Via ATen's NVRTC table: a CUDA build must run on a machine with no libcuda.
    const auto& nvrtc = at::globalContext().getNVRTC();
    CUmodule mod = nullptr;
    AT_CUDA_DRIVER_CHECK(nvrtc.cuModuleLoadData(&mod, {prefix}_cubin));
    AT_CUDA_DRIVER_CHECK(nvrtc.cuModuleGetFunction(&{prefix}_fn[device], mod, "{symbol}"));
{shared_optin}  }});
  return {prefix}_fn[device];
}}
}} // namespace

void launch_{prefix}({tparams}, c10::Stream stream) {{
{arg_decls}
  // Triton's ABI appends two hidden scratch pointers after the visible args.
  CUdeviceptr global_scratch = 0;
  CUdeviceptr profile_scratch = 0;
  void* kernel_args[] = {{{arg_ptrs}, &global_scratch, &profile_scratch}};
  const unsigned gx = {grid_x};
  const unsigned gy = {grid_y};
  const unsigned gz = {grid_z};
  // Per dimension: the product wraps, so a grid of 2^30 x 4 would read as empty
  // and skip a launch the caller is owed.
  if (gx == 0 || gy == 0 || gz == 0) return;
  const auto cuda_stream = c10::cuda::CUDAStream(stream);
  // The stream's device rather than the ambient one, which the module is keyed on:
  // fetching another device's module hands a foreign context to this launch.
  const auto device = cuda_stream.device_index();
  const auto& nvrtc = at::globalContext().getNVRTC();
  // The driver API, unlike the runtime API, never creates a context on demand, so
  // in a thread that has not touched CUDA yet both the load above and this launch
  // fail with CUDA_ERROR_INVALID_CONTEXT. Same fix as inductor's static launcher.
  CUcontext pctx = nullptr;
  AT_CUDA_DRIVER_CHECK(nvrtc.cuCtxGetCurrent(&pctx));
  if (!pctx) {{
    AT_CUDA_DRIVER_CHECK(
        nvrtc.cuDevicePrimaryCtxRetain(&pctx, static_cast<CUdevice>(device)));
    AT_CUDA_DRIVER_CHECK(nvrtc.cuCtxSetCurrent(pctx));
  }}
  AT_CUDA_DRIVER_CHECK(nvrtc.cuLaunchKernel(
                               {prefix}_get(device), gx, gy, gz,
                               {block_x}, 1, 1, {shared},
                               cuda_stream.stream(),
                               kernel_args, nullptr));
}}
"""

    def export(self, b: dict, out_dir: str, arch: str | None = None) -> dict:
        import triton
        from triton.backends.compiler import GPUTarget

        fn = b["fn"]
        kernel: Any = getattr(fn, "jit_kernel", fn)

        sig = [s.strip() for s in b["signature"].split(",")]
        if len(sig) != len(kernel.arg_names):
            raise RuntimeError(
                f"{b['prefix']}: signature has {len(sig)} entries but "
                f"kernel takes {len(kernel.arg_names)}: "
                f"{list(kernel.arg_names)}"
            )

        # Divisibility hints ("*bf16:16") reach str_to_ty as types and raise, so they
        # travel to the compiler as arg attrs instead. Dropping the suffix without
        # passing it on would leave the hint inert and the SASS generically
        # addressed, which is the whole reason a builder writes one.
        constants, arg_types, attrs = {}, {}, {}
        for i, s in enumerate(sig):
            name = kernel.arg_names[i]
            const = self._const_entry(s)
            if const is not None:
                constants[name] = const
                continue
            ty, _, hint = s.partition(":")
            arg_types[name] = ty
            if hint:
                # Keyed by index into the kernel's full parameter list, constexprs
                # included -- see ast_to_ttir, which sizes arg_types by arg_names.
                attrs[(i,)] = [["tt.divisibility", int(hint)]]

        # Target built here, never asked of triton.runtime.driver: resolving the active
        # driver constructs CudaUtils, which needs a libcuda the builders have not got.
        if arch:
            target = GPUTarget("cuda", self._sm_number(arch), 32)
        else:
            import torch

            cap = torch.cuda.get_device_capability()
            target = GPUTarget("cuda", cap[0] * 10 + cap[1], 32)
        src = triton.compiler.ASTSource(
            fn=kernel, constexprs=constants, signature=arg_types, attrs=attrs
        )
        compiled = triton.compile(
            src,
            target=target,
            options={
                # Explicit options outrank TRITON_OVERRIDE_ARCH; GPUTarget does not.
                "arch": f"sm{target.arch}",
                "num_warps": b.get("num_warps", 4),
                "num_stages": b.get("num_stages", 3),
            },
        )
        # The launcher passes both hidden scratch pointers as null, so a kernel that
        # wants either would dereference null on device. Export holds the only copy
        # of the metadata that says so.
        for field in ("global_scratch_size", "profile_scratch_size"):
            size = getattr(compiled.metadata, field, 0) or 0
            if size:
                raise RuntimeError(
                    f"{b['prefix']}: kernel needs {size} bytes of "
                    f"{field.removesuffix('_size')}, which the generated launcher "
                    f"has no way to allocate"
                )
        image_arch = f"sm_{target.arch}{'a' if target.arch >= 90 else ''}"
        image = compress_cubin(compiled.asm["cubin"], image_arch)
        with open(os.path.join(out_dir, b["prefix"] + ".cubin"), "wb") as f:
            f.write(image)
        return {
            "args": b["args"],
            "launch": b["launch"],
            # Recorded so validate_abi can hold the launcher's args against the
            # signature the cubin was built from.
            "signature": b["signature"],
            "symbol": compiled.metadata.name,
            "shared": compiled.metadata.shared,
            # The compiled warp count, not the requested one: warp specialization
            # raises it (ttg.total-num-warps), and a blockDimX short of what the
            # kernel was built for is a wrong answer rather than an error.
            "block_x": 32 * compiled.metadata.num_warps,
        }

    # The C type the launcher must declare for each Triton scalar width. A narrower
    # or wider one reads the wrong bytes out of kernel_args on device.
    _ABI_CTYPES = {
        "i1": "bool",
        "i8": "int8_t",
        "i16": "int16_t",
        "i32": "int32_t",
        "i64": "int64_t",
        "u8": "uint8_t",
        "u16": "uint16_t",
        "u32": "uint32_t",
        "u64": "uint64_t",
        "fp32": "float",
        "fp64": "double",
    }

    def validate_abi(self, sidecar: dict) -> None:
        """Hold the launcher's `args` against the signature the cubin was built from.

        Two independent statements about one ABI: the signature decides what the cubin
        reads, `args` decides what the launcher pushes. A builder that adds a kernel
        parameter and forgets `args` otherwise ships a launcher that pushes one slot
        short, which is a wrong value on device rather than a compile error."""
        prefix = sidecar["prefix"]
        runtime = [
            s
            for s in (e.strip() for e in sidecar["signature"].split(","))
            if self._const_entry(s) is None
        ]
        args = sidecar["args"]
        if len(runtime) != len(args):
            raise RuntimeError(
                f"{prefix}: signature has {len(runtime)} runtime args but the "
                f"launcher pushes {len(args)}: {[a['name'] for a in args]}"
            )
        for spec, arg in zip(runtime, args):
            name, kind = arg["name"], arg["kind"]
            ty = spec.partition(":")[0]
            if ty.startswith("*") != (kind == "tensor"):
                raise RuntimeError(
                    f"{prefix}: signature has {spec!r} where the launcher pushes "
                    f"{name} as a {kind}"
                )
            if kind == "tensor":
                continue
            want = self._ABI_CTYPES.get(ty)
            if want is None:
                raise RuntimeError(
                    f"{prefix}: no C type known for signature entry {spec!r} ({name})"
                )
            if arg["ctype"] != want:
                raise RuntimeError(
                    f"{prefix}: {name} is {spec!r} in the signature, which is "
                    f"{want}, but the launcher declares {arg['ctype']}"
                )

    def gen_launcher(self, sidecar: dict) -> str:
        # Read at GENERATION time from beside the sidecar.
        cubin_path = os.path.join(sidecar["_dir"], sidecar["prefix"] + ".cubin")
        with open(cubin_path, "rb") as f:
            data = f.read()
        cubin_bytes = ",".join(str(x) for x in data)

        args = sidecar["args"]
        tparams, decls, ptrs = [], [], []
        for a in args:
            n = a["name"]
            if a["kind"] == "tensor":
                tparams.append(f"const at::Tensor& {n}")
                # const_data_ptr: data_ptr() would materialize a COW input.
                ptr = (
                    f"{n}.const_data_ptr()"
                    if a.get("read_only")
                    else f"{n}.mutable_data_ptr()"
                )
                decls.append(
                    f"  CUdeviceptr {n}_p = reinterpret_cast<CUdeviceptr>({ptr});"
                )
                ptrs.append(f"&{n}_p")
            else:
                tparams.append(f"{a['ctype']} {n}")
                ptrs.append(f"&{n}")
        launch = sidecar["launch"]
        shared = sidecar["shared"]
        shared_optin = (
            self.SHARED_OPTIN_TMPL.format(prefix=sidecar["prefix"], shared=shared)
            if shared > 49152
            else ""
        )
        return self.LAUNCHER_TMPL.format(
            prefix=sidecar["prefix"],
            symbol=sidecar["symbol"],
            shared_optin=shared_optin,
            cubin_len=len(data),
            cubin_bytes=cubin_bytes,
            tparams=", ".join(tparams),
            arg_decls="\n".join(decls),
            arg_ptrs=", ".join(ptrs),
            grid_x=launch["grid_x"],
            grid_y=launch.get("grid_y", "1"),
            grid_z=launch.get("grid_z", "1"),
            block_x=sidecar["block_x"],
            shared=sidecar["shared"],
        )


TOOLCHAINS: dict[str, Toolchain] = {
    tc.kind: tc for tc in (CuteDslToolchain(), TritonToolchain())
}


def _assert_link_exts_are_exportable(registry: dict[str, Toolchain]) -> None:
    """Every link input a kind names must be something it also exports.

    Generation links `if ext in link_exts`, so an ext the kind cannot produce
    contributes no link input: torch_cuda links green and the first call fails on an
    undefined symbol. Omitting link_exts entirely is the same silence, and the
    subset rule cannot catch it, so it is refused separately."""
    for tc in registry.values():
        if tc.link_exts is None:
            raise RuntimeError(
                f"toolchain {tc.kind}: link_exts is not declared. Name the "
                f"extensions that reach the linker, or () if this kind embeds its "
                f"artifact in the generated source; inheriting the default would "
                f"link nothing, which is the same as not shipping the kernels"
            )
        extra = sorted(set(tc.link_exts) - set(tc.artifact_exts))
        if extra:
            raise RuntimeError(
                f"toolchain {tc.kind}: link_exts {sorted(tc.link_exts)} is not a "
                f"subset of artifact_exts {sorted(tc.artifact_exts)}, so {extra} "
                f"can never be exported and its kernels would not be linked"
            )


_assert_link_exts_are_exportable(TOOLCHAINS)


def get_toolchain(kind: str) -> Toolchain:
    if kind not in TOOLCHAINS:
        raise RuntimeError(
            f"unknown toolchain kind {kind!r}; known: {sorted(TOOLCHAINS)}"
        )
    return TOOLCHAINS[kind]


def all_artifact_exts() -> set[str]:
    """Every extension some toolchain writes beside a sidecar.

    One notion of "kernel artifact" for both sweeps that hunt undescribed files --
    export's orphan check and generation's no-declaration check -- which computed
    separately could disagree about a new toolchain."""
    return {e for tc in TOOLCHAINS.values() for e in tc.artifact_exts}


def for_backend(backend: str) -> dict[str, Toolchain]:
    """The toolchains that can emit kernels for this torch build backend
    ("cuda" or "rocm"), per each kind's BACKENDS."""
    return {k: tc for k, tc in TOOLCHAINS.items() if tc.serves_backend(backend)}
