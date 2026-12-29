#!/usr/bin/env bash
# Regenerate protos/generated/kineto_track_event.{pbzero,descriptor}.h from
# protos/kineto_track_event.proto for CMake builds (which do not run protoc or
# Perfetto's protozero_plugin).
#
# Prerequisites:
#   - `protoc` (in PATH or via --protoc / PROTOC)
#   - Perfetto's `protozero_plugin` built from a Perfetto checkout
#     (in PATH or via --protozero-plugin / PROTOZERO_PLUGIN)
#
# Usage:
#   ./protos/update_generated.sh \
#     [--protoc /path/to/protoc] \
#     [--protozero-plugin /path/to/protozero_plugin]
set -euo pipefail

PROTOC="${PROTOC:-protoc}"
PROTOZERO_PLUGIN="${PROTOZERO_PLUGIN:-protozero_plugin}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --protoc)
      PROTOC="$2"
      shift 2
      ;;
    --protozero-plugin)
      PROTOZERO_PLUGIN="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LIBKINETO_DIR="$(cd "$HERE/.." && pwd)"
OUT_DIR="$HERE/generated"
mkdir -p "$OUT_DIR"

TMPDIR="$(mktemp -d)"
trap 'rm -rf "$TMPDIR"' EXIT

"$PROTOC" \
  -I "$LIBKINETO_DIR" \
  --plugin="protoc-gen-plugin=$PROTOZERO_PLUGIN" \
  --plugin_out="wrapper_namespace=pbzero:$TMPDIR" \
  protos/kineto_track_event.proto

"$PROTOC" \
  -I "$LIBKINETO_DIR" \
  --include_imports \
  --descriptor_set_out="$TMPDIR/kineto_track_event.descriptor" \
  protos/kineto_track_event.proto

python3 - "$TMPDIR/protos/kineto_track_event.pbzero.h" \
          "$TMPDIR/kineto_track_event.descriptor" \
          "$OUT_DIR" <<'PY'
import struct
import sys
from pathlib import Path

pbz_in, desc_in, out_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])

pbz = pbz_in.read_text()
old_pbz_inc = '''#include "perfetto/protozero/field_writer.h"
#include "perfetto/protozero/message.h"
#include "perfetto/protozero/packed_repeated_fields.h"
#include "perfetto/protozero/proto_decoder.h"
#include "perfetto/protozero/proto_utils.h"'''
new_pbz_inc = '''#ifdef KINETO_PERFETTO_AMALGAMATED
#include <perfetto.h>
#else
#include "perfetto/protozero/field_writer.h"
#include "perfetto/protozero/message.h"
#include "perfetto/protozero/packed_repeated_fields.h"
#include "perfetto/protozero/proto_decoder.h"
#include "perfetto/protozero/proto_utils.h"
#endif'''
if old_pbz_inc not in pbz:
  raise SystemExit("expected pbzero include block not found")
(out_dir / "kineto_track_event.pbzero.h").write_text(
    pbz.replace(old_pbz_inc, new_pbz_inc, 1)
)

raw = desc_in.read_bytes()
size = len(raw)
padded = raw + b"\x00" * ((8 - (size % 8)) % 8)
word_count = len(padded) // 8
le_words = struct.unpack(f"<{word_count}Q", padded)
be_words = struct.unpack(f">{word_count}Q", padded)

lines = [
    "/*",
    " * Copyright (c) Meta Platforms, Inc. and affiliates.",
    " * All rights reserved.",
    " *",
    " * This source code is licensed under the BSD-style license found in the",
    " * LICENSE file in the root directory of this source tree.",
    " */",
    "",
    "#ifndef KINETO_TRACK_EVENT_DESCRIPTOR_H_",
    "#define KINETO_TRACK_EVENT_DESCRIPTOR_H_",
    "",
    "#include <stddef.h>",
    "#include <stdint.h>",
    "#include <array>",
    "",
    "#ifdef KINETO_PERFETTO_AMALGAMATED",
    "#include <perfetto.h>",
    "#else",
    '#include "perfetto/base/compiler.h"',
    "#endif",
    "",
    "namespace kineto {",
    "",
    f"inline constexpr std::array<uint64_t, {word_count}> kKinetoTrackEventDescriptorWords{{{{",
    "#if PERFETTO_IS_LITTLE_ENDIAN()",
    *[f"    0x{w:016x}ULL," for w in le_words],
    "#else",
    *[f"    0x{w:016x}ULL," for w in be_words],
    "#endif",
    "}};",
    "struct KinetoTrackEventDescriptorView {",
    "  const uint64_t* words;",
    "",
    "  const uint8_t* data() const {",
    "    return reinterpret_cast<const uint8_t*>(words);",
    "  }",
    f"  constexpr size_t size() const {{ return {size}; }}",
    "  const uint8_t* begin() const { return data(); }",
    "  const uint8_t* end() const { return data() + size(); }",
    "};",
    "inline constexpr KinetoTrackEventDescriptorView kKinetoTrackEventDescriptor{kKinetoTrackEventDescriptorWords.data()};",
    "",
    "}  // namespace kineto",
    "",
    "#endif  // KINETO_TRACK_EVENT_DESCRIPTOR_H_",
    "",
]
(out_dir / "kineto_track_event.descriptor.h").write_text("\n".join(lines))
PY

echo "Updated $OUT_DIR/kineto_track_event.{pbzero,descriptor}.h"
