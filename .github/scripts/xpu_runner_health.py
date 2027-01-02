#!/usr/bin/env python3
"""Check XPU runner health with xpu-smi.

Exits 1 when the runner should not be used, so that setup-xpu takes the runner
offline: xpu-smi cannot read the devices, a health status is Critical, or the
cards are not connected by Xe Link when --require-xe-link is set. Problems that
only slow tests down are reported as warnings.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from typing import Any


def xpu_smi(errors: list[str], *args: str) -> str | None:
    cmd = f"xpu-smi {' '.join(args)}"
    # Level Zero init can fail while another runner on the same host is running
    # xpu-smi, so retry before declaring the runner unhealthy
    for attempt in range(3):
        if attempt:
            time.sleep(15)
        try:
            proc = subprocess.run(
                ["xpu-smi", *args], capture_output=True, text=True, timeout=60
            )
        except (OSError, subprocess.TimeoutExpired) as e:
            error = f"{cmd} failed: {e}"
            continue
        if proc.returncode == 0:
            return proc.stdout
        error = f"{cmd} failed: {proc.stdout}{proc.stderr}"
    errors.append(error)
    return None


def xpu_smi_json(errors: list[str], *args: str) -> Any:
    out = xpu_smi(errors, *args)
    if out is None:
        return None
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        errors.append(f"xpu-smi {' '.join(args)} did not return JSON: {out}")
        return None


def check_health(errors: list[str]) -> list[int]:
    health = xpu_smi_json(errors, "health", "-l", "-j")
    if health is None:
        return []
    devices = health.get("device_list") or []
    if not devices:
        errors.append(f"xpu-smi health -l -j found no devices: {health}")
    for dev in devices:
        for component, info in dev.items():
            if not isinstance(info, dict):
                continue
            status = info.get("status")
            msg = f"GPU {dev['device_id']} {component}: {status}, {info.get('description')}"
            if status == "Critical":
                errors.append(msg)
            elif status == "Warning":
                print(f"::warning::{msg}")
    return [dev["device_id"] for dev in devices]


def check_frequency(errors: list[str], ids: list[int], min_mhz: int) -> None:
    # The configured max frequency, since the current one is 0 on an idle GPU
    for device_id in ids:
        config = xpu_smi_json(errors, "config", "-d", str(device_id), "-j")
        if config is None:
            continue
        for tile in config["tile_config_data"]:
            max_mhz = tile["max_frequency"]
            if max_mhz < min_mhz:
                print(
                    f"::warning::GPU {tile['tile_id']} max frequency is {max_mhz} MHz,"
                    f" below {min_mhz} MHz, so tests will run slower"
                )


def check_xe_link(errors: list[str]) -> None:
    out = xpu_smi(errors, "topology", "-m")
    if out is None:
        return
    lines = out.splitlines()
    header = next((line for line in lines if line.lstrip().startswith("GPU")), None)
    if header is None:
        errors.append(f"Could not read the GPUs from xpu-smi topology -m: {out}")
        return
    cols = re.findall(r"GPU (\d+)/(\d+)", header)
    not_linked = []
    for line in lines:
        m = re.match(r"GPU (\d+)/(\d+)\s+(.*)", line)
        if m is None:
            continue
        row_card, row_tile, cells = m.groups()
        for (card, tile), cell in zip(cols, cells.split()):
            # The matrix is symmetric, so only look above the diagonal
            if int(card) > int(row_card) and not cell.startswith("XL"):
                not_linked.append(f"{row_card}/{row_tile}-{card}/{tile} {cell}")
    if not_linked:
        errors.append(
            "GPUs on different cards are not connected by Xe Link: "
            + ", ".join(not_linked)
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-frequency", type=int, default=1600)
    parser.add_argument("--require-xe-link", action="store_true")
    args = parser.parse_args()

    errors: list[str] = []
    device_ids = check_health(errors)
    check_frequency(errors, device_ids, args.min_frequency)
    if args.require_xe_link:
        check_xe_link(errors)

    for error in errors:
        print(f"::error::{error}")
    if errors:
        print(
            "Please file an issue on pytorch/pytorch reporting the faulty runner."
            " Include a link to the runner logs so the runner can be identified"
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
