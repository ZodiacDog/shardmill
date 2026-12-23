#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# Contributor: Korg (AI assistant, Grok Bot)
"""Compile, round-trip, and exhaustively verify shardmill SCRAWL policy programs.

Usage:
  python3 scrawl/check_scrawl.py [--rust rust/target/release/shardmill-rs] [--write-frames] [--json]
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from shardmill import policy

PROGRAMS: dict[str, dict[str, Any]] = {
    "curation_gate.scrawl": {
        "registers": ["R1", "R2", "R3", "R4"],
        "domain": list(itertools.product(range(4), range(4), range(2), range(2))),
        "expected": lambda i: list(policy.curation_gate(*i)),
        "sample": [1, 2],
    },
    "pack_policy.scrawl": {
        "registers": ["R1", "R2", "R3", "R4"],
        "domain": list(itertools.product(range(4), range(3), range(2), range(2))),
        "expected": lambda i: list(policy.pack_policy(*i)),
        "sample": [1, 0],
    },
    "curriculum_gate.scrawl": {
        "registers": ["R1", "R2", "R3", "R4"],
        "domain": list(itertools.product(range(4), range(3), range(2), range(2))),
        "expected": lambda i: list(policy.curriculum_gate(*i)),
        "sample": [2, 0],
    },
    "admission_v2_gate.scrawl": {
        "registers": ["R1", "R2", "R3", "R4"],
        "domain": list(itertools.product(range(2), range(2), range(2), range(3))),
        "expected": lambda i: list(policy.admission_v2_gate(*i)),
        "sample": [2, 1],
    },
}

RUST_KEYS = {
    "curation_gate.scrawl": "curation_gate",
    "pack_policy.scrawl": "pack_policy",
    "curriculum_gate.scrawl": "curriculum_gate",
    "admission_v2_gate.scrawl": "admission_v2_gate",
}


def find_rosetta() -> str | None:
    env = os.environ.get("ROSETTA")
    if env and os.path.isfile(env):
        return env
    found = shutil.which("rosetta")
    if found:
        return found
    candidate = "/workspace/scrawl-work/SCRAWL-v1.1/target/release/rosetta"
    return candidate if os.path.isfile(candidate) else None


def run(rosetta: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([rosetta, *args], capture_output=True, text=True, timeout=60, check=False)


def yielded(output: str) -> list[int]:
    match = re.search(r"yielded: \[(.*?)\]", output)
    return [int(x) for x in match.group(1).split(",") if x.strip()] if match else []


def render_inputs(source: str, registers: list[str], values: tuple[int, ...]) -> str:
    lines = source.split("\n")
    start, end = lines.index("# @inputs-begin"), lines.index("# @inputs-end")
    sets = [
        f"R9 = state.compare_and_swap({reg}, expected=0, new={val})"
        for reg, val in zip(registers, values, strict=True)
        if val
    ]
    return "\n".join(lines[: start + 1] + sets + lines[end:])


def run_source(rosetta: str, source: str) -> tuple[int, list[int], str]:
    with tempfile.NamedTemporaryFile("w", suffix=".scrawl", delete=False, encoding="utf-8") as tmp:
        tmp.write(source)
        tmp_path = tmp.name
    try:
        result = run(rosetta, "run", tmp_path)
    finally:
        os.unlink(tmp_path)
    return result.returncode, yielded(result.stdout), result.stderr


def check_program(rosetta: str, name: str, write: bool) -> dict[str, Any]:
    path = os.path.join(HERE, name)
    frame_path = os.path.join(HERE, "frames", name.replace(".scrawl", ".syn"))
    check = run(rosetta, "check", path)
    original = run(rosetta, "compile", path).stdout.split()
    frame = bytes.fromhex("".join(original)) if original else b""
    if write:
        os.makedirs(os.path.dirname(frame_path), exist_ok=True)
        with open(frame_path, "wb") as handle:
            handle.write(frame)
    committed = b""
    if os.path.isfile(frame_path):
        with open(frame_path, "rb") as handle:
            committed = handle.read()
    decompiled = run(rosetta, "decompile", frame_path).stdout if committed else ""
    with tempfile.NamedTemporaryFile("w", suffix=".scrawl", delete=False, encoding="utf-8") as tmp:
        tmp.write(decompiled)
        tmp_path = tmp.name
    try:
        again = run(rosetta, "compile", tmp_path).stdout.split()
    finally:
        os.unlink(tmp_path)

    spec = PROGRAMS[name]
    sample_out = yielded(run(rosetta, "run", path).stdout)
    with open(path, encoding="utf-8") as handle:
        source = handle.read()

    mismatches: list[dict[str, Any]] = []
    for values in spec["domain"]:
        expected = spec["expected"](values)
        rendered = render_inputs(source, spec["registers"], values)
        rc, got, err = run_source(rosetta, rendered)
        if rc != 0 or got != expected:
            mismatches.append({"inputs": list(values), "expected": expected, "got": got, "err": err})

    ok = (
        check.returncode == 0
        and bool(frame)
        and frame == committed
        and original == again
        and sample_out == spec["sample"]
        and not mismatches
    )
    return {
        "program": name,
        "ok": ok,
        "frame_bytes": len(frame),
        "round_trip": original == again,
        "frame_matches_committed": frame == committed,
        "sample_ok": sample_out == spec["sample"],
        "domain_size": len(spec["domain"]),
        "mismatches": mismatches,
    }


GATE_OUTPUT_KEYS = {
    "curation_gate": ("decision", "tier"),
    "pack_policy": ("action", "flush_shard"),
    "curriculum_gate": ("sample_weight", "clip_mode"),
    "admission_v2_gate": ("admission_action", "route"),
}
GATE_CLI_NAMES = {
    "curation_gate": "curation",
    "pack_policy": "pack",
    "curriculum_gate": "curriculum",
    "admission_v2_gate": "admission_v2",
}


def check_rust_parity(rust_bin: str) -> dict[str, Any]:
    """Compare Rust shardmill-rs policy-check output against Python for every exhaustive vector."""
    mismatches: list[dict[str, Any]] = []
    total = 0
    for scrawl_name, rust_key in RUST_KEYS.items():
        spec = PROGRAMS[scrawl_name]
        k1, k2 = GATE_OUTPUT_KEYS[rust_key]
        for values in spec["domain"]:
            total += 1
            expected = spec["expected"](values)
            proc = subprocess.run(
                [rust_bin, "policy-check", "--gate", GATE_CLI_NAMES[rust_key], *(str(v) for v in values)],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            got: Any = None
            if proc.returncode == 0:
                try:
                    rows = json.loads(proc.stdout)
                    got = [int(rows[0][k1]), int(rows[0][k2])]
                except (ValueError, KeyError, IndexError, TypeError):
                    got = None
            if got != expected:
                mismatches.append(
                    {"policy": rust_key, "inputs": list(values), "expected": expected, "got": got}
                )
    return {"ok": not mismatches, "checked": total, "mismatches": mismatches}


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify shardmill SCRAWL policies.")
    parser.add_argument("--rust", default=None, help="Path to shardmill-rs binary for 3-way parity.")
    parser.add_argument("--write-frames", action="store_true", help="Write compiled .syn frames.")
    parser.add_argument("--json", action="store_true", help="Emit JSON summary.")
    args = parser.parse_args()

    rosetta = find_rosetta()
    if not rosetta:
        print("ERROR: rosetta binary not found (set ROSETTA or install SCRAWL 1.5.0)", file=sys.stderr)
        return 2

    results = [check_program(rosetta, name, args.write_frames) for name in PROGRAMS]
    rust_res = check_rust_parity(args.rust) if args.rust else None
    all_ok = all(r["ok"] for r in results) and (rust_res["ok"] if rust_res is not None else True)

    if args.json:
        print(json.dumps({"ok": all_ok, "programs": results, "rust": rust_res}, indent=2))
    else:
        total_cases = sum(r["domain_size"] for r in results)
        for r in results:
            status = "PASS" if r["ok"] else "FAIL"
            print(
                f"[{status}] {r['program']}: {r['domain_size']}/{r['domain_size']} cases, "
                f"{r['frame_bytes']}B .syn, round_trip={r['round_trip']}"
            )
            if r["mismatches"]:
                print("  first mismatch:", r["mismatches"][0])
        if rust_res is not None:
            rstatus = "PASS" if rust_res["ok"] else "FAIL"
            print(f"[{rstatus}] rust 3-way parity: {rust_res.get('checked', 0)}/{total_cases} cases")
            if rust_res.get("mismatches"):
                print("  first rust mismatch:", rust_res["mismatches"][0])
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
