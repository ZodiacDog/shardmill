# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# Contributor: Korg (AI assistant, Grok Bot)
"""Three-way policy parity: Python (shardmill.policy) vs Rust (shardmill-rs CLI + libshardmill.so
via ctypes) vs SCRAWL v1.5.0 (rosetta), across every exhaustive input vector of the three gates
(64 + 48 + 48 = 160 vectors), plus .syn frame round-trip verification."""

from __future__ import annotations

import ctypes
import itertools
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

import pytest

from shardmill import policy

ROOT = Path(__file__).resolve().parents[1]
SCRAWL_DIR = ROOT / "scrawl"
RUST_DIR = ROOT / "rust"
RUST_BIN = RUST_DIR / "target" / "release" / "shardmill-rs"
RUST_LIB = RUST_DIR / "target" / "release" / "libshardmill.so"
ROSETTA_DEFAULT = Path("/workspace/scrawl-work/SCRAWL-v1.1/target/release/rosetta")

GATES: dict[str, dict[str, object]] = {
    "curation": {
        "file": "curation_gate.scrawl",
        "domain": list(itertools.product(range(4), range(4), range(2), range(2))),
        "py": policy.curation_gate,
        "symbol": "shardmill_curation_gate",
        "keys": ("decision", "tier"),
        "sample": [1, 2],
    },
    "pack": {
        "file": "pack_policy.scrawl",
        "domain": list(itertools.product(range(4), range(3), range(2), range(2))),
        "py": policy.pack_policy,
        "symbol": "shardmill_pack_policy",
        "keys": ("action", "flush_shard"),
        "sample": [1, 0],
    },
    "curriculum": {
        "file": "curriculum_gate.scrawl",
        "domain": list(itertools.product(range(4), range(3), range(2), range(2))),
        "py": policy.curriculum_gate,
        "symbol": "shardmill_curriculum_gate",
        "keys": ("sample_weight", "clip_mode"),
        "sample": [2, 0],
    },
}

EXPECTED_DOMAIN_SIZES = {"curation": 64, "pack": 48, "curriculum": 48}


def _find_rosetta() -> str | None:
    env = os.environ.get("ROSETTA")
    if env and os.path.isfile(env):
        return env
    found = shutil.which("rosetta")
    if found:
        return found
    return str(ROSETTA_DEFAULT) if ROSETTA_DEFAULT.is_file() else None


def _ensure_rust_built() -> None:
    if RUST_BIN.is_file() and RUST_LIB.is_file():
        return
    cargo = shutil.which("cargo")
    if cargo is None:
        pytest.fail("Rust artifacts missing and cargo not available to build them")
    subprocess.run(
        [cargo, "build", "--release"], cwd=RUST_DIR, check=True, capture_output=True, timeout=600
    )


@pytest.fixture(scope="module")
def rosetta() -> str:
    found = _find_rosetta()
    if not found:
        pytest.fail("SCRAWL rosetta binary not found (set ROSETTA)")
    version = subprocess.run([found, "--version"], capture_output=True, text=True, check=False)
    assert "1.5.0" in version.stdout, f"expected SCRAWL/ROSETTA 1.5.0, got {version.stdout!r}"
    return found


@pytest.fixture(scope="module")
def rust_lib() -> ctypes.CDLL:
    _ensure_rust_built()
    lib = ctypes.CDLL(str(RUST_LIB))
    for spec in GATES.values():
        fn = getattr(lib, str(spec["symbol"]))
        fn.argtypes = [ctypes.c_int32] * 4
        fn.restype = ctypes.c_int32
    return lib


@pytest.fixture(scope="module")
def rust_bin() -> str:
    _ensure_rust_built()
    return str(RUST_BIN)


def _unpack_pair(v: int) -> tuple[int, int]:
    return (v & 0xFF, (v >> 8) & 0xFF)


def _yielded(stdout: str) -> list[int]:
    match = re.search(r"yielded: \[(.*?)\]", stdout)
    if not match:
        return []
    return [int(x) for x in match.group(1).split(",") if x.strip()]


_INPUT_SET_RE = re.compile(r"^R9 = state\.compare_and_swap\(R[1-4], expected=0, new=\d+\)$")


def _render_inputs(source: str, values: tuple[int, ...]) -> str:
    """Substitute gate inputs.

    Source programs delimit their default inputs with @inputs markers. Decompiled .syn frames
    drop comments, so there the leading input-setting instructions are replaced instead.
    """
    lines = source.split("\n")
    sets = [
        f"R9 = state.compare_and_swap(R{i + 1}, expected=0, new={val})"
        for i, val in enumerate(values)
        if val
    ]
    if "# @inputs-begin" in lines:
        start, end = lines.index("# @inputs-begin"), lines.index("# @inputs-end")
        return "\n".join(lines[: start + 1] + sets + lines[end:])
    body = 0
    while body < len(lines) and _INPUT_SET_RE.match(lines[body]):
        body += 1
    return "\n".join(sets + lines[body:])


def _scrawl_eval(rosetta_bin: str, source: str) -> list[int]:
    fd, tmp_path = tempfile.mkstemp(suffix=".scrawl")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(source)
        proc = subprocess.run(
            [rosetta_bin, "run", tmp_path], capture_output=True, text=True, timeout=60, check=False
        )
    finally:
        os.unlink(tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert "halted: true" in proc.stdout
    return _yielded(proc.stdout)


def _rust_cli_eval(rust_bin: str, gate: str, values: tuple[int, ...]) -> tuple[int, int]:
    proc = subprocess.run(
        [rust_bin, "policy-check", "--gate", gate, *(str(v) for v in values)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    rows = json.loads(proc.stdout)
    assert len(rows) == 1 and rows[0]["gate"] == gate
    k1, k2 = GATES[gate]["keys"]  # type: ignore[misc]
    return (int(rows[0][k1]), int(rows[0][k2]))


def _all_vectors() -> list[tuple[str, tuple[int, ...]]]:
    return [
        (gate, tuple(v))
        for gate, spec in GATES.items()
        for v in spec["domain"]  # type: ignore[union-attr]
    ]


ALL_VECTORS = _all_vectors()


def test_exhaustive_domain_has_160_vectors() -> None:
    for gate, size in EXPECTED_DOMAIN_SIZES.items():
        assert len(GATES[gate]["domain"]) == size  # type: ignore[arg-type]
    assert len(ALL_VECTORS) == 160
    assert len(set(ALL_VECTORS)) == 160


@pytest.mark.parametrize(("gate", "values"), ALL_VECTORS, ids=[f"{g}-{'-'.join(map(str, v))}" for g, v in ALL_VECTORS])
def test_three_way_parity_per_vector(
    gate: str, values: tuple[int, ...], rosetta: str, rust_lib: ctypes.CDLL, rust_bin: str
) -> None:
    spec = GATES[gate]
    py_fn: Callable[..., tuple[int, int]] = spec["py"]  # type: ignore[assignment]
    py_out = tuple(py_fn(*values))

    ffi_fn = getattr(rust_lib, str(spec["symbol"]))
    rust_ffi_out = _unpack_pair(ffi_fn(*values))
    rust_cli_out = _rust_cli_eval(rust_bin, gate, values)

    source = (SCRAWL_DIR / str(spec["file"])).read_text(encoding="utf-8")
    scrawl_out = _scrawl_eval(rosetta, _render_inputs(source, values))

    assert list(py_out) == list(rust_ffi_out) == list(rust_cli_out) == scrawl_out, (
        f"{gate}{values}: python={py_out} rust_ffi={rust_ffi_out} "
        f"rust_cli={rust_cli_out} scrawl={scrawl_out}"
    )


def test_three_way_parity_aggregate_160(rosetta: str, rust_lib: ctypes.CDLL, rust_bin: str) -> None:
    agree = 0
    for gate, values in ALL_VECTORS:
        spec = GATES[gate]
        py_fn: Callable[..., tuple[int, int]] = spec["py"]  # type: ignore[assignment]
        py_out = list(py_fn(*values))
        ffi_out = list(_unpack_pair(getattr(rust_lib, str(spec["symbol"]))(*values)))
        cli_out = list(_rust_cli_eval(rust_bin, gate, values))
        source = (SCRAWL_DIR / str(spec["file"])).read_text(encoding="utf-8")
        scrawl_out = _scrawl_eval(rosetta, _render_inputs(source, values))
        if py_out == ffi_out == cli_out == scrawl_out:
            agree += 1
    assert agree == 160


@pytest.mark.parametrize("gate", sorted(GATES))
def test_rust_cli_policy_check_without_gate_returns_all_three(gate: str, rust_bin: str) -> None:
    values = (2, 1, 0, 1)
    proc = subprocess.run(
        [rust_bin, "policy-check", *(str(v) for v in values)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    rows = {row["gate"]: row for row in json.loads(proc.stdout)}
    assert set(rows) == {"curation", "pack", "curriculum"}
    k1, k2 = GATES[gate]["keys"]  # type: ignore[misc]
    expected = GATES[gate]["py"](*values)  # type: ignore[operator]
    assert (rows[gate][k1], rows[gate][k2]) == tuple(expected)


def test_rust_cli_exhaustive_ffi_self_check(rust_bin: str) -> None:
    proc = subprocess.run(
        [rust_bin, "policy-check"], capture_output=True, text=True, timeout=60, check=False
    )
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["ffi_parity"] is True
    assert summary["input_tuples_checked"] == 64


def test_rust_cli_rejects_bad_policy_arguments(rust_bin: str) -> None:
    for args in (["policy-check", "1", "2"], ["policy-check", "--gate", "nope"], ["policy-check", "a", "b", "c", "d"]):
        proc = subprocess.run([rust_bin, *args], capture_output=True, text=True, timeout=60, check=False)
        assert proc.returncode != 0, args


@pytest.mark.parametrize("gate", sorted(GATES))
def test_scrawl_source_checks_and_default_sample(gate: str, rosetta: str) -> None:
    spec = GATES[gate]
    path = SCRAWL_DIR / str(spec["file"])
    check = subprocess.run([rosetta, "check", str(path)], capture_output=True, text=True, check=False)
    assert check.returncode == 0, check.stderr + check.stdout
    run = subprocess.run([rosetta, "run", str(path)], capture_output=True, text=True, check=False)
    assert run.returncode == 0
    assert _yielded(run.stdout) == spec["sample"]


def _compile_hex(rosetta: str, path: Path) -> list[str]:
    proc = subprocess.run([rosetta, "compile", str(path)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.split()


@pytest.mark.parametrize("gate", sorted(GATES))
def test_syn_frame_round_trip(gate: str, rosetta: str, tmp_path: Path) -> None:
    spec = GATES[gate]
    src = SCRAWL_DIR / str(spec["file"])
    frame_path = SCRAWL_DIR / "frames" / str(spec["file"]).replace(".scrawl", ".syn")
    assert frame_path.is_file(), f"missing committed frame {frame_path}"

    compiled = _compile_hex(rosetta, src)
    assert compiled, "compile produced no frame"
    frame = bytes.fromhex("".join(compiled))
    assert frame[:4] == b"SCRW", "frame magic must be SCRW"
    assert frame == frame_path.read_bytes(), "compiled frame differs from committed .syn"

    decompiled = subprocess.run(
        [rosetta, "decompile", str(frame_path)], capture_output=True, text=True, check=False
    )
    assert decompiled.returncode == 0, decompiled.stderr
    assert decompiled.stdout.strip()
    round_src = tmp_path / "roundtrip.scrawl"
    round_src.write_text(decompiled.stdout, encoding="utf-8")
    assert _compile_hex(rosetta, round_src) == compiled, "decompile -> compile is not byte-identical"

    # The decompiled program must behave identically on every input vector.
    for values in spec["domain"]:  # type: ignore[union-attr]
        expected = list(spec["py"](*values))  # type: ignore[operator]
        got = _scrawl_eval(rosetta, _render_inputs(decompiled.stdout, tuple(values)))
        assert got == expected, f"{gate}{tuple(values)} after round trip: {got} != {expected}"


def test_syn_frames_detect_corruption(rosetta: str, tmp_path: Path) -> None:
    frame = (SCRAWL_DIR / "frames" / "pack_policy.syn").read_bytes()
    bad = bytearray(frame)
    bad[0] ^= 0xFF
    bad_path = tmp_path / "bad.syn"
    bad_path.write_bytes(bytes(bad))
    proc = subprocess.run([rosetta, "decompile", str(bad_path)], capture_output=True, text=True, check=False)
    assert proc.returncode != 0 or not proc.stdout.strip()


# ---------------------------------------------------------------------------
# Bucket helpers that feed the gates
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("chars", "expected"),
    [(0, 0), (31, 0), (32, 1), (199, 1), (200, 2), (1999, 2), (2000, 3), (10**6, 3)],
)
def test_length_bucket_boundaries(chars: int, expected: int) -> None:
    assert policy.length_bucket(chars) == expected


def test_length_bucket_custom_min() -> None:
    assert policy.length_bucket(9, min_chars=10) == 0
    assert policy.length_bucket(10, min_chars=10) == 1


@pytest.mark.parametrize(
    ("score", "expected"),
    [(0.0, 0), (0.2999, 0), (0.30, 1), (0.5499, 1), (0.55, 2), (0.7799, 2), (0.78, 3), (1.0, 3)],
)
def test_quality_bucket_boundaries(score: float, expected: int) -> None:
    assert policy.quality_bucket(score) == expected


@pytest.mark.parametrize(
    ("tokens", "ctx", "expected"),
    [
        (0, 2048, 0),
        (3, 2048, 0),
        (4, 2048, 1),
        (511, 2048, 1),
        (512, 2048, 2),
        (2048, 2048, 2),
        (2049, 2048, 3),
        (4, 8, 1),
        (5, 8, 2),
        (8, 8, 2),
        (9, 8, 3),
    ],
)
def test_seq_len_class(tokens: int, ctx: int, expected: int) -> None:
    assert policy.seq_len_class(tokens, ctx) == expected


@pytest.mark.parametrize(
    ("util", "expected"), [(0.0, 0), (0.4999, 0), (0.5, 1), (0.8499, 1), (0.85, 2), (1.0, 2)]
)
def test_bin_util_bucket(util: float, expected: int) -> None:
    assert policy.bin_util_bucket(util) == expected


@pytest.mark.parametrize(
    ("ratio", "expected"),
    [(0.0, 0), (0.6499, 0), (0.65, 1), (1.0, 1), (1.3499, 1), (1.35, 2), (2.4999, 2), (2.5, 3), (9.0, 3)],
)
def test_loss_ratio_bucket(ratio: float, expected: int) -> None:
    assert policy.loss_ratio_bucket(ratio) == expected


@pytest.mark.parametrize(
    ("grad", "max_grad", "expected"),
    [(0.5, 1.0, 0), (1.0, 1.0, 0), (1.5, 1.0, 1), (2.0, 1.0, 1), (2.01, 1.0, 2), (5.0, 0.0, 0), (3.0, 2.0, 1)],
)
def test_grad_norm_bucket(grad: float, max_grad: float, expected: int) -> None:
    assert policy.grad_norm_bucket(grad, max_grad) == expected


# ---------------------------------------------------------------------------
# Documented gate semantics (spot checks of the policy intent)
# ---------------------------------------------------------------------------


def test_curation_gate_semantics() -> None:
    assert policy.curation_gate(3, 3, 0, 1) == (policy.DECISION_DROP, policy.TIER_REJECT)
    assert policy.curation_gate(0, 3, 0, 0) == (policy.DECISION_DROP, policy.TIER_REJECT)
    assert policy.curation_gate(2, 0, 0, 0) == (policy.DECISION_DROP, policy.TIER_REJECT)
    assert policy.curation_gate(3, 3, 0, 0) == (policy.DECISION_KEEP, policy.TIER_HIGH_SIGNAL)
    assert policy.curation_gate(1, 3, 0, 0) == (policy.DECISION_KEEP, policy.TIER_STANDARD)
    assert policy.curation_gate(2, 3, 1, 0) == (policy.DECISION_KEEP, policy.TIER_STANDARD)
    assert policy.curation_gate(1, 3, 1, 0) == (policy.DECISION_DROP, policy.TIER_REJECT)


def test_pack_policy_semantics() -> None:
    assert policy.pack_policy(0, 0, 0, 0) == (policy.PACK_SKIP, 0)
    assert policy.pack_policy(1, 0, 0, 0) == (policy.PACK_BFD, 0)
    assert policy.pack_policy(2, 1, 1, 0) == (policy.PACK_ISOLATE_BLOCK, 0)
    assert policy.pack_policy(3, 0, 0, 0) == (policy.PACK_SPLIT_AND_PACK, 0)
    assert policy.pack_policy(3, 2, 0, 0) == (policy.PACK_SPLIT_AND_PACK, 1)
    assert policy.pack_policy(1, 0, 0, 1) == (policy.PACK_BFD, 1)


def test_curriculum_gate_semantics() -> None:
    assert policy.curriculum_gate(3, 2, 0, 1) == (policy.WEIGHT_SKIP, policy.CLIP_HARD)
    assert policy.curriculum_gate(0, 0, 0, 1) == (policy.WEIGHT_SKIP, policy.CLIP_NONE)
    assert policy.curriculum_gate(0, 0, 1, 1) == (policy.WEIGHT_NORMAL, policy.CLIP_NONE)
    assert policy.curriculum_gate(0, 0, 0, 0) == (policy.WEIGHT_NORMAL, policy.CLIP_NONE)
    assert policy.curriculum_gate(2, 1, 0, 1) == (policy.WEIGHT_HIGH_SIGNAL, policy.CLIP_SOFT)
    assert policy.curriculum_gate(1, 0, 0, 1) == (policy.WEIGHT_NORMAL, policy.CLIP_NONE)


def test_scrawl_check_script_passes_with_rust() -> None:
    _ensure_rust_built()
    proc = subprocess.run(
        [os.fspath(ROOT / ".venv" / "bin" / "python"), str(SCRAWL_DIR / "check_scrawl.py"),
         "--rust", str(RUST_BIN), "--json"],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        cwd=ROOT,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    data = json.loads(proc.stdout)
    assert data["ok"] is True
    assert sum(p["domain_size"] for p in data["programs"]) == 160
    assert data["rust"]["ok"] is True
    assert data["rust"]["checked"] == 160
