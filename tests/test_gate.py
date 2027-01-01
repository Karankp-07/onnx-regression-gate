"""Unit tests for drift math, gate thresholds, and exit codes."""

from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from gate.drift import compute_drift, load_tensor_f32
from gate.gate import (
    EXIT_LATENCY_REGRESSION,
    EXIT_MALFORMED_INPUT,
    EXIT_MEMORY_SPIKE,
    EXIT_NUMERICAL_DRIFT,
    EXIT_OK,
    evaluate_reports,
    main as gate_main,
)


def _sample_report() -> dict:
    return {
        "metadata": {
            "model": "resnet_tiny.onnx",
            "provider": "cpu",
            "ort_version": "1.32.0",
            "cache_enabled": False,
            "threads": 4,
            "warmup_iters": 10,
            "timed_iters": 100,
        },
        "timing_ms": {
            "load_cold": 10.0,
            "load_warm": None,
            "p50": 1.0,
            "p95": 2.0,
        },
        "memory": {
            "peak_rss_mb": 100.0,
        },
        "correctness": {
            "max_abs_err": 0.0,
            "cosine_similarity": 1.0,
            "top1_match": True,
        },
        "status": "OK",
    }


def test_drift_identical_vectors() -> None:
    ref = np.array([0.1, 2.5, -0.4, 0.9], dtype=np.float32)
    res = compute_drift(ref, ref.copy(), k=2)
    assert res.max_abs_err == 0.0
    assert res.cosine_similarity == pytest.approx(1.0)
    assert res.top1_match is True
    assert res.topk_match is True


def test_drift_detects_spike_and_top1_flip() -> None:
    ref = np.array([1.0, 2.0, 0.1], dtype=np.float32)
    cand = np.array([2.5, 1.9, 0.1], dtype=np.float32)
    res = compute_drift(ref, cand, k=2)
    assert res.max_abs_err == pytest.approx(1.5)
    assert res.top1_match is False
    assert res.topk_match is True


def test_drift_zero_vectors() -> None:
    zeros = np.zeros(4, dtype=np.float32)
    res = compute_drift(zeros, zeros)
    assert res.max_abs_err == 0.0
    assert res.cosine_similarity == 1.0
    assert res.top1_match is True


def test_drift_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        compute_drift(np.zeros(4, dtype=np.float32), np.zeros(5, dtype=np.float32))


def test_load_tensor_f32_rejects_bad_size(tmp_path: Path) -> None:
    bad = tmp_path / "bad.bin"
    bad.write_bytes(b"\x01\x02\x03")
    with pytest.raises(ValueError, match="Invalid float32 binary size"):
        load_tensor_f32(bad)


def test_gate_passes_within_thresholds() -> None:
    base = _sample_report()
    cand = copy.deepcopy(base)
    cand["timing_ms"]["p95"] = 2.28  # +14%, within 15%
    cand["memory"]["peak_rss_mb"] = 124.0  # +24%, within 25%
    cand["correctness"] = {
        "max_abs_err": 1e-4,
        "cosine_similarity": 0.9999,
        "top1_match": True,
    }
    code, summary = evaluate_reports(base, cand)
    assert code == EXIT_OK
    assert "PASS" in summary


def test_gate_fails_latency_regression() -> None:
    base = _sample_report()
    cand = copy.deepcopy(base)
    cand["timing_ms"]["p95"] = 2.50  # +25% > 15%
    code, _ = evaluate_reports(base, cand)
    assert code == EXIT_LATENCY_REGRESSION


def test_gate_fails_numerical_drift_err() -> None:
    base = _sample_report()
    cand = copy.deepcopy(base)
    cand["correctness"]["max_abs_err"] = 0.05  # > 1e-2
    code, _ = evaluate_reports(base, cand)
    assert code == EXIT_NUMERICAL_DRIFT


def test_gate_fails_numerical_drift_cosine() -> None:
    base = _sample_report()
    cand = copy.deepcopy(base)
    cand["correctness"]["cosine_similarity"] = 0.95  # < 0.999
    code, _ = evaluate_reports(base, cand)
    assert code == EXIT_NUMERICAL_DRIFT


def test_gate_fails_numerical_drift_top1() -> None:
    base = _sample_report()
    cand = copy.deepcopy(base)
    cand["correctness"]["top1_match"] = False
    code, _ = evaluate_reports(base, cand)
    assert code == EXIT_NUMERICAL_DRIFT


def test_gate_fails_memory_spike() -> None:
    base = _sample_report()
    cand = copy.deepcopy(base)
    cand["memory"]["peak_rss_mb"] = 130.0  # +30% > 25%
    code, _ = evaluate_reports(base, cand)
    assert code == EXIT_MEMORY_SPIKE


def test_gate_cli_malformed_and_missing(tmp_path: Path) -> None:
    base_path = tmp_path / "base.json"
    bad_path = tmp_path / "bad.json"
    base_path.write_text(json.dumps(_sample_report()), encoding="utf-8")
    bad_path.write_text("{not json", encoding="utf-8")

    assert gate_main(["--baseline", str(base_path), "--candidate", str(bad_path)]) == EXIT_MALFORMED_INPUT
    assert gate_main(["--baseline", str(tmp_path / "missing.json"), "--candidate", str(base_path)]) == EXIT_MALFORMED_INPUT


def test_runner_malformed_shape_fixture_exits_5() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    runner = repo_root / "build" / "ov_ort_runner"
    if not runner.is_file():
        pytest.skip("ov_ort_runner binary not built")

    proc = subprocess.run(
        [
            str(runner),
            "--model", str(repo_root / "fixtures" / "models" / "resnet_tiny.onnx"),
            "--input", str(repo_root / "fixtures" / "inputs" / "malformed_shape.bin"),
            "--provider", "cpu",
            "--out", str(repo_root / "build" / "should_not_exist.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == EXIT_MALFORMED_INPUT
    assert "Input shape mismatch" in proc.stderr


def test_runner_openvino_flag_gated_exits_5() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    runner = repo_root / "build" / "ov_ort_runner"
    if not runner.is_file():
        pytest.skip("ov_ort_runner binary not built")

    proc = subprocess.run(
        [
            str(runner),
            "--model", str(repo_root / "fixtures" / "models" / "resnet_tiny.onnx"),
            "--input", str(repo_root / "fixtures" / "inputs" / "sample_01.bin"),
            "--provider", "openvino",
            "--cache-dir", str(repo_root / "build" / "test_ov_cache"),
            "--out", str(repo_root / "build" / "should_not_exist_ov.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == EXIT_OK:
        pytest.skip("ov_ort_runner was built with OpenVINO enabled")
    assert proc.returncode == EXIT_MALFORMED_INPUT
    assert "OpenVINO Execution Provider is disabled" in proc.stderr


def test_runner_cpu_emits_valid_schema(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    runner = repo_root / "build" / "ov_ort_runner"
    if not runner.is_file():
        pytest.skip("ov_ort_runner binary not built")

    out_json = tmp_path / "candidate.json"
    proc = subprocess.run(
        [
            str(runner),
            "--model", str(repo_root / "fixtures" / "models" / "resnet_tiny.onnx"),
            "--input", str(repo_root / "fixtures" / "inputs" / "sample_01.bin"),
            "--provider", "cpu",
            "--warmup", "5",
            "--iters", "20",
            "--threads", "2",
            "--ref-output", str(repo_root / "fixtures" / "inputs" / "ref_output_cpu.bin"),
            "--out", str(out_json),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == EXIT_OK, proc.stderr
    report = json.loads(out_json.read_text(encoding="utf-8"))

    for key in ("metadata", "timing_ms", "memory", "correctness", "status"):
        assert key in report
    assert report["status"] == "OK"
    assert report["metadata"]["provider"] == "cpu"
    assert report["timing_ms"]["p50"] <= report["timing_ms"]["p95"]
    assert report["memory"]["peak_rss_mb"] > 0.0
    assert report["correctness"]["max_abs_err"] == 0.0
    assert report["correctness"]["cosine_similarity"] == pytest.approx(1.0)
    assert report["correctness"]["top1_match"] is True


def test_runner_missing_model_exits_5(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    runner = repo_root / "build" / "ov_ort_runner"
    if not runner.is_file():
        pytest.skip("ov_ort_runner binary not built")

    proc = subprocess.run(
        [
            str(runner),
            "--model", str(tmp_path / "does_not_exist.onnx"),
            "--input", str(repo_root / "fixtures" / "inputs" / "sample_01.bin"),
            "--out", str(tmp_path / "out.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == EXIT_MALFORMED_INPUT
    assert "Model file not found" in proc.stderr


def test_runner_wrong_ref_output_size_exits_5(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    runner = repo_root / "build" / "ov_ort_runner"
    if not runner.is_file():
        pytest.skip("ov_ort_runner binary not built")

    bad_ref = tmp_path / "bad_ref.bin"
    np.zeros(4, dtype=np.float32).tofile(bad_ref)

    proc = subprocess.run(
        [
            str(runner),
            "--model", str(repo_root / "fixtures" / "models" / "resnet_tiny.onnx"),
            "--input", str(repo_root / "fixtures" / "inputs" / "sample_01.bin"),
            "--warmup", "1",
            "--iters", "2",
            "--ref-output", str(bad_ref),
            "--out", str(tmp_path / "out.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == EXIT_MALFORMED_INPUT
    assert "mismatch" in proc.stderr.lower()


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--warmup", "-1"],
        ["--iters", "0"],
        ["--threads", "0"],
        ["--provider", "tpu"],
    ],
)
def test_runner_bad_cli_args_exits_5(tmp_path: Path, extra_args: list[str]) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    runner = repo_root / "build" / "ov_ort_runner"
    if not runner.is_file():
        pytest.skip("ov_ort_runner binary not built")

    proc = subprocess.run(
        [
            str(runner),
            "--model", str(repo_root / "fixtures" / "models" / "resnet_tiny.onnx"),
            "--input", str(repo_root / "fixtures" / "inputs" / "sample_01.bin"),
            "--out", str(tmp_path / "out.json"),
            *extra_args,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == EXIT_MALFORMED_INPUT


def test_gate_cli_pass_prints_markdown_table(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base_path = tmp_path / "base.json"
    cand_path = tmp_path / "cand.json"
    report = _sample_report()
    base_path.write_text(json.dumps(report), encoding="utf-8")
    cand_path.write_text(json.dumps(report), encoding="utf-8")

    code = gate_main(["--baseline", str(base_path), "--candidate", str(cand_path)])
    captured = capsys.readouterr()
    assert code == EXIT_OK
    assert "| Metric | Baseline | Candidate |" in captured.out
    assert "PASS" in captured.out


def test_gate_rejects_invalid_schema_values(tmp_path: Path) -> None:
    base_path = tmp_path / "base.json"
    cand_path = tmp_path / "cand.json"
    base = _sample_report()
    bad = copy.deepcopy(base)
    bad["timing_ms"]["p95"] = -1.0
    base_path.write_text(json.dumps(base), encoding="utf-8")
    cand_path.write_text(json.dumps(bad), encoding="utf-8")

    assert gate_main(["--baseline", str(base_path), "--candidate", str(cand_path)]) == EXIT_MALFORMED_INPUT
