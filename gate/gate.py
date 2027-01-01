"""JSON baseline diff and regression gate for OV-ORT Gate reports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping

EXIT_OK = 0
EXIT_LATENCY_REGRESSION = 2
EXIT_NUMERICAL_DRIFT = 3
EXIT_MEMORY_SPIKE = 4
EXIT_MALFORMED_INPUT = 5

DEFAULT_MAX_LATENCY_RATIO = 1.15
DEFAULT_MAX_RSS_RATIO = 1.25
DEFAULT_MAX_ABS_ERR = 1e-2
DEFAULT_MIN_COSINE = 0.999


def _load_report(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"Report file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"Report root must be a JSON object: {path}")

    for section in ("metadata", "timing_ms", "memory", "correctness"):
        if not isinstance(data.get(section), dict):
            raise ValueError(f"Missing or invalid section '{section}' in {path}")

    for key in ("p50", "p95"):
        val = data["timing_ms"].get(key)
        if not isinstance(val, (int, float)) or val <= 0:
            raise ValueError(f"Invalid timing_ms.{key} in {path}: {val!r}")

    rss = data["memory"].get("peak_rss_mb")
    if not isinstance(rss, (int, float)) or rss <= 0:
        raise ValueError(f"Invalid memory.peak_rss_mb in {path}: {rss!r}")

    return data


def _format_pct_delta(base: float, cand: float) -> str:
    delta = ((cand - base) / base) * 100.0
    return f"{delta:+.2f}%"


def _render_table(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    max_latency_ratio: float,
    max_rss_ratio: float,
    max_abs_err: float,
    min_cosine: float,
    checks: list[tuple[str, bool]],
) -> str:
    base_p50 = float(baseline["timing_ms"]["p50"])
    cand_p50 = float(candidate["timing_ms"]["p50"])
    base_p95 = float(baseline["timing_ms"]["p95"])
    cand_p95 = float(candidate["timing_ms"]["p95"])
    base_rss = float(baseline["memory"]["peak_rss_mb"])
    cand_rss = float(candidate["memory"]["peak_rss_mb"])

    corr = candidate["correctness"]
    err_val = corr.get("max_abs_err")
    cos_val = corr.get("cosine_similarity")
    top1_val = corr.get("top1_match")

    status_map = dict(checks)
    lines = [
        f"### OV-ORT Gate Summary ({candidate['metadata'].get('provider', 'unknown')} vs {baseline['metadata'].get('provider', 'unknown')})",
        "",
        "| Metric | Baseline | Candidate | Delta / Limit | Status |",
        "| :--- | ---: | ---: | :--- | :--- |",
        f"| p50 (ms) | {base_p50:.4f} | {cand_p50:.4f} | {_format_pct_delta(base_p50, cand_p50)} | INFO |",
        f"| p95 (ms) | {base_p95:.4f} | {cand_p95:.4f} | {_format_pct_delta(base_p95, cand_p95)} (<= {base_p95 * max_latency_ratio:.4f}) | {'PASS' if status_map['latency'] else 'FAIL'} |",
        f"| peak_rss (MB) | {base_rss:.2f} | {cand_rss:.2f} | {_format_pct_delta(base_rss, cand_rss)} (<= {base_rss * max_rss_ratio:.2f}) | {'PASS' if status_map['memory'] else 'FAIL'} |",
        f"| max_abs_err | - | {'null' if err_val is None else f'{err_val:.6e}'} | <= {max_abs_err:.1e} | {'PASS' if status_map['drift'] else 'FAIL'} |",
        f"| cosine_similarity | - | {'null' if cos_val is None else f'{cos_val:.6f}'} | >= {min_cosine} | {'PASS' if status_map['drift'] else 'FAIL'} |",
        f"| top1_match | - | {'null' if top1_val is None else str(top1_val).lower()} | true | {'PASS' if status_map['drift'] else 'FAIL'} |",
    ]
    return "\n".join(lines)


def evaluate_reports(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    max_latency_ratio: float = DEFAULT_MAX_LATENCY_RATIO,
    max_rss_ratio: float = DEFAULT_MAX_RSS_RATIO,
    max_abs_err: float = DEFAULT_MAX_ABS_ERR,
    min_cosine: float = DEFAULT_MIN_COSINE,
) -> tuple[int, str]:
    """Evaluate candidate against baseline and return (exit_code, markdown_summary)."""
    base_p95 = float(baseline["timing_ms"]["p95"])
    cand_p95 = float(candidate["timing_ms"]["p95"])
    base_rss = float(baseline["memory"]["peak_rss_mb"])
    cand_rss = float(candidate["memory"]["peak_rss_mb"])

    corr = candidate["correctness"]
    err_val = corr.get("max_abs_err")
    cos_val = corr.get("cosine_similarity")
    top1_val = corr.get("top1_match")

    latency_ok = cand_p95 <= base_p95 * max_latency_ratio
    memory_ok = cand_rss <= base_rss * max_rss_ratio

    drift_ok = True
    if err_val is not None:
        if not isinstance(err_val, (int, float)):
            raise ValueError(f"Invalid correctness.max_abs_err: {err_val!r}")
        drift_ok = drift_ok and (float(err_val) <= max_abs_err)
    if cos_val is not None:
        if not isinstance(cos_val, (int, float)):
            raise ValueError(f"Invalid correctness.cosine_similarity: {cos_val!r}")
        drift_ok = drift_ok and (float(cos_val) >= min_cosine)
    if top1_val is not None:
        if not isinstance(top1_val, bool):
            raise ValueError(f"Invalid correctness.top1_match: {top1_val!r}")
        drift_ok = drift_ok and top1_val

    checks = [
        ("latency", latency_ok),
        ("drift", drift_ok),
        ("memory", memory_ok),
    ]
    summary = _render_table(
        baseline,
        candidate,
        max_latency_ratio,
        max_rss_ratio,
        max_abs_err,
        min_cosine,
        checks,
    )

    if not latency_ok:
        return EXIT_LATENCY_REGRESSION, summary
    if not drift_ok:
        return EXIT_NUMERICAL_DRIFT, summary
    if not memory_ok:
        return EXIT_MEMORY_SPIKE, summary
    return EXIT_OK, summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare OV-ORT Gate candidate.json against baseline.json."
    )
    parser.add_argument("--baseline", required=True, type=Path, help="Path to baseline JSON")
    parser.add_argument("--candidate", required=True, type=Path, help="Path to candidate JSON")
    parser.add_argument(
        "--max-latency-ratio",
        type=float,
        default=DEFAULT_MAX_LATENCY_RATIO,
        help="Max allowed candidate/baseline p95 ratio (default: 1.15)",
    )
    parser.add_argument(
        "--max-rss-ratio",
        type=float,
        default=DEFAULT_MAX_RSS_RATIO,
        help="Max allowed candidate/baseline peak RSS ratio (default: 1.25)",
    )
    parser.add_argument(
        "--max-abs-err",
        type=float,
        default=DEFAULT_MAX_ABS_ERR,
        help="Max allowed absolute tensor error (default: 1e-2)",
    )
    parser.add_argument(
        "--min-cosine",
        type=float,
        default=DEFAULT_MIN_COSINE,
        help="Min allowed cosine similarity (default: 0.999)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        baseline = _load_report(args.baseline)
        candidate = _load_report(args.candidate)
        exit_code, summary = evaluate_reports(
            baseline,
            candidate,
            max_latency_ratio=args.max_latency_ratio,
            max_rss_ratio=args.max_rss_ratio,
            max_abs_err=args.max_abs_err,
            min_cosine=args.min_cosine,
        )
    except ValueError as exc:
        print(f"[GATE VALIDATION ERROR] {exc}", file=sys.stderr)
        return EXIT_MALFORMED_INPUT

    print(summary)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
