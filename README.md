# ONNX Regression Gate

[![ONNX Regression Gate](https://github.com/Karankp-07/onnx-regression-gate/actions/workflows/gate.yml/badge.svg)](https://github.com/Karankp-07/onnx-regression-gate/actions/workflows/gate.yml)

Cross-runtime validation and regression harness for ONNX models. Runs a native C++ ONNX Runtime runner (CPU, optional CUDA, optional OpenVINO EP) with warmup-adjusted latency and peak RSS capture, then compares candidate JSON reports against a committed baseline to fail pull requests on numerical drift, latency regressions, or memory spikes.

## Why / Where It's Used

In ML deployment pipelines, runtime upgrades, quantization (`FP32` to `FP16`/`INT8`), or backend switches (CPU, CUDA, OpenVINO) rarely crash loudly. Instead, they cause two silent failures:

- **Numerical drift:** Changed kernels, graph fusions, or rounding rules return valid tensor shapes with degraded predictions.
- **Latency or memory regressions:** Unintended CPU fallbacks, missed cache reuse, or driver updates spike `p95` latency or peak RSS without breaking API contracts.

Use this harness in CI/CD (GitHub Actions, GitLab CI, nightly hardware runners) to gate model exports, runtime upgrades, and backend changes before merging to production.

## Architecture

```mermaid
flowchart LR
    M["Model (.onnx) + Input (.bin)"] --> R["C++ Runner (ov_ort_runner)"]
    R -->|"CPU / CUDA / OpenVINO EP"| W["Warmup (10) + Timed Loop (100)"]
    W -->|"p50, p95, peak RSS, drift"| J["candidate.json"]
    B["baseline.json"] --> G["gate.py"]
    J --> G
    G -->|"Exit 0 / 2 / 3 / 4 / 5"| CI["CI Pass / Fail + Diff Table"]
```

Each run executes a four-stage pipeline:

1. **Session & Backend Setup (`runner/main.cpp`)**: Loads the target `.onnx` model on `cpu`, `cuda`, or `openvino`. Optional backends are compile-time gated (`-DENABLE_CUDA=ON`, `-DENABLE_OPENVINO=ON`) so CPU-only CI builds cleanly without vendor SDKs. When OpenVINO `cache_dir` is enabled, cold and warm load times are recorded separately.
2. **Warmup & Timed Loop (`runner/metrics.hpp`)**: Runs unmeasured warmup iterations (default `10`), then `N` timed iterations (default `100`) using `std::chrono::steady_clock` (monotonic). Computes `p50`, `p95`, and process peak RSS (`getrusage`). No Python runtime loop runs during timed inference.
3. **Numerical Drift Check (`runner/metrics.hpp`, `gate/drift.py`)**: Compares candidate output tensors against a golden FP32 CPU reference using:
   - `max_abs_err`: `max_i |y_i - y_hat_i|`
   - `cosine_similarity`: `(y . y_hat) / (||y||_2 * ||y_hat||_2)`
   - `top1_match` / `topk_match`: predicted class agreement
4. **JSON Regression Gate (`gate/gate.py`)**: Compares `candidate.json` against `baseline.json`, prints a Markdown diff table, and exits with a deterministic code.

## Benchmarks

All values below are directly measured from `ov_ort_runner` (ORT `1.32.0`, `warmup=10`, `threads=4`) and compared against the golden FP32 CPU output tensor from the same model.

### CI Smoke Model (`resnet_tiny.onnx`, `[1, 3, 16, 16]`, `iters=100`)

| Environment / Backend | Load Time (cold) | p50 (ms) | p95 (ms) | Peak RSS (MB) | Max Abs Err | Cosine Sim | Top-1 Match |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Local CPU (`baseline_cpu.json`) | 2.726 ms | 0.0126 | 0.0142 | 35.02 | 0.0 | 1.000000 | `true` |
| GitHub Actions `ubuntu-latest` CPU (run `53142932058`) | - | 0.0260 | 0.0304 | 29.60 | 1.12e-08 | 1.000000 | `true` |
| Local RTX 4050 (`CUDA 13`) | 75.126 ms | 0.0379 | 0.0838 | 880.01 | 1.68e-08 | 1.000000 | `true` |

### Real-World Model (`ResNet-18`, `[1, 3, 224, 224]`, `iters=50`)

Reproducible via `scripts/export_resnet18.py` (exported to `/tmp/ov_bench` so the 45 MB binary is not committed to git).

| Environment / Backend | Load Time (cold / warm) | p50 (ms) | p95 (ms) | Peak RSS (MB) | Max Abs Err | Cosine Sim | Top-1 Match |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Local CPU (C++ runner, ORT `1.32.0`, 4 threads) | 61.362 ms / - | 10.4751 | 10.8913 | 157.89 | 0.0 | 1.000000 | `true` |
| Local RTX 4050 (C++ runner, `CUDA 13`) | 46.406 ms / - | 1.7115 | 2.8334 | 908.43 | 1.60e-03 | 0.99999993 | `true` |
| Local Intel i7-13700HX (`onnxruntime-openvino 1.23.0`, `cache_dir`) | 180.11 ms / 130.92 ms | 12.5844 | 13.3631 | 400.11 | 2.62e-06 | 1.00000000 | `true` |

Key takeaways:
- On `resnet_tiny.onnx` (`1x3x16x16`), CUDA kernel launch overhead and host-device transfer dominate `p50`/`p95`, so CPU is faster.
- On `ResNet-18` (`1x3x224x224`), RTX 4050 CUDA is **6.1x faster on `p50`** (`1.71 ms` vs `10.48 ms`) and **3.8x faster on `p95`** (`2.83 ms` vs `10.89 ms`).
- Enabling OpenVINO `cache_dir` compiled and cached the graph as a `.blob`, reducing session startup from **`180.11 ms` to `130.92 ms` (1.38x faster)** with `2.62e-06` drift vs. `CPUExecutionProvider`.
- `ResNet-18` shows real cross-backend numerical drift (`max_abs_err = 1.60e-03`) between CPU and cuDNN kernels, still well within the `1e-2` gate threshold with `0.99999993` cosine similarity and matching top-1 class.
- CUDA/cuDNN context allocation accounts for the ~`880-908 MB` host RSS.

## Verification & Tests

Run the full unit and native runner integration suite:

```bash
python -m pytest -v
```

Verified locally (`23 passed in 0.28s` on Python `3.10.11`) and in GitHub Actions CPU CI (run `53144489206`, green in `17s`):

| Area | Tests | What Is Verified |
| :--- | ---: | :--- |
| Drift math (`gate/drift.py`) | 5 | Identical vectors, spike + top-1 flip, zero vectors, shape mismatch, bad float32 byte alignment |
| Gate thresholds & CLI (`gate/gate.py`) | 9 | Pass within limits, exit `2` latency, exit `3` drift (`max_abs_err`, cosine, top-1), exit `4` memory, exit `5` bad/missing/negative schema, Markdown table output |
| C++ runner integration (`ov_ort_runner`) | 9 | End-to-end CPU run & JSON schema (tolerance `<= 1e-5`), malformed shape fixture (exit `5`), missing model (exit `5`), mismatched `--ref-output` (exit `5`), disabled OpenVINO EP (exit `5`), invalid CLI args (exit `5`) |

Backend verification matrix:
- **CPU (`CPUExecutionProvider`)**: Verified locally and in GitHub Actions CI (`pytest` + regression gate).
- **CUDA (`CUDAExecutionProvider`)**: Verified locally on RTX 4050 (`CUDA 13`) via the C++ runner for both `resnet_tiny.onnx` and `ResNet-18`; not run in GitHub Actions because standard runners lack GPUs.
- **OpenVINO (`OpenVINOExecutionProvider`)**: Compile-time gated (`-DENABLE_OPENVINO=ON`) in the C++ runner (tested to exit `5` cleanly when disabled). Cold vs. warm `cache_dir` startup and drift were benchmarked locally on Intel Core i7-13700HX via `onnxruntime-openvino 1.23.0` (`openvino 2026.4.1`).

## Quick Start

### 1. Build

Requires CMake >= 3.16, a C++17 compiler, and the ONNX Runtime C++ SDK.

```bash
# CPU-only (matches CI)
cmake -B build \
  -DONNXRUNTIME_ROOT=/path/to/onnxruntime-linux-x64-1.32.0 \
  -DENABLE_CUDA=OFF \
  -DENABLE_OPENVINO=OFF
cmake --build build -j

# With CUDA Execution Provider
cmake -B build \
  -DONNXRUNTIME_ROOT=/path/to/onnxruntime-linux-x64-gpu_cuda13-1.32.0 \
  -DENABLE_CUDA=ON
cmake --build build -j

# With OpenVINO Execution Provider
cmake -B build \
  -DONNXRUNTIME_ROOT=/path/to/onnxruntime-with-openvino \
  -DENABLE_OPENVINO=ON
cmake --build build -j
```

### 2. Run the C++ Runner

```bash
# Capture CPU baseline + golden output tensor
./build/ov_ort_runner \
  --model fixtures/models/resnet_tiny.onnx \
  --input fixtures/inputs/sample_01.bin \
  --provider cpu \
  --warmup 10 \
  --iters 100 \
  --threads 4 \
  --dump-output fixtures/inputs/ref_output_cpu.bin \
  --out fixtures/baselines/baseline_cpu.json

# Run candidate check against golden output
./build/ov_ort_runner \
  --model fixtures/models/resnet_tiny.onnx \
  --input fixtures/inputs/sample_01.bin \
  --provider cpu \
  --warmup 10 \
  --iters 100 \
  --threads 4 \
  --ref-output fixtures/inputs/ref_output_cpu.bin \
  --out candidate.json
```

For CUDA using Python-installed CUDA wheels (no system CUDA Toolkit on `PATH`):

```bash
NV_LIBS=$(python -c "import glob, os, site; sp=site.getsitepackages()[0]; print(':'.join(sorted(glob.glob(os.path.join(sp, 'nvidia', '*', 'lib')))))")
LD_LIBRARY_PATH="$NV_LIBS" ./build/ov_ort_runner \
  --model fixtures/models/resnet_tiny.onnx \
  --input fixtures/inputs/sample_01.bin \
  --provider cuda \
  --ref-output fixtures/inputs/ref_output_cpu.bin \
  --out candidate_cuda.json
```

To reproduce the `ResNet-18` benchmark locally:

```bash
python scripts/export_resnet18.py --out-dir /tmp/ov_bench
```

### 3. Run the Regression Gate

```bash
python -m gate.gate \
  --baseline fixtures/baselines/baseline_cpu.json \
  --candidate candidate.json
```

### 4. Regenerate Smoke Fixtures (Optional)

Small smoke fixtures are already committed. To regenerate them (requires `onnx` and `numpy`):

```bash
python scripts/generate_fixtures.py
```

## JSON Report Schema

```json
{
  "metadata": {
    "model": "resnet_tiny.onnx",
    "provider": "cpu",
    "ort_version": "1.32.0",
    "cache_enabled": false,
    "threads": 4,
    "warmup_iters": 10,
    "timed_iters": 100
  },
  "timing_ms": {
    "load_cold": 0.0,
    "load_warm": null,
    "p50": 0.0,
    "p95": 0.0
  },
  "memory": {
    "peak_rss_mb": 0.0
  },
  "correctness": {
    "max_abs_err": null,
    "cosine_similarity": null,
    "top1_match": null
  },
  "status": "OK"
}
```

When `--ref-output` is omitted, `correctness` fields are emitted as `null`.

## Exit Codes & Default Thresholds

| Check | Default Threshold | Exit Code | Meaning |
| :--- | :--- | ---: | :--- |
| Pass | All checks within limits | `0` | No regression detected |
| Latency regression | `p95 <= baseline * 1.15` | `2` | Tail latency regressed beyond 15% |
| Numerical drift | `max_abs_err <= 1e-2`, `cosine_similarity >= 0.999`, `top1_match == true` | `3` | Output drifted from golden reference |
| Memory spike | `peak_rss_mb <= baseline * 1.25` | `4` | Peak host RSS grew beyond 25% |
| Malformed input | Invalid shape, missing file, bad JSON, disabled EP | `5` | Controlled validation failure |

## Repository Layout

```text
CMakeLists.txt                       # C++17 build; optional CUDA/OpenVINO flags
runner/
  main.cpp                           # CLI, EP setup, warmup/timed loop, JSON report
  metrics.hpp                        # Monotonic timer, percentiles, peak RSS, drift math
gate/
  gate.py                            # Baseline vs candidate diff & exit-code gate
  drift.py                           # Float32 tensor loader & drift formulas
scripts/
  generate_fixtures.py               # Deterministic smoke fixture & malformed generator
  export_resnet18.py                 # Local ResNet-18 (224x224) benchmark exporter
fixtures/
  models/resnet_tiny.onnx            # Small residual Conv/Add/Relu/GAP/Gemm model
  inputs/sample_01.bin               # Golden float32 input [1,3,16,16]
  inputs/malformed_shape.bin         # Intentionally wrong element count [1,16]
  inputs/ref_output_cpu.bin          # Golden CPU float32 output [1,10]
  baselines/baseline_cpu.json        # Local CPU reference report
  baselines/baseline_ci_cpu.json     # GitHub Actions ubuntu-latest reference report
tests/
  test_gate.py                       # 23 unit & runner integration tests
.github/workflows/gate.yml           # CPU-only GitHub Actions CI workflow
```

## Notes

- OpenVINO EP in the C++ runner is compile-time gated (`-DENABLE_OPENVINO=ON`); the OpenVINO benchmark above was executed via `onnxruntime-openvino 1.23.0` on Intel Core i7-13700HX.
- On shared CI runners, microsecond-scale `p95` timing for tiny models varies across VM SKUs. `gate.yml` compares against `baseline_ci_cpu.json` with `--max-latency-ratio 2.0`, while `gate/gate.py` defaults to `1.15` for dedicated hardware.
- Large benchmark weights (`ResNet-18`, 45 MB) are generated via `scripts/export_resnet18.py` rather than committed, keeping repository clones and CI fast.
