#include "metrics.hpp"

#include <onnxruntime_cxx_api.h>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

namespace {

// Exit codes aligned with Section 6 of the OV-ORT Gate specification.
constexpr int kExitOk = 0;
constexpr int kExitRuntimeError = 1;
constexpr int kExitMalformedInput = 5;

struct Config {
    std::string model_path;
    std::string input_path;
    std::string provider = "cpu";
    std::string cache_dir;
    std::string out_path = "candidate.json";
    std::string ref_output_path;
    std::string dump_output_path;
    int warmup = 10;
    int iters = 100;
    int threads = 4;
};

void print_usage(const char* prog) {
    std::cerr
        << "Usage: " << prog << " [options]\n"
        << "  --model <path>         Path to .onnx model file (required)\n"
        << "  --input <path>         Path to raw float32 input tensor (.bin, required)\n"
        << "  --provider <name>      Execution provider: cpu | cuda | openvino (default: cpu)\n"
        << "  --cache-dir <path>     OpenVINO cache directory (measures cold vs warm load)\n"
        << "  --warmup <int>         Unmeasured warmup iterations (default: 10)\n"
        << "  --iters <int>          Timed inference iterations (default: 100)\n"
        << "  --threads <int>        Intra-op CPU / OpenVINO threads (default: 4)\n"
        << "  --out <path>           Output JSON report path (default: candidate.json)\n"
        << "  --ref-output <path>    Optional golden FP32 output (.bin) for drift metrics\n"
        << "  --dump-output <path>   Optional path to save output tensor (.bin)\n"
        << "  -h, --help             Show this help message\n";
}

bool parse_int(const std::string& text, int& out) {
    try {
        std::size_t pos = 0;
        long val = std::stol(text, &pos);
        if (pos != text.size() || val < std::numeric_limits<int>::min() ||
            val > std::numeric_limits<int>::max()) {
            return false;
        }
        out = static_cast<int>(val);
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_args(int argc, char** argv, Config& cfg) {
    auto require_value = [&](int& i, const std::string& flag) -> std::string {
        if (i + 1 >= argc) {
            throw std::invalid_argument("Missing value for flag: " + flag);
        }
        return argv[++i];
    };

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            std::exit(kExitOk);
        } else if (arg == "--model") {
            cfg.model_path = require_value(i, arg);
        } else if (arg == "--input") {
            cfg.input_path = require_value(i, arg);
        } else if (arg == "--provider") {
            cfg.provider = require_value(i, arg);
        } else if (arg == "--cache-dir") {
            cfg.cache_dir = require_value(i, arg);
        } else if (arg == "--out") {
            cfg.out_path = require_value(i, arg);
        } else if (arg == "--ref-output") {
            cfg.ref_output_path = require_value(i, arg);
        } else if (arg == "--dump-output") {
            cfg.dump_output_path = require_value(i, arg);
        } else if (arg == "--warmup") {
            if (!parse_int(require_value(i, arg), cfg.warmup) || cfg.warmup < 0) {
                throw std::invalid_argument("--warmup must be a non-negative integer");
            }
        } else if (arg == "--iters") {
            if (!parse_int(require_value(i, arg), cfg.iters) || cfg.iters < 1) {
                throw std::invalid_argument("--iters must be an integer >= 1");
            }
        } else if (arg == "--threads") {
            if (!parse_int(require_value(i, arg), cfg.threads) || cfg.threads < 1) {
                throw std::invalid_argument("--threads must be an integer >= 1");
            }
        } else {
            throw std::invalid_argument("Unknown argument: " + arg);
        }
    }

    if (cfg.model_path.empty()) {
        throw std::invalid_argument("--model is required");
    }
    if (cfg.input_path.empty()) {
        throw std::invalid_argument("--input is required");
    }
    if (cfg.provider != "cpu" && cfg.provider != "cuda" && cfg.provider != "openvino") {
        throw std::invalid_argument("Unsupported --provider: " + cfg.provider +
                                    " (expected cpu, cuda, or openvino)");
    }
    return true;
}

std::vector<float> read_float32_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        throw std::invalid_argument("Failed to open binary file: " + path);
    }

    const std::streamsize byte_size = in.tellg();
    if (byte_size <= 0) {
        throw std::invalid_argument("Binary file is empty: " + path);
    }
    if (byte_size % static_cast<std::streamsize>(sizeof(float)) != 0) {
        throw std::invalid_argument("Binary file size is not a multiple of float32 (4 bytes): " +
                                    path);
    }

    const auto count = static_cast<std::size_t>(byte_size) / sizeof(float);
    std::vector<float> data(count);
    in.seekg(0, std::ios::beg);
    if (!in.read(reinterpret_cast<char*>(data.data()), byte_size)) {
        throw std::invalid_argument("Failed to read binary file: " + path);
    }
    return data;
}

void write_float32_file(const std::string& path, const std::vector<float>& data) {
    const fs::path p(path);
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path());
    }
    std::ofstream out(path, std::ios::binary);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to open output tensor file for writing: " + path);
    }
    out.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size() * sizeof(float)));
    if (!out.good()) {
        throw std::runtime_error("Failed to write output tensor file: " + path);
    }
}

std::string json_escape(const std::string& s) {
    std::ostringstream oss;
    for (unsigned char c : s) {
        switch (c) {
            case '"':  oss << "\\\""; break;
            case '\\': oss << "\\\\"; break;
            case '\b': oss << "\\b"; break;
            case '\f': oss << "\\f"; break;
            case '\n': oss << "\\n"; break;
            case '\r': oss << "\\r"; break;
            case '\t': oss << "\\t"; break;
            default:
                if (c < 0x20) {
                    oss << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                        << static_cast<int>(c) << std::dec;
                } else {
                    oss << static_cast<char>(c);
                }
        }
    }
    return oss.str();
}

// Configures Ort::SessionOptions for the requested Execution Provider.
// Optional backends (CUDA, OpenVINO) are compile-time gated so CPU-only CI
// builds and runs cleanly without vendor SDKs or hardware.
void configure_session_options(Ort::SessionOptions& opts, const Config& cfg) {
    opts.SetIntraOpNumThreads(cfg.threads);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    if (cfg.provider == "cpu") {
        // CPUExecutionProvider is registered by default.
        return;
    }

    if (cfg.provider == "cuda") {
#ifdef OV_ORT_ENABLE_CUDA
        OrtCUDAProviderOptions cuda_opts{};
        opts.AppendExecutionProvider_CUDA(cuda_opts);
        return;
#else
        throw std::invalid_argument(
            "CUDA Execution Provider is disabled. Rebuild with -DENABLE_CUDA=ON.");
#endif
    }

    if (cfg.provider == "openvino") {
#ifdef OV_ORT_ENABLE_OPENVINO
        std::unordered_map<std::string, std::string> ov_opts;
        ov_opts["device_type"] = "CPU";
        ov_opts["num_of_threads"] = std::to_string(cfg.threads);
        ov_opts["num_streams"] = "1";
        if (!cfg.cache_dir.empty()) {
            fs::create_directories(cfg.cache_dir);
            ov_opts["cache_dir"] = cfg.cache_dir;
        }
        opts.AppendExecutionProvider("OpenVINO", ov_opts);
        return;
#else
        throw std::invalid_argument(
            "OpenVINO Execution Provider is disabled. Rebuild with -DENABLE_OPENVINO=ON.");
#endif
    }
}

bool dir_has_files(const fs::path& dir) {
    std::error_code ec;
    if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) {
        return false;
    }
    return fs::directory_iterator(dir, ec) != fs::directory_iterator();
}

std::string build_json_report(const Config& cfg,
                              const std::string& ort_version,
                              bool cache_enabled,
                              std::optional<double> load_cold_ms,
                              std::optional<double> load_warm_ms,
                              double p50_ms,
                              double p95_ms,
                              double peak_rss_mb,
                              const std::optional<ovort::DriftMetrics>& drift) {
    auto fmt_opt_double = [](const std::optional<double>& v, int precision) -> std::string {
        if (!v.has_value()) {
            return "null";
        }
        std::ostringstream s;
        s << std::fixed << std::setprecision(precision) << *v;
        return s.str();
    };

    const std::string model_name = fs::path(cfg.model_path).filename().string();

    std::ostringstream json;
    json << std::fixed << std::setprecision(4);
    json << "{\n"
         << "  \"metadata\": {\n"
         << "    \"model\": \"" << json_escape(model_name) << "\",\n"
         << "    \"provider\": \"" << json_escape(cfg.provider) << "\",\n"
         << "    \"ort_version\": \"" << json_escape(ort_version) << "\",\n"
         << "    \"cache_enabled\": " << (cache_enabled ? "true" : "false") << ",\n"
         << "    \"threads\": " << cfg.threads << ",\n"
         << "    \"warmup_iters\": " << cfg.warmup << ",\n"
         << "    \"timed_iters\": " << cfg.iters << "\n"
         << "  },\n"
         << "  \"timing_ms\": {\n"
         << "    \"load_cold\": " << fmt_opt_double(load_cold_ms, 3) << ",\n"
         << "    \"load_warm\": " << fmt_opt_double(load_warm_ms, 3) << ",\n"
         << "    \"p50\": " << p50_ms << ",\n"
         << "    \"p95\": " << p95_ms << "\n"
         << "  },\n"
         << "  \"memory\": {\n"
         << "    \"peak_rss_mb\": " << std::setprecision(2) << peak_rss_mb << "\n"
         << "  },\n"
         << "  \"correctness\": {\n";

    if (drift.has_value()) {
        json << "    \"max_abs_err\": " << std::scientific << std::setprecision(6)
             << drift->max_abs_err << ",\n"
             << "    \"cosine_similarity\": " << std::fixed << std::setprecision(8)
             << drift->cosine_similarity << ",\n"
             << "    \"top1_match\": " << (drift->top1_match ? "true" : "false") << "\n";
    } else {
        json << "    \"max_abs_err\": null,\n"
             << "    \"cosine_similarity\": null,\n"
             << "    \"top1_match\": null\n";
    }

    json << "  },\n"
         << "  \"status\": \"OK\"\n"
         << "}\n";
    return json.str();
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Config cfg;
        parse_args(argc, argv, cfg);

        // Validate input files exist before initializing the runtime.
        if (!fs::exists(cfg.model_path) || !fs::is_regular_file(cfg.model_path)) {
            throw std::invalid_argument("Model file not found: " + cfg.model_path);
        }
        if (!fs::exists(cfg.input_path) || !fs::is_regular_file(cfg.input_path)) {
            throw std::invalid_argument("Input file not found: " + cfg.input_path);
        }

        // Load raw float32 input buffer up front so malformed files fail cleanly.
        std::vector<float> input_data = read_float32_file(cfg.input_path);

        const std::string ort_version = OrtGetApiBase()->GetVersionString();
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "ov_ort_gate");
        Ort::SessionOptions session_opts;
        configure_session_options(session_opts, cfg);

        const bool cache_enabled = (cfg.provider == "openvino" && !cfg.cache_dir.empty());
        const bool had_existing_cache = cache_enabled && dir_has_files(cfg.cache_dir);

        // 1. Measure session load time (cold vs. warm when OpenVINO cache_dir is active).
        ovort::MonotonicTimer timer;
        std::optional<double> load_cold_ms;
        std::optional<double> load_warm_ms;

        timer.start();
        std::unique_ptr<Ort::Session> session =
            std::make_unique<Ort::Session>(env, cfg.model_path.c_str(), session_opts);
        const double first_load_ms = timer.elapsed_ms();

        if (cache_enabled) {
            if (!had_existing_cache) {
                load_cold_ms = first_load_ms;
                // Re-instantiate the session to measure warm load reusing cache_dir.
                session.reset();
                timer.start();
                session = std::make_unique<Ort::Session>(env, cfg.model_path.c_str(), session_opts);
                load_warm_ms = timer.elapsed_ms();
            } else {
                load_warm_ms = first_load_ms;
            }
        } else {
            load_cold_ms = first_load_ms;
        }

        // 2. Inspect model input/output contracts and validate tensor shape.
        Ort::AllocatorWithDefaultOptions allocator;
        if (session->GetInputCount() < 1 || session->GetOutputCount() < 1) {
            throw std::invalid_argument("Model must expose at least one input and one output.");
        }

        auto input_name_alloc = session->GetInputNameAllocated(0, allocator);
        auto output_name_alloc = session->GetOutputNameAllocated(0, allocator);
        const char* input_names[] = {input_name_alloc.get()};
        const char* output_names[] = {output_name_alloc.get()};

        Ort::TypeInfo input_type_info = session->GetInputTypeInfo(0);
        auto tensor_info = input_type_info.GetTensorTypeAndShapeInfo();
        if (tensor_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            throw std::invalid_argument("Only float32 input tensors are currently supported.");
        }

        std::vector<int64_t> input_shape = tensor_info.GetShape();
        int64_t expected_elements = 1;
        for (int64_t& dim : input_shape) {
            if (dim <= 0) {
                // Resolve dynamic dimensions (e.g., batch size = -1) to 1.
                dim = 1;
            }
            if (expected_elements > std::numeric_limits<int64_t>::max() / dim) {
                throw std::invalid_argument("Input tensor shape overflows int64.");
            }
            expected_elements *= dim;
        }

        if (static_cast<std::size_t>(expected_elements) != input_data.size()) {
            std::ostringstream msg;
            msg << "Input shape mismatch: model expects " << expected_elements
                << " float32 elements, but '" << cfg.input_path << "' contains "
                << input_data.size() << ".";
            throw std::invalid_argument(msg.str());
        }

        Ort::MemoryInfo mem_info =
            Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            mem_info, input_data.data(), input_data.size(),
            input_shape.data(), input_shape.size());

        // 3. Warmup phase (unmeasured) to settle allocators and backend graph caches.
        for (int i = 0; i < cfg.warmup; ++i) {
            (void)session->Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1,
                               output_names, 1);
        }

        // 4. Timed inference loop using monotonic clock.
        std::vector<double> latencies_ms;
        latencies_ms.reserve(static_cast<std::size_t>(cfg.iters));
        std::vector<Ort::Value> last_outputs;

        for (int i = 0; i < cfg.iters; ++i) {
            timer.start();
            last_outputs = session->Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1,
                                        output_names, 1);
            latencies_ms.push_back(timer.elapsed_ms());
        }

        const double p50_ms = ovort::compute_percentile(latencies_ms, 50.0);
        const double p95_ms = ovort::compute_percentile(latencies_ms, 95.0);
        const double peak_rss_mb = ovort::get_peak_rss_mb();

        // 5. Extract output tensor, optionally save it or compute drift vs. golden baseline.
        auto out_info = last_outputs[0].GetTensorTypeAndShapeInfo();
        if (out_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            throw std::invalid_argument("Only float32 output tensors are currently supported.");
        }
        const std::size_t out_count = out_info.GetElementCount();
        const float* out_ptr = last_outputs[0].GetTensorData<float>();
        std::vector<float> output_data(out_ptr, out_ptr + out_count);

        if (!cfg.dump_output_path.empty()) {
            write_float32_file(cfg.dump_output_path, output_data);
        }

        std::optional<ovort::DriftMetrics> drift;
        if (!cfg.ref_output_path.empty()) {
            const std::vector<float> ref_data = read_float32_file(cfg.ref_output_path);
            drift = ovort::compute_drift(ref_data, output_data);
        }

        // 6. Emit standardized JSON report.
        const std::string report =
            build_json_report(cfg, ort_version, cache_enabled, load_cold_ms, load_warm_ms,
                              p50_ms, p95_ms, peak_rss_mb, drift);

        const fs::path out_path(cfg.out_path);
        if (out_path.has_parent_path()) {
            fs::create_directories(out_path.parent_path());
        }
        std::ofstream out_file(cfg.out_path);
        if (!out_file.is_open()) {
            throw std::runtime_error("Failed to open report file for writing: " + cfg.out_path);
        }
        out_file << report;
        if (!out_file.good()) {
            throw std::runtime_error("Failed to write report file: " + cfg.out_path);
        }

        std::cout << "Report written to " << cfg.out_path
                  << " (provider=" << cfg.provider
                  << ", p50=" << std::fixed << std::setprecision(4) << p50_ms << "ms"
                  << ", p95=" << p95_ms << "ms"
                  << ", peak_rss=" << std::setprecision(2) << peak_rss_mb << "MB)\n";
        return kExitOk;

    } catch (const std::invalid_argument& e) {
        std::cerr << "[VALIDATION ERROR] " << e.what() << "\n";
        return kExitMalformedInput;
    } catch (const Ort::Exception& e) {
        std::cerr << "[ONNX RUNTIME ERROR] " << e.what() << "\n";
        return kExitMalformedInput;
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << "\n";
        return kExitRuntimeError;
    }
}
