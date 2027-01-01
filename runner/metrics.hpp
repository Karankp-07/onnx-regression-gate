#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

namespace ovort {

// Strictly monotonic timer immune to NTP / wall-clock adjustments.
class MonotonicTimer {
public:
    void start() {
        start_ = std::chrono::steady_clock::now();
    }

    double elapsed_ms() const {
        const auto now = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(now - start_).count();
    }

private:
    std::chrono::steady_clock::time_point start_{};
};

// Computes the p-th percentile (0 <= pct <= 100) using linear interpolation.
// Takes samples by value so the caller's vector order is preserved.
inline double compute_percentile(std::vector<double> samples, double pct) {
    if (samples.empty()) {
        return 0.0;
    }
    if (pct <= 0.0) {
        return *std::min_element(samples.begin(), samples.end());
    }
    if (pct >= 100.0) {
        return *std::max_element(samples.begin(), samples.end());
    }

    std::sort(samples.begin(), samples.end());
    const double rank = (pct / 100.0) * static_cast<double>(samples.size() - 1);
    const auto lo = static_cast<std::size_t>(std::floor(rank));
    const auto hi = static_cast<std::size_t>(std::ceil(rank));
    const double frac = rank - static_cast<double>(lo);
    return samples[lo] + frac * (samples[hi] - samples[lo]);
}

// Returns the process peak Resident Set Size (RSS) in megabytes (MiB).
// On Linux, rusage.ru_maxrss is reported in KiB; on macOS, in bytes.
inline double get_peak_rss_mb() {
#if defined(__APPLE__)
    struct rusage usage {};
    if (getrusage(RUSAGE_SELF, &usage) != 0) {
        return 0.0;
    }
    return static_cast<double>(usage.ru_maxrss) / (1024.0 * 1024.0);
#elif defined(__unix__)
    struct rusage usage {};
    if (getrusage(RUSAGE_SELF, &usage) != 0) {
        return 0.0;
    }
    return static_cast<double>(usage.ru_maxrss) / 1024.0;
#else
    return 0.0;
#endif
}

struct DriftMetrics {
    double max_abs_err = 0.0;
    double cosine_similarity = 0.0;
    bool top1_match = false;
};

// Computes numerical drift between reference (FP32 CPU) and candidate outputs:
//   - max_abs_err:       max_i |y_i - y_hat_i|
//   - cosine_similarity: (y . y_hat) / (||y||_2 * ||y_hat||_2)
//   - top1_match:        argmax(y) == argmax(y_hat)
inline DriftMetrics compute_drift(const std::vector<float>& ref,
                                  const std::vector<float>& cand) {
    if (ref.size() != cand.size() || ref.empty()) {
        throw std::invalid_argument(
            "Output tensor size mismatch or empty tensor during drift check.");
    }

    double max_err = 0.0;
    double dot = 0.0;
    double norm_ref = 0.0;
    double norm_cand = 0.0;

    std::size_t ref_top1 = 0;
    std::size_t cand_top1 = 0;

    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double r = static_cast<double>(ref[i]);
        const double c = static_cast<double>(cand[i]);

        const double err = std::fabs(r - c);
        if (err > max_err) {
            max_err = err;
        }

        dot += r * c;
        norm_ref += r * r;
        norm_cand += c * c;

        if (ref[i] > ref[ref_top1]) {
            ref_top1 = i;
        }
        if (cand[i] > cand[cand_top1]) {
            cand_top1 = i;
        }
    }

    double cos_sim = 0.0;
    const double denom = std::sqrt(norm_ref) * std::sqrt(norm_cand);
    if (denom > 0.0) {
        cos_sim = dot / denom;
    } else if (norm_ref == 0.0 && norm_cand == 0.0) {
        cos_sim = 1.0;
    }

    return DriftMetrics{max_err, cos_sim, ref_top1 == cand_top1};
}

}  // namespace ovort
