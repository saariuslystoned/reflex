#include "reflex_decision_scorer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <sstream>
#include <map>
#if defined(__linux__) || defined(__ANDROID__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#if defined(__linux__) || defined(__ANDROID__)
#include <sched.h>
#endif

#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
#include <sys/auxv.h>
#include <sys/prctl.h>
#ifndef AT_HWCAP2
#define AT_HWCAP2 26
#endif
#ifndef PR_SME_GET_VL
#define PR_SME_GET_VL 64
#endif
extern "C" void sme2_gemm_i8i32_packed(const int8_t* a_packed, const int8_t* b_packed,
                                       int32_t* c_out, uint64_t m_tiles, uint64_t n_tiles,
                                       uint64_t k_steps, uint64_t c_row_stride_b);
#endif

namespace reflex_decision {
namespace {
constexpr uint64_t kMaxFileBytes = 2ULL * 1024 * 1024 * 1024;
std::mutex& ScorerMutex() { static std::mutex m; return m; }  // 1T serialization

uint32_t CeilDiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

// B-panel element lookup: [n_tiles][k_steps][128B], 16 cols x 4 k per 64B half.
inline int8_t PackedElem(const int8_t* p, uint32_t n, uint32_t k, uint32_t k_steps) {
    const uint32_t tile = n / 32, within = n % 32, step = k / 4, krem = k % 4;
    return p[((size_t)tile * k_steps + step) * 128 + (within / 16) * 64 + (within % 16) * 4 + krem];
}

std::string Fmt(float v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.6g", static_cast<double>(v));
    return buf;
}
}  // namespace


// Affinity policy: mid_core_1t_sme2 (prefer performance mid-cores).
std::vector<int> reflex_select_mid_core_cpus() {
    std::map<long, std::vector<int>> tiers;  // max_freq_khz -> cpus
    for (int cpu = 0; cpu <= 31; ++cpu) {
        long freq = -1;
        for (const char* leaf : {"cpuinfo_max_freq", "scaling_max_freq"}) {
            char path[128];
            std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/%s", cpu, leaf);
            FILE* f = std::fopen(path, "r");
            if (!f) continue;
            long v = -1;
            if (std::fscanf(f, "%ld", &v) == 1 && v > 0) freq = v;
            std::fclose(f);
            if (freq > 0) break;
        }
        if (freq > 0) tiers[freq].push_back(cpu);
    }
    if (tiers.size() < 3) return {};
    auto it = tiers.rbegin(); ++it;  // highest tier below prime = mid tier
    return it->second;
}

AffinityResult reflex_pin_mid_core_sme2() {
    static AffinityResult cached = []() {
        AffinityResult r;
#if defined(__linux__) || defined(__ANDROID__)
        std::vector<int> cpus = reflex_select_mid_core_cpus();
        if (!cpus.empty()) {
            cpu_set_t mask; CPU_ZERO(&mask);
            for (int c : cpus) CPU_SET(c, &mask);
            if (sched_setaffinity(0, sizeof(cpu_set_t), &mask) == 0) {
                r.pinned_cluster = "mid"; r.pinned_cpus = cpus;
            }
        }
        r.active_cpu = sched_getcpu();
#endif
        return r;
    }();
#if defined(__linux__) || defined(__ANDROID__)
    cached.active_cpu = sched_getcpu();
#endif
    return cached;
}

namespace {
std::string AffinityJson(const AffinityResult& a) {
    std::ostringstream ss;
    ss << "\"affinity_policy\":\"" << a.policy << "\",\"pinned_cluster\":\""
       << a.pinned_cluster << "\",\"pinned_cpus\":[";
    for (size_t i = 0; i < a.pinned_cpus.size(); ++i) { if (i) ss << ","; ss << a.pinned_cpus[i]; }
    ss << "],\"active_cpu\":" << a.active_cpu;
    return ss.str();
}
}  // namespace

// Fast IEEE-754 expf approximation (~2e-4 rel err, auto-vectorizes cleanly on NEON).
float FastExpf(float x) {
    x = std::max(-80.0f, std::min(80.0f, x));
    const float t = x * 1.4426950408889634f;
    const float fi = std::floor(t);
    const float f = t - fi;
    const float p = 1.0f + f * (0.69314718f + f * (0.24022651f + f * 0.05550411f));
    const int32_t e = ((int32_t)fi + 127) << 23;
    float pow2;
    std::memcpy(&pow2, &e, sizeof(float));
    return pow2 * p;
}

namespace {
inline float FastGelu(float v) { return v / (1.0f + FastExpf(-1.702f * v)); }
inline float FastSilu(float v) { return v / (1.0f + FastExpf(-v)); }

inline int8_t QuantI8(float v) {
    const int iv = (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
    return (int8_t)(iv > 127 ? 127 : (iv < -127 ? -127 : iv));
}

// Pack row-major [R, K] int8 (R % 32 == 0, K % 4 == 0) into SME2 32x4 panels.
void Pack32x4(const int8_t* src, uint32_t R, uint32_t K, std::vector<int8_t>& dst) {
    const uint32_t tiles = R / 32, ksteps = K / 4;
    dst.resize((size_t)tiles * ksteps * 128);
    for (uint32_t t = 0; t < tiles; ++t) {
        int8_t* panel = dst.data() + (size_t)t * ksteps * 128;
        const int8_t* base_lo = src + (size_t)t * 32 * K;
        const int8_t* base_hi = base_lo + (size_t)16 * K;
        for (uint32_t ks = 0; ks < ksteps; ++ks) {
            int8_t* p_lo = panel + (size_t)ks * 128;
            int8_t* p_hi = p_lo + 64;
            const uint32_t koff = ks * 4;
            for (uint32_t r = 0; r < 16; ++r) {
                std::memcpy(p_lo + r * 4, base_lo + (size_t)r * K + koff, 4);
                std::memcpy(p_hi + r * 4, base_hi + (size_t)r * K + koff, 4);
            }
        }
    }
}
inline void RmsNormRow(const float* in, const float* w, float* out, uint32_t dim, float eps = 1e-6f) {
    float ss = 0.0f;
    for (uint32_t i = 0; i < dim; ++i) ss += in[i] * in[i];
    const float inv = 1.0f / std::sqrt(ss / (float)dim + eps);
    if (w) {
        for (uint32_t i = 0; i < dim; ++i) out[i] = in[i] * inv * w[i];
    } else {
        for (uint32_t i = 0; i < dim; ++i) out[i] = in[i] * inv;
    }
}

inline void ApplyRopeNeoX(float* vec, uint32_t hd, uint32_t pos, float theta) {
    const uint32_t half = hd / 2;
    for (uint32_t j = 0; j < half; ++j) {
        const float freq = 1.0f / std::pow(theta, (2.0f * (float)j) / (float)hd);
        const float ang = (float)pos * freq;
        const float c = std::cos(ang), s = std::sin(ang);
        const float x0 = vec[j], x1 = vec[j + half];
        vec[j] = x0 * c - x1 * s;
        vec[j + half] = x1 * c + x0 * s;
    }
}

bool IsV2Magic(const RflxQ8Header& h) {
    return std::memcmp(h.magic, kRflxQ8MagicV2, 8) == 0;
}

uint32_t HeaderHeadDim(const RflxQ8Header& h) {
    if (IsV2Magic(h) && h.reserved > 0) return h.reserved;
    return h.heads ? h.d / h.heads : 0;
}
}  // namespace

uint64_t PackedBytes(uint32_t out_features, uint32_t in_features) {
    return (uint64_t)CeilDiv(out_features, 32) * CeilDiv(in_features, 4) * 128;
}

uint64_t ExpectedPayloadBytes(const RflxQ8Header& h) {
    const bool v2 = IsV2Magic(h);
    const uint32_t hd = HeaderHeadDim(h);
    const uint32_t qdim = h.heads * hd;
    const uint32_t kvdim = h.kv_heads * hd;
    const uint32_t qkv = qdim + 2 * kvdim;
    uint64_t total = (uint64_t)h.vocab_size * h.d + (uint64_t)h.vocab_size * 4;
    auto add = [&](uint32_t o, uint32_t i) { total += PackedBytes(o, i) + (uint64_t)o * 4; };
    for (uint32_t l = 0; l < h.layers; ++l) {
        if (v2) total += (uint64_t)h.d * 4;  // input_layernorm
        add(qkv, h.d);
        if (v2) total += (uint64_t)hd * 4 * 2;  // q_norm + k_norm
        add(h.d, v2 ? qdim : h.d);
        if (v2) total += (uint64_t)h.d * 4;  // post_attention_layernorm
        add(h.d_ff, h.d); add(h.d_ff, h.d); add(h.d, h.d_ff);
    }
    if (v2) {
        total += (uint64_t)h.d * 4;  // final_norm
        const uint32_t lw_out = h.K + 1;
        add(lw_out, h.d); total += (uint64_t)lw_out * 4;  // listwise_bias
        add(2, h.d); total += 2ULL * 4;                   // copy_span_bias
        add(h.num_hazards, h.d); total += (uint64_t)h.num_hazards * 4;  // hazard_bias
    } else {
        add(h.K + h.num_globals + 1, h.d); add(2, h.d); add(h.num_hazards, h.d);
    }
    return total;
}

bool ValidateHeader(const RflxQ8Header& h, std::string* error) {
    auto fail = [&](const char* m) { if (error) *error = m; return false; };
    const bool v1 = std::memcmp(h.magic, kRflxQ8Magic, 8) == 0;
    const bool v2 = IsV2Magic(h);
    if (!v1 && !v2) return fail("bad magic");
    if (h.header_size != kRflxQ8HeaderSize) return fail("bad header_size");
    if (h.arch != kArchModernBert149M && h.arch != kArchQwen3Bidir) return fail("bad arch");
    if (h.lineage_origin != kLineageCleanPublic &&
        h.lineage_origin != kLineageTeacherDistilledPrivate) return fail("bad lineage_origin");
    if (h.layers < 1 || h.layers > 64 || h.d < 1 || h.d > 8192 || h.d_ff < 1 || h.d_ff > 32768)
        return fail("dims out of range");
    if (h.heads < 1 || h.kv_heads < 1 || h.kv_heads > h.heads) return fail("bad heads");
    if (v1 && (h.d % h.heads != 0)) return fail("bad heads");
    if (v2) {
        const uint32_t hd = HeaderHeadDim(h);
        if (hd < 2 || hd > 512 || (hd % 2 != 0)) return fail("bad head_dim");
    }
    if (h.num_globals != 7 || h.num_hazards != 4) return fail("num_globals/num_hazards");
    if (h.K < 1 || h.K > 48 || h.max_L < 16 || h.max_L > 8192 || h.vocab_size < 1)
        return fail("K/max_L/vocab out of range");
    if (!(h.temperature > 0.0f) || h.conformal_q < 0.0f || h.conformal_q > 1.0f)
        return fail("bad temperature/conformal_q");
    if (h.payload_bytes != ExpectedPayloadBytes(h)) return fail("payload size mismatch");
    return true;
}

bool DecisionScorer::Sme2Available() {
    if (sme2_state_ >= 0) return sme2_state_ == 1;
    sme2_state_ = 0;
#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
    const uint64_t hwcap2 = static_cast<uint64_t>(getauxval(AT_HWCAP2));
    const bool sme = (hwcap2 & (1ULL << 23)) != 0;
    const bool sme2 = (hwcap2 & (1ULL << 37)) != 0;
    const bool i8i32 = (hwcap2 & (1ULL << 26)) != 0;
    if (sme && sme2 && i8i32) {
        const int vl = prctl(PR_SME_GET_VL, 0, 0, 0, 0);
        if (vl >= 0 && (vl & 0xffff) == 64) sme2_state_ = 1;
    }
#endif
    return sme2_state_ == 1;
}

bool DecisionScorer::Load(const std::string& path) {
    std::lock_guard<std::mutex> lock(ScorerMutex());
    Unload();
    const uint8_t* raw_base = nullptr;
    size_t size = 0;
#if defined(__linux__) || defined(__ANDROID__) || defined(__APPLE__)
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { last_error_ = "cannot open .rflxq8"; return false; }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < (off_t)kRflxQ8HeaderSize ||
        (uint64_t)st.st_size > kMaxFileBytes) {
        ::close(fd); last_error_ = "bad file size"; return false;
    }
    size = (size_t)st.st_size;
    void* mapped = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) { last_error_ = "mmap failed"; return false; }
    mmap_base_ = static_cast<const uint8_t*>(mapped);
    mmap_size_ = size;
    raw_base = mmap_base_;
#else
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { last_error_ = "cannot open .rflxq8"; return false; }
    std::fseek(f, 0, SEEK_END);
    const long fsize = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (fsize < (long)kRflxQ8HeaderSize || (uint64_t)fsize > kMaxFileBytes) {
        std::fclose(f); last_error_ = "bad file size"; return false;
    }
    size = (size_t)fsize;
    bytes_.resize(size);
    if (std::fread(bytes_.data(), 1, size, f) != size) {
        std::fclose(f); bytes_.clear(); last_error_ = "short read"; return false;
    }
    std::fclose(f);
    raw_base = bytes_.data();
#endif
    std::memcpy(&header_, raw_base, sizeof(header_));
    std::string err;
    if (!ValidateHeader(header_, &err) ||
        (uint64_t)size != kRflxQ8HeaderSize + header_.payload_bytes) {
        last_error_ = err.empty() ? "file size != header+payload" : err;
        Unload(); return false;
    }
    const uint8_t* base = raw_base + kRflxQ8HeaderSize;
    size_t off = 0;
    is_v2_ = IsV2Magic(header_);
    head_dim_ = HeaderHeadDim(header_);
    embedding_q_ = reinterpret_cast<const int8_t*>(base + off);
    off += (size_t)header_.vocab_size * header_.d;
    embedding_scales_ = reinterpret_cast<const float*>(base + off);
    off += (size_t)header_.vocab_size * 4;
    auto take_f32 = [&](uint32_t n) -> const float* {
        const float* p = reinterpret_cast<const float*>(base + off);
        off += (size_t)n * 4;
        return p;
    };
    auto take = [&](uint32_t o, uint32_t i) {
        TensorRef t;
        t.packed = reinterpret_cast<const int8_t*>(base + off);
        off += (size_t)PackedBytes(o, i);
        t.scales = reinterpret_cast<const float*>(base + off);
        off += (size_t)o * 4;
        t.out = o; t.in = i;
        return t;
    };
    const uint32_t hd = head_dim_;
    const uint32_t qdim = header_.heads * hd;
    const uint32_t qkv = qdim + 2 * header_.kv_heads * hd;
    layers_.clear();
    for (uint32_t l = 0; l < header_.layers; ++l) {
        LayerRefs lr;
        if (is_v2_) lr.input_norm = take_f32(header_.d);
        lr.qkv = take(qkv, header_.d);
        if (is_v2_) {
            lr.q_norm = take_f32(hd);
            lr.k_norm = take_f32(hd);
        }
        lr.o = take(header_.d, is_v2_ ? qdim : header_.d);
        if (is_v2_) lr.post_attn_norm = take_f32(header_.d);
        lr.up = take(header_.d_ff, header_.d);
        lr.gate = take(header_.d_ff, header_.d);
        lr.down = take(header_.d, header_.d_ff);
        layers_.push_back(lr);
    }
    if (is_v2_) {
        final_norm_ = take_f32(header_.d);
        const uint32_t lw_out = header_.K + 1;
        listwise_ = take(lw_out, header_.d);
        listwise_bias_ = take_f32(lw_out);
        copy_span_ = take(2, header_.d);
        copy_span_bias_ = take_f32(2);
        hazard_ = take(header_.num_hazards, header_.d);
        hazard_bias_ = take_f32(header_.num_hazards);
    } else {
        final_norm_ = nullptr;
        listwise_ = take(header_.K + header_.num_globals + 1, header_.d);
        listwise_bias_ = nullptr;
        copy_span_ = take(2, header_.d);
        copy_span_bias_ = nullptr;
        hazard_ = take(header_.num_hazards, header_.d);
        hazard_bias_ = nullptr;
    }
    (void)copy_span_;  // span head weights are loaded; span decode is caller's policy layer.
    (void)copy_span_bias_;
    loaded_ = true;
    last_error_.clear();
    return true;
}

void DecisionScorer::Unload() {
    loaded_ = false;
    is_v2_ = false;
    head_dim_ = 0;
#if defined(__linux__) || defined(__ANDROID__) || defined(__APPLE__)
    if (mmap_base_ && mmap_size_ > 0) {
        ::munmap(const_cast<uint8_t*>(mmap_base_), mmap_size_);
    }
    mmap_base_ = nullptr;
    mmap_size_ = 0;
#endif
    bytes_.clear(); bytes_.shrink_to_fit();
    layers_.clear();
    embedding_q_ = nullptr; embedding_scales_ = nullptr;
    final_norm_ = nullptr;
    listwise_bias_ = nullptr; copy_span_bias_ = nullptr; hazard_bias_ = nullptr;
}

void DecisionScorer::GemmPacked(const std::vector<float>& x, uint32_t rows,
                                const TensorRef& t, std::vector<float>* y) {
    y->resize((size_t)rows * t.out);
    if (rows == 0 || t.in == 0 || t.out == 0) return;
    const uint32_t k_steps = CeilDiv(t.in, 4);
    bool used_sme2 = false;
#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
    if (Sme2Available() && rows >= 32) {
        const uint32_t m_tiles = rows / 32, n_tiles = CeilDiv(t.out, 32);
        const uint32_t prow = m_tiles * 32, pcol = n_tiles * 32;
        const uint32_t k_pad = k_steps * 4;
        scratch_.xq.resize((size_t)prow * k_pad);
        scratch_.a_scale.resize(prow);
        for (uint32_t r = 0; r < prow; ++r) {
            const float* xrow = x.data() + (size_t)r * t.in;
            float amax = 1e-6f;
            for (uint32_t k = 0; k < t.in; ++k) {
                const float av = std::fabs(xrow[k]);
                if (av > amax) amax = av;
            }
            scratch_.a_scale[r] = amax * (1.0f / 127.0f);
            const float inv = 127.0f / amax;
            int8_t* dst = scratch_.xq.data() + (size_t)r * k_pad;
            for (uint32_t k = 0; k < t.in; ++k) dst[k] = QuantI8(xrow[k] * inv);
            for (uint32_t k = t.in; k < k_pad; ++k) dst[k] = 0;
        }
        Pack32x4(scratch_.xq.data(), prow, k_pad, scratch_.a_packed);
        scratch_.c_buf.resize((size_t)prow * pcol);
        sme2_gemm_i8i32_packed(scratch_.a_packed.data(), t.packed, scratch_.c_buf.data(),
                               m_tiles, n_tiles, k_steps, (uint64_t)pcol * sizeof(int32_t));
        sme2_hits_ += (uint64_t)m_tiles * n_tiles * k_steps;
        for (uint32_t r = 0; r < prow; ++r) {
            const float sc = scratch_.a_scale[r];
            const int32_t* crow = scratch_.c_buf.data() + (size_t)r * pcol;
            float* yrow = y->data() + (size_t)r * t.out;
            for (uint32_t n = 0; n < t.out; ++n) yrow[n] = (float)crow[n] * sc * t.scales[n];
        }
        used_sme2 = true;
        for (uint32_t r = prow; r < rows; ++r) {
            const float* xrow = x.data() + (size_t)r * t.in;
            float* yrow = y->data() + (size_t)r * t.out;
            for (uint32_t n = 0; n < t.out; ++n) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < t.in; ++k)
                    acc += xrow[k] * (float)PackedElem(t.packed, n, k, k_steps);
                yrow[n] = acc * t.scales[n];
            }
        }
    }
#endif
    if (used_sme2) return;
    for (uint32_t r = 0; r < rows; ++r) {
        const float* xrow = x.data() + (size_t)r * t.in;
        float* yrow = y->data() + (size_t)r * t.out;
        for (uint32_t n = 0; n < t.out; ++n) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < t.in; ++k)
                acc += xrow[k] * (float)PackedElem(t.packed, n, k, k_steps);
            yrow[n] = acc * t.scales[n];
        }
    }
}

std::string DecisionScorer::ScoreJson(const std::vector<int32_t>& token_ids,
                                      const std::vector<int32_t>& anchor_offsets,
                                      int32_t num_candidates) {
    std::lock_guard<std::mutex> lock(ScorerMutex());  // strictly 1T SME2
    const AffinityResult affinity = reflex_pin_mid_core_sme2();
    const auto t0 = std::chrono::steady_clock::now();
    auto err_json = [&](const std::string& e) {
        return std::string("{\"ok\":false,\"error\":\"") + e + "\"," + AffinityJson(affinity) + "}";
    };
    if (!loaded_) return err_json("decision model not loaded");
    const uint32_t d = header_.d, hd = head_dim_;
    const uint32_t L = (uint32_t)std::min<size_t>(token_ids.size(), header_.max_L);
    if (L == 0) return err_json("empty token_ids");
    const int32_t n_cand = std::max<int32_t>(
        0, std::min<int32_t>(num_candidates, (int32_t)header_.K));

    // Embedding lookup (Q8_0 dequant).
    std::vector<float> hidden((size_t)L * d, 0.0f);
    for (uint32_t i = 0; i < L; ++i) {
        const int32_t tok = token_ids[i];
        if (tok < 0 || (uint32_t)tok >= header_.vocab_size) continue;
        const float s = embedding_scales_[tok];
        const int8_t* erow = embedding_q_ + (size_t)tok * d;
        float* hrow = hidden.data() + (size_t)i * d;
        for (uint32_t j = 0; j < d; ++j) hrow[j] = (float)erow[j] * s;
    }

    // Encoder layers: SME2-accelerated bidirectional attention (QK^T + PV) + fast GELU/SiLU MLP.
    std::vector<float> norm_h, qkv, attn, o_out, up, gate, ff, down;
    const uint32_t qdim = header_.heads * hd, kvdim = header_.kv_heads * hd;
    const float scale = 1.0f / std::sqrt((float)hd);
    const bool is_qwen = (header_.arch == kArchQwen3Bidir);
    const float rope_theta = is_qwen ? 1000000.0f : 10000.0f;
    const uint32_t L_pad = CeilDiv(L, 32) * 32;
    const bool use_sme2_attn =
#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
        Sme2Available() && (L >= 32) && (hd % 32 == 0);
#else
        false;
#endif
    if (use_sme2_attn) {
        scratch_.q_i8.resize((size_t)L_pad * hd);
        scratch_.k_i8.resize((size_t)L_pad * hd);
        scratch_.p_i8.resize((size_t)L_pad * L_pad);
        scratch_.vt_i8.resize((size_t)hd * L_pad);
        scratch_.s_i32.resize((size_t)L_pad * L_pad);
        scratch_.o_i32.resize((size_t)L_pad * hd);
        scratch_.qs.resize(L_pad);
        scratch_.ks.resize(L_pad);
        scratch_.vs.resize(hd);
    }
    scratch_.scores.resize(L_pad);

    for (const auto& lr : layers_) {
        const std::vector<float>* attn_in = &hidden;
        if (is_v2_ && lr.input_norm) {
            norm_h.resize(hidden.size());
            for (uint32_t i = 0; i < L; ++i)
                RmsNormRow(hidden.data() + (size_t)i * d, lr.input_norm, norm_h.data() + (size_t)i * d, d);
            attn_in = &norm_h;
        }
        GemmPacked(*attn_in, L, lr.qkv, &qkv);
        const uint32_t qd = lr.qkv.out;

        if (is_v2_) {
            // Per-head Q/K RMSNorm + NeoX RoPE (matches Qwen3-0.6B-Bidir exactly).
            for (uint32_t i = 0; i < L; ++i) {
                for (uint32_t h = 0; h < header_.heads; ++h) {
                    float* qi = qkv.data() + (size_t)i * qd + h * hd;
                    if (lr.q_norm) RmsNormRow(qi, lr.q_norm, qi, hd);
                    ApplyRopeNeoX(qi, hd, i, rope_theta);
                }
                for (uint32_t kh = 0; kh < header_.kv_heads; ++kh) {
                    float* ki = qkv.data() + (size_t)i * qd + qdim + kh * hd;
                    if (lr.k_norm) RmsNormRow(ki, lr.k_norm, ki, hd);
                    ApplyRopeNeoX(ki, hd, i, rope_theta);
                }
            }
        }

        attn.resize((size_t)L * qdim);
#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
        if (use_sme2_attn) {
            for (uint32_t hhead = 0; hhead < header_.heads; ++hhead) {
                const uint32_t kv_head = (hhead * header_.kv_heads) / header_.heads;
                std::memset(scratch_.q_i8.data() + (size_t)L * hd, 0, (size_t)(L_pad - L) * hd);
                std::memset(scratch_.k_i8.data() + (size_t)L * hd, 0, (size_t)(L_pad - L) * hd);
                for (uint32_t i = L; i < L_pad; ++i) { scratch_.qs[i] = 1.0f; scratch_.ks[i] = 1.0f; }
                for (uint32_t i = 0; i < L; ++i) {
                    const float* qi = qkv.data() + (size_t)i * qd + hhead * hd;
                    const float* ki = qkv.data() + (size_t)i * qd + qdim + kv_head * hd;
                    float mq = 1e-6f, mk = 1e-6f;
                    for (uint32_t p = 0; p < hd; ++p) {
                        const float aq = std::fabs(qi[p]), ak = std::fabs(ki[p]);
                        if (aq > mq) mq = aq;
                        if (ak > mk) mk = ak;
                    }
                    scratch_.qs[i] = mq * (1.0f / 127.0f);
                    scratch_.ks[i] = mk * (1.0f / 127.0f);
                    const float iq = 127.0f / mq, ik = 127.0f / mk;
                    int8_t* qd_row = scratch_.q_i8.data() + (size_t)i * hd;
                    int8_t* kd_row = scratch_.k_i8.data() + (size_t)i * hd;
                    for (uint32_t p = 0; p < hd; ++p) {
                        qd_row[p] = QuantI8(qi[p] * iq);
                        kd_row[p] = QuantI8(ki[p] * ik);
                    }
                }
                Pack32x4(scratch_.q_i8.data(), L_pad, hd, scratch_.q_pk);
                Pack32x4(scratch_.k_i8.data(), L_pad, hd, scratch_.k_pk);
                sme2_gemm_i8i32_packed(scratch_.q_pk.data(), scratch_.k_pk.data(),
                                       scratch_.s_i32.data(), L_pad / 32, L_pad / 32, hd / 4,
                                       (uint64_t)L_pad * sizeof(int32_t));
                sme2_hits_ += (uint64_t)(L_pad / 32) * (L_pad / 32) * (hd / 4);

                std::memset(scratch_.p_i8.data(), 0, (size_t)L_pad * L_pad);
                for (uint32_t i = 0; i < L; ++i) {
                    const float qsi = scratch_.qs[i] * scale;
                    const int32_t* srow = scratch_.s_i32.data() + (size_t)i * L_pad;
                    float mx = -1e30f;
                    for (uint32_t j = 0; j < L; ++j) {
                        const float v = (float)srow[j] * qsi * scratch_.ks[j];
                        scratch_.scores[j] = v;
                        if (v > mx) mx = v;
                    }
                    float sum = 0.0f;
                    for (uint32_t j = 0; j < L; ++j) {
                        const float e = FastExpf(scratch_.scores[j] - mx);
                        scratch_.scores[j] = e;
                        sum += e;
                    }
                    const float inv_sum = 127.0f / (sum > 0.0f ? sum : 1.0f);
                    int8_t* prow = scratch_.p_i8.data() + (size_t)i * L_pad;
                    for (uint32_t j = 0; j < L; ++j) prow[j] = QuantI8(scratch_.scores[j] * inv_sum);
                }

                for (uint32_t p = 0; p < hd; ++p) {
                    float mv = 1e-6f;
                    for (uint32_t j = 0; j < L; ++j) {
                        const float av = std::fabs(qkv[(size_t)j * qd + qdim + kvdim + kv_head * hd + p]);
                        if (av > mv) mv = av;
                    }
                    scratch_.vs[p] = mv * (1.0f / 127.0f) * (1.0f / 127.0f);
                    const float iv = 127.0f / mv;
                    int8_t* vt_row = scratch_.vt_i8.data() + (size_t)p * L_pad;
                    for (uint32_t j = 0; j < L; ++j)
                        vt_row[j] = QuantI8(qkv[(size_t)j * qd + qdim + kvdim + kv_head * hd + p] * iv);
                    for (uint32_t j = L; j < L_pad; ++j) vt_row[j] = 0;
                }
                Pack32x4(scratch_.p_i8.data(), L_pad, L_pad, scratch_.p_pk);
                Pack32x4(scratch_.vt_i8.data(), hd, L_pad, scratch_.vt_pk);
                sme2_gemm_i8i32_packed(scratch_.p_pk.data(), scratch_.vt_pk.data(),
                                       scratch_.o_i32.data(), L_pad / 32, hd / 32, L_pad / 4,
                                       (uint64_t)hd * sizeof(int32_t));
                sme2_hits_ += (uint64_t)(L_pad / 32) * (hd / 32) * (L_pad / 4);

                for (uint32_t i = 0; i < L; ++i) {
                    const int32_t* orow = scratch_.o_i32.data() + (size_t)i * hd;
                    float* arow = attn.data() + (size_t)i * qdim + hhead * hd;
                    for (uint32_t p = 0; p < hd; ++p) arow[p] = (float)orow[p] * scratch_.vs[p];
                }
            }
        } else
#endif
        {
            for (uint32_t hhead = 0; hhead < header_.heads; ++hhead) {
                const uint32_t kv_head = (hhead * header_.kv_heads) / header_.heads;
                for (uint32_t i = 0; i < L; ++i) {
                    const float* qi = qkv.data() + (size_t)i * qd + hhead * hd;
                    float mx = -1e30f;
                    for (uint32_t j = 0; j < L; ++j) {
                        const float* kj = qkv.data() + (size_t)j * qd + qdim + kv_head * hd;
                        float s = 0.0f;
                        for (uint32_t e = 0; e < hd; ++e) s += qi[e] * kj[e];
                        scratch_.scores[j] = s * scale;
                        if (scratch_.scores[j] > mx) mx = scratch_.scores[j];
                    }
                    float denom = 0.0f;
                    for (uint32_t j = 0; j < L; ++j) {
                        scratch_.scores[j] = FastExpf(scratch_.scores[j] - mx);
                        denom += scratch_.scores[j];
                    }
                    const float inv_d = 1.0f / (denom > 0.0f ? denom : 1.0f);
                    for (uint32_t j = 0; j < L; ++j) scratch_.scores[j] *= inv_d;
                    float* arow = attn.data() + (size_t)i * qdim + hhead * hd;
                    std::memset(arow, 0, (size_t)hd * sizeof(float));
                    for (uint32_t j = 0; j < L; ++j) {
                        const float wj = scratch_.scores[j];
                        const float* vj = qkv.data() + (size_t)j * qd + qdim + kvdim + kv_head * hd;
                        for (uint32_t e = 0; e < hd; ++e) arow[e] += wj * vj[e];
                    }
                }
            }
        }
        GemmPacked(attn, L, lr.o, &o_out);
        for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += o_out[i];

        const std::vector<float>* mlp_in = &hidden;
        if (is_v2_ && lr.post_attn_norm) {
            norm_h.resize(hidden.size());
            for (uint32_t i = 0; i < L; ++i)
                RmsNormRow(hidden.data() + (size_t)i * d, lr.post_attn_norm, norm_h.data() + (size_t)i * d, d);
            mlp_in = &norm_h;
        }
        GemmPacked(*mlp_in, L, lr.up, &up);
        GemmPacked(*mlp_in, L, lr.gate, &gate);
        ff.resize(up.size());
        if (is_qwen) {
            for (size_t i = 0; i < up.size(); ++i) ff[i] = up[i] * FastSilu(gate[i]);
        } else {
            for (size_t i = 0; i < up.size(); ++i) ff[i] = up[i] * FastGelu(gate[i]);
        }
        GemmPacked(ff, L, lr.down, &down);
        for (size_t i = 0; i < hidden.size(); ++i) hidden[i] += down[i];
    }

    if (is_v2_ && final_norm_) {
        for (uint32_t i = 0; i < L; ++i)
            RmsNormRow(hidden.data() + (size_t)i * d, final_norm_, hidden.data() + (size_t)i * d, d);
    }

    // Global pooled vector (exact mean over L real tokens).
    std::vector<float> mean(d, 0.0f);
    for (uint32_t i = 0; i < L; ++i)
        for (uint32_t j = 0; j < d; ++j) mean[j] += hidden[(size_t)i * d + j] / (float)L;

    std::vector<float> mean_logits_v, hazard_logits_v;
    GemmPacked(mean, 1, listwise_, &mean_logits_v);
    if (listwise_bias_) {
        for (uint32_t i = 0; i < listwise_.out; ++i) mean_logits_v[i] += listwise_bias_[i];
    }
    GemmPacked(mean, 1, hazard_, &hazard_logits_v);
    if (hazard_bias_) {
        for (uint32_t i = 0; i < hazard_.out; ++i) hazard_logits_v[i] += hazard_bias_[i];
    }

    std::vector<float> logits;
    if (is_v2_) {
        // V2 (Qwen3-0.6B-Bidir): listwise_head(mean) -> 0..n_cand-1 + ABSTAIN at index K (48).
        for (int32_t c = 0; c < n_cand; ++c) logits.push_back(mean_logits_v[c]);
        logits.push_back(mean_logits_v[header_.K]);
    } else {
        std::vector<float> pooled((size_t)std::max<int32_t>(n_cand, 1) * d, 0.0f);
        for (int32_t c = 0; c < n_cand; ++c) {
            int32_t a = c < (int32_t)anchor_offsets.size() ? anchor_offsets[c] : 0;
            a = std::max<int32_t>(0, std::min<int32_t>(a, (int32_t)L - 1));
            for (uint32_t j = 0; j < d; ++j) pooled[(size_t)c * d + j] = hidden[(size_t)a * d + j];
        }
        std::vector<float> cand_logits;
        GemmPacked(pooled, (uint32_t)std::max<int32_t>(n_cand, 1), listwise_, &cand_logits);
        const uint32_t lw = listwise_.out;
        for (int32_t c = 0; c < n_cand; ++c) logits.push_back(cand_logits[(size_t)c * lw + c]);
        for (uint32_t g = 0; g < header_.num_globals; ++g)
            logits.push_back(mean_logits_v[header_.K + g]);
        logits.push_back(mean_logits_v[header_.K + header_.num_globals]);
    }

    const float temp = header_.temperature > 0 ? header_.temperature : 1.0f;
    float mx = *std::max_element(logits.begin(), logits.end());
    std::vector<float> probs(logits.size(), 0.0f);
    float denom = 0.0f;
    for (size_t i = 0; i < logits.size(); ++i) {
        probs[i] = FastExpf((logits[i] - mx) / temp); denom += probs[i];
    }
    if (denom <= 0) denom = 1.0f;
    for (float& p : probs) p /= denom;

    const float thresh = 1.0f - header_.conformal_q;  // LAC conformal set
    int set_size = 0;
    for (float p : probs) if (p >= thresh) ++set_size;
    if (set_size == 0) set_size = (int)probs.size();

    const double elapsed = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    std::ostringstream ss;
    ss << "{\"ok\":true,\"candidate_probs\":[";
    for (int32_t c = 0; c < n_cand; ++c) { if (c) ss << ","; ss << Fmt(probs[c]); }
    ss << "],\"raw_logits\":[";
    for (size_t i = 0; i < logits.size(); ++i) { if (i) ss << ","; ss << Fmt(logits[i]); }
    ss << "],\"global_probs\":[";
    for (uint32_t g = 0; g < header_.num_globals; ++g) {
        if (g) ss << ",";
        const float gp = (!is_v2_ && n_cand + (int32_t)g < (int32_t)probs.size())
                             ? probs[n_cand + g]
                             : 0.0f;
        ss << Fmt(gp);
    }
    ss << "],\"abstain_prob\":" << Fmt(probs.back()) << ",\"hazard_probs\":[";
    for (uint32_t hzx = 0; hzx < header_.num_hazards; ++hzx) {
        if (hzx) ss << ",";
        ss << Fmt(1.0f / (1.0f + FastExpf(-hazard_logits_v[hzx])));
    }
    ss << "],\"conformal_set_size\":" << set_size
       << ",\"elapsed_ms\":" << elapsed
       << ",\"sme2_hits\":" << sme2_hits_
       << ",\"lineage_origin\":" << header_.lineage_origin
       << ",\"temperature\":" << Fmt(header_.temperature)
       << ",\"conformal_q\":" << Fmt(header_.conformal_q)
       << ",\"format_version\":" << (is_v2_ ? 2 : 1)
       << ",\"head_dim\":" << head_dim_
       << ",\"arch\":" << header_.arch << ",\"threads\":1,"
       << AffinityJson(affinity) << "}";
    return ss.str();
}

DecisionScorer& GlobalScorer() {
    static DecisionScorer scorer;
    return scorer;
}

}  // namespace reflex_decision
