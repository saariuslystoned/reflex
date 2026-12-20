#pragma once
// .rflxq8 Q8_0 pre-packed weight format + 1T SME2 decision scorer (Track A).
// Exact mirror of src/reflex/decision/rflxq8_format.py. Runs strictly on ONE
// thread: 2T causes 5.3x-6.4x shared-SSU contention (v2 proof).
#include <cstdint>
#include <string>
#include <vector>

namespace reflex_decision {

constexpr char kRflxQ8Magic[8] = {'R', 'F', 'L', 'X', 'Q', '8', 'V', '1'};
constexpr char kRflxQ8MagicV2[8] = {'R', 'F', 'L', 'X', 'Q', '8', 'V', '2'};
constexpr uint32_t kArchModernBert149M = 1;
constexpr uint32_t kArchQwen3Bidir = 2;
constexpr uint32_t kLineageCleanPublic = 0x01;
constexpr uint32_t kLineageTeacherDistilledPrivate = 0xFF;
constexpr uint32_t kRflxQ8HeaderSize = 96;

#pragma pack(push, 1)
struct RflxQ8Header {
    char magic[8];
    uint32_t arch;          // 1=modernbert_149m, 2=qwen3_0_6b_bidir
    uint32_t layers;
    uint32_t d;
    uint32_t d_ff;
    uint32_t heads;
    uint32_t kv_heads;
    uint32_t vocab_size;
    uint32_t max_L;
    uint32_t K;
    uint32_t num_globals;   // must be 7
    uint32_t num_hazards;   // must be 4
    uint32_t lineage_origin;  // 0x01 clean public, 0xFF teacher-distilled private
    float temperature;
    float conformal_q;
    float hazard_thresholds[4];
    uint32_t header_size;   // 96
    uint32_t reserved;
    uint64_t payload_bytes;
};
#pragma pack(pop)
static_assert(sizeof(RflxQ8Header) == 96, "RflxQ8Header must be 96 bytes");

// ARM64 mid-core 1T SME2 affinity policy.
struct AffinityResult {
    std::string policy = "mid_core_1t_sme2";
    std::string pinned_cluster = "fallback";  // "mid" | "fallback"
    std::vector<int> pinned_cpus;             // exact CPUs pinned, [] on fallback
    int active_cpu = -1;                      // sched_getcpu(), -1 if unavailable
};
std::vector<int> reflex_select_mid_core_cpus();
AffinityResult reflex_pin_mid_core_sme2();

uint64_t PackedBytes(uint32_t out_features, uint32_t in_features);
uint64_t ExpectedPayloadBytes(const RflxQ8Header& h);
bool ValidateHeader(const RflxQ8Header& h, std::string* error);
float FastExpf(float x);

// 1-thread SME2 scorer. All GEMMs go through the pre-packed 32x4 panels of
// native/sme2_gemm_packed.S (scalar unpack fallback when SME2 is absent).
class DecisionScorer {
public:
    DecisionScorer() = default;
    ~DecisionScorer() { Unload(); }
    DecisionScorer(const DecisionScorer&) = delete;
    DecisionScorer& operator=(const DecisionScorer&) = delete;

    bool Load(const std::string& path);
    void Unload();
    bool Loaded() const { return loaded_; }
    const RflxQ8Header& Header() const { return header_; }
    std::string LastError() const { return last_error_; }
    // Returns JSON: candidate_probs, abstain_prob, hazard_probs,
    // conformal_set_size, elapsed_ms, sme2_hits, lineage_origin, temperature.
    std::string ScoreJson(const std::vector<int32_t>& token_ids,
                          const std::vector<int32_t>& anchor_offsets,
                          int32_t num_candidates);

private:
    struct TensorRef {
        const int8_t* packed = nullptr;
        const float* scales = nullptr;
        uint32_t out = 0;
        uint32_t in = 0;
    };
    struct LayerRefs {
        TensorRef qkv, o, up, gate, down;
        const float* input_norm = nullptr;
        const float* q_norm = nullptr;
        const float* k_norm = nullptr;
        const float* post_attn_norm = nullptr;
    };
    struct Scratch {
        std::vector<int8_t> xq, a_packed;
        std::vector<float> a_scale;
        std::vector<int32_t> c_buf;
        std::vector<int8_t> q_i8, k_i8, p_i8, vt_i8;
        std::vector<int8_t> q_pk, k_pk, p_pk, vt_pk;
        std::vector<int32_t> s_i32, o_i32;
        std::vector<float> qs, ks, vs, scores;
    };

    // GEMM: Y[rows, t.out] = X[rows, t.in] * dequant(W)^T  (1 thread only).
    void GemmPacked(const std::vector<float>& x, uint32_t rows, const TensorRef& t,
                    std::vector<float>* y);
    bool Sme2Available();

    bool loaded_ = false;
    bool is_v2_ = false;
    uint32_t head_dim_ = 0;
    RflxQ8Header header_{};
    const uint8_t* mmap_base_ = nullptr;
    size_t mmap_size_ = 0;
    std::vector<uint8_t> bytes_;
    std::string last_error_;
    const int8_t* embedding_q_ = nullptr;
    const float* embedding_scales_ = nullptr;
    const float* final_norm_ = nullptr;
    std::vector<LayerRefs> layers_;
    TensorRef listwise_, copy_span_, hazard_;
    const float* listwise_bias_ = nullptr;
    const float* copy_span_bias_ = nullptr;
    const float* hazard_bias_ = nullptr;
    Scratch scratch_;
    uint64_t sme2_hits_ = 0;
    int sme2_state_ = -1;  // -1 unknown, 0 no, 1 yes
};

DecisionScorer& GlobalScorer();

}  // namespace reflex_decision
