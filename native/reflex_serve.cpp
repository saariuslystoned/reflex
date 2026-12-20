// Persistent OSRS RFLXQ8V2 scorer loop (stdin -> stdout JSON, one line per request).
//
// Loads the model once (mmap), prints one `{"ready":true,...}` line, then for each
// request line `<n_cand> <anchor_0> ... <anchor_{n_cand-1}> <tok_0> <tok_1> ...`
// prints `DecisionScorer::ScoreJson(...)` and flushes. Built against upstream
// `saariuslystoned/reflex` (PR #24 anchor-gather, #25 2-term W8A8/FMOPA, #26 P-core pool).
#include "reflex_decision_scorer.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {
bool ParsePositiveInt(const char* s, int* out) {
    if (!s || !*s) return false;
    char* end = nullptr;
    long v = std::strtol(s, &end, 10);
    if (!end || *end != '\0' || v < 1 || v > 1024) return false;
    *out = static_cast<int>(v);
    return true;
}
}  // namespace

int main(int argc, char** argv) {
    std::string model_path;
    int threads = 1;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--threads") == 0) {
            if (i + 1 >= argc || !ParsePositiveInt(argv[i + 1], &threads)) {
                std::fprintf(stderr, "usage: reflex_osrs_serve <model.rflxq8v2> [--threads N]\n");
                return 2;
            }
            ++i;
        } else if (argv[i][0] == '-') {
            std::fprintf(stderr, "unknown flag: %s\n", argv[i]);
            return 2;
        } else if (model_path.empty()) {
            model_path = argv[i];
        } else {
            std::fprintf(stderr, "unexpected arg: %s\n", argv[i]);
            return 2;
        }
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "usage: reflex_osrs_serve <model.rflxq8v2> [--threads N]\n");
        return 2;
    }
    reflex_decision::DecisionScorer scorer;
    if (!scorer.SetNumThreads(threads)) {
        std::cout << "{\"ready\":false,\"error\":\"bad_threads\"}\n" << std::flush;
        std::fprintf(stderr, "SetNumThreads failed: %s\n", scorer.LastError().c_str());
        return 2;
    }
    if (!scorer.Load(model_path)) {
        std::cout << "{\"ready\":false,\"error\":\"load_failed\"}\n" << std::flush;
        std::fprintf(stderr, "Load failed: %s\n", scorer.LastError().c_str());
        return 1;
    }
    std::cout << "{\"ready\":true,\"proto\":\"reflex_osrs_serve.v1\",\"threads\":"
              << scorer.NumThreads() << "}\n"
              << std::flush;
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        if (line == "quit") break;
        std::istringstream iss(line);
        int32_t n_cand = 0;
        if (!(iss >> n_cand) || n_cand < 1 || n_cand > 48) {
            std::cout << "{\"ok\":false,\"error\":\"bad_n_cand\"}\n" << std::flush;
            continue;
        }
        std::vector<int32_t> anchors((size_t)n_cand, 0);
        bool ok = true;
        for (int32_t c = 0; c < n_cand; ++c) {
            if (!(iss >> anchors[(size_t)c])) { ok = false; break; }
        }
        std::vector<int32_t> toks;
        int32_t t = 0;
        while (iss >> t) toks.push_back(t);
        if (!ok || toks.empty()) {
            std::cout << "{\"ok\":false,\"error\":\"bad_request\"}\n" << std::flush;
            continue;
        }
        std::cout << scorer.ScoreJson(toks, anchors, n_cand) << "\n" << std::flush;
    }
    return 0;
}
