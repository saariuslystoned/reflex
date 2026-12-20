// Minimal host C++ CLI harness for verifying DecisionScorer (.rflxq8 v1/v2)
// exact numerical parity against PyTorch reference checkpoints.
#include "reflex_decision_scorer.h"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: reflex_v2_parity_cli <model.rflxq8>\n");
        return 2;
    }
    reflex_decision::DecisionScorer scorer;
    if (!scorer.Load(argv[1])) {
        std::fprintf(stderr, "Load failed: %s\n", scorer.LastError().c_str());
        return 1;
    }
    // Reads lines of: <num_candidates> <tok0> <tok1> ...
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        int32_t n_cand = 0;
        if (!(iss >> n_cand)) continue;
        std::vector<int32_t> toks;
        int32_t t = 0;
        while (iss >> t) toks.push_back(t);
        std::vector<int32_t> anchors;
        std::string out = scorer.ScoreJson(toks, anchors, n_cand);
        std::cout << out << "\n" << std::flush;
    }
    return 0;
}
