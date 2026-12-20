# Reflex — Sub-1B Local Action-Selection & Conformal Safety Engine

**Reflex** splits computer-use and game agents into two layers: a slow frontier cloud planner for strategy, and a **tiny local action-selection router** (`GBDT` / `ModernBERT-149M` / `Qwen3-0.6B` int8 `RFLXQ8V2` on ARM64 SME2) that handles routine deterministic steps in **5–65 ms** — with **fail-closed Gate-0 safety and calibrated abstention (`escalate_to_planner`)** whenever confidence drops below threshold `tau`.

## Why Closed-Set Action Selection?

Instead of asking a local model to hallucinate raw coordinates or free-form JSON arguments:
1. Deterministic code enumerates only the **legal, parameter-bound candidate actions** at each decision boundary (plus `escalate_to_planner`).
2. Reflex scores the closed shortlist (`K <= 48`) in a single bidirectional forward pass (or `< 5 ms` CPU LightGBM).
3. **Fail-Closed Gate-0 & Conformal Calibration**: If calibrated confidence `< tau` or a hazard/consequence invariant triggers, Reflex refuses to act and hands back to the frontier planner.

## Open Ecosystem

- **Dataset (`182,676` turns, Apache-2.0)**: [`freesilicon/osrs-agent-corpus`](https://huggingface.co/datasets/freesilicon/osrs-agent-corpus) (includes 1-command local scrubber + Hugging Face PR contributor CLI)
- **Clean-Room Simulator**: [`saariuslystoned/osrs-twin`](https://github.com/saariuslystoned/osrs-twin)
- **Read-Only Telemetry & Planners**: [`saariuslystoned/osrs-terminal`](https://github.com/saariuslystoned/osrs-terminal)
- **Live Player Harness**: [`saariuslystoned/osrs-player`](https://github.com/saariuslystoned/osrs-player)

## Repository Layout

```text
.
├── src/reflex/
│   ├── cli.py                       # Core CLI: observe, validate-action, safety-check
│   ├── contract/                    # Compact UI observer (<=600 tok), action schema, Gate-0 safety
│   ├── decision/                    # Closed-set candidate compiler, Gate-0 interlock, RFLXQ8 format, universal candidates_v1
│   └── backends/                    # Pluggable backend ABC, deterministic Tier-0, llama.cpp SME2 adapter
├── native/
│   ├── reflex_decision_scorer.h/.cpp# C++17 RFLXQ8V2 bidirectional transformer scorer
│   ├── sme2_gemm_packed.S           # ARMv9 SME2 int8 smopa GEMM kernel
│   ├── reflex_v2_parity_cli.cpp     # Host C++17 parity verifier vs FP32 reference
│   └── reflex_serve.cpp             # Persistent stdin/stdout JSON inference server
├── scripts/
│   └── export_qwen3_rflxq8_v2.py    # Export Qwen3-0.6B bidir checkpoints to 598 MB RFLXQ8V2 int8
├── training/
│   ├── train_osrs_gbdt.py           # <5 ms CPU LightGBM router trained on freesilicon/osrs-agent-corpus
│   ├── train_modernbert_mps.py      # 149M bidirectional shortlist scorer
│   ├── train_decision_scorer.py     # Qwen3-0.6B bidirectional SFT + DPO scorer
│   └── eval_offline.py              # Offline calibration, ECE & Clopper-Pearson evaluation
└── tests/                           # Zero-dependency Python unit tests + C++17 RFLXQ8V2 parity test
```

## Quickstart

Core SDK and offline tests require only **Python 3.11+ standard library** (plus `clang++`/`g++` for the native `RFLXQ8V2` parity test):

```bash
# Run full offline Python + native C++17 RFLXQ8V2 parity test suite
PYTHONPATH=src python3 -m unittest discover -s tests -v

# Verify Qwen3-0.6B RFLXQ8V2 exact byte layout (598,362,136 bytes)
python3 scripts/export_qwen3_rflxq8_v2.py --dry-run

# Train a <5 ms CPU GBDT router directly on the public Hugging Face corpus
pip install -e ".[train]"
python3 training/train_osrs_gbdt.py --config v8 --out reflex_osrs_gbdt.pkl
```

## License

Licensed under [Apache-2.0](LICENSE).
