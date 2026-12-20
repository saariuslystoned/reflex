# Training Reflex Local Routers

Reflex separates **fast local closed-set action selection** from **slow cloud planning**:
a compact scorer ranks only the deterministic legal candidate shortlist (plus an explicit `escalate_to_planner` option) and abstains whenever calibrated confidence is below threshold `tau`.

## 1. Fast `< 5 ms` CPU Router on `freesilicon/osrs-agent-corpus`

```bash
pip install -e ".[train]"
python3 training/train_osrs_gbdt.py --config v8 --out reflex_osrs_gbdt.pkl
```

## 2. Bidirectional Neural Routers (`ModernBERT-149M` & `Qwen3-0.6B` -> `RFLXQ8V2` SME2)

- `training/train_modernbert_mps.py`: 149M bidirectional shortlist ranker (`~9 ms` MPS)
- `training/train_decision_scorer.py`: `Qwen/Qwen3-0.6B` bidirectional shortlist ranker + DPO preference loss
- `scripts/export_qwen3_rflxq8_v2.py`: Exports trained `Qwen3-0.6B` checkpoints to compact `598 MB` int8 `RFLXQ8V2` weights for the native ARM64 SME2 scorer (`native/`).
