#!/usr/bin/env python3
"""Train a fast (<5 ms CPU) LightGBM Reflex router directly on `freesilicon/osrs-agent-corpus`."""
from __future__ import annotations

import argparse
import json
import math
import pickle
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
from datasets import load_dataset
from scipy.optimize import minimize_scalar
from sklearn.feature_extraction.text import HashingVectorizer


def _row_features(row: dict[str, Any], vec: HashingVectorizer) -> tuple[np.ndarray, np.ndarray]:
    cands = json.loads(row["candidates_json"])
    goal = row.get("goal") or ""
    prev_cmd = row.get("prev_cmd") or ""
    n = len(cands)
    texts = [f"G:{goal} P:{prev_cmd} C:{c.get('label', '')}" for c in cands]
    X_txt = vec.transform(texts).toarray().astype(np.float32)
    meta = np.zeros((n, 4), dtype=np.float32)
    for i, c in enumerate(cands):
        lbl = str(c.get("label") or "")
        meta[i, 0] = float(i) / max(1, n - 1)
        meta[i, 1] = 1.0 if lbl == "escalate_to_planner" else 0.0
        meta[i, 2] = 1.0 if lbl.startswith("runner(") else 0.0
        meta[i, 3] = 1.0 if lbl.startswith("observe(") else 0.0
    X = np.hstack([X_txt, meta])
    y = np.zeros(n, dtype=np.int32)
    y[int(row["gold_idx"])] = 1
    return X, y


def _build_matrix(split: Any, vec: HashingVectorizer, max_rows: int) -> tuple[np.ndarray, np.ndarray, list[int]]:
    xs, ys, groups = [], [], []
    for idx, row in enumerate(split):
        if max_rows > 0 and idx >= max_rows:
            break
        X, y = _row_features(row, vec)
        xs.append(X)
        ys.append(y)
        groups.append(len(y))
    return np.vstack(xs), np.concatenate(ys), groups


def _eval_groups(scores: np.ndarray, y: np.ndarray, groups: list[int], temp: float = 1.0) -> tuple[float, float]:
    pos = 0
    correct = 0
    nll = 0.0
    for g in groups:
        s = scores[pos : pos + g] / max(temp, 1e-3)
        s = s - np.max(s)
        p = np.exp(s) / np.sum(np.exp(s))
        gold = int(np.argmax(y[pos : pos + g]))
        if int(np.argmax(p)) == gold:
            correct += 1
        nll -= math.log(max(float(p[gold]), 1e-12))
        pos += g
    return correct / max(1, len(groups)), nll / max(1, len(groups))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="freesilicon/osrs-agent-corpus")
    ap.add_argument("--config", default="v8")
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("reflex_osrs_gbdt.pkl"))
    args = ap.parse_args()

    ds = load_dataset(args.dataset, args.config)
    vec = HashingVectorizer(n_features=256, ngram_range=(1, 2), alternate_sign=False)
    X_tr, y_tr, _ = _build_matrix(ds["train"], vec, args.max_train)
    X_va, y_va, g_va = _build_matrix(ds["validation"], vec, 0)
    X_te, y_te, g_te = _build_matrix(ds["test"], vec, 0)

    clf = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, random_state=42, n_jobs=-1)
    clf.fit(X_tr, y_tr)

    va_logits = clf.predict(X_va, raw_score=True)
    res = minimize_scalar(lambda t: _eval_groups(va_logits, y_va, g_va, t)[1], bounds=(0.5, 4.0), method="bounded")
    t_star = float(res.x)
    va_acc, va_nll = _eval_groups(va_logits, y_va, g_va, t_star)
    te_logits = clf.predict(X_te, raw_score=True)
    te_acc, te_nll = _eval_groups(te_logits, y_te, g_te, t_star)

    print(f"Val  Top-1={va_acc:.2%} NLL={va_nll:.4f} (T*={t_star:.2f})")
    print(f"Test Top-1={te_acc:.2%} NLL={te_nll:.4f}")
    with args.out.open("wb") as f:
        pickle.dump({"model": clf, "vectorizer": vec, "temp": t_star}, f)
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
