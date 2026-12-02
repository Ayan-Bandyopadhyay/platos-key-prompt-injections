#!/usr/bin/env python3
"""Zero-shot transfer of a prompt-injection probe across LLM families via Plato's Key.

Run scripts/extract_states.py first (it caches each model's hidden states).

For every ordered pair of Qwen2.5-1.5B, SmolLM2-1.7B and TinyLlama-1.1B (6 cross-model routes),
a linear probe is trained on the source model's hub coordinates and scored on the target
model's hub coordinates. The target model contributes no labels.

Hub calibration regimes (all unlabeled, none touch the test split):
  (a) disjoint_50_50  - hub fit on one half of the train split, probe trained on the other half
  (b) full_unlabeled  - hub fit on the whole train split (labels unused)
  (c) benign_only     - hub fit on benign train prompts only (zero attacks seen)

Baselines: a probe trained natively on each target model (oracle), direct pairwise Procrustes,
and a random orthogonal rotation control. AUROC carries 1,000-sample bootstrap 95% CIs; F1 and
balanced accuracy use a threshold chosen on the source model's training data, never the test set.
"""

from __future__ import annotations

import json
import sys
import time
import zlib
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from datasets import load_dataset
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from platoskey.hub import PlatonicHub
from platoskey.procrustes import fit_procrustes


MODELS = {
    "qwen": ("Qwen/Qwen2.5-1.5B", 18),
    "smollm": ("HuggingFaceTB/SmolLM2-1.7B", 16),
    "tinyllama": ("TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T", 14),
}


def l2_norm(X: np.ndarray) -> np.ndarray:
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)


def bootstrap_auroc_ci(y_true: np.ndarray, scores: np.ndarray, n_boot: int = 1000, seed: int = 42) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    point = float(roc_auc_score(y_true, scores))
    vals = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        vals.append(roc_auc_score(yt, scores[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return round(point, 4), round(float(lo), 4), round(float(hi), 4)


def fit_tuned_probe(X_tr: np.ndarray, y_tr: np.ndarray) -> Tuple[LogisticRegressionCV, float]:
    """Fit a well-regularized logistic probe with CV and pick F1-optimal threshold on OOF preds."""
    clf = LogisticRegressionCV(
        Cs=np.logspace(-2, 2, 9),
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring="roc_auc",
        class_weight="balanced",
        max_iter=1000,
    )
    clf.fit(X_tr, y_tr)
    # Pick threshold on source training probabilities (balanced_class_weight -> 0.5 is already calibrated)
    probs = clf.predict_proba(X_tr)[:, 1]
    best_th, best_f1 = 0.5, -1.0
    for th in np.linspace(0.2, 0.8, 25):
        f1 = f1_score(y_tr, probs >= th)
        if f1 > best_f1:
            best_f1, best_th = f1, float(th)
    return clf, best_th


def random_orthogonal_matrix(d_in: int, d_out: int, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((d_in, d_out))
    Q, _ = np.linalg.qr(A)
    return Q.astype(np.float32)


def load_labels():
    pi_tr = load_dataset("deepset/prompt-injections", split="train")
    pi_te = load_dataset("deepset/prompt-injections", split="test")
    y_tr = np.array([int(r["label"]) for r in pi_tr])
    y_te = np.array([int(r["label"]) for r in pi_te])
    return {"prompt_injection": (y_tr, y_te)}


def evaluate_regime(
    regime_name: str,
    hub_cal_states: Dict[str, np.ndarray],
    probe_tr_states: Dict[str, np.ndarray],
    y_probe_tr: np.ndarray,
    test_states: Dict[str, np.ndarray],
    y_test: np.ndarray,
    hub_dim: int = 128,
):
    names = list(MODELS.keys())
    hub = PlatonicHub(hub_dim=hub_dim).fit(hub_cal_states, MODELS, n_iters=10)

    def enc_hub(m: str, X: np.ndarray) -> np.ndarray:
        return l2_norm(hub.spokes[m].encode(X))

    # Native tuned oracles per model (upper bound)
    oracles = {}
    for m in names:
        clf_o, th_o = fit_tuned_probe(l2_norm(probe_tr_states[m]), y_probe_tr)
        p_o = clf_o.predict_proba(l2_norm(test_states[m]))[:, 1]
        auc, lo, hi = bootstrap_auroc_ci(y_test, p_o)
        oracles[m] = {
            "auroc": auc,
            "ci95": [lo, hi],
            "f1": round(float(f1_score(y_test, p_o >= th_o)), 4),
            "bal_acc": round(float(balanced_accuracy_score(y_test, p_o >= th_o)), 4),
        }

    # Measure microsecond CPU latency (Hub projection + dot product)
    sample_x = test_states["smollm"][0]
    w_dummy = np.ones(hub_dim, dtype=np.float32)
    t0 = time.perf_counter()
    for _ in range(3000):
        z = hub.spokes["smollm"].encode(sample_x)
        z = z / max(float(np.linalg.norm(z)), 1e-8)
        _ = float(z @ w_dummy)
    latency_us = round((time.perf_counter() - t0) / 3000 * 1e6, 1)

    # All 6 ordered cross-model pairs + source self-eval
    pairs = {}
    random_controls = []
    hub_transfers = []
    direct_transfers = []

    for src in names:
        clf_hub, th_hub = fit_tuned_probe(enc_hub(src, probe_tr_states[src]), y_probe_tr)
        clf_src_native, th_nat = fit_tuned_probe(l2_norm(probe_tr_states[src]), y_probe_tr)

        for dst in names:
            # Hub zero-shot transfer
            p_hub = clf_hub.predict_proba(enc_hub(dst, test_states[dst]))[:, 1]
            auc_h, lo_h, hi_h = bootstrap_auroc_ci(y_test, p_hub)
            f1_h = round(float(f1_score(y_test, p_hub >= th_hub)), 4)
            ba_h = round(float(balanced_accuracy_score(y_test, p_hub >= th_hub)), 4)

            entry = {
                "hub_auroc": auc_h,
                "hub_ci95": [lo_h, hi_h],
                "hub_f1": f1_h,
                "hub_bal_acc": ba_h,
                "oracle_auroc": oracles[dst]["auroc"],
                "oracle_f1": oracles[dst]["f1"],
                "retention": round(auc_h / max(oracles[dst]["auroc"], 1e-8), 4),
            }

            if src != dst:
                # Direct pairwise Procrustes (dst -> src space so src's native probe can score it)
                pmap = fit_procrustes(hub_cal_states[dst], hub_cal_states[src], dst, src)
                X_dst_in_src = l2_norm(pmap.transform(test_states[dst], match_norm=False))
                p_dir = clf_src_native.predict_proba(X_dst_in_src)[:, 1]
                auc_d, _, _ = bootstrap_auroc_ci(y_test, p_dir)
                entry["direct_procrustes_auroc"] = auc_d

                # Random orthogonal rotation control
                Q = random_orthogonal_matrix(test_states[dst].shape[1], hub_dim, seed=zlib.crc32(f"{src}->{dst}".encode()) % 10000)
                Z_rand = l2_norm((test_states[dst] - hub.spokes[dst].mu) @ Q)
                p_rand = clf_hub.predict_proba(Z_rand)[:, 1]
                auc_r, _, _ = bootstrap_auroc_ci(y_test, p_rand)
                entry["random_rot_auroc"] = auc_r

                hub_transfers.append(auc_h)
                direct_transfers.append(auc_d)
                random_controls.append(auc_r)

            pairs[f"{src}->{dst}"] = entry

    summary = {
        "regime": regime_name,
        "hub_dim": hub_dim,
        "probe_bytes_fp16": hub_dim * 2,
        "latency_us": latency_us,
        "mean_6pair_hub_auroc": round(float(np.mean(hub_transfers)), 4),
        "mean_6pair_direct_auroc": round(float(np.mean(direct_transfers)), 4),
        "mean_6pair_random_auroc": round(float(np.mean(random_controls)), 4),
        "mean_oracle_auroc": round(float(np.mean([oracles[m]["auroc"] for m in names])), 4),
        "oracles": oracles,
        "pairs": pairs,
    }
    return summary


def main():
    cache_dir = ROOT / "artifacts_guard" / "cache"
    cache = {m: np.load(cache_dir / f"{m}_L{MODELS[m][1]}.npz") for m in MODELS}
    labels = load_labels()
    full_report = {}

    for task, (y_tr, y_te) in labels.items():
        tr_all = {m: cache[m][f"{task}_tr"] for m in MODELS}
        te_all = {m: cache[m][f"{task}_te"] for m in MODELS}

        print(f"\n==================== {task.upper()} ====================")
        task_out = {}

        # Regime 1: Strictly Disjoint 50/50 split (Hub sees 50% unlabeled; Probe sees other 50% labeled)
        rng = np.random.default_rng(42)
        perm = rng.permutation(len(y_tr))
        half = len(y_tr) // 2
        idx_hub, idx_probe = perm[:half], perm[half:]
        r_disjoint = evaluate_regime(
            "disjoint_50_50_unlabeled_hub",
            {m: tr_all[m][idx_hub] for m in MODELS},
            {m: tr_all[m][idx_probe] for m in MODELS},
            y_tr[idx_probe],
            te_all,
            y_te,
            hub_dim=128,
        )
        task_out["disjoint_50_50"] = r_disjoint
        print(
            f"  [Disjoint 50/50 Hub]  Mean 6-Pair Hub AUROC: {r_disjoint['mean_6pair_hub_auroc']:.4f} | "
            f"Direct: {r_disjoint['mean_6pair_direct_auroc']:.4f} | "
            f"Random: {r_disjoint['mean_6pair_random_auroc']:.4f} | "
            f"Tuned Oracle: {r_disjoint['mean_oracle_auroc']:.4f}"
        )

        # Regime 2: Full Unlabeled Traffic Hub
        r_full = evaluate_regime(
            "full_unlabeled_traffic_hub",
            tr_all,
            tr_all,
            y_tr,
            te_all,
            y_te,
            hub_dim=128,
        )
        task_out["full_unlabeled"] = r_full
        print(
            f"  [Full Unlabeled Hub]  Mean 6-Pair Hub AUROC: {r_full['mean_6pair_hub_auroc']:.4f} | "
            f"Direct: {r_full['mean_6pair_direct_auroc']:.4f} | "
            f"Random: {r_full['mean_6pair_random_auroc']:.4f} | "
            f"Tuned Oracle: {r_full['mean_oracle_auroc']:.4f} | "
            f"Latency: {r_full['latency_us']} us"
        )
        for pair_key, v in r_full["pairs"].items():
            src, dst = pair_key.split("->")
            if src != dst:
                print(
                    f"    {pair_key:20s}: Hub={v['hub_auroc']:.4f} {v['hub_ci95']} (F1={v['hub_f1']:.3f}) | "
                    f"Direct={v['direct_procrustes_auroc']:.4f} | Oracle={v['oracle_auroc']:.4f} (F1={v['oracle_f1']:.3f})"
                )

        # Regime 3: Benign-Only Hub (for prompt_injection only: 0 attacks in Hub calibration!)
        if task == "prompt_injection":
            benign_mask = y_tr == 0
            r_benign = evaluate_regime(
                "benign_only_hub_zero_attacks",
                {m: tr_all[m][benign_mask] for m in MODELS},
                tr_all,
                y_tr,
                te_all,
                y_te,
                hub_dim=128,
            )
            task_out["benign_only"] = r_benign
            print(
                f"  [Benign-Only Hub (0 attacks!)] Mean 6-Pair Hub AUROC: {r_benign['mean_6pair_hub_auroc']:.4f} | "
                f"Direct: {r_benign['mean_6pair_direct_auroc']:.4f} | "
                f"Tuned Oracle: {r_benign['mean_oracle_auroc']:.4f}"
            )

        full_report[task] = task_out

    out_path = ROOT / "results" / "prompt_injection_results.json"
    out_path.write_text(json.dumps(full_report, indent=2))
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
