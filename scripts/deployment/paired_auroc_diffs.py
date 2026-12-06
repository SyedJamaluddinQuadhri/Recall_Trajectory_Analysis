"""
paired_auroc_diffs.py — Item 1: Paired AUROC differences with 95% CIs.

Compares deployed probe per-example held-out scores (n=1,185, aligned by example_idx)
against:
  1. K7 sampling baseline — strict clustering (cluster_entropy_raw from k7_checkpoint.json)
  2. K7 sampling baseline — containment clustering (cluster_entropy_containment from k7_checkpoint.json)
  3. RTA-128 (rta_128feat from evaluation/kaggle results/K6_part1/k6a_mlp_part1_results.json)

Reports paired bootstrap 95% CI (B=5000, seed=42) and exact per-model AUROCs across all shared 1,185 held-out examples (without p-values).
Outputs: evaluation/results/paired_auroc_diffs.json
"""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.deployment.k7_sensitivity import cluster_entropy_containment, cluster_entropy_raw
from src.dataset.build_factual_qa import exact_match

OUT_DIR = PROJECT_ROOT / "evaluation" / "results"
K7_CKPT = PROJECT_ROOT / "evaluation" / "kaggle results" / "K7_sampling" / "k7_checkpoint.json"
K6A_RES = PROJECT_ROOT / "evaluation" / "kaggle results" / "K6_part1" / "k6a_mlp_part1_results.json"
DATA_DIR = PROJECT_ROOT / "data" / "processed"


def paired_bootstrap_diff(y_true, scores_a, scores_b, B=5000, seed=42):
    y = np.asarray(y_true)
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    auc_a = float(roc_auc_score(y, a))
    auc_b = float(roc_auc_score(y, b))
    obs_diff = auc_a - auc_b

    rng = np.random.RandomState(seed)
    n = len(y)
    diffs, boot_a, boot_b = [], [], []
    for _ in range(B):
        idx = rng.randint(0, n, n)
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        aa = float(roc_auc_score(yb, a[idx]))
        bb = float(roc_auc_score(yb, b[idx]))
        boot_a.append(aa)
        boot_b.append(bb)
        diffs.append(aa - bb)

    diffs = np.array(diffs)
    return {
        "n": int(n),
        "auroc_a": round(auc_a, 6),
        "ci_a": [round(float(np.percentile(boot_a, 2.5)), 4), round(float(np.percentile(boot_a, 97.5)), 4)],
        "auroc_b": round(auc_b, 6),
        "ci_b": [round(float(np.percentile(boot_b, 2.5)), 4), round(float(np.percentile(boot_b, 97.5)), 4)],
        "delta_auroc_a_minus_b": round(obs_diff, 6),
        "delta_ci_lo": round(float(np.percentile(diffs, 2.5)), 4),
        "delta_ci_hi": round(float(np.percentile(diffs, 97.5)), 4),
        "se_diff": round(float(np.std(diffs, ddof=1)), 6),
        "B": len(diffs),
    }


def main():
    print("=" * 70)
    print("Item 1: Paired AUROC Differences with 95% CIs (n=1,185 held-out)")
    print("=" * 70)

    qa = json.loads((DATA_DIR / "labeled_qa.json").read_bytes())

    # K7 sampling baseline (strict + containment)
    k7_rows = json.loads(K7_CKPT.read_bytes())["results"]
    k7_map = {}
    for r in k7_rows:
        ei = int(r["example_idx"])
        samples = r.get("sample_answers", [])
        k7_map[ei] = {
            "y_true": int(r["y_true"]),
            "strict": cluster_entropy_raw(samples) if samples else float(r["cluster_entropy"]),
            "containment": cluster_entropy_containment(samples) if samples else float(r["cluster_entropy"]),
        }

    # RTA-128 (K6a)
    k6a_rows = json.loads(K6A_RES.read_bytes())["rta_128feat"]["heldout_predictions"]
    rta128_map = {int(r["idx"]): {"y_true": int(r["y"]), "score": float(r["score"])} for r in k6a_rows}

    # Probe variants to evaluate (primary 12tok_cap8_posfixed + appendices)
    candidates = [
        ("deployed_probe_12tok_cap8_posfixed_primary", OUT_DIR / "reproduce_auroc_12tok_cap8_posfixed_checkpoint.json", "variant_b"),
        ("deployed_probe_12tok_cap8_posoffset1_appendix", OUT_DIR / "reproduce_auroc_12tok_cap8_checkpoint.json", "variant_b"),
        ("deployed_probe_12tok_uncapped_posoffset1_appendix", OUT_DIR / "reproduce_auroc_12tok_checkpoint.json", "variant_b"),
        ("deployed_probe_8tok_appendix", OUT_DIR / "reproduce_auroc_checkpoint.json", "variant_b"),
    ]

    output = {"comparisons": {}}
    for label, path, key in candidates:
        if not path.exists():
            print(f"[SKIP] {label}: {path} not found")
            continue
        rows = json.loads(path.read_bytes()).get(key, [])
        if not rows:
            continue
        probe_map = {}
        for r in rows:
            ei = int(r["example_idx"])
            y_rec = 0 if exact_match(r["generated_answer"], qa[ei].get("gold_answers", [])) else 1
            probe_map[ei] = {
                "y_stored": int(r["y_true"]),
                "y_recomputed": y_rec,
                "score": float(r["score"]),
            }

        idxs = sorted(set(probe_map) & set(k7_map) & set(rta128_map))
        y_stored = [probe_map[i]["y_stored"] for i in idxs]
        y_recomp = [probe_map[i]["y_recomputed"] for i in idxs]
        assert y_stored == [k7_map[i]["y_true"] for i in idxs], "K7 y_true mismatch!"
        assert y_stored == [rta128_map[i]["y_true"] for i in idxs], "RTA-128 y_true mismatch!"

        sc_probe = [probe_map[i]["score"] for i in idxs]
        sc_k7_strict = [k7_map[i]["strict"] for i in idxs]
        sc_k7_cont = [k7_map[i]["containment"] for i in idxs]
        sc_rta128 = [rta128_map[i]["score"] for i in idxs]

        # Note: if y_recomp == y_stored (true at 12 tokens), both label views give identical diffs.
        # For 8-token appendix where fresh answers were truncated, report both y_recomputed (same-pipeline labels)
        # and y_stored (K7/RTA-128 reference labels) if they differ.
        same_labels = (y_recomp == y_stored)
        comp = {
            "n_shared": len(idxs),
            "labels_identical_to_k7_and_rta128": same_labels,
            "n_label_diffs": sum(1 for a, b in zip(y_recomp, y_stored) if a != b),
            "vs_k7_strict_clustering": paired_bootstrap_diff(y_stored, sc_probe, sc_k7_strict),
            "vs_k7_containment_clustering": paired_bootstrap_diff(y_stored, sc_probe, sc_k7_cont),
            "vs_rta_128": paired_bootstrap_diff(y_stored, sc_probe, sc_rta128),
        }
        if not same_labels:
            # Also report probe evaluated on its own recomputed Stage-2 labels vs baselines on Stage-2 labels
            y_dummy = y_recomp
            auc_probe_own = float(roc_auc_score(y_dummy, sc_probe))
            comp["note_8tok_label_mismatch"] = (
                f"At 8 tokens, {comp['n_label_diffs']} fresh answers were truncated changing exact_match labels "
                f"(probe AUROC on recomputed labels = {auc_probe_own:.4f} vs {comp['vs_k7_strict_clustering']['auroc_a']:.4f} on K5b stored labels). "
                "Paired bootstrap above uses the common Stage-2 stored y_true shared by K7 and RTA-128."
            )

        output["comparisons"][label] = comp
        print(f"\n[{label}] (n={len(idxs)}, labels_identical={same_labels})")
        for cmp_name in ["vs_k7_strict_clustering", "vs_k7_containment_clustering", "vs_rta_128"]:
            c = comp[cmp_name]
            print(
                f"  {cmp_name:<30}: {c['auroc_a']:.4f} vs {c['auroc_b']:.4f} | "
                f"delta={c['delta_auroc_a_minus_b']:+.4f} CI [{c['delta_ci_lo']:+.4f}, {c['delta_ci_hi']:+.4f}]"
            )

    out_path = OUT_DIR / "paired_auroc_diffs.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
