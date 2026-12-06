import json

data = json.load(open('evaluation/results/all_models_fold_and_rank_norm_metrics_v3.json'))
print('=== Headline Models Dev & Heldout ===')
for k, m in data['models'].items():
    if m['headline']:
        gap = m['deflation_gap_raw_minus_mean']
        print(f"{k:<30} | Dev Mean: {m['mean_fold_auroc']:.4f} +/- {m['std_fold_auroc']:.4f} | Rank-Norm: {m['rank_norm_pooled_auroc']:.4f} [{m['rank_norm_pooled_ci_95'][0]:.4f}, {m['rank_norm_pooled_ci_95'][1]:.4f}] | Raw: {m['raw_pooled_auroc']:.4f} (Gap: {gap:+.4f}) | Held: {m['heldout_auroc']:.4f} [{m['heldout_ci_95'][0]:.4f}, {m['heldout_ci_95'][1]:.4f}]")

print('\n=== Edge Checks for MLPs ===')
for mid, ec in data['edge_checks'].items():
    if ec['type'] == 'MLP_union_grid':
        print(f"\nModel: {mid}")
        for fe in ec['fold_edge_status']:
            print(f"  Fold {fe['fold']}: width={fe['width']} (edge={fe['width_edge']}), lr={fe['lr']} (edge={fe['lr_edge']}), pw={fe['pos_weight_scale']} (edge={fe['pos_weight_edge']}) -> any_edge={fe['any_edge']}")
        he = ec['heldout_edge_status']
        print(f"  Heldout: width={he['width']} (edge={he['width_edge']}), lr={he['lr']} (edge={he['lr_edge']}), pw={he['pos_weight_scale']} (edge={he['pos_weight_edge']})")

print('\n=== Edge Checks for Probes ===')
for mid, ec in data['edge_checks'].items():
    if ec['type'] != 'MLP_union_grid':
        print(f"{mid:<25} | Grid: {ec['grid']} | Selected C: {ec.get('selected_C_outer')} | Edge: {ec['is_edge']} | {ec.get('comment')}")
