import json
import numpy as np
from sklearn.metrics import roc_auc_score

splits = json.load(open('evaluation/results/splits.json'))
dev_folds = splits['dev_folds']

# Create mapping from example_idx to fold_id
example_to_fold = {}
for fold_id, fold_data in enumerate(dev_folds):
    for idx in fold_data['test_indices']:
        example_to_fold[idx] = fold_id

print(f"Total mapped dev examples: {len(example_to_fold)}")
for f in range(5):
    print(f"Fold {f} test count: {sum(1 for v in example_to_fold.values() if v == f)}")

k5_oof = json.load(open('evaluation/kaggle results/k5/k5_oof_predictions.json'))
for model_name, preds in k5_oof.items():
    print(f"\n--- Model: {model_name} (K5) ---")
    fold_aucs = []
    for f in range(5):
        y_true_f = [p['y_true'] for p in preds if example_to_fold[p['example_idx']] == f]
        score_f = [p['score'] for p in preds if example_to_fold[p['example_idx']] == f]
        auc_f = roc_auc_score(y_true_f, score_f)
        fold_aucs.append(auc_f)
        print(f"  Fold {f}: AUROC = {auc_f:.4f} (N={len(y_true_f)})")
    print(f"  Mean fold AUROC: {np.mean(fold_aucs):.4f} +/- {np.std(fold_aucs, ddof=1):.4f}")
    
    # Raw pooled
    y_true_all = [p['y_true'] for p in preds]
    score_all = [p['score'] for p in preds]
    raw_pooled = roc_auc_score(y_true_all, score_all)
    print(f"  Raw Pooled OOF AUROC: {raw_pooled:.4f}")
    
    # Rank-normalized pooled
    rank_scores = [0.0] * len(preds)
    for f in range(5):
        fold_indices = [i for i, p in enumerate(preds) if example_to_fold[p['example_idx']] == f]
        f_scores = [preds[i]['score'] for i in fold_indices]
        ranks = np.argsort(np.argsort(f_scores)) / (len(f_scores) - 1.0)
        for i, r in zip(fold_indices, ranks):
            rank_scores[i] = r
    rank_pooled = roc_auc_score(y_true_all, rank_scores)
    print(f"  Rank-Normalized Pooled OOF AUROC: {rank_pooled:.4f}")
