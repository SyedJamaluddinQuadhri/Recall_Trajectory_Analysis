import json

k3_oof = json.load(open('evaluation/kaggle results/K3_analysis/K3_analysis/results/nested_cv_oof_predictions.json'))
print("K3 models:", list(k3_oof.keys()))
for m in ['rta_128feat', 'rta_6feat', 'all_confounds']:
    val = k3_oof[m]
    print(f"Model {m}: len={len(val)}, first 2={val[:2]}")

k4_oof = json.load(open('evaluation/kaggle results/K4/m14_k4_oof_predictions.json'))
print("\nK4 models:", list(k4_oof.keys()))
for m in k4_oof:
    val = k4_oof[m]
    print(f"Model {m}: len={len(val)}, first 2={val[:2]}")

k5_oof = json.load(open('evaluation/kaggle results/k5/k5_oof_predictions.json'))
print("\nK5 models:", list(k5_oof.keys()))
for m in k5_oof:
    val = k5_oof[m]
    print(f"Model {m}: len={len(val)}, first 2={val[:2]}")
