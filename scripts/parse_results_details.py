import json
import hashlib
import os

with open('evaluation/kaggle results/K3_analysis/K3_analysis/results/final_protocol_log.json', 'r', encoding='utf-8') as f:
    text = f.read()

decoder = json.JSONDecoder()
pos = 0
objs = []
while pos < len(text):
    while pos < len(text) and text[pos].isspace():
        pos += 1
    if pos >= len(text):
        break
    obj, end = decoder.raw_decode(text, pos)
    objs.append(obj)
    pos = end

final_models = [o for o in objs if o.get('type') == 'heldout_final']
print('Total heldout_final models:', len(final_models))
for o in final_models:
    ci = o.get('heldout_auroc_ci', [])
    ci_str = f"[{ci[0]:.4f}, {ci[1]:.4f}]" if ci else "none"
    print(f"  {o['model_id']}: heldout_auroc={o['heldout_auroc']:.4f}, CI={ci_str}")

dev_metrics = json.load(open('evaluation/kaggle results/K3_analysis/K3_analysis/results/nested_cv_metrics_dev.json'))
held_metrics = json.load(open('evaluation/kaggle results/K3_analysis/K3_analysis/results/heldout_metrics.json'))
print('\nModels in nested_cv_metrics_dev.json:', len(dev_metrics), sorted(dev_metrics.keys()))
print('Models in heldout_metrics.json:', len(held_metrics), sorted(held_metrics.keys()))

# Model ID mapping:
# M1: rta_6feat
# M2: rta_128feat
# M3: raw_max_prob
# M4: raw_entropy
# M5: raw_mean_logprob
# M6: logistic_raw3
# M7: final_layer_only
# M8: question_confounds
# M9: answer_confounds
# M10: all_confounds
# M11: confounds_plus_rta6
# M12: confounds_plus_rta128
# M13: hidden_probe_best_layer
# M14: hidden_probe_concat
# M15: simplified_single_layer_probe

model_map = {
    'M1': 'rta_6feat',
    'M2': 'rta_128feat',
    'M3': 'raw_max_prob',
    'M4': 'raw_entropy',
    'M5': 'raw_mean_logprob',
    'M6': 'logistic_raw3',
    'M7': 'final_layer_only',
    'M8': 'question_confounds',
    'M9': 'answer_confounds',
    'M10': 'all_confounds',
    'M11': 'confounds_plus_rta6',
    'M12': 'confounds_plus_rta128',
    'M13': 'hidden_probe_best_layer',
    'M14': 'hidden_probe_concat',
    'M15': 'simplified_single_layer_probe',
}

print("\nModel completeness check:")
for mid, mname in model_map.items():
    in_dev = mname in dev_metrics
    in_held = mname in held_metrics
    in_log = any(o.get('model_id') == mname and o.get('type') == 'heldout_final' for o in objs)
    print(f"  {mid} ({mname}): dev={in_dev}, heldout={in_held}, log={in_log}")

# Inner config count per MLP model
mlp_models = ['rta_6feat', 'rta_128feat', 'final_layer_only', 'confounds_plus_rta6', 'confounds_plus_rta128']
inner_mlp = [o for o in objs if o.get('type') == 'inner_config']
from collections import Counter
mlp_counts = Counter(o.get('model_id') for o in inner_mlp)
print("\nMLP inner config entries:")
for m in mlp_models:
    print(f"  {m}: {mlp_counts[m]} logged entries (expected: 24 configs * 5 folds = 120)")

# Logreg inner config count
inner_lr = [o for o in objs if o.get('type') == 'inner_config_logreg']
lr_counts = Counter(o.get('model_id') for o in inner_lr)
print("\nLogReg inner config entries:")
for m in sorted(lr_counts.keys()):
    print(f"  {m}: {lr_counts[m]} logged entries (expected: 5 C-values * 5 folds = 25, or 25 + timing)")
