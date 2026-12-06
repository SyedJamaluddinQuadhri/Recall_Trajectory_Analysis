import json

splits = json.load(open('evaluation/results/splits.json'))
print("Keys in splits.json:", list(splits.keys()))
for k in splits:
    if isinstance(splits[k], list):
        print(f"  {k}: list of length {len(splits[k])}")
        if len(splits[k]) > 0 and isinstance(splits[k][0], dict):
            print(f"    first elem keys: {list(splits[k][0].keys())}")
        elif len(splits[k]) > 0 and isinstance(splits[k][0], list):
            print(f"    first elem is list of length {len(splits[k][0])}")
    elif isinstance(splits[k], dict):
        print(f"  {k}: dict with keys {list(splits[k].keys())[:5]}")
    else:
        print(f"  {k}: {splits[k]}")
