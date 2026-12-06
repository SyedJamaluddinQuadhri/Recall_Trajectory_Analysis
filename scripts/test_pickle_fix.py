import sys
import types
import pickle
from dataclasses import dataclass, field
from typing import List

# Register dummy src.instrumentation.trajectory_extractor for unpickling
if "src" not in sys.modules:
    sys.modules["src"] = types.ModuleType("src")
if "src.instrumentation" not in sys.modules:
    sys.modules["src.instrumentation"] = types.ModuleType("src.instrumentation")
if "src.instrumentation.trajectory_extractor" not in sys.modules:
    traj_mod = types.ModuleType("src.instrumentation.trajectory_extractor")
    sys.modules["src.instrumentation.trajectory_extractor"] = traj_mod

    @dataclass
    class LayerTrajectory:
        prompt: str = ""
        answer_text: str = ""
        answer_token_ids: List[int] = field(default_factory=list)
        n_layers: int = 32
        n_answer_tokens: int = 1
        prob_trajectory: List[float] = field(default_factory=list)
        entropy_trajectory: List[float] = field(default_factory=list)
        rank_trajectory: List[int] = field(default_factory=list)
        mlp_norm_trajectory: List[float] = field(default_factory=list)
        per_token_prob_trajectories: List[List[float]] = field(default_factory=list)
        top10_tokens_per_layer: List[List[int]] = field(default_factory=list)

    traj_mod.LayerTrajectory = LayerTrajectory

with open("data/trajectories/all_trajectories.pkl", "rb") as f:
    traj_data = pickle.load(f)

print(f"Success! Loaded {len(traj_data['trajectories'])} trajectories without external 'src' package.")
t0 = traj_data['trajectories'][0]
print(f"Trajectory 0 prompt: {t0.prompt[:40]}...")
print(f"Prob trajectory len: {len(t0.prob_trajectory)}")
print(f"Entropy trajectory len: {len(t0.entropy_trajectory)}")
print(f"MLP norm trajectory len: {len(t0.mlp_norm_trajectory)}")
print(f"Rank trajectory len: {len(t0.rank_trajectory)}")
