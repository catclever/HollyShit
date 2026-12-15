"""Zero-parameter baselines for the Phase 5 v6 4-gate ablation (graveyard #080 rule).

Measures, on the exact same unseen val split (seed=42, 240 items):
  (a) resolution: cos(target answer, hardest distractor answer) in raw / whitened z_god space;
  (b) B0 copy-best-fact: pick the fact beat most similar to the query beat, use it as the answer vector;
  (c) B1 iterative hop: chain query -> fact -> next fact (exclude visited) up to 3 hops;
  (d) B2 last-fact: use the last fact beat as the answer (recency heuristic).
R@1 = cos(pred, target) > max cos(pred, distractors), same as evaluate_arm_four_gates.
"""
import os
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

REPO = str(Path(__file__).resolve().parents[2])
if REPO not in sys.path:
    sys.path.insert(0, REPO)
os.chdir(REPO)

from experiments.phase5_v6_reasoning.verify_reasoning_ablation import (  # noqa: E402
    generate_reasoning_ablation_splits,
    preencode_reasoning_split,
)
from training.core.char_tokenizer import CharTokenizer  # noqa: E402
from training.infra.bicameral_runtime_utils import load_frozen_phase1_v3_encoder  # noqa: E402

device = torch.device("cpu")
tok = CharTokenizer()
p1 = load_frozen_phase1_v3_encoder("checkpoints/p1_v3/charencoder_pt_v3_best", device=device)
enc = p1["encoder"]
_, val_items = generate_reasoning_ablation_splits(tokenizer=tok, n_train=1800, n_val=240, seed=42)
val = preencode_reasoning_split(val_items, enc, tok, device=device)


def r1(pred, tgt, dists):
    pred = F.normalize(pred, dim=-1)
    c_t = float((pred * F.normalize(tgt, dim=-1)).sum())
    c_d = (F.normalize(dists, dim=-1) @ pred).max().item()
    return (1.0 if c_t > c_d else 0.0), c_t, c_t - c_d


def roles_of(it):
    return [int(r) for r in it["prompt_roles"]]


stats = {}
for it in val:
    fam = it["family"]
    if fam == "direct_zero_think":
        continue
    tgt = it["ans_macro_z_raw"][0]
    dists = it["distractor_z_raw"]
    if dists.numel() == 0:
        continue
    pz = it["prompt_beat_z_raw"]
    roles = roles_of(it)
    fact_idx = [i for i, r in enumerate(roles) if r == 0]
    q_idx = [i for i, r in enumerate(roles) if r == 1]
    q = pz[q_idx].mean(0) if q_idx else pz[-1]
    facts = pz[fact_idx]
    s = stats.setdefault(fam, {"n": 0, "res_cos": 0.0, "B0": 0.0, "B0_cos": 0.0, "B1": 0.0, "B2": 0.0, "n_dist": 0})
    s["n"] += 1
    s["n_dist"] += dists.size(0)
    s["res_cos"] += float(F.cosine_similarity(tgt.unsqueeze(0), dists, dim=-1).max())

    sims = F.normalize(facts, dim=-1) @ F.normalize(q, dim=-1)
    b0 = facts[int(sims.argmax())]
    hit, c_t, _ = r1(b0, tgt, dists)
    s["B0"] += hit
    s["B0_cos"] += c_t

    visited = {int(sims.argmax())}
    cur = facts[int(sims.argmax())]
    for _ in range(2):
        sim_n = F.normalize(facts, dim=-1) @ F.normalize(cur, dim=-1)
        for v in visited:
            sim_n[v] = -9.0
        nxt = int(sim_n.argmax())
        visited.add(nxt)
        cur = facts[nxt]
    s["B1"] += r1(cur, tgt, dists)[0]
    s["B2"] += r1(facts[-1], tgt, dists)[0]

print("family | n | #dist/item | max cos(tgt, distractor) | B0 copy-best-fact R@1 (cos_tgt) | B1 iter-hop R@1 | B2 last-fact R@1")
for fam, s in stats.items():
    n = s["n"]
    print(
        f"{fam} | {n} | {s['n_dist'] / n:.1f} | {s['res_cos'] / n:.4f} | "
        f"{100 * s['B0'] / n:.1f}% ({s['B0_cos'] / n:.3f}) | {100 * s['B1'] / n:.1f}% | {100 * s['B2'] / n:.1f}%"
    )

ex = [it for it in val_items if it["family"] == "gate2a_multi_hop"][0]
print("\nG2A example prompt_beats:", ex["prompt_beats"], "roles:", ex["prompt_roles"])
print("G2A answer:", ex["ans_sents"], "| distractors:", ex["distractor_texts"])
ex1 = [it for it in val_items if it["family"] == "gate1_multi_entity"][0]
print("G1 example prompt_beats:", ex1["prompt_beats"])
print("G1 answer:", ex1["ans_sents"], "| distractors:", ex1["distractor_texts"])
