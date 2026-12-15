"""Probe A (#107): how precise must the right-brain z_god be for the frozen #098 left brain to copy exactly?

Gate 1 unseen val answers (n<=60) are decoded beat-by-beat by the frozen #098 SimplexFlowBrocaV43 (K=4),
feeding GT answer-beat z_god vectors perturbed to cos(z_p, z) = alpha, under three candidate pools:
  correct_only : A_active = the single correct fact clause from the prompt
  full_prompt  : A_active = every clause of the prompt (facts + query)
  empty        : no A_active
Two perturbation directions:
  iso      : random tangent direction (isotropic)
  tmpl     : toward the mean answer-beat vector over Gate 1 val (mimics regression-to-template)
Metrics: entity hit, value hit, exact sentence, distractor leak (other entities or other values).
"""
import argparse
import json
import os
from pathlib import Path
import re
import sys
import time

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
from model.phase4_v43_utf8_utils import sample_simplex_best_of_k_p1  # noqa: E402
from model.phase5_v5_pure_zgod_right_brain_cuda import PureZGodWhitenerV5  # noqa: E402
from model.phase5_v6_reasoning_deltanet import (  # noqa: E402
    build_clause_intact_knowledge_pool,
    load_frozen_simplex_broca_v43,
)
from training.core.char_tokenizer import CharTokenizer  # noqa: E402
from training.infra.bicameral_runtime_utils import load_frozen_phase1_v3_encoder  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="mps")
ap.add_argument("--max_items", type=int, default=60)
ap.add_argument("--alphas", default="1.0,0.85,0.8,0.7,0.6")
ap.add_argument("--out", default="experiments/phase5_v6_reasoning/results/probe_a_out")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

device = torch.device(args.device)
tok = CharTokenizer()
pad_id = int(getattr(tok, "pad_token_id", 256))
unk_id = int(getattr(tok, "unk_token_id", 0))
p1 = load_frozen_phase1_v3_encoder("checkpoints/p1_v3/charencoder_pt_v3_best", device=device)
enc = p1["encoder"]
lb = load_frozen_simplex_broca_v43(
    "checkpoints/p4_v43_simplex_1p6m/phase4_v43_simplex_1p6m.safetensors", p1_bundle=p1, device=device
)
broca, lpred, stats = lb["broca"], lb["length_predictor"], lb["stats"]
max_beats = int(getattr(broca, "max_beats", 16))

_, val_items = generate_reasoning_ablation_splits(tokenizer=tok, n_train=1800, n_val=240, seed=42)
g1_raw = [it for it in val_items if it["family"] == "gate1_multi_entity"][: args.max_items]
g1 = preencode_reasoning_split(g1_raw, enc, tok, device=device)
all_val = preencode_reasoning_split(val_items, enc, tok, device=device)

wht = PureZGodWhitenerV5(1024).to(device)
z_fit = []
for it in all_val:
    z_fit.append(it["prompt_beat_z_raw"])
    z_fit.append(it["ans_macro_z_raw"])
    for bz in it["ans_beats_z_raw"]:
        z_fit.append(bz)
wht.fit(torch.cat(z_fit, 0).cpu(), g_mean_override=stats.get("g_mean"), g_std_override=stats.get("g_std"))

n_items = len(g1)
n_beats = [int(it["ans_beats_z_raw"][0].size(0)) for it in g1]
max_k = max(n_beats)
beat_z = [[it["ans_beats_z_raw"][0][k] for k in range(n_beats[i])] for i, it in enumerate(g1)]
macro_z = [it["ans_macro_z_raw"][0] for it in g1]

tmpl_beat = []
for k in range(max_k):
    vs = [F.normalize(beat_z[i][k], dim=-1) for i in range(n_items) if n_beats[i] > k]
    tmpl_beat.append(torch.stack(vs).mean(0))
tmpl_macro = torch.stack([F.normalize(z, dim=-1) for z in macro_z]).mean(0)


def perturb(z, alpha, mode, tmpl_dir, gen):
    if alpha >= 0.9999:
        return z.clone()
    zn = F.normalize(z, dim=-1)
    if mode == "iso":
        d = torch.randn(z.shape, generator=gen)
    else:
        d = tmpl_dir.clone()
    d = d - (d * zn).sum() * zn
    d = F.normalize(d, dim=-1)
    out = alpha * zn + (1.0 - alpha ** 2) ** 0.5 * d
    return F.normalize(out, dim=-1) * z.norm()


def correct_clause(it):
    t_ent = it["eval_meta"]["target_ent"]
    for pb, r in zip(it["prompt_beats"], it["prompt_roles"]):
        if int(r) == 0 and t_ent in pb:
            return pb
    return it["ans_text"]


pool_texts = {
    "correct_only": [correct_clause(it) for it in g1],
    "full_prompt": [it["prompt_text"] for it in g1],
}
pool_tensors = {}
for name, texts in pool_texts.items():
    pool = build_clause_intact_knowledge_pool(
        prompt_texts=texts, external_knowledge_texts=None, encoder=enc, tokenizer=tok,
        whitener=wht, device=device, pad_token_id=pad_id,
    )
    d_tok = pool.span_tokens.size(-1)
    rows_t, rows_i = [], []
    for b in range(n_items):
        v = pool.span_valid[b]
        toks = pool.span_tokens[b][v].reshape(-1, d_tok)
        ids = pool.span_ids[b][v].reshape(-1)
        m = pool.span_tok_mask[b][v].reshape(-1)
        rows_t.append(toks[m][:192])
        rows_i.append(ids[m][:192])
    L = max(max(r.size(0) for r in rows_i), 1)
    a_tok = torch.zeros((n_items, L, d_tok), device=device)
    a_ids = torch.full((n_items, L), pad_id, device=device, dtype=torch.long)
    a_m = torch.zeros((n_items, L), device=device, dtype=torch.bool)
    for b in range(n_items):
        n = rows_i[b].size(0)
        a_tok[b, :n] = rows_t[b]
        a_ids[b, :n] = rows_i[b]
        a_m[b, :n] = True
    pool_tensors[name] = (a_tok, a_ids, a_m)
d_tok = pool_tensors["full_prompt"][0].size(-1)
pool_tensors["empty"] = (
    torch.zeros((n_items, 1, d_tok), device=device),
    torch.full((n_items, 1), pad_id, device=device, dtype=torch.long),
    torch.zeros((n_items, 1), device=device, dtype=torch.bool),
)


def encode_ctx(texts):
    seqs = []
    for t in texts:
        ids = tok.encode(t or "", add_special_tokens=False)[-96:]
        seqs.append(ids if ids else [unk_id])
    L = max(len(s) for s in seqs)
    ids_t = torch.full((len(seqs), L), pad_id, device=device, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids_t[i, : len(s)] = torch.tensor(s, device=device, dtype=torch.long)
    m = ids_t != pad_id
    with torch.no_grad():
        ct = enc.encode_tokens(ids_t, attention_mask=m.float()).float()
    return ct, m


def run_config(pool_name, mode, alpha):
    gen = torch.Generator().manual_seed(1234)
    zb = [[perturb(beat_z[i][k], alpha, mode, tmpl_beat[k], gen) for k in range(n_beats[i])] for i in range(n_items)]
    zm = torch.stack([perturb(macro_z[i], alpha, mode, tmpl_macro, gen) for i in range(n_items)]).to(device)
    zm_wht = wht.whiten(zm)
    a_tok, a_ids, a_m = pool_tensors[pool_name]
    decoded = ["" for _ in range(n_items)]
    for k in range(max_k):
        idx = [i for i in range(n_items) if n_beats[i] > k]
        if not idx:
            break
        idx_t = torch.tensor(idx, device=device)
        zc = torch.stack([zb[i][k] for i in idx]).to(device)
        ct, cm = encode_ctx([g1[i]["prompt_text"] + decoded[i] for i in idx])
        with torch.no_grad():
            out = sample_simplex_best_of_k_p1(
                broca, lpred, enc, tok,
                z_chunk_raw=zc, z_chunk_wht=wht.whiten(zc), z_macro_wht=zm_wht[idx_t],
                has_macro=torch.ones((len(idx),), device=device),
                beat_idx=torch.full((len(idx),), min(k, max_beats - 1), device=device, dtype=torch.long),
                ctx_tokens=ct, ctx_mask=cm,
                a_tokens=a_tok[idx_t], a_ids=a_ids[idx_t], a_mask=a_m[idx_t],
                k_candidates=4, pad_token_id=pad_id, seed=7 + k,
            )
        for j, i in enumerate(idx):
            decoded[i] += out["gen_texts"][j]
    return decoded


def score(decoded):
    ent = val = exact = leak = 0
    ent_chr = 0.0
    for it, dec in zip(g1, decoded):
        meta = it["eval_meta"]
        t_ent, t_val = str(meta["target_ent"]), str(meta["target_val"])
        d_ents = [str(e) for e in meta.get("distractor_ents", [])]
        d_vals = set()
        for dt in it.get("distractor_texts", []):
            d_vals.update(re.findall(r"\d+", dt))
        d_vals.discard(t_val)
        ent += int(t_ent in dec)
        ent_chr += sum(1 for ch in t_ent if ch in dec) / max(len(t_ent), 1)
        val += int(t_val in dec)
        exact += int(dec.replace(" ", "") == it["ans_text"].replace(" ", ""))
        leak += int(any(e in dec for e in d_ents) or any(v in dec for v in d_vals))
    n = len(decoded)
    return {"entity_hit": ent / n, "entity_char_recall": ent_chr / n, "value_hit": val / n, "exact": exact / n, "leak": leak / n}


alphas = [float(a) for a in args.alphas.split(",")]
results = []
examples = {}
t0 = time.time()
for pool_name in ["correct_only", "full_prompt", "empty"]:
    for alpha in alphas:
        modes = ["iso"] if alpha >= 0.9999 else ["iso", "tmpl"]
        for mode in modes:
            dec = run_config(pool_name, mode, alpha)
            s = score(dec)
            s.update({"pool": pool_name, "alpha": alpha, "mode": mode if alpha < 0.9999 else "clean"})
            results.append(s)
            examples[f"{pool_name}|{s['mode']}|{alpha}"] = [
                {"gt": g1[i]["ans_text"], "dec": dec[i]} for i in range(min(4, n_items))
            ]
            print(
                f"[{time.time() - t0:6.0f}s] pool={pool_name:12s} alpha={alpha:.2f} mode={s['mode']:5s} | "
                f"entity={100 * s['entity_hit']:5.1f}% ent_chr={100 * s['entity_char_recall']:5.1f}% value={100 * s['value_hit']:5.1f}% "
                f"exact={100 * s['exact']:5.1f}% leak={100 * s['leak']:5.1f}%",
                flush=True,
            )

with open(os.path.join(args.out, "probe_a_results.json"), "w", encoding="utf-8") as f:
    json.dump({"n_items": n_items, "results": results, "examples": examples}, f, ensure_ascii=False, indent=2)
print("saved", os.path.join(args.out, "probe_a_results.json"))
