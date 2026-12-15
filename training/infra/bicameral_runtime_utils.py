"""Shared bicameral runtime, encoder-loader, data-packing, and evaluation utilities.

Canonical home for shared helpers used across `model/`, `training/`, `evals/`, and
`experiments/` so that production modules (`model/*`, `training/*`) NEVER depend on
`evals/*` or `experiments/*`.
"""

from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
import json
import math
import os
import random
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

from model.phase1_charencoder_v3_cuda import HolographicCharEncoderV3CUDA
from model.phase4_v4_anchor_flow_cuda import project_out_char_subspace_strict
from training.train_phase0_v4_cuda import _torch_load_compat
from training.train_phase1_v3_charencoder_cuda import (
    _is_valid_phase1_v3_ckpt_dir,
    load_phase1_v3_checkpoint,
)

try:
    from training.infra.colab_drive_guard import resolve_or_fetch_parquet_path
except ImportError:
    def resolve_or_fetch_parquet_path(
        parquet_path: str, args: Any, ds_config: Optional[dict]
    ) -> str:
        return parquet_path


_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------------------
# 1. Shared Constants & Entity Regexes
# ---------------------------------------------------------------------------

DEFAULT_CORPUS_CANDIDATES: Tuple[str, ...] = (
    "corpus_planb_50k.jsonl",
    "data/corpus_planb_50k.jsonl",
    "evals/corpus_planb_50k.jsonl",
    "/content/drive/MyDrive/hollyshit/data/corpus_planb_50k.jsonl",
    "/content/drive/MyDrive/hollyshit/corpus_planb_50k.jsonl",
    "/Users/kael/.gemini/antigravity/brain/8fab1fa1-2dc3-4ba7-bf11-56b9be189851/"
    "scratch/planb_verify_bundle/corpus_planb_50k.jsonl",
)

SWAP_PROBE_SPECS: List[Dict[str, Any]] = [
    {
        "name": "cat_mouse",
        "sent_a": "小猫一直在院子里追逐那只灰老鼠",
        "sent_b": "灰老鼠一直在院子里追逐那只小猫",
        "entity_1": "小猫",
        "entity_2": "灰老鼠",
        "entity_1_aliases": ["小猫", "猫"],
        "entity_2_aliases": ["灰老鼠", "老鼠", "鼠"],
    },
    {
        "name": "doctor_patient",
        "sent_a": "年轻的医生连夜救活了重伤的病人",
        "sent_b": "重伤的病人连夜救活了年轻的医生",
        "entity_1": "医生",
        "entity_2": "病人",
        "entity_1_aliases": ["医生", "医"],
        "entity_2_aliases": ["病人", "病"],
    },
    {
        "name": "brother_sister_book",
        "sent_a": "哥哥主动把那本旧书借给了妹妹",
        "sent_b": "妹妹主动把那本旧书借给了哥哥",
        "entity_1": "哥哥",
        "entity_2": "妹妹",
        "entity_1_aliases": ["哥哥", "哥"],
        "entity_2_aliases": ["妹妹", "妹"],
    },
    {
        "name": "fox_crow_cheese",
        "sent_a": "狡猾的狐狸骗走了树上乌鸦的奶酪",
        "sent_b": "树上的乌鸦骗走了狡猾狐狸的奶酪",
        "entity_1": "狐狸",
        "entity_2": "乌鸦",
        "entity_1_aliases": ["狐狸", "狐"],
        "entity_2_aliases": ["乌鸦", "鸦"],
    },
    {
        "name": "company_engineer",
        "sent_a": "公司解雇了一位经验丰富的老工程师",
        "sent_b": "一位经验丰富的老工程师解雇了公司",
        "entity_1": "公司",
        "entity_2": "工程师",
        "entity_1_aliases": ["公司"],
        "entity_2_aliases": ["工程师", "工程"],
    },
]

SWAP_PROBE_PAIRS: List[Tuple[str, str]] = [
    (spec["sent_a"], spec["sent_b"]) for spec in SWAP_PROBE_SPECS
]

ORACLE_REF_ROW: Tuple[str, Dict[str, Any]] = (
    "#091 oracle_h_tokens (Upper Bound)",
    {
        "char_pred": 0.574,
        "char_ora": 0.746,
        "short": 0.677,
        "long": 0.342,
        "long_bi": 0.732,
        "bi_f1": 0.844,
        "uni_f1": 0.926,
        "order": 0.911,
        "rt": "0.962/0.948",
        "sem_r1": None,
        "ent_rec": None,
        "cav85": 0.778,
        "non_stut": None,
    },
)

_ASCII_ENTITY_RE = re.compile(r"[A-Za-z0-9_.\-+/℃%]{2,}")
_QUOTED_ENTITY_RE = re.compile(r"[«《「『“\"']([^«»《》「」『』“”\"'\n]{2,24})[»》」』”\"']")
_CJK_ENTITY_SEG_RE = re.compile(r"[\u4e00-\u9fff]{3,}")
_CJK_PARTICLE_SPLIT_RE = re.compile(r"[的了着过是在与和及或把被将从并且但而也都就还很请吗呢吧啊嘛]+")


# ---------------------------------------------------------------------------
# 2. Runtime, Device, AMP, LR & Formatting Helpers
# ---------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_arg)


def get_amp_context(device: torch.device):
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.amp.autocast("cuda", dtype=dtype), dtype
    return nullcontext(), torch.float32


def _fp32_autocast_off(device: torch.device):
    if device.type in ("cuda", "cpu", "mps", "xpu"):
        return torch.autocast(device_type=device.type, enabled=False)
    return nullcontext()


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _move_state_to_cpu(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _move_state_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_state_to_cpu(v) for v in obj]
    return obj


def _cosine_lr(step: int, total_steps: int, base_lr: float) -> float:
    warmup = min(500, max(1, total_steps // 20))
    if step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    prog = float(step - warmup) / float(max(1, total_steps - warmup))
    return base_lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * min(1.0, prog))))


def _fmt_pct(v: Optional[float]) -> str:
    return "-" if v is None else f"{100.0 * float(v):.1f}%"


def _fmt_f3(v: Optional[float]) -> str:
    return "-" if v is None else f"{float(v):.3f}"


def _strip_gen_texts(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if k not in ("gen_texts", "prefixes_log", "spoken_chunks")}


# ---------------------------------------------------------------------------
# 3. Frozen Phase 1 v3 Encoder Loader
# ---------------------------------------------------------------------------


def _resolve_phase1_v3_ckpt_dir(p1_ckpt: str) -> str:
    if not p1_ckpt:
        raise FileNotFoundError("Phase 1 v3 checkpoint path (--p1_ckpt) is empty.")
    if os.path.isfile(p1_ckpt):
        return p1_ckpt
    ok, _ = _is_valid_phase1_v3_ckpt_dir(p1_ckpt)
    if ok:
        return p1_ckpt
    if not os.path.isdir(p1_ckpt):
        raise FileNotFoundError(f"Phase 1 v3 checkpoint not found at: {p1_ckpt}")

    cands: List[Tuple[int, int, str]] = []
    for entry in sorted(os.listdir(p1_ckpt)):
        child = os.path.join(p1_ckpt, entry)
        ok_c, step_c = _is_valid_phase1_v3_ckpt_dir(child)
        if not ok_c:
            continue
        is_emerg = 0 if ("emergency" in entry) else 1
        cands.append((int(step_c or 0), is_emerg, child))
    if cands:
        cands.sort(key=lambda item: (item[0], item[1], item[2]))
        chosen = cands[-1][2]
        print(f"[P1 v3] Auto-resolved checkpoint: {chosen} (step={cands[-1][0]})", flush=True)
        return chosen

    raise FileNotFoundError(f"No valid Phase 1 v3 checkpoint found under: {p1_ckpt}")


def _infer_p1_v3_arch_from_state_dict(sd: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    vocab_size, d_model = int(sd["tok_emb.weight"].shape[0]), int(sd["tok_emb.weight"].shape[1])
    d_sub = int(sd["char_subspace_proj.weight"].shape[0])
    z_dim = int(sd["holo_pooler.glob_lin.weight"].shape[0])
    num_slots = int(sd["holo_pooler.holo_dict"].shape[0])
    slot_code_dim = int(sd["holo_pooler.holo_dict"].shape[1])
    num_pos_freqs = int(sd["holo_pooler.pos_mlp.0.weight"].shape[1]) // 2
    layer_indices = {
        int(m.group(1))
        for k in sd.keys()
        for m in [re.match(r"^layers\.(\d+)\.", k)]
        if m is not None
    }
    n_layers = (max(layer_indices) + 1) if layer_indices else 6
    return {
        "vocab_size": vocab_size,
        "d_model": d_model,
        "n_heads": 8 if d_model % 8 == 0 else max(1, d_model // 64),
        "n_layers": n_layers,
        "z_dim": z_dim,
        "d_sub": d_sub,
        "num_slots": num_slots,
        "slot_code_dim": slot_code_dim,
        "num_pos_freqs": num_pos_freqs,
    }


def load_frozen_phase1_v3_encoder(
    p1_ckpt: str,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Loads frozen Phase 1 v3 `HolographicCharEncoderV3CUDA` plus `proto_unit`, `logit_scale`,
    `tok_emb_unit`, and `w_sub` from either a standard Phase 1 v3 checkpoint directory or a
    compact `.pt` bundle.
    """
    resolved = _resolve_phase1_v3_ckpt_dir(p1_ckpt)
    arch_cfg: Dict[str, Any] = {}
    ca_state: Optional[Dict[str, torch.Tensor]] = None
    teacher_ckpt_hint: Optional[str] = None
    global_step = 0

    if os.path.isfile(resolved):
        ckpt = _torch_load_compat(resolved, map_location="cpu")
        if "config" in ckpt and isinstance(ckpt["config"], dict):
            arch_cfg = dict(ckpt["config"])
        sd = ckpt.get("student_state") or ckpt.get("state_dict") or ckpt
        if not arch_cfg:
            arch_cfg = _infer_p1_v3_arch_from_state_dict(sd)
        arch_cfg.pop("version", None)
        encoder = HolographicCharEncoderV3CUDA(**arch_cfg)
        encoder.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
        ca_state = ckpt.get("char_anchor_head_state")
        global_step = int(ckpt.get("global_step", 0))
        teacher_ckpt_hint = ckpt.get("teacher_ckpt")
    else:
        stats_path = os.path.join(resolved, "char_subspace_stats.pt")
        if os.path.isfile(stats_path):
            st_meta = _torch_load_compat(stats_path, map_location="cpu")
            if isinstance(st_meta, dict):
                if isinstance(st_meta.get("arch_config"), dict):
                    arch_cfg = dict(st_meta["arch_config"])
                teacher_ckpt_hint = st_meta.get("teacher_ckpt")
                if st_meta.get("global_step") is not None:
                    global_step = int(st_meta["global_step"])

        if not arch_cfg:
            stu_pt = os.path.join(resolved, "student.pt")
            if os.path.isfile(stu_pt):
                arch_cfg = _infer_p1_v3_arch_from_state_dict(
                    _torch_load_compat(stu_pt, map_location="cpu")
                )
            else:
                from safetensors.torch import load_file as load_safetensors_file

                for fn in (
                    "phase1_v3_charencoder.safetensors",
                    "phase1_charencoder.safetensors",
                    "student.safetensors",
                ):
                    fp = os.path.join(resolved, fn)
                    if os.path.isfile(fp):
                        arch_cfg = _infer_p1_v3_arch_from_state_dict(load_safetensors_file(fp))
                        break

        arch_cfg.pop("version", None)
        encoder = HolographicCharEncoderV3CUDA(**arch_cfg)
        meta = load_phase1_v3_checkpoint(resolved, encoder, device=torch.device("cpu"))
        if global_step == 0:
            global_step = int(meta.get("global_step", 0))

        ca_path = os.path.join(resolved, "char_anchor_head.pt")
        if os.path.isfile(ca_path) and os.path.getsize(ca_path) > 0:
            ca_state = _torch_load_compat(ca_path, map_location="cpu")

    encoder = encoder.float().to(device).eval()
    for p in encoder.parameters():
        p.requires_grad_(False)

    if ca_state is not None and "char_prototypes" in ca_state:
        proto_unit = F.normalize(ca_state["char_prototypes"].float(), p=2, dim=-1)
        logit_scale = float(
            ca_state.get("logit_scale", torch.tensor(20.0)).float().clamp(1.0, 60.0).item()
        )
    else:
        with torch.no_grad():
            all_ids = torch.arange(encoder.vocab_size, device=device, dtype=torch.long)
            emb_u = encoder.get_normalized_embeddings(all_ids)
            h_mean = encoder.char_token_mean.detach().to(device=device, dtype=emb_u.dtype)
            proto_raw = encoder.char_subspace_proj(emb_u - h_mean).float().cpu()
            proto_unit = F.normalize(proto_raw, p=2, dim=-1, eps=1e-6)
        logit_scale = 20.0

    tok_emb_unit = F.normalize(encoder.tok_emb.weight.detach().float().cpu(), p=2, dim=-1)
    w_sub = encoder.char_subspace_proj.weight.detach().float().cpu()

    return {
        "ckpt_path": resolved,
        "global_step": global_step,
        "teacher_ckpt_hint": teacher_ckpt_hint,
        "encoder": encoder,
        "proto_unit": proto_unit,
        "logit_scale": logit_scale,
        "tok_emb_unit": tok_emb_unit,
        "w_sub": w_sub,
    }


# ---------------------------------------------------------------------------
# 4. Corpus Splits, Data Packing & Context Encoding
# ---------------------------------------------------------------------------


def _auto_discover_corpus_jsonl(corpus_path: Optional[str]) -> Optional[str]:
    if corpus_path:
        if os.path.isfile(corpus_path) and os.path.getsize(corpus_path) > 0:
            return corpus_path
        ws_cand = os.path.join(_REPO_ROOT, corpus_path)
        if os.path.isfile(ws_cand) and os.path.getsize(ws_cand) > 0:
            return ws_cand
        raise FileNotFoundError(f"Explicit --corpus_path not found: {corpus_path}")

    for cand in DEFAULT_CORPUS_CANDIDATES:
        full = cand if os.path.isabs(cand) else os.path.join(_REPO_ROOT, cand)
        if os.path.isfile(full) and os.path.getsize(full) > 0:
            return full
    return None


def _build_splits_from_parquet(
    parquet_path: str,
    n_train: int = 50000,
    n_val: int = 1000,
    seed: int = 42,
) -> Dict[str, List[dict]]:
    if not os.path.isfile(parquet_path):
        raise FileNotFoundError(
            f"Neither `corpus_planb_50k.jsonl` nor fallback Parquet `{parquet_path}` exists."
        )

    texts: List[str] = []
    try:
        import pyarrow.parquet as pq

        tbl = pq.read_table(parquet_path)
        col_name = "chunks" if "chunks" in tbl.column_names else tbl.column_names[0]
        texts = [str(x).strip() for x in tbl[col_name].to_pylist()]
    except ImportError:
        import pandas as pd

        df = pd.read_parquet(parquet_path)
        col_name = "chunks" if "chunks" in df.columns else df.columns[0]
        texts = [str(x).strip() for x in df[col_name].tolist()]

    val_start = max(len(texts) - max(n_val * 4, 4000), len(texts) // 2)
    rng = random.Random(seed)

    def _collect(lo: int, hi: int, split_name: str, limit: int) -> List[dict]:
        short_recs: List[dict] = []
        long_recs: List[dict] = []
        for idx in range(max(lo, 1), min(hi, len(texts))):
            tgt = texts[idx]
            ctx = texts[idx - 1]
            if len(tgt) < 6 or len(tgt) > 84 or len(ctx) < 2:
                continue
            rec = {
                "doc_id": f"{split_name}_{idx}",
                "split": split_name,
                "domain": "general",
                "ctx_text": ctx,
                "target_text": tgt,
            }
            if len(tgt) <= 30:
                short_recs.append(rec)
            else:
                long_recs.append(rec)
            if len(short_recs) >= limit and len(long_recs) >= limit:
                break
        rng.shuffle(short_recs)
        rng.shuffle(long_recs)
        target_long = min(len(long_recs), int(round(limit * 0.30)))
        target_short = min(len(short_recs), limit - target_long)
        picked = short_recs[:target_short] + long_recs[:target_long]
        if len(picked) < limit:
            rem = short_recs[target_short:] + long_recs[target_long:]
            picked.extend(rem[: limit - len(picked)])
        rng.shuffle(picked)
        return picked[:limit]

    return {
        "train": _collect(1, val_start, "train", n_train),
        "val": _collect(val_start + 1, len(texts), "val", n_val),
    }


def load_corpus_splits(
    corpus_path: Optional[str] = None,
    parquet_path: Optional[str] = None,
    max_train_samples: int = 0,
    max_val_samples: int = 0,
    seed: int = 42,
) -> Tuple[Dict[str, List[dict]], str]:
    found_jsonl = _auto_discover_corpus_jsonl(corpus_path)
    if found_jsonl is not None:
        splits: Dict[str, List[dict]] = {"train": [], "val": []}
        with open(found_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                sp = rec.get("split", "")
                if sp in splits:
                    splits[sp].append(rec)
        source_desc = found_jsonl
    else:
        pq_path = parquet_path or "data/Basic_ZH/chunked_mixed_omni.parquet"
        pq_resolved = resolve_or_fetch_parquet_path(pq_path, None, {})
        splits = _build_splits_from_parquet(
            pq_resolved,
            n_train=max_train_samples if max_train_samples > 0 else 50000,
            n_val=max_val_samples if max_val_samples > 0 else 1000,
            seed=seed,
        )
        source_desc = pq_resolved

    if max_train_samples > 0:
        splits["train"] = splits["train"][:max_train_samples]
    if max_val_samples > 0:
        splits["val"] = splits["val"][:max_val_samples]
    return splits, source_desc


def encode_raw_char_ids(
    text: str,
    tokenizer: Any,
    max_len: int,
    from_tail: bool = False,
) -> List[int]:
    """Encode raw character IDs without BOS/EOS, ensuring length in [1, max_len]."""
    ids = tokenizer.encode(text or "", add_special_tokens=False)
    if from_tail:
        ids = ids[-max_len:] if max_len > 0 else []
    else:
        ids = ids[:max_len] if max_len > 0 else []
    if not ids:
        ids = [int(tokenizer.unk_token_id)]
    return ids


def pack_id_sequences(
    seqs: Sequence[Sequence[int]],
    max_len: int,
    pad_id: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack variable-length raw ID sequences into (ids [N, max_len], lens [N])."""
    n = len(seqs)
    ids = torch.full((n, max_len), int(pad_id), dtype=torch.long)
    lens = torch.zeros(n, dtype=torch.long)
    for i, seq in enumerate(seqs):
        l_seq = min(len(seq), max_len)
        if l_seq > 0:
            ids[i, :l_seq] = torch.tensor(seq[:l_seq], dtype=torch.long)
        lens[i] = max(l_seq, 1)
    return ids, lens


@torch.no_grad()
def encode_texts_dual_raw(
    texts: Sequence[str],
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    max_len: int,
    batch_size: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batch-encode texts with raw char IDs via frozen encoder.encode_dual."""
    pad_id = int(tokenizer.pad_token_id)
    seqs = [encode_raw_char_ids(t, tokenizer, max_len=max_len, from_tail=False) for t in texts]
    ids, lens = pack_id_sequences(seqs, max_len=max_len, pad_id=pad_id)
    n = len(texts)
    h_sub = torch.zeros((n, max_len, encoder.d_sub), dtype=torch.float16)
    z_god = torch.zeros((n, encoder.z_dim), dtype=torch.float32)
    amp_ctx, _ = get_amp_context(device)
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        b_ids = ids[s:e].to(device)
        b_mask = (b_ids != pad_id).float()
        with amp_ctx:
            out = encoder.encode_dual(b_ids, attention_mask=b_mask, return_hidden=False)
        h_sub[s:e] = out["h_sub"].to(torch.float16).cpu()
        z_god[s:e] = out["z_god"].float().cpu()
    return ids, lens, h_sub, z_god


@torch.no_grad()
def build_full_sentence_cache(
    recs: List[dict],
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    max_target_len: int,
    max_ctx_len: int,
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Pre-encode full-sentence targets (raw char IDs) and context IDs."""
    pad_id = int(tokenizer.pad_token_id)
    target_texts = [str(r.get("target_text", "")) for r in recs]
    ctx_texts = [str(r.get("ctx_text", "")) for r in recs]
    target_ids, target_len, target_h_sub, target_z_god = encode_texts_dual_raw(
        target_texts, encoder, tokenizer, max_target_len, batch_size, device
    )
    ctx_seqs = [
        encode_raw_char_ids(c, tokenizer, max_len=max_ctx_len, from_tail=True) for c in ctx_texts
    ]
    ctx_ids, ctx_len = pack_id_sequences(ctx_seqs, max_len=max_ctx_len, pad_id=pad_id)
    return {
        "target_ids": target_ids,
        "target_len": target_len,
        "target_h_sub": target_h_sub,
        "target_z_god": target_z_god,
        "ctx_ids": ctx_ids,
        "ctx_len": ctx_len,
        "target_texts": target_texts,
        "ctx_texts": ctx_texts,
        "domains": [str(r.get("domain", "general")) for r in recs],
        "categories": [str(r.get("category", "")) for r in recs],
        "doc_ids": [str(r.get("doc_id", i)) for i, r in enumerate(recs)],
        "recs": recs,
    }


def compute_whitening_stats(
    z_god: torch.Tensor,
    h_sub: torch.Tensor,
    lens: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Compute train-only whitening statistics for z_god and valid h_sub slots."""
    z_f = z_god.float()
    g_mean = z_f.mean(dim=0)
    g_std = z_f.std(dim=0, unbiased=False).clamp_min(1e-5)

    n, seq_len, d_sub = h_sub.shape
    pos = torch.arange(seq_len).unsqueeze(0)
    valid = pos < lens.unsqueeze(1)
    sum_v = torch.zeros(d_sub, dtype=torch.float64)
    sq_v = torch.zeros(d_sub, dtype=torch.float64)
    count = 0
    for s in range(0, n, 2048):
        e = min(s + 2048, n)
        vals = h_sub[s:e][valid[s:e]].to(torch.float64)
        if vals.numel() > 0:
            sum_v += vals.sum(dim=0)
            sq_v += (vals * vals).sum(dim=0)
            count += vals.size(0)
    denom = float(max(count, 1))
    sub_mean = (sum_v / denom).float()
    sub_var = (sq_v / denom - (sum_v / denom) ** 2).clamp_min(1e-10)
    sub_std = torch.sqrt(sub_var).float().clamp_min(1e-5)
    return {"g_mean": g_mean, "g_std": g_std, "sub_mean": sub_mean, "sub_std": sub_std}


@torch.no_grad()
def encode_ctx_batch(
    encoder: HolographicCharEncoderV3CUDA,
    ctx_ids: torch.Tensor,
    pad_id: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode padded raw context IDs into frozen encoder hidden tokens & bool mask."""
    ids_dev = ctx_ids.to(device)
    mask_b = ids_dev != int(pad_id)
    amp_ctx, _ = get_amp_context(device)
    with amp_ctx:
        toks = encoder.encode_tokens(ids_dev, attention_mask=mask_b.float())
    return toks.float(), mask_b


def slice_cache(cache: Dict[str, Any], limit: int) -> Dict[str, Any]:
    """Slice a full-sentence cache to the first `limit` items."""
    k = min(limit, len(cache["target_texts"]))
    return {
        key: (val[:k] if isinstance(val, (torch.Tensor, list)) else val)
        for key, val in cache.items()
    }


def pack_real_active_ctx_ids(
    ctx_texts: Sequence[str],
    tokenizer: Any,
    max_active_len: int = 192,
    head_keep: int = 112,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack ONLY `orig_ctx_text` preserving head+tail entities up to `max_active_len`."""
    pad_id = int(tokenizer.pad_token_id)
    max_l = max(1, int(max_active_len))
    h_keep = min(int(head_keep), max_l)
    t_keep = max_l - h_keep
    n = len(ctx_texts)
    ids = torch.full((n, max_l), pad_id, dtype=torch.long)
    lens = torch.zeros(n, dtype=torch.long)
    for i, txt in enumerate(ctx_texts):
        raw = tokenizer.encode(txt or "", add_special_tokens=False)
        kept = raw if len(raw) <= max_l else (raw[:h_keep] + (raw[-t_keep:] if t_keep > 0 else []))
        l_k = len(kept)
        if l_k > 0:
            ids[i, :l_k] = torch.tensor(kept, dtype=torch.long)
        lens[i] = l_k
    return ids, lens


@torch.no_grad()
def encode_real_active_ctx(
    encoder: HolographicCharEncoderV3CUDA,
    active_ids_or_texts: Union[torch.Tensor, Sequence[str]],
    pad_id: int,
    device: torch.device,
    tokenizer: Optional[Any] = None,
    max_active_len: int = 192,
    head_keep: int = 112,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode strictly real `orig_ctx_text` pool via frozen Phase 1 v3 `encode_dual`."""
    if isinstance(active_ids_or_texts, torch.Tensor):
        ids_dev = active_ids_or_texts.to(device=device, dtype=torch.long)
    else:
        if tokenizer is None:
            raise ValueError("tokenizer is required when passing raw ctx_texts")
        packed, _ = pack_real_active_ctx_ids(
            active_ids_or_texts, tokenizer, max_active_len=max_active_len, head_keep=head_keep
        )
        ids_dev = packed.to(device=device, dtype=torch.long)

    bsz = ids_dev.size(0)
    mask_b = ids_dev != int(pad_id)
    if bsz == 0 or not bool(mask_b.any()):
        return (
            torch.zeros((bsz, 1, encoder.d_model), device=device, dtype=torch.float32),
            torch.zeros((bsz, 1, encoder.d_sub), device=device, dtype=torch.float32),
            torch.zeros((bsz, 1), device=device, dtype=torch.bool),
        )
    eff_len = int(torch.nonzero(mask_b.any(dim=0), as_tuple=False).max().item()) + 1
    ids_sl, mask_sl = ids_dev[:, :eff_len], mask_b[:, :eff_len]
    amp_ctx, _ = get_amp_context(device)
    with amp_ctx:
        out = encoder.encode_dual(
            ids_sl, attention_mask=mask_sl.float(), return_hidden=True, center_subspace=True
        )
    m_3d = mask_sl.unsqueeze(-1)
    a_tokens = torch.where(m_3d, out["h_tokens"].float(), torch.zeros_like(out["h_tokens"].float()))
    a_h_sub = torch.where(m_3d, out["h_sub"].float(), torch.zeros_like(out["h_sub"].float()))
    return a_tokens, a_h_sub, mask_sl


def _slice_active_ids(
    p_act_ids: torch.Tensor,
    a_mask: torch.Tensor,
    pad_id: int,
    device: torch.device,
) -> torch.Tensor:
    bsz, eff_len = a_mask.size(0), a_mask.size(1)
    if bool(a_mask.any()):
        return p_act_ids[:, :eff_len].to(device=device, dtype=torch.long)
    return torch.full((bsz, eff_len), int(pad_id), device=device, dtype=torch.long)


# ---------------------------------------------------------------------------
# 5. Spherical Perturbation & Cavity Augmentation
# ---------------------------------------------------------------------------


def _spherical_mix_exact(vec: torch.Tensor, eps: torch.Tensor, alpha: float) -> torch.Tensor:
    """
    Perturbs `vec` on the hypersphere preserving exact radius `||vec||_2` and exact cosine
    `cos(mixed, vec) == alpha` (by orthogonalizing `eps` against `vec`).
    """
    norm_v = vec.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    u_v = vec / norm_v
    if alpha >= 1.0 - 1e-7:
        return vec.clone()
    eps_orth = eps - (eps * u_v).sum(dim=-1, keepdim=True) * u_v
    u_e = F.normalize(eps_orth, p=2, dim=-1, eps=1e-8)
    beta = math.sqrt(max(0.0, 1.0 - alpha * alpha))
    mixed_dir = F.normalize(alpha * u_v + beta * u_e, p=2, dim=-1, eps=1e-8)
    return mixed_dir * norm_v


def _spherical_mix_batched(
    vec: torch.Tensor,
    alpha: torch.Tensor,
    w_sub_ortho: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Radius-preserving spherical mix with optional orthogonal-complement noise projection."""
    v = vec.float()
    norm_v = v.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    u_v = v / norm_v
    eps = torch.randn(v.shape, device=v.device, dtype=torch.float32, generator=generator)
    if w_sub_ortho is not None:
        eps = project_out_char_subspace_strict(eps, w_sub_ortho)
    eps_orth = eps - (eps * u_v).sum(dim=-1, keepdim=True) * u_v
    u_e = F.normalize(eps_orth, p=2, dim=-1, eps=1e-8)
    beta = torch.sqrt((1.0 - alpha * alpha).clamp(min=0.0))
    mixed = F.normalize(alpha * u_v + beta * u_e, p=2, dim=-1, eps=1e-8) * norm_v
    if w_sub_ortho is not None:
        mixed = project_out_char_subspace_strict(mixed, w_sub_ortho)
    return mixed


def apply_pure_zgod_cavity_augmentation(
    z_chunk_raw: torch.Tensor,
    prob: float,
    alpha_min: float = 0.85,
    alpha_max: float = 1.00,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Radius-preserving spherical cavity augmentation strictly on raw z_chunk."""
    z_f = z_chunk_raw.float()
    bsz = z_f.size(0)
    if prob <= 0.0 or bsz == 0:
        return z_f.clone(), torch.zeros(bsz, device=z_f.device, dtype=torch.bool)
    aug_mask = torch.rand(bsz, device=z_f.device, generator=generator) < float(prob)
    if not bool(aug_mask.any()):
        return z_f.clone(), aug_mask
    alpha_z = torch.empty((bsz, 1), device=z_f.device, dtype=torch.float32).uniform_(
        float(alpha_min), float(alpha_max), generator=generator
    )
    z_mixed = _spherical_mix_batched(z_f, alpha_z, w_sub_ortho=None, generator=generator)
    return torch.where(aug_mask.unsqueeze(-1), z_mixed, z_f), aug_mask


# ---------------------------------------------------------------------------
# 6. Text, Order, Entity Recall & 3-Axis Paraphrase-Aware Scorecard Metrics
# ---------------------------------------------------------------------------


def non_stutter_rate(text: str) -> float:
    if len(text) < 2:
        return 1.0
    repeats = sum(1 for i in range(1, len(text)) if text[i] == text[i - 1])
    return 1.0 - (repeats / float(len(text) - 1))


def char_unigram_bag_f1(gen_text: str, gt_text: str) -> float:
    """Order-blind character unigram multiset F1 overlap (bag-of-chars control)."""
    if len(gen_text) == 0 and len(gt_text) == 0:
        return 1.0
    if len(gen_text) == 0 or len(gt_text) == 0:
        return 0.0
    ug_gen = Counter(gen_text)
    ug_gt = Counter(gt_text)
    overlap = sum((ug_gen & ug_gt).values())
    if overlap == 0:
        return 0.0
    prec = float(overlap) / float(len(gen_text))
    rec = float(overlap) / float(len(gt_text))
    return 2.0 * prec * rec / (prec + rec)


def char_bigram_f1(gen_text: str, gt_text: str) -> float:
    """Order-sensitive character bigram multiset F1 overlap with GT."""
    if len(gen_text) == 0 and len(gt_text) == 0:
        return 1.0
    if len(gen_text) < 2 or len(gt_text) < 2:
        if len(gen_text) < 2 and len(gt_text) < 2:
            return 1.0 if gen_text == gt_text and len(gt_text) > 0 else 0.0
        return 0.0
    bg_gen = Counter(gen_text[i : i + 2] for i in range(len(gen_text) - 1))
    bg_gt = Counter(gt_text[i : i + 2] for i in range(len(gt_text) - 1))
    overlap = sum((bg_gen & bg_gt).values())
    if overlap == 0:
        return 0.0
    prec = float(overlap) / float(len(gen_text) - 1)
    rec = float(overlap) / float(len(gt_text) - 1)
    return 2.0 * prec * rec / (prec + rec)


def order_retention_score(bigram_f1: float, unigram_bag_f1: float) -> float:
    """`OrderRetention = BigramF1 / max(UnigramBagF1, 1e-6)` (separates order from char-bag)."""
    if unigram_bag_f1 <= 1e-6:
        return 0.0
    return float(bigram_f1) / max(float(unigram_bag_f1), 1e-6)


def strip_special_tokens(ids: List[int], tokenizer: Any) -> List[int]:
    special = {
        tokenizer.pad_token_id,
        tokenizer.unk_token_id,
        tokenizer.bos_token_id,
        tokenizer.eos_token_id,
    }
    return [i for i in ids if i not in special]


def aligned_content_acc(gen_ids: List[int], gt_ids: List[int], tokenizer: Any) -> float:
    g = strip_special_tokens(gen_ids, tokenizer)
    t = strip_special_tokens(gt_ids, tokenizer)
    denom = max(len(g), len(t), 1)
    matches = sum(1 for a, b in zip(g, t) if a == b)
    return float(matches) / float(denom)


@torch.no_grad()
def reencode_texts_z_god(
    texts: List[str],
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    max_target_len: int,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Re-encodes generated texts through frozen Phase 1 v3 to obtain `z_god_pred [N, z_dim]`."""
    n = len(texts)
    if n == 0:
        return torch.zeros((0, encoder.z_dim), dtype=torch.float32)
    pad_id = int(tokenizer.pad_token_id)
    amp_ctx, _ = get_amp_context(device)
    g_out = torch.zeros((n, encoder.z_dim), dtype=torch.float32)

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        seq_list = [
            tokenizer.encode(txt, add_special_tokens=True)[:max_target_len] for txt in texts[s:e]
        ]
        l_max = max((len(x) for x in seq_list), default=1)
        l_max = max(l_max, 1)
        ids = torch.full((e - s, l_max), pad_id, dtype=torch.long)
        for i, seq in enumerate(seq_list):
            if len(seq) > 0:
                ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        ids_dev = ids.to(device)
        mask_dev = (ids_dev != pad_id).float()
        with amp_ctx:
            res = encoder.encode_dual(ids_dev, attention_mask=mask_dev, return_hidden=False)
        g_out[s:e] = res["z_god"].float().cpu()
    return g_out


def _select_side_by_side_examples(
    recs: List[dict], true_lens: List[int], k: int = 12
) -> List[Tuple[int, str]]:
    n = len(recs)
    chosen: List[Tuple[int, str]] = []
    used = set()

    def _dom(i: int) -> str:
        return str(recs[i].get("domain", "")).lower()

    def _is_code(i: int) -> bool:
        d = _dom(i)
        return any(tok in d for tok in ("code", "python", "prog", "tech"))

    def _is_dialogue(i: int) -> bool:
        d = _dom(i)
        if any(tok in d for tok in ("dialog", "chat", "conv", "daily", "spoken", "role")):
            return True
        ctx = recs[i].get("ctx_text", "")
        return ("？" in ctx or "?" in ctx) and (not _is_code(i)) and true_lens[i] <= 40

    q_each = max(1, k // 3)
    for i in range(n):
        if len(chosen) >= q_each:
            break
        if _is_dialogue(i) and not _is_code(i):
            chosen.append((i, "dialogue"))
            used.add(i)
    for i in range(n):
        if len(chosen) >= q_each * 2:
            break
        if i not in used and not _is_code(i) and not _is_dialogue(i):
            chosen.append((i, "qa_general"))
            used.add(i)
    for i in range(n):
        if len(chosen) >= k:
            break
        if i not in used and (_is_code(i) or true_lens[i] >= 33):
            chosen.append((i, "code_long"))
            used.add(i)
    for i in range(n):
        if len(chosen) >= k:
            break
        if i not in used:
            chosen.append((i, "other"))
            used.add(i)
    return chosen[:k]


def _find_entity_position(
    text: str, primary: str, aliases: Optional[Sequence[str]] = None
) -> int:
    if primary:
        pos = text.find(primary)
        if pos >= 0:
            return pos
    if aliases:
        for al in aliases:
            if al and al != primary:
                pos = text.find(al)
                if pos >= 0:
                    return pos
    return -1


def check_entity_order(
    text: str,
    first_entity: str,
    second_entity: str,
    first_aliases: Optional[Sequence[str]] = None,
    second_aliases: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    p1 = _find_entity_position(text, first_entity, first_aliases)
    p2 = _find_entity_position(text, second_entity, second_aliases)
    strict_p1 = text.find(first_entity) if first_entity else -1
    strict_p2 = text.find(second_entity) if second_entity else -1
    return {
        "pos_first": p1,
        "pos_second": p2,
        "both_present": (p1 >= 0) and (p2 >= 0),
        "order_correct": (p1 >= 0) and (p2 >= 0) and (p1 < p2),
        "exact_order_correct": (strict_p1 >= 0) and (strict_p2 >= 0) and (strict_p1 < strict_p2),
    }


def compute_semantic_retrieval_metrics(
    hat_z: torch.Tensor,
    gt_z: torch.Tensor,
    stats: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, float]:
    """Axis 1: RT z_god cosine (raw/wht) + Top-1/Top-5 Retrieval Recall & MRR over N items."""
    n = int(hat_z.size(0))
    if n == 0:
        return {
            "rt_zgod_cos_raw": 0.0,
            "rt_zgod_cos_wht": 0.0,
            "sem_r1": 0.0,
            "sem_r5": 0.0,
            "sem_mrr": 0.0,
        }
    hat_f = hat_z.detach().float().cpu()
    gt_f = gt_z.detach().float().cpu()
    hat_u = F.normalize(hat_f, p=2, dim=-1, eps=1e-8)
    gt_u = F.normalize(gt_f, p=2, dim=-1, eps=1e-8)
    sim = torch.matmul(hat_u, gt_u.transpose(0, 1))
    rt_raw = float(sim.diag().mean().item())
    if stats is not None and "g_mean" in stats and "g_std" in stats:
        gm, gs = stats["g_mean"].float().cpu(), stats["g_std"].float().cpu()
        rt_wht = float(
            F.cosine_similarity((hat_f - gm) / gs, (gt_f - gm) / gs, dim=-1, eps=1e-6).mean().item()
        )
    else:
        rt_wht = rt_raw
    order = torch.argsort(sim, dim=-1, descending=True)
    ranks = (order == torch.arange(n).unsqueeze(1)).nonzero(as_tuple=False)[:, 1]
    return {
        "rt_zgod_cos_raw": rt_raw,
        "rt_zgod_cos_wht": rt_wht,
        "sem_r1": float((ranks < 1).float().mean().item()),
        "sem_r5": float((ranks < 5).float().mean().item()),
        "sem_mrr": float((1.0 / (ranks.float() + 1.0)).mean().item()),
    }


def extract_shared_context_entities(orig_ctx_text: str, target_text: str) -> List[str]:
    """Extract ASCII/numeric (>=2) and quoted/CJK (>=3) entity spans shared by orig_ctx & target."""
    if not orig_ctx_text or not target_text:
        return []
    found: List[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        t = tok.strip()
        if t and t not in seen:
            seen.add(t)
            found.append(t)

    for m in _ASCII_ENTITY_RE.finditer(target_text):
        tok = m.group(0)
        if any(ch.isalnum() for ch in tok) and tok in orig_ctx_text:
            _add(tok)
    for m in _QUOTED_ENTITY_RE.finditer(target_text):
        tok = m.group(1).strip()
        if len(tok) >= 2 and tok in orig_ctx_text:
            _add(tok)
    for m in _CJK_ENTITY_SEG_RE.finditer(target_text):
        for seg in _CJK_PARTICLE_SPLIT_RE.split(m.group(0)):
            i, seg_len = 0, len(seg)
            while i <= seg_len - 3:
                if seg[i : i + 3] in orig_ctx_text:
                    j = i + 3
                    while j < seg_len and seg[i : j + 1] in orig_ctx_text:
                        j += 1
                    _add(seg[i:j])
                    i = j
                else:
                    i += 1
    return found


def compute_context_entity_recall(
    gen_texts: Sequence[str],
    target_texts: Sequence[str],
    ctx_texts: Sequence[str],
) -> Dict[str, Any]:
    """Axis 3: Exact recall of shared orig_ctx/target entity spans in generated text."""
    hits_total, ents_total = 0, 0
    item_recalls: List[float] = []
    for g, t, c in zip(gen_texts, target_texts, ctx_texts):
        ents = extract_shared_context_entities(c, t)
        if not ents:
            continue
        hits = sum(1 for e in ents if e in g)
        hits_total += hits
        ents_total += len(ents)
        item_recalls.append(float(hits) / float(len(ents)))
    micro = float(hits_total) / float(ents_total) if ents_total > 0 else 0.0
    macro = float(sum(item_recalls)) / float(len(item_recalls)) if item_recalls else 0.0
    return {
        "entity_recall": micro,
        "entity_recall_micro": micro,
        "entity_recall_macro": macro,
        "n_items_with_entities": len(item_recalls),
        "n_entities_total": int(ents_total),
        "n_entities_hit": int(hits_total),
    }


@torch.no_grad()
def score_generated_texts_v4(
    gen_texts: Sequence[str],
    gt_texts: Sequence[str],
    ctx_texts: Sequence[str],
    gt_z_god: torch.Tensor,
    stats: Dict[str, torch.Tensor],
    encoder: HolographicCharEncoderV3CUDA,
    tokenizer: Any,
    max_target_len: int,
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Compute complete 3-Axis Paraphrase-Aware Scorecard metrics on generated full sentences."""
    char_accs, short_accs, long_accs, long_bis = [], [], [], []
    bi_f1s, uni_f1s, len_maes, non_stutters = [], [], [], []
    for g_txt, t_txt in zip(gen_texts, gt_texts):
        g_ids = tokenizer.encode(g_txt, add_special_tokens=False)
        t_ids = tokenizer.encode(t_txt, add_special_tokens=False)[:max_target_len]
        acc = aligned_content_acc(g_ids, t_ids, tokenizer)
        bi = char_bigram_f1(g_txt, t_txt)
        char_accs.append(acc)
        if len(t_ids) <= 32:
            short_accs.append(acc)
        else:
            long_accs.append(acc)
            long_bis.append(bi)
        bi_f1s.append(bi)
        uni_f1s.append(char_unigram_bag_f1(g_txt, t_txt))
        len_maes.append(abs(len(g_ids) - len(t_ids)))
        non_stutters.append(non_stutter_rate(g_txt))

    _, _, _, hat_z = encode_texts_dual_raw(
        list(gen_texts), encoder, tokenizer, max_target_len, batch_size, device
    )
    sem_m = compute_semantic_retrieval_metrics(hat_z, gt_z_god, stats=stats)
    ent_m = compute_context_entity_recall(gen_texts, gt_texts, ctx_texts)
    mean_bi = sum(bi_f1s) / max(len(bi_f1s), 1)
    mean_uni = sum(uni_f1s) / max(len(uni_f1s), 1)
    out: Dict[str, Any] = {
        "n": len(gen_texts),
        "char_acc": sum(char_accs) / max(len(char_accs), 1),
        "short_acc": sum(short_accs) / max(len(short_accs), 1) if short_accs else 0.0,
        "long_acc": sum(long_accs) / max(len(long_accs), 1) if long_accs else 0.0,
        "long_bigram_f1": sum(long_bis) / max(len(long_bis), 1) if long_bis else 0.0,
        "n_short": len(short_accs),
        "n_long": len(long_accs),
        "bigram_f1": mean_bi,
        "unigram_bag_f1": mean_uni,
        "order_retention": order_retention_score(mean_bi, mean_uni),
        "len_mae": sum(len_maes) / max(len(len_maes), 1),
        "non_stutter": sum(non_stutters) / max(len(non_stutters), 1),
    }
    out.update(sem_m)
    out.update(ent_m)
    return out


def evaluate_v4_scorecard(val_pred: Dict[str, Any], role_swap: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate 3-Axis Paraphrase-Aware Go/No-Go checklist on Unseen Val + Role-Swap."""
    rt_ok = bool(val_pred["rt_zgod_cos_raw"] >= 0.85)
    r1_ok = bool(val_pred["sem_r1"] >= 0.85)
    ns98_ok = bool(val_pred["non_stutter"] >= 0.98)
    ns99_ok = bool(val_pred["non_stutter"] >= 0.99)
    swap_ok = bool(role_swap.get("sem_disc_acc", 0.0) >= 0.80)
    ent_ok = bool(val_pred.get("entity_recall", 0.0) >= 0.50)
    return {
        "axis1_rt_zgod_ge_085": rt_ok,
        "axis1_sem_r1_ge_85": r1_ok,
        "axis1_role_swap_disc_ge_80": swap_ok,
        "axis2_non_stutter_ge_98": ns98_ok,
        "axis2_non_stutter_ge_99": ns99_ok,
        "axis3_entity_recall_ge_50": ent_ok,
        "all_passed": bool(rt_ok and r1_ok and ns98_ok),
    }


__all__ = [
    "DEFAULT_CORPUS_CANDIDATES",
    "SWAP_PROBE_SPECS",
    "SWAP_PROBE_PAIRS",
    "ORACLE_REF_ROW",
    "_ASCII_ENTITY_RE",
    "_QUOTED_ENTITY_RE",
    "_CJK_ENTITY_SEG_RE",
    "_CJK_PARTICLE_SPLIT_RE",
    "set_seed",
    "resolve_device",
    "get_amp_context",
    "_fp32_autocast_off",
    "_sync_if_cuda",
    "_move_state_to_cpu",
    "_cosine_lr",
    "_fmt_pct",
    "_fmt_f3",
    "_strip_gen_texts",
    "_resolve_phase1_v3_ckpt_dir",
    "_infer_p1_v3_arch_from_state_dict",
    "load_frozen_phase1_v3_encoder",
    "_auto_discover_corpus_jsonl",
    "_build_splits_from_parquet",
    "load_corpus_splits",
    "encode_raw_char_ids",
    "pack_id_sequences",
    "encode_texts_dual_raw",
    "build_full_sentence_cache",
    "compute_whitening_stats",
    "encode_ctx_batch",
    "slice_cache",
    "pack_real_active_ctx_ids",
    "encode_real_active_ctx",
    "_slice_active_ids",
    "_spherical_mix_exact",
    "_spherical_mix_batched",
    "apply_pure_zgod_cavity_augmentation",
    "non_stutter_rate",
    "char_unigram_bag_f1",
    "char_bigram_f1",
    "order_retention_score",
    "strip_special_tokens",
    "aligned_content_acc",
    "reencode_texts_z_god",
    "_select_side_by_side_examples",
    "_find_entity_position",
    "check_entity_order",
    "compute_semantic_retrieval_metrics",
    "extract_shared_context_entities",
    "compute_context_entity_recall",
    "score_generated_texts_v4",
    "evaluate_v4_scorecard",
]
