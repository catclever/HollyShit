"""
Phase 0 v4 Chunked Extractor for SONAR (6th Teacher, 1024-D) and MUVERA 2D Bucket Targets (2112-D).
Writes:
  - <out_dir>/sonar/sonar_embeddings_chunk_{start:07d}_{end:07d}.npz  ((N, 1024), float16)
  - <out_dir>/sonar_muvera/sonar_muvera_chunk_{start:07d}_{end:07d}.npz  ((N, 2112), float16)
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import inspect
import json
import sys
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.phase0_god_encoder_v4_cuda import (
    FixedMuveraSimHashPartitionerCUDA,
    FrozenSonarOnlineTeacherCUDA,
)
from tools.extract_embeddings_sota_cuda import (
    ActiveChunkManager,
    StringDataset,
    save_progress,
)
from training.data.alignment_dataloader import is_valid_npz_archive, validate_npz_archive


class SafeActiveChunkManager(ActiveChunkManager):
    """
    Wraps `ActiveChunkManager` to:
      1. Ensure chunk subdirectories (`sonar/`, `sonar_muvera/`) exist before flushing.
      2. Validate written `.npz` archives via `validate_npz_archive` before optional upload/cleanup.
      3. Call `ChunkUploader` safely across signature variants (`repo_type`/`repo_subdir` optional).
    """

    def __init__(
        self,
        out_dir: str,
        base_name: str,
        chunk_size: int,
        hidden_dim: int,
        repo_id: Optional[str] = None,
        token: Optional[str] = None,
        repo_type: str = "auto",
        repo_subdir: str = "",
        delete_chunks: bool = False,
    ):
        os.makedirs(out_dir, exist_ok=True)
        super().__init__(
            out_dir=out_dir,
            base_name=base_name,
            chunk_size=chunk_size,
            hidden_dim=hidden_dim,
            repo_id=None,
            token=token,
            repo_type=repo_type,
            repo_subdir=repo_subdir,
            delete_chunks=delete_chunks,
        )
        self.repo_id = repo_id
        if repo_id:
            from tools.chunk_and_upload import ChunkUploader

            init_sig = inspect.signature(ChunkUploader.__init__).parameters
            init_kwargs = {"ms_repo_id": repo_id, "ms_token": token}
            if "repo_type" in init_sig:
                init_kwargs["repo_type"] = repo_type
            self.uploader = ChunkUploader(**init_kwargs)

    def get_chunk_file_path(self, chunk_idx: int) -> str:
        start = chunk_idx * self.chunk_size
        end = start + self.chunk_size
        return os.path.join(self.out_dir, f"{self.base_name}_chunk_{start:07d}_{end:07d}.npz")

    def flush_chunk(self, final_cut: Optional[int] = None):
        if self.buffer is None or self.current_chunk_idx < 0:
            return
        os.makedirs(self.out_dir, exist_ok=True)
        start = self.current_chunk_idx * self.chunk_size
        data_to_save = self.buffer[:final_cut] if final_cut is not None else self.buffer
        end = start + int(data_to_save.shape[0])
        chunk_path = os.path.join(self.out_dir, f"{self.base_name}_chunk_{start:07d}_{end:07d}.npz")

        print(f"\n[ChunkManager] Flushing {data_to_save.shape} ({data_to_save.dtype}) -> {chunk_path}")
        tmp_path = f"{chunk_path}.tmp.npz"
        np.savez_compressed(tmp_path, features=data_to_save)
        validate_npz_archive(tmp_path)
        os.replace(tmp_path, chunk_path)

        if self.uploader:
            print(f"[ChunkManager] Pushing chunk to ModelScope ({self.repo_id})...")
            push_sig = inspect.signature(self.uploader.push).parameters
            if "repo_subdir" in push_sig:
                success = self.uploader.push(
                    chunk_path, delete_source=self.delete_chunks, repo_subdir=self.repo_subdir
                )
            else:
                success = self.uploader.push(chunk_path, delete_source=self.delete_chunks)
            if not success:
                raise RuntimeError(f"Chunk upload failed: {chunk_path}")

        self.buffer = None


def _detect_completed_chunk_rows(
    sonar_dir: str,
    muvera_dir: Optional[str],
    chunk_size: int,
    extract_muvera: bool,
) -> int:
    """Finds the highest contiguous valid chunk boundary `[0, chunk_size, 2*chunk_size, ...]` on disk."""
    if chunk_size <= 0 or not os.path.isdir(sonar_dir):
        return 0
    idx = 0
    while True:
        start = idx * chunk_size
        end = start + chunk_size
        s_path = os.path.join(sonar_dir, f"sonar_embeddings_chunk_{start:07d}_{end:07d}.npz")
        if not is_valid_npz_archive(s_path):
            break
        if extract_muvera and muvera_dir is not None:
            m_path = os.path.join(muvera_dir, f"sonar_muvera_chunk_{start:07d}_{end:07d}.npz")
            if not is_valid_npz_archive(m_path):
                break
        idx += 1
    return idx * chunk_size


def _resolve_dtype(dtype_str: str, device: torch.device) -> torch.dtype:
    if dtype_str == "bf16":
        return torch.bfloat16
    if dtype_str == "fp16":
        return torch.float16
    if dtype_str == "fp32":
        return torch.float32
    if device.type == "cuda":
        bf16_ok = bool(hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported())
        return torch.bfloat16 if bf16_ok else torch.float16
    return torch.float32


def get_extract_sonar_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 0 v4 Chunked Extractor for SONAR Embeddings + MUVERA 2D Bucket Targets"
    )
    parser.add_argument("--parquet_path", type=str, default="data/Basic_ZH/chunked_mixed_omni.parquet")
    parser.add_argument("--out_dir", type=str, default="./embs")
    parser.add_argument("--sonar_model", type=str, default="cointegrated/SONAR_200_text_encoder")
    parser.add_argument("--sonar_lang", type=str, default="zho_Hans")
    parser.add_argument(
        "--sonar_dtype",
        type=str,
        default="auto",
        choices=["auto", "bf16", "fp16", "fp32"],
    )
    parser.add_argument("--local_files_only", action="store_true")

    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_seq_len", type=int, default=256)
    parser.add_argument("--max_items", type=int, default=0)

    parser.add_argument(
        "--extract_muvera",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to simultaneously pack & write 2D MUVERA bucket targets (N, 2112)",
    )
    parser.add_argument("--muvera_seed", type=int, default=42)
    parser.add_argument("--bucket_sketch_dim", type=int, default=64)
    parser.add_argument("--num_l1_bits", type=int, default=4)
    parser.add_argument("--num_l2_bits", type=int, default=1)

    parser.add_argument("--resume", "--continue", dest="resume", action="store_true")
    parser.add_argument("--chunk_size", type=int, default=500000)
    parser.add_argument("--ms_repo_id", type=str, default=None)
    parser.add_argument(
        "--ms_token",
        type=str,
        default=os.environ.get("MODELSCOPE_API_TOKEN", ""),
    )
    parser.add_argument(
        "--ms_repo_type",
        type=str,
        choices=["auto", "model", "dataset"],
        default="auto",
    )
    parser.add_argument("--delete_chunks", action="store_true")
    return parser


def extract_sonar_and_muvera(
    args: argparse.Namespace,
    teacher: Optional[FrozenSonarOnlineTeacherCUDA] = None,
) -> dict:
    if args.chunk_size <= 0:
        raise ValueError(f"--chunk_size must be positive, got {args.chunk_size}")

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    sonar_dir = os.path.join(args.out_dir, "sonar")
    muvera_dir = os.path.join(args.out_dir, "sonar_muvera")
    os.makedirs(sonar_dir, exist_ok=True)
    if args.extract_muvera:
        os.makedirs(muvera_dir, exist_ok=True)

    progress_path = os.path.join(args.out_dir, "sonar_extraction_progress.json")

    print(f"[SONAR Extractor] Loading text chunks from: {args.parquet_path}")
    df = pd.read_parquet(args.parquet_path, columns=["chunks"])
    all_chunks = df["chunks"].explode().dropna().tolist()
    del df
    if args.max_items > 0:
        all_chunks = all_chunks[: args.max_items]
    total_elements = len(all_chunks)
    print(f"[SONAR Extractor] Total clauses to extract: {total_elements}")

    if teacher is None:
        sonar_dtype = _resolve_dtype(args.sonar_dtype, device)
        teacher = FrozenSonarOnlineTeacherCUDA(
            model_name_or_path=args.sonar_model,
            src_lang=args.sonar_lang,
            max_seq_len=args.max_seq_len,
            dtype=sonar_dtype,
            local_files_only=args.local_files_only,
        ).to(device)
    else:
        teacher = teacher.to(device)

    sonar_dim = teacher.hidden_size
    partitioner = None
    muvera_dim = 0
    if args.extract_muvera:
        partitioner = FixedMuveraSimHashPartitionerCUDA(
            seq_dim=sonar_dim,
            num_l1_bits=args.num_l1_bits,
            num_l2_bits=args.num_l2_bits,
            sketch_dim=args.bucket_sketch_dim,
            seed=args.muvera_seed,
        ).to(device)
        muvera_dim = partitioner.packed_2d_dim

    start_idx = 0
    if args.resume:
        disk_rows = _detect_completed_chunk_rows(
            sonar_dir=sonar_dir,
            muvera_dir=muvera_dir if args.extract_muvera else None,
            chunk_size=args.chunk_size,
            extract_muvera=args.extract_muvera,
        )
        json_flushed = 0
        if os.path.isfile(progress_path):
            try:
                with open(progress_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                json_flushed = int(payload.get("flushed_rows", 0))
            except Exception:
                json_flushed = 0
        # When delete_chunks=True, completed chunks were deleted after upload so rely on flushed_rows aligned to chunk_size
        raw_resume = json_flushed if args.delete_chunks else max(disk_rows, json_flushed)
        start_idx = min((raw_resume // args.chunk_size) * args.chunk_size, total_elements)
        print(f"[SONAR Extractor] Resuming from aligned chunk boundary start_idx={start_idx}")

    if start_idx == 0:
        save_progress(
            progress_path,
            {
                "sonar_model": args.sonar_model,
                "sonar_lang": args.sonar_lang,
                "extract_muvera": bool(args.extract_muvera),
                "total_elements": int(total_elements),
                "written_rows": 0,
                "flushed_rows": 0,
                "completed": False,
            },
        )

    sonar_mgr = SafeActiveChunkManager(
        out_dir=sonar_dir,
        base_name="sonar_embeddings",
        chunk_size=args.chunk_size,
        hidden_dim=sonar_dim,
        repo_id=args.ms_repo_id,
        token=args.ms_token,
        repo_type=args.ms_repo_type,
        repo_subdir="sonar",
        delete_chunks=args.delete_chunks,
    )
    muvera_mgr = (
        SafeActiveChunkManager(
            out_dir=muvera_dir,
            base_name="sonar_muvera",
            chunk_size=args.chunk_size,
            hidden_dim=muvera_dim,
            repo_id=args.ms_repo_id,
            token=args.ms_token,
            repo_type=args.ms_repo_type,
            repo_subdir="sonar_muvera",
            delete_chunks=args.delete_chunks,
        )
        if args.extract_muvera
        else None
    )

    dataset = StringDataset(all_chunks[start_idx:])
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    last_flushed_rows = start_idx
    written_chunk_paths = []

    with torch.inference_mode():
        for batch_texts in tqdm(dataloader, desc="Extracting SONAR+MUVERA"):
            e_sonar, seq_embs, mask = teacher.encode_texts(list(batch_texts), device=device)
            sonar_np = e_sonar.cpu().to(torch.float16).numpy()
            if not np.isfinite(sonar_np).all():
                raise RuntimeError(f"Non-finite SONAR embeddings encountered at start_idx={start_idx}")

            prev_chunk_idx = sonar_mgr.current_chunk_idx
            sonar_mgr.write(start_idx, sonar_np)
            if prev_chunk_idx >= 0 and sonar_mgr.current_chunk_idx != prev_chunk_idx:
                last_flushed_rows = sonar_mgr.current_chunk_idx * args.chunk_size
                written_chunk_paths.append(sonar_mgr.get_chunk_file_path(prev_chunk_idx))

            if muvera_mgr is not None and partitioner is not None:
                packed_2d = partitioner.pack_to_2d(seq_embs, mask)
                muvera_np = packed_2d.cpu().clamp(min=-65504.0, max=65504.0).to(torch.float16).numpy()
                if not np.isfinite(muvera_np).all():
                    raise RuntimeError(
                        f"Non-finite MUVERA packed 2D features encountered at start_idx={start_idx}"
                    )
                prev_m_idx = muvera_mgr.current_chunk_idx
                muvera_mgr.write(start_idx, muvera_np)
                if prev_m_idx >= 0 and muvera_mgr.current_chunk_idx != prev_m_idx:
                    written_chunk_paths.append(muvera_mgr.get_chunk_file_path(prev_m_idx))

            start_idx += int(sonar_np.shape[0])

            if start_idx % 10000 < args.batch_size:
                save_progress(
                    progress_path,
                    {
                        "sonar_model": args.sonar_model,
                        "sonar_lang": args.sonar_lang,
                        "extract_muvera": bool(args.extract_muvera),
                        "total_elements": int(total_elements),
                        "written_rows": int(start_idx),
                        "flushed_rows": int(last_flushed_rows),
                        "completed": False,
                    },
                )

    if total_elements > 0 and sonar_mgr.buffer is not None:
        final_valid_rows = total_elements % args.chunk_size
        if final_valid_rows == 0:
            final_valid_rows = args.chunk_size
        final_start = sonar_mgr.current_chunk_idx * args.chunk_size
        final_end = final_start + final_valid_rows
        sonar_mgr.flush_chunk(final_cut=final_valid_rows)
        written_chunk_paths.append(
            os.path.join(sonar_dir, f"sonar_embeddings_chunk_{final_start:07d}_{final_end:07d}.npz")
        )
        if muvera_mgr is not None and muvera_mgr.buffer is not None:
            muvera_mgr.flush_chunk(final_cut=final_valid_rows)
            written_chunk_paths.append(
                os.path.join(muvera_dir, f"sonar_muvera_chunk_{final_start:07d}_{final_end:07d}.npz")
            )
        last_flushed_rows = total_elements

    save_progress(
        progress_path,
        {
            "sonar_model": args.sonar_model,
            "sonar_lang": args.sonar_lang,
            "extract_muvera": bool(args.extract_muvera),
            "sonar_dim": int(sonar_dim),
            "muvera_dim": int(muvera_dim),
            "total_elements": int(total_elements),
            "written_rows": int(start_idx),
            "flushed_rows": int(last_flushed_rows),
            "completed": bool(start_idx == total_elements),
        },
    )
    print(f"\n[SUCCESS] SONAR + MUVERA extraction finished ({start_idx}/{total_elements} rows).")
    return {
        "total_elements": total_elements,
        "written_rows": start_idx,
        "sonar_dir": sonar_dir,
        "muvera_dir": muvera_dir if args.extract_muvera else None,
        "chunk_paths": written_chunk_paths,
        "progress_path": progress_path,
    }


def main():
    parser = get_extract_sonar_parser()
    args = parser.parse_args()
    extract_sonar_and_muvera(args)


if __name__ == "__main__":
    main()
