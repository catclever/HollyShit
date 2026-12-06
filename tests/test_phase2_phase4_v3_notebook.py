#!/usr/bin/env python3
"""
100% Offline AST, Schema & CLI-Compatibility Verification Suite for
`notebooks/HollyShit_Phase2_v3_and_Phase4_Gate3.ipynb` (#090).

Validates:
  1. Valid nbformat 4 JSON with exact 9-cell architecture (Cell 0 Markdown + Cells 1..8 Code)
     and Colab GPU L4 High-RAM metadata.
  2. Every code cell is 100% pure valid Python AST (zero `%`/`!` Colab line magics).
  3. Exact CLI flag compatibility against `training.train_phase2_v3_translator_cuda.get_phase2_v3_translator_parser()`
     and `evals.verify_phase4_v3_holographic_50k.build_arg_parser()` (zero typos, both corpus
     and parquet fallback branches parse cleanly).
  4. Phase 2 safety caps (`P2_MAX_SAMPLES=250000`, `P2_MAX_STEPS=6000`, `--max_samples`, `--max_steps`)
     and central Cell 3 defaults preventing 9M-row Parquet OOM.
  5. Graveyard #064 Drive mount/flush guards (`assert_colab_drive_mounted`, `os.path.ismount`,
     unswallowed `drive.flush_and_unmount()`, guarded `runtime.unassign()`, zero `rm -rf`).
  6. Report inspector (#075 baseline comparison) & artifact byte-size integrity audit.
"""

from __future__ import annotations

import ast
import json
import os
import re
import sys
from typing import Any, Dict, List, Set

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evals.verify_phase4_v3_holographic_50k import build_arg_parser as build_phase4_parser
from training.train_phase2_v3_translator_cuda import get_phase2_v3_translator_parser

NOTEBOOK_PATH = os.path.join(
    PROJECT_ROOT, "notebooks", "HollyShit_Phase2_v3_and_Phase4_Gate3.ipynb"
)


def _load_notebook() -> Dict[str, Any]:
    assert os.path.isfile(NOTEBOOK_PATH), f"Missing notebook: {NOTEBOOK_PATH}"
    with open(NOTEBOOK_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _cell_source(nb: Dict[str, Any], idx: int) -> str:
    return "".join(nb["cells"][idx]["source"])


def _extract_cli_flags_from_ast(tree: ast.AST) -> List[str]:
    """Extracts all `--flag` string literals passed into command lists/extends/appends."""
    flags: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value
            if val.startswith("--") and re.fullmatch(r"--[a-zA-Z0-9][a-zA-Z0-9_-]*", val):
                flags.append(val)
    return flags


def _extract_top_level_literals(tree: ast.Module) -> Dict[str, Any]:
    """Extracts top-level `NAME = <literal>` assignments from a cell AST."""
    values: Dict[str, Any] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            tgt = stmt.targets[0]
            if isinstance(tgt, ast.Name):
                try:
                    values[tgt.id] = ast.literal_eval(stmt.value)
                except (ValueError, TypeError):
                    pass
    return values


def _dotted_call_name(call_node: ast.Call) -> str:
    parts: List[str] = []
    cur: ast.AST = call_node.func
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    return ".".join(reversed(parts))


def test_notebook_nbformat_metadata_and_cell_structure() -> None:
    print("\n--- [Test 1] nbformat 4 JSON, Metadata & 9-Cell Architecture ---")
    nb = _load_notebook()

    assert nb.get("nbformat") == 4, f"Expected nbformat=4, got {nb.get('nbformat')}"
    cells = nb.get("cells", [])
    assert len(cells) == 9, f"Expected exactly 9 cells (1 markdown + 8 code), got {len(cells)}"

    assert cells[0]["cell_type"] == "markdown", "Cell 0 must be markdown"
    for idx in range(1, 9):
        assert cells[idx]["cell_type"] == "code", f"Cell {idx} must be code"

    meta = nb.get("metadata", {})
    assert meta.get("accelerator") == "GPU"
    assert meta.get("colab", {}).get("gpuType") == "L4"
    assert meta.get("colab", {}).get("machine_shape") == "hm"

    cell0_md = _cell_source(nb, 0)
    for marker in ("#088", "#089", "Gate 3", "#049", "#064", "#075", "26.78%", "8.72%", "35.89%"):
        assert marker in cell0_md, f"Missing expected overview marker in Cell 0 markdown: {marker}"

    print("  [OK] nbformat 4, L4 High-RAM GPU metadata, and 9-cell structure verified.")


def test_all_code_cells_are_pure_valid_python_ast() -> None:
    print("\n--- [Test 2] Pure Python AST Verification (Zero Colab Magics) ---")
    nb = _load_notebook()

    for idx in range(1, 9):
        src = _cell_source(nb, idx)
        for line_no, line in enumerate(src.splitlines(), 1):
            stripped = line.lstrip()
            assert not stripped.startswith(("!", "%")), (
                f"Cell {idx} line {line_no} uses Colab magic ({stripped!r}); "
                f"use pure Python subprocess/os calls for clean AST compatibility."
            )
        ast.parse(src, filename=f"<HollyShit_Phase2_v3_and_Phase4_Gate3_cell_{idx}>")

    print("  [OK] All 8 code cells parse directly with ast.parse() and zero Colab magics.")


def test_cli_flags_match_phase2_and_phase4_parsers() -> None:
    print("\n--- [Test 3] Exact CLI Flag Parity with Phase 2 v3 & Phase 4 Gate 3 Parsers ---")
    nb = _load_notebook()

    # --- Phase 2 v3 Translator (Cell 4) ---
    cell4_src = _cell_source(nb, 4)
    cell4_tree = ast.parse(cell4_src, filename="<cell_4>")
    assert "training.train_phase2_v3_translator_cuda" in cell4_src

    p2_flags = _extract_cli_flags_from_ast(cell4_tree)
    p2_flag_set: Set[str] = set(p2_flags)
    p2_parser = get_phase2_v3_translator_parser()
    p2_valid_opts = set(p2_parser._option_string_actions.keys())

    unknown_p2 = p2_flag_set - p2_valid_opts
    assert not unknown_p2, f"Cell 4 contains invalid Phase 2 CLI flags: {sorted(unknown_p2)}"

    expected_p2_flags = {
        "--encoder_ckpt",
        "--encoder_version",
        "--data_path",
        "--max_seq_len",
        "--max_samples",
        "--max_steps",
        "--batch_size",
        "--eval_steps",
        "--save_steps",
        "--out_dir",
        "--auto_resume",
        "--keep_last_ckpts",
        "--hf_ckpt_repo",
    }
    missing_p2 = expected_p2_flags - p2_flag_set
    assert not missing_p2, f"Cell 4 missing required Phase 2 CLI flags: {sorted(missing_p2)}"

    # End-to-end argparse validation matching Cell 4 invocation
    p2_ns = p2_parser.parse_args(
        [
            "--encoder_ckpt", "/content/nvme_cache/p1_v3_ckpt",
            "--encoder_version", "v3",
            "--data_path", "/content/nvme_cache/chunked_mixed_omni.parquet",
            "--max_seq_len", "128",
            "--max_samples", "250000",
            "--max_steps", "6000",
            "--batch_size", "256",
            "--eval_steps", "500",
            "--save_steps", "1000",
            "--out_dir", "/content/drive/MyDrive/hollyshit/checkpoints/p2_v3",
            "--auto_resume",
            "--keep_last_ckpts", "3",
            "--hf_ckpt_repo", "user/hollyshit-checkpoints",
        ]
    )
    assert p2_ns.encoder_version == "v3"
    assert p2_ns.max_seq_len == 128
    assert p2_ns.max_samples == 250000
    assert p2_ns.max_steps == 6000
    assert p2_ns.batch_size == 256
    assert p2_ns.eval_steps == 500
    assert p2_ns.save_steps == 1000
    assert p2_ns.auto_resume is True
    assert p2_ns.keep_last_ckpts == 3

    # --- Phase 4 v3 Gate 3 50k Ablation (Cell 5) ---
    cell5_src = _cell_source(nb, 5)
    cell5_tree = ast.parse(cell5_src, filename="<cell_5>")
    assert "evals/verify_phase4_v3_holographic_50k.py" in cell5_src

    p4_flags = _extract_cli_flags_from_ast(cell5_tree)
    p4_flag_set: Set[str] = set(p4_flags)
    p4_parser = build_phase4_parser()
    p4_valid_opts = set(p4_parser._option_string_actions.keys())

    unknown_p4 = p4_flag_set - p4_valid_opts
    assert not unknown_p4, f"Cell 5 contains invalid Phase 4 CLI flags: {sorted(unknown_p4)}"

    expected_p4_flags = {
        "--p1_ckpt",
        "--p0_ckpt",
        "--translator_ckpt",
        "--corpus_path",
        "--parquet_path",
        "--cond_mode",
        "--steps",
        "--batch_size",
        "--out_dir",
        "--save_ckpt",
        "--seed",
    }
    missing_p4 = expected_p4_flags - p4_flag_set
    assert not missing_p4, f"Cell 5 missing required Phase 4 CLI flags: {sorted(missing_p4)}"

    # Branch A: explicit corpus_planb_50k.jsonl
    p4_ns_corpus = p4_parser.parse_args(
        [
            "--p1_ckpt", "/content/nvme_cache/p1_v3_ckpt",
            "--p0_ckpt", "/content/nvme_cache/p0_v4_ckpt",
            "--translator_ckpt", "/content/nvme_cache/translator_32d_ckpt",
            "--cond_mode", "all",
            "--steps", "10000",
            "--batch_size", "128",
            "--out_dir", "/content/drive/MyDrive/hollyshit/evals/p4_v3_50k",
            "--seed", "42",
            "--corpus_path", "/content/nvme_cache/corpus_planb_50k.jsonl",
            "--save_ckpt",
        ]
    )
    assert p4_ns_corpus.cond_mode == "all"
    assert p4_ns_corpus.steps == 10000
    assert p4_ns_corpus.batch_size == 128
    assert p4_ns_corpus.save_ckpt is True
    assert p4_ns_corpus.corpus_path == "/content/nvme_cache/corpus_planb_50k.jsonl"

    # Branch B: automatic Parquet fallback
    p4_ns_parquet = p4_parser.parse_args(
        [
            "--p1_ckpt", "/content/nvme_cache/p1_v3_ckpt",
            "--p0_ckpt", "/content/nvme_cache/p0_v4_ckpt",
            "--translator_ckpt", "/content/nvme_cache/translator_32d_ckpt",
            "--cond_mode", "all",
            "--steps", "10000",
            "--batch_size", "128",
            "--out_dir", "/content/drive/MyDrive/hollyshit/evals/p4_v3_50k",
            "--seed", "42",
            "--parquet_path", "/content/nvme_cache/chunked_mixed_omni.parquet",
            "--save_ckpt",
        ]
    )
    assert p4_ns_parquet.corpus_path is None
    assert p4_ns_parquet.parquet_path == "/content/nvme_cache/chunked_mixed_omni.parquet"

    print(
        f"  [OK] Verified {len(p2_flag_set)} Phase 2 CLI flags and {len(p4_flag_set)} Phase 4 CLI flags "
        f"against live argparse schemas."
    )


def test_phase2_safety_caps_and_central_config_defaults() -> None:
    print("\n--- [Test 4] Central Config Defaults & Phase 2 OOM Safety Caps ---")
    nb = _load_notebook()
    cell3_src = _cell_source(nb, 3)
    cell3_tree = ast.parse(cell3_src, filename="<cell_3>")
    cfg = _extract_top_level_literals(cell3_tree)

    expected_defaults = {
        "RUN_PHASE2_TRANSLATOR": True,
        "RUN_PHASE4_GATE3": True,
        "AUTO_UNASSIGN_ON_FINISH": True,
        "P1_V3_CKPT": "/content/drive/MyDrive/hollyshit/checkpoints/p1_v3/charencoder_pt_v3_best",
        "P0_V4_CKPT": "/content/drive/MyDrive/hollyshit/checkpoints/p0_v4/p0_v4_muvera_sonar_step_48000",
        "P2_DATA_PATH": "/content/drive/MyDrive/hollyshit/data/Basic_ZH/chunked_mixed_omni.parquet",
        "P2_OUT_DIR": "/content/drive/MyDrive/hollyshit/checkpoints/p2_v3",
        "P2_MAX_SAMPLES": 250000,
        "P2_MAX_STEPS": 6000,
        "P2_BATCH_SIZE": 256,
        "P2_MAX_SEQ_LEN": 128,
        "P2_EVAL_STEPS": 500,
        "P2_SAVE_STEPS": 1000,
        "P4_CORPUS_PATH": "/content/drive/MyDrive/hollyshit/data/corpus_planb_50k.jsonl",
        "P4_OUT_DIR": "/content/drive/MyDrive/hollyshit/evals/p4_v3_50k",
        "P4_COND_MODE": "all",
        "P4_STEPS": 10000,
        "P4_BATCH_SIZE": 128,
        "P4_SAVE_CKPT": True,
        "HF_CKPT_REPO": "",
    }
    for key, expected_val in expected_defaults.items():
        assert key in cfg, f"Missing config variable in Cell 3: {key}"
        assert cfg[key] == expected_val, (
            f"Config mismatch for {key}: expected {expected_val!r}, got {cfg[key]!r}"
        )

    # Auto-fallback for missing P1 best -> highest charencoder_pt_v3_step_*
    assert "charencoder_pt_v3_step_" in cell3_src
    # Local NVMe staging present
    assert "shutil.copytree" in cell3_src and "shutil.copy2" in cell3_src

    print("  [OK] Central config defaults, P2_MAX_SAMPLES=250000, P2_MAX_STEPS=6000, and fallbacks verified.")


def test_graveyard_064_drive_guards_and_zero_destructive_commands() -> None:
    print("\n--- [Test 5] Graveyard #064 Drive Guards, Safe Unmount/Shutdown & Zero rm -rf ---")
    nb = _load_notebook()

    # 1. Zero destructive rm -rf or shutil.rmtree anywhere in the notebook
    for idx, cell in enumerate(nb["cells"]):
        src = "".join(cell["source"])
        assert not re.search(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f", src), (
            f"Forbidden destructive 'rm -rf' detected in Cell {idx}!"
        )
        assert "shutil.rmtree" not in src, (
            f"Forbidden destructive 'shutil.rmtree' detected in Cell {idx}!"
        )

    # 2. os.path.ismount guard in Cell 1, Cell 2, Cell 8
    for idx in (1, 2, 8):
        assert "os.path.ismount" in _cell_source(nb, idx), (
            f"Cell {idx} must verify Google Drive mount via os.path.ismount"
        )

    # 3. assert_colab_drive_mounted guard in Cell 3, Cell 4, Cell 5, Cell 7
    for idx in (3, 4, 5, 7):
        src = _cell_source(nb, idx)
        assert "assert_colab_drive_mounted" in src, (
            f"Cell {idx} must import and invoke assert_colab_drive_mounted (#064)"
        )

    # 4. Cell 8 AST audit: os.sync -> drive.flush_and_unmount (unswallowed!) -> guarded runtime.unassign
    cell8_src = _cell_source(nb, 8)
    cell8_tree = ast.parse(cell8_src, filename="<cell_8>")

    assert "os.sync()" in cell8_src
    assert "drive.flush_and_unmount()" in cell8_src
    assert "runtime.unassign()" in cell8_src
    assert cell8_src.index("os.sync()") < cell8_src.index("drive.flush_and_unmount()")
    assert cell8_src.index("drive.flush_and_unmount()") < cell8_src.index("runtime.unassign()")

    # Ensure drive.flush_and_unmount() is NEVER wrapped in a try/except block that could swallow errors
    for node in ast.walk(cell8_tree):
        if isinstance(node, ast.Try):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and _dotted_call_name(sub) == "drive.flush_and_unmount":
                    raise AssertionError(
                        "Cell 8 must NOT wrap drive.flush_and_unmount() in try/except (#064)!"
                    )

    # Ensure runtime.unassign() is strictly inside an `if` guard checking BOTH flush_ok & AUTO_UNASSIGN_ON_FINISH
    guarded_unassign_found = False
    for node in ast.walk(cell8_tree):
        if isinstance(node, ast.If):
            test_names = {n.id for n in ast.walk(node.test) if isinstance(n, ast.Name)}
            if {"flush_ok", "AUTO_UNASSIGN_ON_FINISH"}.issubset(test_names):
                for stmt in node.body:
                    for sub in ast.walk(stmt):
                        if isinstance(sub, ast.Call) and _dotted_call_name(sub) == "runtime.unassign":
                            guarded_unassign_found = True
    assert guarded_unassign_found, (
        "Cell 8 must guard runtime.unassign() strictly under `if flush_ok and AUTO_UNASSIGN_ON_FINISH:`!"
    )

    print("  [OK] Graveyard #064 mount guards, unswallowed flush_and_unmount, guarded unassign & zero rm -rf passed.")


def test_report_inspector_and_artifact_integrity_audit() -> None:
    print("\n--- [Test 6] Inline Report Inspector (#075 Baseline) & Artifact Integrity Audit ---")
    nb = _load_notebook()

    cell6_src = _cell_source(nb, 6)
    for marker in (
        "phase4_v3_holographic_report.json",
        "phase4_v3_holographic_report.md",
        "translator_32d_meta.json",
        "26.78",
        "8.72",
        "35.89",
        "holo_unfold",
        "flat_zgod",
        "order_retention",
    ):
        assert marker in cell6_src, f"Cell 6 missing expected report/baseline marker: {marker}"

    cell7_src = _cell_source(nb, 7)
    for marker in (
        "os.path.getsize",
        "translator_32d.pt",
        "translator_32d.safetensors",
        "translator_32d_meta.json",
        "phase4_v3_holographic_report.json",
        "phase4_v3_holographic_report.md",
        "mirror_checkpoint_to_hf_hub",
    ):
        assert marker in cell7_src, f"Cell 7 missing expected artifact audit marker: {marker}"

    print("  [OK] Cell 6 inline report/Go-No-Go comparator and Cell 7 artifact integrity audit verified.")


if __name__ == "__main__":
    test_notebook_nbformat_metadata_and_cell_structure()
    test_all_code_cells_are_pure_valid_python_ast()
    test_cli_flags_match_phase2_and_phase4_parsers()
    test_phase2_safety_caps_and_central_config_defaults()
    test_graveyard_064_drive_guards_and_zero_destructive_commands()
    test_report_inspector_and_artifact_integrity_audit()
    print("\n✅ ALL PHASE 2 V3 & PHASE 4 GATE 3 COLAB NOTEBOOK TESTS PASSED!")
