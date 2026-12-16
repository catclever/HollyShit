"""Offline unit tests for `scripts/build_phase5_v6_reasoning_corpus.py` (Task #110)."""

from __future__ import annotations

import ast
import json
import os
import sys
import tempfile
import unittest
from typing import Any, Dict, List

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import scripts.build_phase5_v6_reasoning_corpus as builder
from training.core.char_tokenizer import CharTokenizer


REQUIRED_V6_KEYS = {
    "prompt_text",
    "prompt_beats",
    "prompt_roles",
    "need_think",
    "think_beats",
    "ans_sents",
    "lang",
    "domain",
    "source",
}


class TestBuildPhase5V6ReasoningCorpus(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tok = CharTokenizer()

    def _assert_valid_v6_record(self, rec: Dict[str, Any]) -> None:
        self.assertEqual(set(rec.keys()), REQUIRED_V6_KEYS)
        self.assertIsInstance(rec["prompt_text"], str)
        self.assertGreaterEqual(len(rec["prompt_text"]), 4)
        self.assertLessEqual(len(rec["prompt_text"]), 600)

        p_beats = rec["prompt_beats"]
        p_roles = rec["prompt_roles"]
        self.assertIsInstance(p_beats, list)
        self.assertIsInstance(p_roles, list)
        self.assertTrue(1 <= len(p_beats) <= 12, msg=f"prompt_beats len={len(p_beats)}")
        self.assertEqual(len(p_beats), len(p_roles))
        self.assertTrue(all(r in (0, 1) for r in p_roles))
        self.assertIn(1, p_roles)

        self.assertIs(rec["need_think"], True)

        t_beats = rec["think_beats"]
        self.assertIsInstance(t_beats, list)
        self.assertTrue(
            2 <= len(t_beats) <= 10,
            msg=f"think_beats count out of range [2, 10]: {len(t_beats)} -> {t_beats}",
        )
        for tb in t_beats:
            self.assertIsInstance(tb, str)
            self.assertTrue(tb.strip())
            tok_len = len(self.tok.encode(tb, add_special_tokens=False))
            self.assertLessEqual(
                tok_len,
                12,
                msg=f"think_beat exceeds 12 tokens ({tok_len}): {tb!r}",
            )

        ans_sents = rec["ans_sents"]
        self.assertIsInstance(ans_sents, list)
        self.assertTrue(
            1 <= len(ans_sents) <= 4,
            msg=f"ans_sents count out of range [1, 4]: {len(ans_sents)}",
        )
        for s in ans_sents:
            self.assertIsInstance(s, str)
            self.assertTrue(s.strip())
            self.assertNotIn("<think>", s.lower())
            self.assertNotIn("</think>", s.lower())
            self.assertNotIn("####", s)
            self.assertNotIn("\\boxed{", s)

        self.assertIn(rec["lang"], ("zh", "en"))
        self.assertIn(rec["domain"], builder.VALID_DOMAINS)
        self.assertIsInstance(rec["source"], str)
        self.assertTrue(rec["source"])

    # ------------------------------------------------------------------
    # 1. Architecture hygiene: zero `evals.` imports
    # ------------------------------------------------------------------
    def test_zero_evals_imports(self) -> None:
        script_path = os.path.join(_REPO_ROOT, "scripts", "build_phase5_v6_reasoning_corpus.py")
        with open(script_path, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=script_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(
                        alias.name == "evals" or alias.name.startswith("evals."),
                        msg=f"Forbidden evals import: {alias.name}",
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                self.assertFalse(
                    mod == "evals" or mod.startswith("evals."),
                    msg=f"Forbidden evals from-import: {mod}",
                )

    # ------------------------------------------------------------------
    # 2. All 3 Universal CoT Extractors (ZH + EN)
    # ------------------------------------------------------------------
    def test_extractor_think_tags_zh_and_en(self) -> None:
        zh_rec = {
            "prompt": "一个长方形长12厘米，宽8厘米。求它的周长是多少？",
            "response": (
                "<think>\n"
                "长方形周长公式是2×(长+宽)。\n"
                "先算长加宽：12+8=20厘米。\n"
                "再乘以2：2×20=40厘米。\n"
                "</think>\n"
                "**最终答案**：这个长方形的周长是40厘米。"
            ),
        }
        v6_zh, err_zh = builder.convert_record_to_v6(
            zh_rec, self.tok, source_name="test_think_zh", default_domain="math"
        )
        self.assertIsNone(err_zh)
        assert v6_zh is not None
        self._assert_valid_v6_record(v6_zh)
        self.assertEqual(v6_zh["lang"], "zh")
        self.assertEqual(v6_zh["prompt_roles"], [0, 1])
        self.assertIn("40厘米", v6_zh["ans_sents"][0])

        en_conv_rec = {
            "conversations": [
                {"from": "human", "value": "A box holds 6 apples. How many apples are in 4 boxes?"},
                {
                    "from": "gpt",
                    "value": (
                        "<|begin_of_thought|>\n"
                        "Each box has 6 apples.\n"
                        "Multiply 6 by 4 to get 24 apples.\n"
                        "<|end_of_thought|>\n"
                        "<|begin_of_solution|>\n"
                        "There are 24 apples in total.\n"
                        "<|end_of_solution|>"
                    ),
                },
            ]
        }
        v6_en, err_en = builder.convert_record_to_v6(
            en_conv_rec, self.tok, source_name="test_openthoughts_en", default_domain="mixed"
        )
        self.assertIsNone(err_en)
        assert v6_en is not None
        self._assert_valid_v6_record(v6_en)
        self.assertEqual(v6_en["lang"], "en")
        self.assertEqual(v6_en["prompt_roles"], [0, 1])
        self.assertIn("24", v6_en["ans_sents"][0])

    def test_extractor_explicit_reasoning_fields_zh_and_en(self) -> None:
        zh_rec = {
            "input": "如果所有的A都是B，所有的B都是C，那么所有的A都是C吗？",
            "reasoning_content": (
                "根据集合包含关系，A是B的子集，B是C的子集。"
                "由传递性可知A必然是C的子集。"
                "因此所有的A都是C。"
            ),
            "content": "是的，根据逻辑传递性，所有的A都是C。",
        }
        v6_zh, err_zh = builder.convert_record_to_v6(
            zh_rec, self.tok, source_name="test_explicit_zh", default_domain="mixed"
        )
        self.assertIsNone(err_zh)
        assert v6_zh is not None
        self._assert_valid_v6_record(v6_zh)
        self.assertEqual(v6_zh["lang"], "zh")
        self.assertEqual(v6_zh["domain"], "logic")

        en_rec = {
            "Question": "Why does binary search run in O(log n) time?",
            "Complex_CoT": (
                "At each step, binary search compares the target with the middle element. "
                "Half of the remaining search interval is eliminated every iteration. "
                "After k steps, n / 2^k = 1, so k = log2(n)."
            ),
            "Response": "Binary search halves the search range each step, giving O(log n) time complexity.",
        }
        v6_en, err_en = builder.convert_record_to_v6(
            en_rec, self.tok, source_name="test_explicit_en", default_domain="mixed"
        )
        self.assertIsNone(err_en)
        assert v6_en is not None
        self._assert_valid_v6_record(v6_en)
        self.assertEqual(v6_en["lang"], "en")
        self.assertEqual(v6_en["prompt_roles"], [1])

    def test_extractor_gsm8k_hash_and_boxed_math_zh_and_en(self) -> None:
        gsm8k_en = {
            "question": (
                "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
                "How many clips did Natalia sell altogether in April and May?"
            ),
            "answer": (
                "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\n"
                "Natalia sold 48+24 = <<48+24=72>>72 clips altogether in April and May.\n"
                "#### 72"
            ),
        }
        v6_gsm_en, err_ge = builder.convert_record_to_v6(
            gsm8k_en, self.tok, source_name="gsm8k-main", default_domain="math"
        )
        self.assertIsNone(err_ge)
        assert v6_gsm_en is not None
        self._assert_valid_v6_record(v6_gsm_en)
        self.assertEqual(v6_gsm_en["lang"], "en")
        self.assertEqual(v6_gsm_en["ans_sents"], ["72"])
        self.assertFalse(any("<<" in b for b in v6_gsm_en["think_beats"]))

        gsm8k_zh = {
            "question_zh": "小明有15元，买铅笔花了6元，买本子花了4元。他还剩多少钱？",
            "answer_zh": (
                "小明总共花了6+4=<<6+4=10>>10元。\n"
                "剩下的钱为15-10=<<15-10=5>>5元。\n"
                "#### 5"
            ),
        }
        v6_gsm_zh, err_gz = builder.convert_record_to_v6(
            gsm8k_zh, self.tok, source_name="GSM8K_zh", default_domain="math"
        )
        self.assertIsNone(err_gz)
        assert v6_gsm_zh is not None
        self._assert_valid_v6_record(v6_gsm_zh)
        self.assertEqual(v6_gsm_zh["lang"], "zh")
        self.assertEqual(v6_gsm_zh["ans_sents"], ["5"])

        # Nested braces inside `\boxed{\frac{3}{2}}`
        numina_en = {
            "problem": "Solve for x when 2x = 3.",
            "solution": (
                "We start from the linear equation $2x = 3$.\n"
                "Divide both sides by 2 to isolate $x$.\n"
                "Therefore, $x = \\boxed{\\frac{3}{2}}$."
            ),
        }
        v6_num_en, err_ne = builder.convert_record_to_v6(
            numina_en, self.tok, source_name="NuminaMath-CoT", default_domain="math"
        )
        self.assertIsNone(err_ne)
        assert v6_num_en is not None
        self._assert_valid_v6_record(v6_num_en)
        self.assertEqual(v6_num_en["lang"], "en")
        self.assertEqual(v6_num_en["ans_sents"], ["3/2"])

        boxed_zh = {
            "problem": "已知 3x + 1 = 10，求 x 的值。",
            "solution": (
                "先移项得到 3x = 10 - 1 = 9。\n"
                "两边同时除以 3 得 x = 9 / 3 = 3。\n"
                "故最终答案为 $\\boxed{3}$。"
            ),
        }
        v6_box_zh, err_bz = builder.convert_record_to_v6(
            boxed_zh, self.tok, source_name="zh_math_boxed", default_domain="math"
        )
        self.assertIsNone(err_bz)
        assert v6_box_zh is not None
        self._assert_valid_v6_record(v6_box_zh)
        self.assertEqual(v6_box_zh["lang"], "zh")
        self.assertEqual(v6_box_zh["ans_sents"], ["3"])

    # ------------------------------------------------------------------
    # 3. Smart Compression Preserves Conclusion Step & Token Bound
    # ------------------------------------------------------------------
    def test_long_cot_smart_compression_preserves_final_deduction(self) -> None:
        long_steps = [
            "嗯，让我仔细看一下题目。",
            "设甲的速度为每小时60千米，乙的速度为每小时40千米。",
            "两地相距300千米，两人同时相向而行。",
            "每小时两人共缩短距离60+40=100千米。",
            "第1小时后剩余距离300-100=200千米。",
            "第2小时后剩余距离200-100=100千米。",
            "检查单位换算：千米与小时保持一致。",
            "也可以用方程60t+40t=300来验证。",
            "合并同类项得到100t=300。",
            "两边同除以100解得t=3。",
            "再次核对：60×3=180，40×3=120，180+120=300。",
            "最终推导出相遇时间等于3小时。",
        ]
        rec = {
            "prompt": "甲乙两车分别从相距300千米的两地相向而行，甲速60千米/时，乙速40千米/时。几小时后相遇？",
            "reasoning_content": "\n".join(long_steps),
            "content": "两车在3小时后相遇。",
        }
        v6, err = builder.convert_record_to_v6(rec, self.tok, source_name="long_cot_test", default_domain="math")
        self.assertIsNone(err)
        assert v6 is not None
        self._assert_valid_v6_record(v6)
        self.assertLessEqual(len(v6["think_beats"]), 10)
        self.assertGreaterEqual(len(v6["think_beats"]), 2)
        # Final deduction ("3小时") MUST NOT be truncated!
        tail_joined = "".join(v6["think_beats"][-3:])
        self.assertIn("3小时", tail_joined)

    def test_language_threshold_and_ans_sent_capping(self) -> None:
        # 2 CJK chars out of 10 non-ws -> 0.20 >= 0.15 -> zh
        self.assertEqual(builder.detect_lang("计算12345678"), "zh")
        # 1 CJK char out of 10 non-ws -> 0.10 < 0.15 -> en
        self.assertEqual(builder.detect_lang("算123456789"), "en")

        many_sents = "First sentence. Second sentence. Third sentence. Fourth sentence. Final answer is 99."
        ans = builder.build_ans_sents(many_sents, max_sents=4)
        self.assertEqual(len(ans), 4)
        self.assertIn("99", ans[-1])

    # ------------------------------------------------------------------
    # 4. Quality Filtering (degenerate think, mojibake, long prompt, empty ans)
    # ------------------------------------------------------------------
    def test_quality_filters(self) -> None:
        # Degenerate think (<2 beats)
        rec_short_think = {
            "prompt": "计算 2 + 2 等于多少？",
            "reasoning_content": "显然是4。",
            "content": "4",
        }
        v6, err = builder.convert_record_to_v6(rec_short_think, self.tok, "qtest", "math")
        self.assertIsNone(v6)
        self.assertEqual(err, "degenerate_think")

        # Mojibake / heavy LaTeX garble
        rec_mojibake = {
            "prompt": "计算这个数值\ufffd是多少？",
            "reasoning_content": "第一步计算A=1。第二步计算B=2。所以A+B=3。",
            "content": "答案是3。",
        }
        v6, err = builder.convert_record_to_v6(rec_mojibake, self.tok, "qtest", "math")
        self.assertIsNone(v6)
        self.assertEqual(err, "noisy_or_mojibake")

        rec_tikz = {
            "prompt": "Find the shaded area in the figure.",
            "reasoning_content": "\\begin{tikzpicture}\\draw (0,0)--(1,1);\\end{tikzpicture} Step 1. Step 2.",
            "content": "The area is 1.",
        }
        v6, err = builder.convert_record_to_v6(rec_tikz, self.tok, "qtest", "math")
        self.assertIsNone(v6)
        self.assertEqual(err, "noisy_or_mojibake")

        # Excessively long prompt (>600 chars)
        rec_long_prompt = {
            "prompt": "已知条件：" + ("某实验记录了一组用于测试的数据样本。" * 45) + "请问总和是多少？",
            "reasoning_content": "先汇总所有条目数量。再计算总和为100。因此答案是100。",
            "content": "总和是100。",
        }
        v6, err = builder.convert_record_to_v6(rec_long_prompt, self.tok, "qtest", "math")
        self.assertIsNone(v6)
        self.assertEqual(err, "prompt_too_long")

        # Empty answer after cleaning
        rec_empty_ans = {
            "prompt": "What is 5 + 7?",
            "reasoning_content": "Add 5 and 7 together. That yields 12.",
            "content": "<think>only think no answer</think>   ",
        }
        v6, err = builder.convert_record_to_v6(rec_empty_ans, self.tok, "qtest", "math")
        self.assertIsNone(v6)
        self.assertIn(err, ("empty_answer", "extract_failed"))

    # ------------------------------------------------------------------
    # 5. Dedup, Val-1000 Exclusion, ZH/EN Quota, Per-Source Cap, HF Fallback
    # ------------------------------------------------------------------
    def _make_synthetic_zh(self, idx: int) -> Dict[str, Any]:
        a = idx + 3
        b = idx + 5
        return {
            "prompt": f"第{idx}题：小明买了{a}支笔，又买了{b}支笔。一共买了多少支笔？",
            "reasoning_content": f"先计算第一次购买数量为{a}支。再加上第二次购买{b}支。总数为{a}+{b}={a+b}支。",
            "content": f"小明一共买了{a+b}支笔。",
        }

    def _make_synthetic_en(self, idx: int) -> Dict[str, Any]:
        a = idx + 4
        b = idx + 6
        return {
            "question": f"Problem {idx}: Alice has {a} coins and finds {b} more coins. How many coins does she have?",
            "answer": (
                f"Alice starts with {a} coins.\n"
                f"Adding {b} more gives {a}+{b} = <<{a}+{b}={a+b}>>{a+b} coins.\n"
                f"#### {a+b}"
            ),
        }

    def test_dedup_val_exclusion_quota_per_source_cap_and_hf_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create Val-1000 holdout JSONL overlapping ZH idx=0 (with different punct/spaces) and EN idx=0
            val_path = os.path.join(tmpdir, "val_1000.jsonl")
            with open(val_path, "w", encoding="utf-8") as vf:
                vf.write(
                    json.dumps(
                        {"ctx_text": "第0题：小明买了3支笔，又买了5支笔。一共买了多少支笔？ "},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                vf.write(
                    json.dumps(
                        {"prompt": "problem 0: alice has 4 coins and finds 6 more coins. how many coins does she have?"},
                        ensure_ascii=False,
                    )
                    + "\n"
                )

            # Build mocked HF catalog: 1 failing source, 2 ZH sources, 2 EN sources
            mock_specs = [
                builder.SourceSpec("broken_gated_source", "mock/gated", None, "train", "zh", "math"),
                builder.SourceSpec("zh_src_a", "mock/zh_a", None, "train", "zh", "math"),
                builder.SourceSpec("zh_src_b", "mock/zh_b", None, "train", "zh", "math"),
                builder.SourceSpec("en_src_a", "mock/en_a", "main", "train", "en", "math"),
                builder.SourceSpec("en_src_b", "mock/en_b", None, "train", "en", "math"),
            ]

            zh_a_rows = [
                self._make_synthetic_zh(0),  # Val overlap!
                self._make_synthetic_zh(1),  # Accepted #1
                self._make_synthetic_zh(1),  # Duplicate!
                self._make_synthetic_zh(2),  # Accepted #2
                self._make_synthetic_zh(3),  # Accepted #3 (hits per_source_cap=3)
                self._make_synthetic_zh(4),  # Capped!
                self._make_synthetic_zh(5),  # Capped!
            ]
            zh_b_rows = [self._make_synthetic_zh(i) for i in range(10, 20)]
            en_a_rows = [
                self._make_synthetic_en(0),  # Val overlap!
                self._make_synthetic_en(1),  # Accepted #1
                self._make_synthetic_en(2),  # Accepted #2
                self._make_synthetic_en(3),  # Accepted #3 (hits per_source_cap=3)
                self._make_synthetic_en(4),  # Capped!
            ]
            en_b_rows = [self._make_synthetic_en(i) for i in range(10, 20)]

            data_map = {
                "mock/zh_a": zh_a_rows,
                "mock/zh_b": zh_b_rows,
                "mock/en_a": en_a_rows,
                "mock/en_b": en_b_rows,
            }

            def mock_load_dataset(hf_id: str, *args: Any, **kwargs: Any) -> List[Dict[str, Any]]:
                if hf_id == "mock/gated":
                    raise ConnectionError("401 Unauthorized / gated repo")
                return data_map[hf_id]

            out_jsonl = os.path.join(tmpdir, "out_v6.jsonl")
            summary_path = os.path.join(tmpdir, "summary.json")
            prev_endpoint = os.environ.get("HF_ENDPOINT")
            try:
                summary = builder.build_reasoning_corpus(
                    out_path=out_jsonl,
                    summary_json=summary_path,
                    max_samples=10,
                    zh_ratio=0.60,  # Expect 6 ZH + 4 EN
                    per_source_cap=3,
                    hf_endpoint="https://hf-mirror.example",
                    stream_hf=True,
                    hf_sources=mock_specs,
                    exclude_val_jsonl=[val_path],
                    tokenizer=self.tok,
                    load_dataset_fn=mock_load_dataset,
                    verbose=False,
                )
                self.assertEqual(os.environ.get("HF_ENDPOINT"), "https://hf-mirror.example")
            finally:
                if prev_endpoint is None:
                    os.environ.pop("HF_ENDPOINT", None)
                else:
                    os.environ["HF_ENDPOINT"] = prev_endpoint

            self.assertEqual(summary["total_written"], 10)
            self.assertEqual(summary["zh_count"], 6)
            self.assertEqual(summary["en_count"], 4)
            self.assertEqual(summary["val_overlap_dropped"], 2)
            self.assertEqual(summary["dedup_dropped"], 1)
            self.assertEqual(len(summary["failed_sources"]), 1)
            self.assertEqual(summary["failed_sources"][0]["source"], "broken_gated_source")
            # Per-source cap strictly enforced: no source > 3
            for src, cnt in summary["by_source"].items():
                self.assertLessEqual(cnt, 3, msg=f"Source {src} exceeded cap: {cnt}")
            self.assertEqual(summary["by_source"]["zh_src_a"], 3)
            self.assertEqual(summary["by_source"]["zh_src_b"], 3)
            self.assertEqual(summary["by_source"]["en_src_a"], 3)
            self.assertEqual(summary["by_source"]["en_src_b"], 1)

            # Verify every written line obeys full schema
            with open(out_jsonl, "r", encoding="utf-8") as f:
                rows = [json.loads(ln) for ln in f if ln.strip()]
            self.assertEqual(len(rows), 10)
            for row in rows:
                self._assert_valid_v6_record(row)

            self.assertTrue(os.path.isfile(summary_path))
            with open(summary_path, "r", encoding="utf-8") as sf:
                disk_summary = json.load(sf)
            self.assertEqual(disk_summary["total_written"], 10)

    # ------------------------------------------------------------------
    # 6. End-to-End CLI Test (`--local_inputs` JSONL + Parquet, `--dry_run`)
    # ------------------------------------------------------------------
    def test_cli_end_to_end_local_inputs_jsonl_parquet_and_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            local_jsonl = os.path.join(tmpdir, "mix_local.jsonl")
            local_parquet = os.path.join(tmpdir, "en_local.parquet")
            val_jsonl = os.path.join(tmpdir, "val.jsonl")
            out_jsonl = os.path.join(tmpdir, "reasoning_cot_v6.jsonl")
            summary_json = os.path.join(tmpdir, "reasoning_summary.json")
            dry_out_jsonl = os.path.join(tmpdir, "should_not_exist.jsonl")

            # Write mixed local JSONL (ZH <think>, ZH explicit, EN boxed, plus noisy & dup rows)
            jsonl_rows = [
                {
                    "prompt": "一辆汽车每小时行驶80千米，行驶了3小时。一共行驶了多少千米？",
                    "response": (
                        "<think>\n速度为80千米每小时。\n时间为3小时。\n路程等于80×3=240千米。\n</think>\n"
                        "汽车一共行驶了240千米。"
                    ),
                },
                {
                    "prompt": "一个书架有4层，每层放15本书。书架一共放了多少本书？",
                    "reasoning_content": "已知书架共有4层。每层放置15本书。总数等于4×15=60本。",
                    "content": "书架一共放了60本书。",
                },
                {
                    "prompt": "一个书架有4层，每层放15本书。书架一共放了多少本书？",
                    "reasoning_content": "已知书架共有4层。每层放置15本书。总数等于4×15=60本。",
                    "content": "书架一共放了60本书。",
                },
                {
                    "prompt": "如果所有的猫都会爬树，橘猫是猫。那么橘猫会爬树吗？",
                    "reasoning_content": "前提一：所有猫都会爬树。前提二：橘猫属于猫。由此必然推出橘猫会爬树。",
                    "content": "是的，橘猫会爬树。",
                },
                {
                    "prompt": "请分析这段坏数据\ufffd。",
                    "reasoning_content": "第一步出错。第二步出错。",
                    "content": "无解。",
                },
                {
                    "problem": "Evaluate 3 * (4 + 5).",
                    "solution": "First compute inside parentheses: 4 + 5 = 9.\nThen multiply: 3 * 9 = 27.\nThe answer is \\boxed{27}.",
                },
            ]
            with open(local_jsonl, "w", encoding="utf-8") as f:
                for r in jsonl_rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

            # Write local Parquet with EN GSM8K rows
            import pyarrow as pa
            import pyarrow.parquet as pq

            pq_rows = [
                {
                    "question": "Tom has 10 pens and buys 7 more pens. How many pens does Tom have now?",
                    "answer": "Tom starts with 10 pens.\nHe buys 7 more: 10+7 = <<10+7=17>>17 pens.\n#### 17",
                },
                {
                    "question": "A train travels 60 miles per hour for 2 hours. How far does it travel?",
                    "answer": "Distance equals speed times time.\n60 * 2 = <<60*2=120>>120 miles.\n#### 120",
                },
            ]
            pq.write_table(pa.Table.from_pylist(pq_rows), local_parquet)

            # Empty val file (just to exercise CLI flag)
            with open(val_jsonl, "w", encoding="utf-8") as vf:
                vf.write(json.dumps({"prompt_text": "unrelated validation prompt"}) + "\n")

            # Run CLI end-to-end
            builder.main(
                [
                    "--local_inputs",
                    local_jsonl,
                    local_parquet,
                    "--exclude_val_jsonl",
                    val_jsonl,
                    "--max_samples",
                    "5",
                    "--zh_ratio",
                    "0.60",
                    "--per_source_cap",
                    "10",
                    "--out_path",
                    out_jsonl,
                    "--summary_json",
                    summary_json,
                ]
            )

            self.assertTrue(os.path.isfile(out_jsonl))
            self.assertTrue(os.path.isfile(summary_json))

            with open(out_jsonl, "r", encoding="utf-8") as f:
                out_rows = [json.loads(ln) for ln in f if ln.strip()]
            self.assertEqual(len(out_rows), 5)
            for row in out_rows:
                self._assert_valid_v6_record(row)

            with open(summary_json, "r", encoding="utf-8") as sf:
                summary = json.load(sf)
            self.assertEqual(summary["total_written"], 5)
            self.assertEqual(summary["zh_count"], 3)
            self.assertEqual(summary["en_count"], 2)
            self.assertEqual(summary["dedup_dropped"], 1)
            self.assertGreaterEqual(summary["skipped_reasons"].get("noisy_or_mojibake", 0), 1)
            self.assertFalse(summary["dry_run"])

            # Verify --dry_run does NOT write --out_path
            builder.main(
                [
                    "--local_inputs",
                    local_jsonl,
                    "--max_samples",
                    "5",
                    "--out_path",
                    dry_out_jsonl,
                    "--dry_run",
                ]
            )
            self.assertFalse(os.path.exists(dry_out_jsonl))


if __name__ == "__main__":
    unittest.main()
