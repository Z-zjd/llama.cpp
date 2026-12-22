"""质量复评规则、表达式白名单与归档产物测试。"""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixture_utils import repo_data_root

from optimizer.quality import (
    ExpressionError,
    evaluate_output,
    review_dataset,
    safe_eval,
    write_quality_artifacts,
)


class SafeExpressionTests(unittest.TestCase):
    def test_whitelisted_expressions(self):
        self.assertAlmostEqual(safe_eval("2^10"), 1024)
        self.assertAlmostEqual(safe_eval("16*1024"), 16384)
        self.assertAlmostEqual(safe_eval("2 * 16 + 15"), 47)
        self.assertAlmostEqual(safe_eval("(30)/(90)"), 1 / 3)
        self.assertAlmostEqual(safe_eval("2e9"), 2e9)
        self.assertAlmostEqual(safe_eval("-(2.5)"), -2.5)

    def test_rejects_code_and_out_of_range(self):
        bad = [
            "__import__('os')",
            "open('x')",
            "2**10",
            "2^99",
            "1/0",
            "0^-1",
            "1+",
            "(1+2",
            "x+1",
            "1_000",
            "9" * 200,
        ]
        for expr in bad:
            with self.subTest(expr=expr):
                with self.assertRaises(ExpressionError):
                    safe_eval(expr)


class ReviewRuleTests(unittest.TestCase):
    def assertVerdict(self, qno, expected, output, verdict):
        result = evaluate_output(qno, expected, output)
        self.assertEqual(result["verdict"], verdict, msg=f"{output!r} -> {result}")
        if verdict == "待复核":
            self.assertTrue(result["review_reason"])
        else:
            self.assertEqual(result["review_reason"], "")
            self.assertTrue(result["evidence"])
        return result

    def test_units_and_alternatives(self):
        self.assertVerdict(2, 8, "8字节", "错误")
        self.assertVerdict(2, 8, "8 bits", "正确")
        self.assertVerdict(9, 20, "20个周期", "错误")
        self.assertVerdict(1, 1024, "512 或 1024", "待复核")

    def test_keep_review(self):
        root = repo_data_root()
        if not root:
            self.skipTest("需要实验数据")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "manual_review.csv"
            write_quality_artifacts(root, folder)
            with path.open(encoding="utf8", newline="") as stream:
                rows = list(csv.reader(stream))
            rows[1][-3:] = ["错误", "test", "已复核"]
            with path.open("w", encoding="utf8", newline="") as stream:
                csv.writer(stream).writerows(rows)
            # Simulate a clean Git for Windows checkout of the multi-line CSV.
            with path.open(newline="", encoding="utf8") as stream:
                raw = stream.read()
            path.write_bytes(raw.replace("\r\n", "\n").replace("\n", "\r\n").encode())
            meta = write_quality_artifacts(root, folder)
            self.assertEqual(meta["final"]["reviewed"], 1)
            self.assertEqual(meta["final"]["wrong"], meta["wrong"] + 1)
            self.assertEqual(meta["final"]["pending"], meta["pending"] - 1)
            self.assertIn("已复核 1 条", (path.parent / "summary.md").read_text(encoding="utf8"))
            with path.open(encoding="utf8", newline="") as stream:
                self.assertEqual(list(csv.reader(stream)), rows)

    def test_positive_equivalents(self):
        self.assertVerdict(1, 1024, "1024", "正确")
        self.assertVerdict(1, 1024, "1024 字节", "正确")
        self.assertVerdict(1, 1024, "1024 字节。", "正确")
        self.assertVerdict(1, 1024, "2^10", "正确")
        self.assertVerdict(1, 1024, " 2^{10} ", "正确")
        self.assertVerdict(1, 1024, "1 KiB 等于 1024 字节。", "正确")
        self.assertVerdict(1, 1024, "1024.", "正确")
        self.assertVerdict(9, 20, "2e9", "正确")
        self.assertVerdict(9, 20, "2,000,000,000", "正确")
        self.assertVerdict(9, 20, "$2 \\times 10^9$ 个周期。", "正确")
        self.assertVerdict(9, 20, "20亿个周期", "正确")
        self.assertVerdict(9, 20, "2 GHz处理器每秒有20亿个周期。  \n答：20。", "正确")
        self.assertVerdict(11, 64, "64", "正确")
        self.assertVerdict(11, 64, "64 KiB", "正确")
        self.assertVerdict(11, 64, "65536 B", "正确")
        self.assertVerdict(3, 255, "255.", "正确")
        self.assertVerdict(6, 47, "47.", "正确")
        self.assertVerdict(4, -8, "-8", "正确")
        self.assertVerdict(10, 2.5, "2.5", "正确")
        self.assertVerdict(16, 3, "答：3", "正确")
        self.assertVerdict(11, 64, "答：64", "正确")
        self.assertVerdict(15, 8, "答：8。", "正确")

    def test_negative_cases_and_no_substring_credit(self):
        self.assertVerdict(8, 1024, "2\n\n答：2", "错误")
        self.assertVerdict(11, 64, "16*1024=16384", "错误")
        self.assertVerdict(8, 1024, "64 KiB = 64 × 1024 = 65,536 bytes", "错误")
        self.assertVerdict(8, 1024, "64 KiB = 64 × 1024 B = 65536 B", "错误")
        self.assertVerdict(3, 255, "答：8071", "错误")
        self.assertVerdict(4, -8, "4位二进制补码的最小整数是：**0000**。", "错误")
        self.assertVerdict(7, 4, "32位数据总线每次传输 **32** 字节。", "错误")
        self.assertVerdict(14, 400, "200个FP16权重仅数据占 **200** 字节。", "错误")
        self.assertVerdict(11, 64, "16 KiB", "错误")
        self.assertVerdict(9, 20, "1000000000", "错误")
        self.assertVerdict(16, 3, "加速比是 $\\frac{30}{90} = \\frac{1}{3}$。", "错误")
        # 出现期望数字但最终答案是别的，不能判对。
        self.assertVerdict(1, 1024, "1024 是错误的，正确答案是 2", "错误")
        self.assertVerdict(1, 1024, "不是 1024，应为 512", "错误")

    def test_pending_for_truncation_conflict_or_no_final_answer(self):
        cases = [
            (8, 1024, "64 KiB 缓存每行 64 字节，共多少行？\n\n64 KiB ="),
            (5, 45, "101101₂ = 1×2⁵ + 0×2⁴ + 1"),
            (6, 47, "2F = 2 * 16 + 15 = 32 + 15 = 4"),
            (1, 1024, "2^10 = 1024，因此 1 KiB 等于 102"),
            (5, 45, "101101（二进制）转换为十进制的步骤如下：\n\n- 从右"),
            (7, 4, "2\n\n解析：32位数据总线每次传输的数据量是32位，即4字节。"),
            (10, 2.5, "平均CPI = 总周期数 / 总指令数 = 250 / 100 ="),
            (11, 64, "地址线共16条，按字节寻址，最大寻址空间为：\n\n$$\n16 \\"),
            (16, 3, "加速比是优化前时间与优化后时间的比值。\n\n优化前时间：90秒  \n优化后"),
            (1, 1024, "__import__('os').system('echo hi')"),
            (1, 1024, ""),
        ]
        for qno, expected, output in cases:
            with self.subTest(output=output):
                result = self.assertVerdict(qno, expected, output, "待复核")
                self.assertTrue(result["review_reason"])

    def test_inconsistent_chain_is_pending_even_if_last_number_matches(self):
        # 等号链前面算出 47，末尾写 4，属于截断/不一致，即使题目期望 4 也不能直接判对。
        self.assertVerdict(7, 4, "2F = 2 * 16 + 15 = 32 + 15 = 4", "待复核")


class QualityBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = repo_data_root()
        if cls.root is None:
            raise unittest.SkipTest("未找到资料仓库 data/，跳过质量批量集成测试")

    def test_reviews_176_records_and_preserves_originals(self):
        records = review_dataset(self.root, code_commit="abc")
        self.assertEqual(len(records), 176)
        self.assertEqual(sum(1 for r in records if r["source"].startswith("quant-")), 80)
        self.assertEqual(sum(1 for r in records if r["source"].startswith("scale-")), 96)
        self.assertEqual(len({r["source"] for r in records}), 11)
        # 保留原字段与追加字段。
        for key in ("question", "expected", "output", "correct", "source", "模型", "精度", "提示版本", "题号",
                    "严格判定", "复评判定", "判定依据", "待复核原因"):
            self.assertIn(key, records[0])

    def test_artifacts_and_manual_review_left_unreviewed(self):
        with tempfile.TemporaryDirectory() as tmp:
            meta = write_quality_artifacts(self.root, tmp, code_commit="abc1234")
            out = Path(tmp)
            self.assertEqual(meta["records"], 176)
            self.assertEqual(meta["pending"], sum(1 for r in review_dataset(self.root) if r["复评判定"] == "待复核"))
            data = json.loads((out / "quality_review.json").read_text(encoding="utf-8"))
            self.assertEqual(len(data), 176)
            with (out / "manual_review.csv").open(encoding="utf-8", newline="") as handle:
                manual = list(csv.DictReader(handle))
            self.assertEqual(len(manual), meta["pending"])
            for row in manual:
                self.assertEqual(row["复核状态"], "未复核")
                self.assertEqual(row["人工复核结论"], "")
                self.assertEqual(row["复核人"], "")
            summary = (out / "summary.md").read_text(encoding="utf-8")
            self.assertIn("连续输出 3", summary)
            self.assertIn("16/16", summary)
            self.assertIn("未复核项单列", summary)
            self.assertIn("abc1234", summary)
            # 原始文件未被修改的抽查：归档目录外不存在写入，且原始输出保持原样。
            first = json.loads((self.root / "quant-20261220-194812" / "F16-quiz.json").read_text(encoding="utf-8"))[0]
            self.assertEqual(first["output"], "2^10")
            self.assertFalse(first["correct"])


if __name__ == "__main__":
    unittest.main()
