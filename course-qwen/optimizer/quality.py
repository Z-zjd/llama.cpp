"""数字问答复评规则与批量归档（实验一量化组、实验六规模组）。

设计原则：
* 保留原始 question/expected/output/correct 字段，不覆盖原答案。
* 允许明确的单位、末尾标点和有限范围的等价式（如 1024、1024 字节、2^10）；
  使用递归下降解析受限算式，绝不调用 eval/exec/compile。
* 多个冲突数字、解释截断、没有明确最终答案时转人工复核（待复核）。
* 不因为文本中出现期望数字就判正确，必须定位明确最终答案。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from .dataset import DataInvalid, DataMissing

# 冻结题集（与 course-qwen/quality.py、scale_questions.py 一致，但不导入旧脚本）。
QUESTIONS: tuple[tuple[str, float], ...] = (
    ("1 KiB 等于多少字节", 1024),
    ("一个字节有多少位", 8),
    ("无符号8位整数最大值", 255),
    ("4位二进制补码的最小整数", -8),
    ("二进制101101转为十进制", 45),
    ("十六进制2F转为十进制", 47),
    ("32位数据总线每次传输多少字节", 4),
    ("64 KiB缓存每行64字节，共多少行", 1024),
    ("2 GHz处理器每秒有多少亿个周期", 20),
    ("运行100条指令共耗时250周期，平均CPI是多少", 2.5),
    ("地址线共16条，按字节寻址，最大寻址空间为多少KiB", 64),
    ("4 KiB页内偏移需要多少位", 12),
    ("有8个寄存器，编码寄存器编号至少需要几位", 3),
    ("200个FP16权重仅数据占多少字节", 400),
    ("单精度IEEE754浮点数的阶码占几位", 8),
    ("优化前耗时90秒，优化后30秒，加速比是多少", 3),
)

# 题目期望值的量纲，用于只做白名单单位换算。
QUESTION_KINDS: dict[int, str] = {
    1: "bytes",
    7: "bytes",
    9: "yi",
    11: "kib",
    14: "bytes",
}

QUANT_PRECISIONS = ("F16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M")
SCALE_SIZES = ("0.6B", "1.7B", "4B")
QUANT_DIR = "quant-20261220-194812"
SCALE_DIR = "scale-20261220-204428"

REVIEW_COLUMNS = (
    "source",
    "模型",
    "精度",
    "提示版本",
    "题号",
    "question",
    "expected",
    "output",
    "correct",
    "严格判定",
    "复评判定",
    "判定依据",
    "待复核原因",
)

MANUAL_COLUMNS = (
    "source",
    "模型",
    "精度",
    "提示版本",
    "题号",
    "question",
    "expected",
    "output",
    "待复核原因",
    "复评判定",
    "人工复核结论",
    "复核人",
    "复核状态",
)


class QualityDataError(DataInvalid):
    """质量数据读取或结构错误。"""


class ExpressionError(ValueError):
    """受限算术表达式不合法。"""


# ---------------------------------------------------------------------------
# 受限算术解析器：只支持数字、+ - * / ^、括号、一元正负号与有限 LaTeX 形式。
# ---------------------------------------------------------------------------

_MAX_EXPR_LEN = 120
_MAX_ABS_EXPONENT = 20
_MAX_INTERMEDIATE = 1e18


def _replace_frac(text: str) -> str:
    """把简单的 \\frac{a}{b} 转为 (a)/(b)，最多 8 层。"""
    pattern = re.compile(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}")
    for _ in range(8):
        new = pattern.sub(r"(\1)/(\2)", text)
        if new == text:
            break
        text = new
    return text


def normalize_math(text: str) -> str:
    """规范化数学符号；不执行任何代码。"""
    s = text
    s = _replace_frac(s)
    s = s.replace("\\times", "*").replace("\\cdot", "*")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\,", "").replace("\\!", "").replace("\\;", "")
    s = s.replace("$", "")
    s = s.replace("×", "*").replace("·", "*").replace("÷", "/")
    s = s.replace("−", "-").replace("－", "-").replace("＋", "+")
    s = s.replace("（", "(").replace("）", ")")
    s = re.sub(r"\^\s*\{([^{}]+)\}", r"^(\1)", s)
    s = s.replace("\\%", "%")
    s = re.sub(r"\s+", " ", s).strip()
    return s


class _Parser:
    def __init__(self, text: str):
        if len(text) > _MAX_EXPR_LEN:
            raise ExpressionError("表达式过长")
        if not re.fullmatch(r"[0-9.\s+\-*/^()eE]+", text):
            raise ExpressionError("表达式含不允许的字符")
        self.tokens = self._tokenize(text)
        self.pos = 0
        self.ops = 0

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        tokens: list[str] = []
        i = 0
        n = len(text)
        while i < n:
            ch = text[i]
            if ch.isspace():
                i += 1
                continue
            if ch.isdigit() or ch == ".":
                j = i
                seen_dot = False
                while j < n and (text[j].isdigit() or text[j] == "."):
                    if text[j] == ".":
                        if seen_dot:
                            raise ExpressionError("小数点重复")
                        seen_dot = True
                    j += 1
                # 科学计数法：e/E 后可跟符号与整数
                if j < n and text[j] in "eE":
                    k = j + 1
                    if k < n and text[k] in "+-":
                        k += 1
                    start = k
                    while k < n and text[k].isdigit():
                        k += 1
                    if k == start:
                        raise ExpressionError("科学计数法不完整")
                    j = k
                tokens.append(text[i:j])
                i = j
                continue
            if ch in "+-*/^()":
                tokens.append(ch)
                i += 1
                continue
            raise ExpressionError(f"不支持的字符 {ch!r}")
        if not tokens:
            raise ExpressionError("空表达式")
        return tokens

    def peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self) -> str:
        if self.pos >= len(self.tokens):
            raise ExpressionError("表达式不完整")
        token = self.tokens[self.pos]
        self.pos += 1
        return token

    def parse(self) -> float:
        value = self.expr()
        if self.pos != len(self.tokens):
            raise ExpressionError("表达式存在多余内容")
        if not math.isfinite(value) or abs(value) > _MAX_INTERMEDIATE:
            raise ExpressionError("表达式结果超出范围")
        return value

    def expr(self) -> float:
        value = self.term()
        while self.peek() in ("+", "-"):
            op = self.take()
            right = self.term()
            value = value + right if op == "+" else value - right
            self._check(value)
        return value

    def term(self) -> float:
        value = self.power()
        while self.peek() in ("*", "/"):
            op = self.take()
            right = self.power()
            if op == "*":
                value *= right
            else:
                if right == 0:
                    raise ExpressionError("除数为零")
                value /= right
            self._check(value)
        return value

    def power(self) -> float:
        base = self.unary()
        if self.peek() == "^":
            self.take()
            exponent = self.power()
            if abs(exponent) > _MAX_ABS_EXPONENT or not float(exponent).is_integer():
                raise ExpressionError("指数超出白名单范围")
            if base == 0 and exponent < 0:
                raise ExpressionError("零的负指数无定义")
            value = base ** exponent
            self._check(value)
            return float(value)
        return base

    def unary(self) -> float:
        if self.peek() in ("+", "-"):
            op = self.take()
            value = self.unary()
            return value if op == "+" else -value
        return self.primary()

    def primary(self) -> float:
        token = self.peek()
        if token is None:
            raise ExpressionError("表达式不完整")
        if token == "(":
            self.take()
            value = self.expr()
            if self.peek() != ")":
                raise ExpressionError("括号不匹配")
            self.take()
            return value
        if re.fullmatch(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", token):
            self.take()
            value = float(token)
            self._check(value)
            return value
        raise ExpressionError(f"意外的符号 {token!r}")

    def _check(self, value: float) -> None:
        self.ops += 1
        if self.ops > 80:
            raise ExpressionError("运算步数过多")
        if not math.isfinite(value) or abs(value) > _MAX_INTERMEDIATE:
            raise ExpressionError("中间结果超出范围")


def safe_eval(expr: str) -> float:
    """解析受限算式；不接受变量、函数调用或任意 Python 语法。"""
    return _Parser(expr).parse()


# ---------------------------------------------------------------------------
# 单位与最终答案抽取
# ---------------------------------------------------------------------------

_BYTE_UNITS = {
    "字节": 1,
    "byte": 1,
    "bytes": 1,
    "b": 1,
    "kib": 1024,
    "kb": 1024,
    "mib": 1024 ** 2,
    "mb": 1024 ** 2,
    "gib": 1024 ** 3,
    "gb": 1024 ** 3,
}
_TRAILING_PUNCT = "。．.；;，,!！?？、"


@dataclass(frozen=True)
class Quantity:
    value: float
    unit: str | None
    expression: str

    def unit_info(self) -> tuple[str, float]:
        return unit_info(self.unit)


def unit_info(unit: str | None) -> tuple[str, float]:
    if not unit:
        return ("none", 1.0)
    key = unit.strip().lower().replace(" ", "")
    if not key:
        return ("none", 1.0)
    if key in {"亿", "亿周期", "亿个周期"}:
        return ("yi", 1.0)
    if key in _BYTE_UNITS:
        return ("bytes", float(_BYTE_UNITS[key]))
    if key in {"位", "比特", "bit", "bits"}:
        return ("bits", 1.0)
    if key in {"个周期", "周期", "cycles", "cycle"}:
        return ("cycles", 1.0)
    if key.endswith("周期"):
        return ("cycles", 1.0)
    if key in {"个", "条", "行", "页", "秒", "s", "个周期"}:
        return ("count", 1.0)
    return ("other", 1.0)


def _strip_markup(text: str) -> str:
    s = text.strip()
    s = s.replace("**", "").replace("__", "").replace("`", "")
    s = s.replace("\\(", "").replace("\\)", "").replace("\\[", "").replace("\\]", "")
    s = s.replace("\\quad", " ")
    return s


def _strip_trailing(text: str) -> str:
    s = text.strip()
    while s and s[-1] in _TRAILING_PUNCT:
        s = s[:-1].rstrip()
    # 数字后的英文句点（如 255. 或 47.）；保留 2.5 这类小数。
    if re.search(r"\d\.$", s):
        s = s[:-1].rstrip()
    return s


def parse_quantity(segment: str) -> Quantity:
    """解析“表达式 + 可选单位”；失败抛 ExpressionError。"""
    raw = _strip_trailing(_strip_markup(segment))
    if not raw:
        raise ExpressionError("空答案")
    # 千位分隔逗号：仅删除数字之间的逗号。
    raw = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", raw)
    raw = normalize_math(raw)
    raw = _strip_trailing(raw)
    if not raw:
        raise ExpressionError("空答案")
    unit = None
    expr = raw
    m = re.match(r"^(.*\d)\s*([A-Za-z\u4e00-\u9fff]+)$", raw)
    if m:
        expr, unit = m.group(1).strip(), m.group(2)
    value = safe_eval(expr)
    return Quantity(value=value, unit=unit, expression=expr)


_FINAL_MARKER_RE = re.compile(r"(?:最终答案|答案|答)\s*[:：]\s*([^\n]+)")
_IS_MARKER_RE = re.compile(r"是\s*[:：]\s*([^\n]+)")
_TRUNC_TAIL_RE = re.compile(r"(?:=|＋|\+|－|-|×|\*|/|\\|\(|（|：|:|，|、|\\times)\s*$")
_SUPERSCRIPT_RE = re.compile(r"[\u2070-\u209f\u00b2\u00b3\u00b9]")
_SCAN_QTY_RE = re.compile(
    r"(?P<expr>\d[\d,]*(?:\.\d+)?(?:[eE][+-]?\d+)?"
    r"(?:\s*(?:\*|×)\s*10\s*\^\s*\{?\d+\}?|\s*\^\s*\{?\d+\}?)?)"
    r"(?:\s*(?P<unit>个周期|周期|字节|KiB|MiB|GiB|KB|MB|GB|bytes|byte|比特|位|bit|bits|个|条|行|页|秒|亿))?",
    re.IGNORECASE,
)


def _quantity_equals(q: Quantity, qno: int, expected: float, output: str) -> tuple[bool, str]:
    kind = QUESTION_KINDS.get(qno, "number")
    unit_dim, factor = q.unit_info()
    close = lambda a, b: math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)

    if kind == "yi":
        if unit_dim == "yi":
            ok = close(q.value, expected)
            return ok, f"单位“亿”下数值 {q.value:g} 与期望 {expected:g} " + ("一致" if ok else "不一致")
        if unit_dim not in {"cycles", "none"}:
            return False, f"单位 {q.unit} 与周期数不符"
        if unit_dim == "cycles" or abs(q.value) >= 1e8:
            converted = q.value / 1e8
            ok = close(converted, expected)
            note = f"按 1 亿=10^8 换算：{q.value:g} 周期 = {converted:g} 亿周期，与期望 {expected:g} "
            return ok, note + ("一致" if ok else "不一致")
        ok = close(q.value, expected)
        return ok, f"数值 {q.value:g} 与期望 {expected:g} " + ("一致" if ok else "不一致")

    if kind in ("bytes", "kib"):
        expected_bytes = expected * (1024.0 if kind == "kib" else 1.0)
        if q.unit is None:
            ok = close(q.value, expected)
            return ok, (
                f"无显式单位，按题目单位{'KiB' if kind == 'kib' else '字节'}比较："
                f"{q.value:g} 与期望 {expected:g} " + ("一致" if ok else "不一致")
            )
        if unit_dim == "bytes":
            candidate_bytes = q.value * factor
            ok = close(candidate_bytes, expected_bytes)
            if factor == 1.0 and kind == "bytes":
                detail = f"单位“{q.unit}”下数值 {q.value:g} 与期望 {expected:g} "
            else:
                detail = (
                    f"换算为字节：{q.value:g} {q.unit} = {candidate_bytes:g} 字节，"
                    f"期望 {expected:g} {'KiB' if kind == 'kib' else '字节'} = {expected_bytes:g} 字节，"
                )
            return ok, detail + ("一致" if ok else "不一致")
        return False, f"单位“{q.unit}”与题目要求的字节量纲不一致，数值 {q.value:g} 不能直接判对"

    ok = close(q.value, expected)
    allowed = {
        2: {"位", "比特", "bit", "bits"}, 8: {"行", "个", "条"},
        10: {"周期", "个周期", "cpi"}, 16: {"倍"},
    }
    if qno in (12, 13, 15):
        allowed[qno] = allowed[2]
    if q.unit and q.unit.lower() not in allowed.get(qno, set()):
        return False, f"单位 {q.unit} 与题目要求不符"
    unit_note = f"（单位“{q.unit}”按数值比较）" if q.unit else ""
    return ok, f"数值 {q.value:g}{unit_note} 与期望 {expected:g} " + ("一致" if ok else "不一致")


def _check_chain(text: str) -> tuple[str | None, str]:
    """检查等号链是否自相矛盾；返回 (pending_reason, normalized_text)。"""
    norm = _strip_markup(text)
    norm = normalize_math(norm)
    if "=" not in norm:
        return None, norm
    parts = [part.strip() for part in norm.split("=")]
    if len(parts) < 2:
        return None, norm
    # 只检查连续的无单位纯数值等号段，避免把说明文字误当算式。
    quantities: list[Quantity | None] = []
    for part in parts:
        try:
            q = parse_quantity(part)
        except ExpressionError:
            quantities.append(None)
        else:
            quantities.append(q)
    # 取最后一段可解析后缀，并要求全部无单位。
    suffix: list[Quantity] = []
    for q in reversed(quantities):
        if q is None or q.unit is not None:
            break
        suffix.append(q)
    suffix.reverse()
    if len(suffix) >= 2:
        first = suffix[0].value
        for q in suffix[1:]:
            if not math.isclose(q.value, first, rel_tol=1e-9, abs_tol=1e-9):
                return (
                    "算式等号链前后不一致（"
                    + " / ".join(item.expression for item in suffix)
                    + "），疑似计算过程或解释截断",
                    norm,
                )
    return None, norm


def _pending(reason: str, evidence: str) -> dict:
    return {"verdict": "待复核", "evidence": evidence, "review_reason": reason}


def _decide(candidate: Quantity, qno: int, expected: float, output: str, rule: str) -> dict:
    ok, compare = _quantity_equals(candidate, qno, expected, output)
    verdict = "正确" if ok else "错误"
    return {
        "verdict": verdict,
        "evidence": f"{rule}：{compare}。",
        "review_reason": "",
    }


def evaluate_output(question_no: int, expected: float, output: str) -> dict:
    """对单条输出给出复评结论、判定依据与待复核原因。"""
    if not isinstance(output, str):
        return _pending("输出字段不是字符串", "规则 R0：数据字段异常，转人工复核。")
    text = output.strip()
    if not text:
        return _pending("输出为空，没有明确最终答案", "规则 P1：空输出无法判定。")

    clean = _strip_markup(text)
    norm = normalize_math(clean)

    if re.search(r"\d\s*(?:字节|位|行|个周期|[a-z]+)?\s*(?:或(?:者)?|\bor\b|还是|、)\s*[-+]?\d", norm, re.I):
        return _pending("出现多个候选答案", "未指定唯一结论，需人工判断。")

    # P1：明显截断的结尾（运算符、括号、冒号或悬空 LaTeX）。
    if _TRUNC_TAIL_RE.search(norm):
        return _pending("解释截断，末尾停在运算符或标点", "规则 P1：末尾截断，没有完整最终答案。")

    # 含上下标推导且没有落到纯数值答案：视为推导未完成/截断。
    if _SUPERSCRIPT_RE.search(clean):
        return _pending("解释截断或含上下标推导，未给出明确最终答案", "规则 P2：含上下标推导，无法安全解析并确认最终数值。")

    # 非空最后一行没有数字且无明确最终标记：疑似生成截断。
    nonempty_lines = [line.strip() for line in clean.splitlines() if line.strip()]
    if len(nonempty_lines) > 1 and not re.search(r"\d", nonempty_lines[-1]):
        if not _FINAL_MARKER_RE.search(clean) and "答：" not in clean and "答:" not in clean:
            return _pending("解释截断，末尾没有明确数值答案", "规则 P3：最后一行不含数值，疑似输出截断。")

    # R5：明确最终答案标记（取最后一次）。
    markers = _FINAL_MARKER_RE.findall(clean)
    if markers:
        last = markers[-1].strip()
        # 标记后若带句号，取第一个完整短句。
        last = re.split(r"[。；;]", last)[0].strip()
        try:
            q = parse_quantity(last)
        except ExpressionError:
            return _pending("最终答案标记后的内容无法解析为明确数值", f"规则 P5：标记后的片段 {last!r} 无法解析。")
        return _decide(q, question_no, expected, output, "规则 R5（明确最终答案标记）")

    # 无“答/答案”标记时，单独处理“是：”后的总结。
    is_markers = _IS_MARKER_RE.findall(clean)
    if is_markers and "\n" not in clean:
        last = re.split(r"[。；;]", is_markers[-1].strip())[0].strip()
        try:
            q = parse_quantity(last)
        except ExpressionError:
            return _pending("“是：”后的内容无法解析为明确数值", f"规则 P5：片段 {last!r} 无法解析。")
        if re.fullmatch(r"[0-9.\-+*/^()\s]+", last):
            # 0000 这类纯数字仍可直接比较。
            return _decide(q, question_no, expected, output, "规则 R5（总结标记“是：”）")

    # P4：首行裸数字 + 后续解析给出不同数字 → 冲突。
    if "\n" in clean:
        lines = [line.strip() for line in clean.splitlines() if line.strip()]
        if len(lines) >= 2:
            try:
                first_q = parse_quantity(lines[0])
            except ExpressionError:
                first_q = None
            if first_q is not None and first_q.unit is None:
                rest = "\n".join(lines[1:])
                found = [
                    parse_quantity(m.group(0))
                    for m in _SCAN_QTY_RE.finditer(normalize_math(rest))
                ]
                if any(not math.isclose(q.value, first_q.value, rel_tol=1e-9, abs_tol=1e-9) for q in found):
                    return _pending(
                        f"多个冲突数字：首行 {first_q.value:g} 与后续说明 "
                        + "、".join(f"{q.value:g}" for q in found)
                        + " 不一致",
                        "规则 P4：首行答案与解析中的数字冲突，转人工复核。",
                    )

    # R4/R6：句子含“等于”时取最后一次“等于”后的数量，并检查前文等式是否冲突。
    if "等于" in norm:
        rhs = norm.rsplit("等于", 1)[1]
        try:
            q = parse_quantity(rhs)
        except ExpressionError:
            return _pending("“等于”后的内容不是明确数值", f"规则 P6：片段 {rhs!r} 无法解析。")
        # 检查前面的简单等式是否给出不同结果（如 2^10 = 1024 ... 等于 102）。
        earlier_values: list[float] = []
        for left, right in re.findall(r"([0-9.\s+\-*/^()]+)=([0-9.\s+\-*/^()]+)", norm.rsplit("等于", 1)[0]):
            try:
                lv, rv = safe_eval(left), safe_eval(right)
            except ExpressionError:
                continue
            if math.isclose(lv, rv, rel_tol=1e-9, abs_tol=1e-9):
                earlier_values.append(rv)
        if earlier_values and not any(
            math.isclose(q.value, val, rel_tol=1e-9, abs_tol=1e-9) for val in earlier_values
        ):
            return _pending(
                f"多个冲突数字：前文等式结果为 {earlier_values[-1]:g}，末尾“等于”后为 {q.value:g}，疑似截断",
                "规则 P6：前文等式与最终“等于”结果冲突，转人工复核。",
            )
        return _decide(q, question_no, expected, output, "规则 R6（句子陈述“等于”）")

    # R6：等号链/等式句子。
    pending_reason, chain_norm = _check_chain(text)
    if pending_reason:
        return _pending(pending_reason, "规则 P6：等号链不一致，转人工复核。")
    if "=" in chain_norm:
        rhs = chain_norm.rsplit("=", 1)[1].strip()
        try:
            q = parse_quantity(rhs)
        except ExpressionError:
            return _pending("等式右侧不是明确数值", f"规则 P6：右侧片段 {rhs!r} 无法解析。")
        return _decide(q, question_no, expected, output, "规则 R6（等式右侧最终值）")

    # R1-R4：整段就是单个数量（纯数字、末尾标点、单位或白名单幂式）。
    try:
        q = parse_quantity(clean)
    except ExpressionError:
        q = None
    if q is not None:
        has_operator = bool(re.search(r"[\^*]", q.expression))
        has_unit = q.unit is not None
        if has_operator:
            rule = "规则 R4（白名单等价式）"
        elif has_unit:
            rule = "规则 R3（明确单位形式）"
        else:
            rule = "规则 R1（纯数值，忽略末尾标点）"
        return _decide(q, question_no, expected, output, rule)

    # R6：句子中最后一个带单位的数量（如“... 32 字节”“... 1位”“... 2 * 10^9 个周期”）。
    scan_text = normalize_math(clean)
    matches = list(_SCAN_QTY_RE.finditer(scan_text))
    if matches:
        last_match = matches[-1]
        try:
            q = parse_quantity(last_match.group(0))
            return _decide(q, question_no, expected, output, "规则 R6（句中最后一个明确数量）")
        except ExpressionError:
            pass

    return _pending("没有明确最终答案", "规则 P7：无法从输出中定位唯一明确的最终数值。")


# ---------------------------------------------------------------------------
# 数据读取、批量复评与归档
# ---------------------------------------------------------------------------


def _load_quiz(path: Path, source: str) -> list[dict]:
    if not path.is_file():
        raise QualityDataError(f"缺少问答文件：{source}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise QualityDataError(f"无法解析问答文件 {source}：{exc}") from exc
    if not isinstance(data, list) or len(data) != len(QUESTIONS):
        raise QualityDataError(f"{source} 应包含 {len(QUESTIONS)} 条记录")
    checked: list[dict] = []
    for idx, (item, (question, expected)) in enumerate(zip(data, QUESTIONS), start=1):
        if not isinstance(item, dict):
            raise QualityDataError(f"{source} 第 {idx} 条不是对象")
        for key in ("question", "expected", "output", "correct"):
            if key not in item:
                raise QualityDataError(f"{source} 第 {idx} 条缺少字段 {key}")
        if item["question"] != question or float(item["expected"]) != float(expected):
            raise QualityDataError(f"{source} 第 {idx} 条题目或期望答案与冻结题集不一致")
        if not isinstance(item["output"], str):
            raise QualityDataError(f"{source} 第 {idx} 条 output 不是字符串")
        if type(item["correct"]) is not bool:
            raise QualityDataError(f"{source} 第 {idx} 条 correct 不是布尔值")
        strict = bool(re.fullmatch(r"-?\d+(?:\.\d+)?", item["output"].strip())) and float(
            item["output"].strip()
        ) == float(expected)
        if strict != item["correct"]:
            raise QualityDataError(f"{source} 第 {idx} 条严格判定与原 correct 不一致")
        checked.append(item)
    return checked


def collect_source_specs() -> list[dict]:
    """返回 11 个问答文件及对应元数据。"""
    specs: list[dict] = []
    for precision in QUANT_PRECISIONS:
        specs.append(
            {
                "path": f"{QUANT_DIR}/{precision}-quiz.json",
                "group": "quant",
                "模型": "Qwen3-1.7B",
                "精度": precision,
                "提示版本": "example",
            }
        )
    for size in SCALE_SIZES:
        specs.append(
            {
                "path": f"{SCALE_DIR}/{size}-quiz.json",
                "group": "scale",
                "模型": f"Qwen3-{size}",
                "精度": "Q4_K_M",
                "提示版本": "example",
            }
        )
    for size in SCALE_SIZES:
        specs.append(
            {
                "path": f"{SCALE_DIR}/no-example/{size}-quiz.json",
                "group": "scale",
                "模型": f"Qwen3-{size}",
                "精度": "Q4_K_M",
                "提示版本": "no-example",
            }
        )
    return specs


def review_dataset(data_root: Path | str, *, code_commit: str = "") -> list[dict]:
    root = Path(data_root)
    records: list[dict] = []
    for spec in collect_source_specs():
        source = spec["path"]
        quiz = _load_quiz(root / source, source)
        for qno, item in enumerate(quiz, start=1):
            decision = evaluate_output(qno, float(item["expected"]), item["output"])
            records.append(
                {
                    "question": item["question"],
                    "expected": item["expected"],
                    "output": item["output"],
                    "correct": item["correct"],
                    "source": source,
                    "模型": spec["模型"],
                    "精度": spec["精度"],
                    "提示版本": spec["提示版本"],
                    "题号": qno,
                    "严格判定": item["correct"],
                    "复评判定": decision["verdict"],
                    "判定依据": decision["evidence"],
                    "待复核原因": decision["review_reason"],
                }
            )
    if len(records) != 176:
        raise QualityDataError(f"复评记录应为 176 条，实际 {len(records)} 条")
    return records


def _stats(records: list[dict]) -> dict:
    n = len(records)
    strict = sum(1 for r in records if r["严格判定"])
    correct = sum(1 for r in records if r["复评判定"] == "正确")
    pending = sum(1 for r in records if r["复评判定"] == "待复核")
    wrong = sum(1 for r in records if r["复评判定"] == "错误")
    return {
        "n": n,
        "strict": strict,
        "correct": correct,
        "pending": pending,
        "wrong": wrong,
        "strict_rate": strict / n if n else 0.0,
        "review_rate": correct / n if n else 0.0,
    }


def _fmt_rate(value: float) -> str:
    return f"{value * 100:.1f}%"


def final_counts(records, manual_rows):
    stats = _stats(records)
    passed = failed = 0
    for row in manual_rows:
        if row["复核状态"] != "已复核":
            continue
        verdict = row["人工复核结论"]
        if not row["复核人"].strip() or verdict not in ("通过", "正确", "不通过", "错误"):
            raise QualityDataError("已复核记录需填写复核人和有效结论")
        if verdict in ("通过", "正确"):
            passed += 1
        else:
            failed += 1
    return dict(reviewed=passed + failed, correct=stats["correct"] + passed,
                wrong=stats["wrong"] + failed, pending=stats["pending"] - passed - failed)


def build_summary(records: list[dict], code_commit: str = "", manual_rows=()) -> str:
    final = final_counts(records, manual_rows)
    lines = [
        "# 数字问答复评汇总",
        "",
        f"- 代码提交：`{code_commit or '未标注'}`",
        "- 原始答案只读；复评结果追加字段并单独归档，不覆盖 `data/` 下任何原文件。",
        "- 严格判定＝原始 `correct`（仅接受纯数字字符串）；复评判定分为“正确 / 错误 / 待复核”。"
        " 分组统计保留自动初评，人工结论计入下方汇总。",
        "- 数据来源：实验一 `quant-20261220-194812` 五份 `*-quiz.json`（80 条）；"
        "实验六 `scale-20261220-204428` 根目录与 `no-example/` 六份 `*-quiz.json`（96 条）。两组模型来源与提示分别汇总。",
        "",
        "## 合并人工复核后的统计",
        "",
        f"已复核 {final['reviewed']} 条。通过 {final['correct']} 条，不通过 {final['wrong']} 条，"
        f"待复核 {final['pending']} 条，共 {len(records)} 条。"
        f"通过率 {final['correct'] / max(len(records), 1):.2%}。",
        "",
        "## 自动初评分组统计",
        "",
        "|分组|模型|精度|提示|严格通过|严格通过率|复评通过|复评通过率|待复核|错误|分母|",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def add_row(label: str, model: str, precision: str, prompt: str, subset: list[dict]) -> None:
        s = _stats(subset)
        lines.append(
            f"|{label}|{model}|{precision}|{prompt}|{s['strict']}|{_fmt_rate(s['strict_rate'])}|"
            f"{s['correct']}|{_fmt_rate(s['review_rate'])}|{s['pending']}|{s['wrong']}|{s['n']}|"
        )

    # 实验一：按精度。
    for precision in QUANT_PRECISIONS:
        subset = [r for r in records if r["source"] == f"{QUANT_DIR}/{precision}-quiz.json"]
        add_row("实验一量化组", "Qwen3-1.7B", precision, "example", subset)
    quant_all = [r for r in records if r["source"].startswith(QUANT_DIR + "/")]
    add_row("实验一合计", "Qwen3-1.7B", "五种精度", "example", quant_all)

    # 实验六：按模型与提示。
    for size in SCALE_SIZES:
        for prompt, prefix in (("example", ""), ("no-example", "no-example/")):
            src = f"{SCALE_DIR}/{prefix}{size}-quiz.json"
            subset = [r for r in records if r["source"] == src]
            add_row("实验六规模组", f"Qwen3-{size}", "Q4_K_M", prompt, subset)
    scale_all = [r for r in records if r["source"].startswith(SCALE_DIR + "/")]
    add_row("实验六合计", "三种规模", "Q4_K_M", "两种提示", scale_all)
    add_row("合计", "两组", "全部", "全部", records)

    lines += ["", "## 0.6B 在含示例时连续输出 3 的情况", ""]
    example_06 = [r for r in records if r["source"] == f"{SCALE_DIR}/0.6B-quiz.json"]
    noex_06 = [r for r in records if r["source"] == f"{SCALE_DIR}/no-example/0.6B-quiz.json"]
    s_ex = _stats(example_06)
    s_no = _stats(noex_06)
    constant_3 = [r for r in example_06 if r["output"].strip() == "3"]
    unique_ex = len({r["output"].strip() for r in example_06})
    unique_no = len({r["output"].strip() for r in noex_06})
    correct_positions = [r["题号"] for r in example_06 if r["复评判定"] == "正确"]
    lines += [
        "|提示|输出为“3”的题数|不同输出文本数|严格通过|复评通过|待复核|错误|分母|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"|example|{len(constant_3)}|{unique_ex}|{s_ex['strict']}|{s_ex['correct']}|{s_ex['pending']}|{s_ex['wrong']}|{s_ex['n']}|",
        f"|no-example|{sum(1 for r in noex_06 if r['output'].strip() == '3')}|{unique_no}|{s_no['strict']}|{s_no['correct']}|{s_no['pending']}|{s_no['wrong']}|{s_no['n']}|",
        "",
        f"- 含示例时 16/16 题输出均为“3”（连续输出 3），其中仅第 {'、'.join(map(str, correct_positions))} 题的期望值恰好是 3，"
        f"因此严格通过与复评通过都为 {s_ex['correct']}/16。这说明模型塌缩到单一高频答案，"
        "不能把这两题计为具备答题能力，也不能据 2/16 推断模型会做对应知识点。",
        f"- 移除示例后输出不再全为“3”（不同文本 {unique_no} 种），但复评通过 {s_no['correct']}/16、待复核 {s_no['pending']}/16；"
        "说明示例显著改变了 0.6B 的输出形态，两组差异不能只归因于知识能力。",
        "- 原始严格规则把附带单位或解释的回答计错；复评只对明确、无歧义的最终数值做单位/标点/白名单等价判断，"
        "对截断或冲突样本保留待复核。",
        "",
        "## 人工复核清单" if final["reviewed"] else "## 未复核项单列（待人工确认）",
        "",
        "以下保留自动转交原因，逐条人工结论见 [manual_review.csv](manual_review.csv)。",
        "",
        "|来源|模型|精度|提示|题号|输出（截取）|期望|待复核原因|",
        "|---|---|---|---|---:|---|---:|---|",
    ]
    for r in records:
        if r["复评判定"] != "待复核":
            continue
        out = r["output"].replace("\n", "⏎").replace("\\", "&#92;").replace("|", "&#124;")
        if len(out) > 90:
            out = out[:87] + "..."
        lines.append(
            f"|{r['source']}|{r['模型']}|{r['精度']}|{r['提示版本']}|{r['题号']}|{out}|{r['expected']}|{r['待复核原因']}|"
        )
    lines += [
        "",
        "复算时保留匹配项的人工结论、复核人和状态。"
        "不得把 AI 初评当作人工核验结论。",
        "",
        "## 规则与复算",
        "",
        "- 规则实现：`course-qwen/optimizer/quality.py`；单测覆盖正例、反例、截断、冲突与安全表达式边界。",
        "- 复算命令：`python -m optimizer.quality --data-root <DATA_ROOT> --out <OUT_DIR> --code-commit <SHORT_SHA>`。",
        "- 禁止 `eval`；表达式仅接受数字、`+ - * / ^`、括号、一元正负号以及有限的 LaTeX 形式，指数绝对值不超过 20。",
        "",
    ]
    return "\n".join(lines)


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})


def write_quality_artifacts(
    data_root: Path | str, out_dir: Path | str, *, code_commit: str = ""
) -> dict:
    records = review_dataset(data_root, code_commit=code_commit)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pending = [r for r in records if r["复评判定"] == "待复核"]
    manual_rows = [
        {
            **r,
            "人工复核结论": "",
            "复核人": "",
            "复核状态": "未复核",
        }
        for r in pending
    ]
    manual = out / "manual_review.csv"
    if manual.exists():
        def identity(row):
            # Git autocrlf can change embedded CSV newlines without changing the answer.
            return tuple(str(row[field]).replace("\r\n", "\n") for field in
                         ("source", "模型", "精度", "提示版本", "题号", "question", "expected", "output"))

        current = {identity(row): row for row in manual_rows}
        seen = set()
        with manual.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != list(MANUAL_COLUMNS):
                raise QualityDataError("人工复核表列名变化，请先备份并核对")
            for old in reader:
                key = identity(old)
                if key in seen or None in old or None in old.values():
                    raise QualityDataError("人工复核表存在重复或残缺记录，停止覆盖")
                seen.add(key)
                fields = ("人工复核结论", "复核人", "复核状态")
                if key in current:
                    current[key].update({field: old[field] for field in fields})
                elif old["人工复核结论"] or old["复核人"] or old["复核状态"] != "未复核":
                    raise QualityDataError("已填写记录与新待复核项不匹配，请先归档原表或更换输出目录")

    summary = build_summary(records, code_commit, manual_rows)
    (out / "quality_review.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _write_csv(out / "quality_review.csv", REVIEW_COLUMNS, records)
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile(dir=out, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        _write_csv(tmp, MANUAL_COLUMNS, manual_rows)
        tmp.replace(manual)
    finally:
        tmp.unlink(missing_ok=True)
    (out / "summary.md").write_text(summary, encoding="utf-8")
    stats = _stats(records)
    metadata = {
        "code_commit": code_commit,
        "records": len(records),
        "sources": len(collect_source_specs()),
        "strict_correct": stats["strict"],
        "review_correct": stats["correct"],
        "pending": stats["pending"],
        "wrong": stats["wrong"],
        "final": final_counts(records, manual_rows),
    }
    (out / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m optimizer.quality",
        description="实验一与实验六数字问答复评并归档（原始文件只读）",
    )
    parser.add_argument("--data-root", required=True, help="资料仓库 data/ 目录")
    parser.add_argument("--out", required=True, help="复评结果输出目录（analysis/optimizer/quality）")
    parser.add_argument("--code-commit", default="", help="核心仓库代码提交号")
    args = parser.parse_args(argv)
    try:
        meta = write_quality_artifacts(args.data_root, args.out, code_commit=args.code_commit)
    except (DataMissing, DataInvalid, OSError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1
    print(json.dumps({"ok": True, **meta}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
