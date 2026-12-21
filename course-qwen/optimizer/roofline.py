"""实验三 Qwen3-1.7B Q4_K_M 的 Roofline 建模与可重画 SVG 图表。

口径：
* 运算量只统计线性投影 + 注意力打分/加权；每个乘加计 2 FLOPs（FP32 口径）。
* 访存量分别统计权重读取、KV 写入、KV 读取（按因果长度累计的朴素上界）与层间隐状态读写粗估。
* pp256 批量处理时权重只读一次（256 token 复用）；tg64 逐词生成时每 token 重读全部有效权重。
* 算力默认取标称值，带宽可由实测样本计算；CPU FP32 峰值缺少可靠值时只画带宽边界并标注缺口。
* 输出：模型输入表、峰值输入表、阶段运算量/访存量表、结果表、JSON、SVG 图与 summary.md。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from statistics import median
from pathlib import Path

from .dataset import DataInvalid, DataMissing

BACKENDS_DIR = "backends-20261220-200541"
BACKENDS_RELATIVE = f"{BACKENDS_DIR}/runs.csv"
MANIFEST_RELATIVE = "quant-20261220-194812/manifest.json"

# Qwen/Qwen3-1.7B config.json @ 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e（Apache-2.0）
MODEL = {
    "name": "Qwen3-1.7B",
    "layers": 28,
    "hidden": 2048,
    "intermediate": 6144,
    "heads": 16,
    "kv_heads": 8,
    "head_dim": 128,
    "vocab": 151936,
    "tie_word_embeddings": True,
}
PROMPT_TOKENS = 256
GEN_TOKENS = 64
THREADS = 8
KV_BYTES = 2          # F16 KV cache
ACT_BYTES = 2         # F16 层间激活粗估
WEIGHT_QUANT = "Q4_K_M"

# 标称峰值（不是实测值；不得改写成实测）。
DEFAULT_GPU_FLOPS_TFLOPS = 14.56   # 3072 CUDA cores × 2 FLOP/cycle × 2.37 GHz
DEFAULT_GPU_BW_GBPS = 256.0        # 128-bit GDDR6 @ 16 Gbps
DEFAULT_CPU_BW_GBPS = 83.2         # 假设 DDR5-5200 双通道理论值，待确认/实测


def load_backend_throughput(data_root: Path | str) -> dict[str, dict[str, float]]:
    """读取实验三 runs.csv，按后端计算 pp256 / tg64 三轮均值。"""
    path = Path(data_root) / BACKENDS_DIR / "runs.csv"
    if not path.is_file():
        raise DataMissing(f"缺少后端对比数据文件：{BACKENDS_RELATIVE}")
    try:
        text = path.read_bytes().decode("utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise DataInvalid(f"无法读取 {BACKENDS_RELATIVE}：{exc}") from exc
    reader = csv.DictReader(text.splitlines())
    required = {"round", "backend", "pp256", "tg64"}
    if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
        raise DataInvalid(f"{BACKENDS_RELATIVE} 缺少必要列 {sorted(required)}")
    groups: dict[str, list[tuple[int, float, float]]] = {}
    seen: set[tuple[str, int]] = set()
    for row in reader:
        if not row or not row.get("backend"):
            continue
        backend = row["backend"].strip()
        if backend not in ("cpu", "vulkan", "cuda"):
            raise DataInvalid(f"未知后端 {backend!r}")
        try:
            rnd = int(row["round"])
            pp = float(row["pp256"])
            tg = float(row["tg64"])
        except (TypeError, ValueError) as exc:
            raise DataInvalid(f"{BACKENDS_RELATIVE} 数值无法解析") from exc
        if not (math.isfinite(pp) and math.isfinite(tg) and pp > 0 and tg > 0):
            raise DataInvalid("后端吞吐必须为有限正数")
        if (backend, rnd) in seen:
            raise DataInvalid(f"重复记录 {backend} 第 {rnd} 轮")
        seen.add((backend, rnd))
        groups.setdefault(backend, []).append((rnd, pp, tg))
    expected = {"cpu", "vulkan", "cuda"}
    if set(groups) != expected:
        raise DataInvalid(f"后端应包含 {sorted(expected)}，实际 {sorted(groups)}")
    result: dict[str, dict[str, float]] = {}
    for backend, rows in groups.items():
        if sorted(r for r, _, _ in rows) != [1, 2, 3]:
            raise DataInvalid(f"{backend} 应有第 1、2、3 轮记录")
        result[backend] = {
            "pp256": sum(pp for _, pp, _ in rows) / len(rows),
            "tg64": sum(tg for _, _, tg in rows) / len(rows),
            "rounds": len(rows),
        }
    return result


def load_weight_bytes(data_root: Path | str) -> int:
    path = Path(data_root) / MANIFEST_RELATIVE
    if not path.is_file():
        raise DataMissing(f"缺少权重清单：{MANIFEST_RELATIVE}")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        size = int(manifest[WEIGHT_QUANT]["bytes"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise DataInvalid(f"无法从 manifest.json 取得 {WEIGHT_QUANT} 字节数：{exc}") from exc
    if size <= 0:
        raise DataInvalid("权重字节数必须为正")
    return size


def phase_models(weight_bytes: int) -> dict[str, dict[str, float | int]]:
    """估算 pp256 与 tg64 的运算量、访存量与算术强度。"""
    L = MODEL["layers"]
    d = MODEL["hidden"]
    f = MODEL["intermediate"]
    kv_dim = MODEL["kv_heads"] * MODEL["head_dim"]
    kv_token_layer = 2 * kv_dim * KV_BYTES  # K 和 V 各一份，F16
    kv_token_all_layers = kv_token_layer * L

    attn_params_layer = 2 * d * d + 2 * d * kv_dim  # q,o 为 d×d；k,v 为 d×kv_dim
    mlp_params_layer = 3 * d * f                      # gate, up, down
    params_layer = attn_params_layer + mlp_params_layer
    lm_head_params = d * MODEL["vocab"]               # tie_word_embeddings：复用嵌入矩阵，不重复读入
    params_per_token = L * params_layer + lm_head_params
    linear_flops_per_token = 2 * params_per_token

    # pp256：256 个输入 token 批量处理，权重只读一次。
    S = PROMPT_TOKENS
    prompt_linear = linear_flops_per_token * S
    prompt_attn = 4 * S * S * d * L  # 每层 QK^T + AV 各 2*S^2*d，完整 S×S 上界（未按因果掩码折半）
    prompt_weights = weight_bytes
    prompt_kv_write = S * kv_token_all_layers
    prompt_kv_read = (S * (S + 1) // 2) * kv_token_layer * L  # 每个查询位置读其之前全部 K/V
    prompt_act = 2 * S * d * ACT_BYTES * L  # 层间隐状态写+读粗估

    # tg64：逐词生成 64 个 token；第 k 步上下文长度为 k（k=0..63）。
    G = GEN_TOKENS
    decode_linear = linear_flops_per_token * G
    context_sum = G * (G - 1) // 2
    decode_attn = 4 * d * L * context_sum
    decode_weights = weight_bytes * G
    decode_kv_write = G * kv_token_all_layers
    decode_kv_read = context_sum * kv_token_all_layers
    decode_act = G * L * 2 * d * ACT_BYTES

    def pack(tokens, linear, attn, weights, kv_w, kv_r, act, weight_reads):
        total_flops = linear + attn
        total_bytes = weights + kv_w + kv_r + act
        return {
            "tokens": tokens,
            "weight_reads": weight_reads,
            "params_per_layer": params_layer,
            "linear_flops_per_token": linear_flops_per_token,
            "linear_flops": linear,
            "attention_flops": attn,
            "total_flops": total_flops,
            "flops_per_token": total_flops / tokens,
            "weights_bytes": weights,
            "kv_write_bytes": kv_w,
            "kv_read_bytes": kv_r,
            "activation_bytes": act,
            "kv_bytes_per_token_all_layers": kv_token_all_layers,
            "total_bytes": total_bytes,
            "bytes_per_token": total_bytes / tokens,
            "arithmetic_intensity": total_flops / total_bytes,
        }

    return {
        "pp256": pack(S, prompt_linear, prompt_attn, prompt_weights,
                      prompt_kv_write, prompt_kv_read, prompt_act, 1),
        "tg64": pack(G, decode_linear, decode_attn, decode_weights,
                     decode_kv_write, decode_kv_read, decode_act, G),
    }


def _write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})


def _fmt_num(value) -> str:
    if value is None:
        return ""
    if isinstance(value, int):
        return str(value)
    return f"{value:.6g}"


def _svg_escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _roofline_svg(
    phase_data: dict[str, dict],
    results: list[dict],
    gpu_flops: float | None,
    gpu_bw: float,
) -> str:
    W, H = 880, 580
    left, right, top, bottom = 92, 540, 66, 500
    x_min_exp, x_max_exp = -1.0, 3.0
    y_min_exp, y_max_exp = 10.0, 13.7

    def xs(ai: float) -> float:
        e = math.log10(ai)
        return left + (e - x_min_exp) / (x_max_exp - x_min_exp) * (right - left)

    def ys(flops: float) -> float:
        e = math.log10(flops)
        return bottom - (e - y_min_exp) / (y_max_exp - y_min_exp) * (bottom - top)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="Arial, Microsoft YaHei, sans-serif" font-size="13" fill="#1f2937">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="46" y="34" font-size="20" font-weight="bold">RTX 4060 Laptop Roofline · Qwen3-1.7B Q4_K_M</text>',
        '<text x="46" y="54" font-size="12" fill="#4b5563">输入参数来源见 peak_inputs.csv。观测点为实验三吞吐 × 估算运算量。</text>',
    ]
    # 网格与刻度
    for exp in range(int(x_min_exp), int(x_max_exp) + 1):
        x = xs(10 ** exp)
        parts.append(f'<path d="M{x:.1f} {top} V{bottom}" stroke="#e5e7eb" stroke-width="1"/>')
        label = { -1: "0.1", 0: "1", 1: "10", 2: "100", 3: "1000" }[exp]
        parts.append(f'<text x="{x:.1f}" y="{bottom + 20}" text-anchor="middle" font-size="12">{label}</text>')
    for exp in range(10, 14):
        y = ys(10 ** exp)
        parts.append(f'<path d="M{left} {y:.1f} H{right}" stroke="#e5e7eb" stroke-width="1"/>')
        label = {10: "10 G", 11: "100 G", 12: "1 T", 13: "10 T"}[exp]
        parts.append(f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" font-size="12">{label}</text>')
    parts.append(f'<path d="M{left} {top} V{bottom} H{right}" fill="none" stroke="#374151" stroke-width="1.5"/>')
    parts.append(f'<text x="{(left + right) / 2}" y="{H - 18}" text-anchor="middle" font-size="13">算术强度 I（估算 FLOP/Byte，对数轴）</text>')
    parts.append(f'<text x="18" y="{(top + bottom) / 2}" text-anchor="middle" font-size="13" transform="rotate(-90 18 {(top + bottom) / 2})">有效算力（估算 FLOP/s，对数轴）</text>')

    # 带宽斜线
    if gpu_flops:
        ridge = gpu_flops / gpu_bw
        x1 = xs(10 ** x_min_exp)
        y1 = ys(gpu_bw * 10 ** x_min_exp)
        x2 = xs(ridge)
        y2 = ys(gpu_flops)
        parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#9b2c2c" stroke-width="2.5"/>')
        parts.append(f'<line x1="{x2:.1f}" y1="{y2:.1f}" x2="{right}" y2="{y2:.1f}" stroke="#9b2c2c" stroke-width="2.5"/>')
        parts.append(f'<line x1="{x2:.1f}" y1="{top}" x2="{x2:.1f}" y2="{bottom}" stroke="#9b2c2c" stroke-width="1.2" stroke-dasharray="5 5"/>')
        parts.append(f'<text x="{x2 + 6:.1f}" y="{top + 16}" font-size="11" fill="#9b2c2c">拐点 {ridge:.1f} FLOP/B</text>')
        parts.append(f'<text x="{x1 + 8:.1f}" y="{y1 - 10:.1f}" font-size="12" fill="#9b2c2c">带宽上界 B×I（B={gpu_bw / 1e9:g} GB/s）</text>')
        parts.append(f'<text x="{right - 8}" y="{y2 - 8:.1f}" text-anchor="end" font-size="12" fill="#9b2c2c">FP32 峰值 {gpu_flops / 1e12:g} TFLOP/s</text>')
    else:
        parts.append('<text x="300" y="120" fill="#9b2c2c">GPU 算力峰值缺口，仅画带宽边界</text>')

    # 数据点
    colors = {"cuda": "#1d4ed8", "vulkan": "#0f766e", "cpu": "#b45309"}
    shapes = {"cuda": "circle", "vulkan": "rect", "cpu": "diamond"}
    offsets = {
        ("cuda", "pp256"): (-58, -14),
        ("cuda", "tg64"): (10, -16),
        ("vulkan", "pp256"): (-62, 20),
        ("vulkan", "tg64"): (10, 18),
    }
    for row in results:
        backend = row["backend"]
        if backend == "cpu":
            continue
        phase = row["phase"]
        flops = row["achieved_flops"]
        ai = row["arithmetic_intensity"]
        if flops <= 0:
            continue
        x, y = xs(ai), ys(flops)
        color = colors[backend]
        if shapes[backend] == "circle":
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{color}" stroke="#fff" stroke-width="1.5"/>')
        else:
            parts.append(f'<rect x="{x - 5.5:.1f}" y="{y - 5.5:.1f}" width="11" height="11" fill="{color}" stroke="#fff" stroke-width="1.5"/>')
        dx, dy = offsets.get((backend, phase), (-10, -12))
        alias = {"prompt": "pp256", "decode": "tg64"}[row["phase_label"]]
        text = f'{backend.upper()} {alias} · {flops / 1e12:.2f} TFLOP/s'
        parts.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" font-size="11.5" fill="{color}">{_svg_escape(text)}</text>')

    # 图例
    lx, ly = 650, 90
    parts.append(f'<rect x="{lx - 8}" y="{ly - 20}" width="205" height="112" rx="6" fill="#f9fafb" stroke="#e5e7eb"/>')
    parts.append(f'<line x1="{lx}" y1="{ly}" x2="{lx + 30}" y2="{ly}" stroke="#9b2c2c" stroke-width="2.5"/><text x="{lx + 38}" y="{ly + 4}" font-size="12">模型上界</text>')
    parts.append(f'<circle cx="{lx + 10}" cy="{ly + 28}" r="5" fill="#1d4ed8"/><text x="{lx + 38}" y="{ly + 32}" font-size="12">CUDA 观测点</text>')
    parts.append(f'<rect x="{lx + 5}" y="{ly + 45}" width="10" height="10" fill="#0f766e"/><text x="{lx + 38}" y="{ly + 54}" font-size="12">Vulkan 观测点</text>')
    parts.append(f'<text x="{lx}" y="{ly + 78}" font-size="11" fill="#4b5563">CPU 上界另见</text>')
    parts.append(f'<text x="{lx}" y="{ly + 92}" font-size="11" fill="#4b5563">bandwidth_boundary.svg</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def _boundary_svg(results: list[dict], phase_data: dict[str, dict]) -> str:
    W, H = 880, 560
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="Arial, Microsoft YaHei, sans-serif" font-size="13" fill="#1f2937">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="42" y="32" font-size="20" font-weight="bold">带宽/算力上界与观测吞吐（tokens/s，对数轴）</text>',
        '<text x="42" y="52" font-size="12" fill="#4b5563">GPU 线为 min(P_peak, B×I) 模型输入上界；CPU 未提供峰值时仅用带宽边界</text>',
    ]
    panels = [("pp256", 78), ("tg64", 318)]
    colors = {"cpu": "#b45309", "vulkan": "#0f766e", "cuda": "#1d4ed8"}
    for phase, top in panels:
        left, right = 170, 835
        x_min, x_max = 1.0, 4.0  # log10 1 .. 10000 tokens/s
        def xs(val: float) -> float:
            return left + (math.log10(max(val, 1e-9)) - x_min) / (x_max - x_min) * (right - left)
        title = "pp256（输入处理，256 token）" if phase == "pp256" else "tg64（逐词生成，64 token）"
        parts.append(f'<text x="42" y="{top}" font-size="15" font-weight="bold">{title}</text>')
        for exp in range(1, 5):
            x = xs(10 ** exp)
            parts.append(f'<path d="M{x:.1f} {top + 10} V{top + 178}" stroke="#e5e7eb"/>')
            parts.append(f'<text x="{x:.1f}" y="{top + 196}" text-anchor="middle" font-size="11">{10 ** exp:g}</text>')
        rows = [r for r in results if r["phase"] == phase]
        # 上界参考线
        gpu_ceiling = next(r["roofline_ceiling_tokens_s"] for r in rows if r["backend"] == "cuda")
        cpu_bw = next(r["bandwidth_bound_tokens_s"] for r in rows if r["backend"] == "cpu")
        for value, label, color, dash, ly in (
            (gpu_ceiling, f"GPU 上界 {gpu_ceiling:.1f}", "#9b2c2c", "6 4", top + 22),
            (cpu_bw, f"CPU 带宽边界 {cpu_bw:.1f}", "#6b7280", "2 4", top + 170),
        ):
            x = xs(value)
            parts.append(f'<line x1="{x:.1f}" y1="{top + 10}" x2="{x:.1f}" y2="{top + 178}" stroke="{color}" stroke-width="1.6" stroke-dasharray="{dash}"/>')
            if x > right - 150:
                parts.append(f'<text x="{x - 4:.1f}" y="{ly}" text-anchor="end" font-size="10.5" fill="{color}">{label}</text>')
            else:
                parts.append(f'<text x="{x + 4:.1f}" y="{ly}" font-size="10.5" fill="{color}">{label}</text>')
        # 观测条形
        y = top + 38
        for backend in ("cpu", "vulkan", "cuda"):
            row = next(r for r in rows if r["backend"] == backend)
            value = row["observed_tokens_s"]
            x0, x1 = float(left), xs(value)
            parts.append(f'<rect x="{x0:.1f}" y="{y}" width="{x1 - x0:.1f}" height="20" rx="3" fill="{colors[backend]}" opacity="0.86"/>')
            parts.append(f'<text x="{left - 12}" y="{y + 15}" text-anchor="end" font-size="12">{backend.upper()}</text>')
            parts.append(f'<text x="{min(x1 + 6, right - 30):.1f}" y="{y + 15}" font-size="11.5" fill="{colors[backend]}">{value:.1f}（{row["percent_of_ceiling"]:.1f}% 上界）</text>')
            y += 34
    parts.append('<text x="440" y="545" text-anchor="middle" font-size="12">观测吞吐为实验三三轮均值；上界由输入参数估算，百分比为观测吞吐与模型上界的比值</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def read_measurements(path):
    """Recompute all eight medians from the fixed measure_machine protocol."""
    data = json.loads(Path(path).read_text(encoding="utf8"))
    sizes = {"copy": 512, "write": 256, "read": 512, "vram_read": 256,
             "vram_copy": 512, "vram_write": 256, "pcie_h2d_pinned": 64, "pcie_d2h_pinned": 64}
    rows = {}
    try:
        if not data["cpu"]["ok"] or data["gpu"]["validation"] != "passed":
            raise ValueError("带宽校验未通过")
        for device in ("cpu", "gpu"):
            for sample in data[device]["results"]:
                name = sample["pattern"].split()[0]
                times = sample["timings_s"]
                count = sizes[name] << 20
                if (name in rows or sample["bytes_moved"] != count or len(times) != data["repeats"]
                        or len(times) < 3 or not all(math.isfinite(t) and t > 0 for t in times)):
                    raise ValueError(f"无效带宽样本 {name}")
                elapsed = median(times)
                rate = count / elapsed / 1e9
                if not math.isclose(rate, sample["bandwidth_gbps"], abs_tol=0.001):
                    raise ValueError(f"带宽与计时不一致 {name}")
                rows[name] = dict(
                    scope="CPU 主存" if device == "cpu" else ("PCIe" if name.startswith("pcie") else "GPU 显存"),
                    device=data[device]["device"], pattern=name,
                    working_set_mib=64 if name.startswith("pcie") else 256,
                    bytes_moved=count, bytes_moved_basis="2N" if sizes[name] == 512 else "N",
                    repeats=len(times), warmup=data["warmup"], measured_median_s=elapsed,
                    measured_bandwidth_gbps=round(rate, 3), status="实测",
                    method_or_command=data[device]["method"], environment=data["os"],
                    notes=f"{Path(path).name} / {data['before']['time']}")
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("原始计时格式无效") from exc
    if rows.keys() != sizes.keys():
        raise ValueError("缺少测试项")
    return rows


def build_roofline_outputs(
    data_root: Path | str,
    out_dir: Path | str,
    *,
    gpu_flops_tflops: float = DEFAULT_GPU_FLOPS_TFLOPS,
    gpu_bw_gbps: float = DEFAULT_GPU_BW_GBPS,
    cpu_bw_gbps: float = DEFAULT_CPU_BW_GBPS,
    cpu_flops_tflops: float = 0.0,
    measurements: Path | str | None = None,
    code_commit: str = "",
) -> dict:
    root = Path(data_root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    measured = read_measurements(measurements) if measurements else None
    if measured:
        gpu_bw_gbps = measured["vram_read"]["measured_bandwidth_gbps"]
        cpu_bw_gbps = measured["read"]["measured_bandwidth_gbps"]
    if not all(math.isfinite(x) and x > 0 for x in (gpu_bw_gbps, cpu_bw_gbps, gpu_flops_tflops)) or not math.isfinite(cpu_flops_tflops) or cpu_flops_tflops < 0:
        raise ValueError("带宽与 GPU 算力必须为有限正数，CPU 算力可为零表示未知")
    weight_bytes = load_weight_bytes(root)
    observed = load_backend_throughput(root)
    phases = phase_models(weight_bytes)
    gpu_flops = gpu_flops_tflops * 1e12 if gpu_flops_tflops and gpu_flops_tflops > 0 else None
    cpu_flops = cpu_flops_tflops * 1e12 if cpu_flops_tflops and cpu_flops_tflops > 0 else None
    custom = "自定义模型参数，未经实测核验"
    gpu_status = "标称值，非实测" if gpu_flops_tflops == DEFAULT_GPU_FLOPS_TFLOPS else custom
    gpu_bw_status = "标称值，非实测" if gpu_bw_gbps == DEFAULT_GPU_BW_GBPS else custom
    cpu_bw_status = "双通道 DDR5-5200 假设，非实测" if cpu_bw_gbps == DEFAULT_CPU_BW_GBPS else custom
    if measured:
        gpu_bw_status = cpu_bw_status = "实测读带宽（中位数）"
        cpu_source = Path(measurements).name + " / CPU memcmp"
        gpu_source = Path(measurements).name + " / CUDA vram_read"
        _write_csv(out / "bandwidth_measurements.csv", list(measured["read"]), list(measured.values()))
    cpu_status = custom if cpu_flops else "CPU 算力峰值缺口"
    cpu_ridge = cpu_flops / (cpu_bw_gbps * 1e9) if cpu_flops else None
    # 模型输入表
    model_rows = [
        ["模型", "模型名称", "model", MODEL["name"], "-", "实验三固定模型"],
        ["模型", "隐藏层数", "L", MODEL["layers"], "层", "Qwen/Qwen3-1.7B config.json @ 70d244c"],
        ["模型", "hidden_size", "d", MODEL["hidden"], "元素", "同上 config.json"],
        ["模型", "intermediate_size", "f", MODEL["intermediate"], "元素", "同上 config.json"],
        ["模型", "注意力头数", "H", MODEL["heads"], "个", "同上 config.json"],
        ["模型", "KV 头数", "H_kv", MODEL["kv_heads"], "个", "同上 config.json"],
        ["模型", "每头维度", "D", MODEL["head_dim"], "元素", "同上 config.json"],
        ["模型", "词表大小", "V", MODEL["vocab"], "词", "同上 config.json"],
        ["模型", "tie_word_embeddings", "tied", MODEL["tie_word_embeddings"], "-", "lm_head 与嵌入共享权重"],
        ["模型", "Q4_K_M 文件字节数", "W", weight_bytes, "字节", f"{MANIFEST_RELATIVE}（{weight_bytes / 2**20:.1f} MiB）"],
        ["运行", "CUDA/Vulkan 线程数", "t", THREADS, "线程", "实验三固定 8 线程"],
        ["运行", "pp256 输入 token 数", "S", PROMPT_TOKENS, "token", "实验三 llama-bench pp256"],
        ["运行", "tg64 生成 token 数", "G", GEN_TOKENS, "token", "实验三 llama-bench tg64"],
        ["运行", "KV cache 元素字节", "b_kv", KV_BYTES, "字节/元素", "F16（实验三默认）"],
        ["运行", "层间激活估算字节", "b_act", ACT_BYTES, "字节/元素", "F16 粗估，忽略 FFN 中间激活与算子融合"],
    ]
    _write_csv(out / "model_inputs.csv", ["类别", "参数", "符号", "数值", "单位", "来源与说明"], [dict(zip(["类别", "参数", "符号", "数值", "单位", "来源与说明"], r)) for r in model_rows])

    peak_rows = [
        {
            "device": "rtx4060_laptop",
            "used_by": "cuda;vulkan",
            "precision_basis": "FP32 FMA（2 FLOP/cycle/core）",
            "peak_flops_tflops": _fmt_num(gpu_flops_tflops),
            "peak_flops_status": gpu_status,
            "peak_flops_source": "3072 CUDA cores × 2 × 2.37 GHz = 14.56 TFLOP/s（NVIDIA 规格上限加速频率）" if gpu_status != custom else "调用者提供",
            "peak_bandwidth_gbps": _fmt_num(gpu_bw_gbps),
            "peak_bandwidth_status": gpu_bw_status,
            "peak_bandwidth_source": gpu_source if measured else ("128-bit GDDR6，256 GB/s 标称" if gpu_bw_status != custom else "调用者提供"),
            "ridge_point_flop_per_byte": _fmt_num((gpu_flops / (gpu_bw_gbps * 1e9)) if gpu_flops else ""),
            "note": "Q4_K_M 实际内核可能使用整数/张量指令；FP32 峰值只与本文 2×MAC 的 FLOP 口径配套，不等于内核可达峰值",
        },
        {
            "device": "ryzen7_7745hx",
            "used_by": "cpu",
            "precision_basis": "FP32" if cpu_flops else "FP32（峰值缺口）",
            "peak_flops_tflops": _fmt_num(cpu_flops_tflops) if cpu_flops else "",
            "peak_flops_status": cpu_status,
            "peak_flops_source": "未估计，不把猜测值写成峰值" if cpu_status != custom else "调用者提供",
            "peak_bandwidth_gbps": _fmt_num(cpu_bw_gbps),
            "peak_bandwidth_status": cpu_bw_status,
            "peak_bandwidth_source": cpu_source if measured else ("假设双通道 DDR5-5200：2×8×5200 MT/s ≈ 83.2 GB/s" if cpu_bw_status != custom else "调用者提供"),
            "ridge_point_flop_per_byte": _fmt_num(cpu_ridge) if cpu_ridge else "",
            "note": "按输入峰值建模" if cpu_flops else "仅计算带宽边界",
        },
    ]
    _write_csv(out / "peak_inputs.csv", list(peak_rows[0].keys()), peak_rows)

    phase_rows = []
    for phase in ("pp256", "tg64"):
        d = phases[phase]
        phase_rows.append({
            "phase": phase,
            "tokens": d["tokens"],
            "weight_reads": d["weight_reads"],
            "params_per_layer": d["params_per_layer"],
            "linear_flops_per_token": d["linear_flops_per_token"],
            "linear_flops": d["linear_flops"],
            "attention_flops": d["attention_flops"],
            "total_flops": d["total_flops"],
            "flops_per_token": round(d["flops_per_token"], 3),
            "weights_bytes": d["weights_bytes"],
            "kv_write_bytes": d["kv_write_bytes"],
            "kv_read_bytes": d["kv_read_bytes"],
            "activation_bytes": d["activation_bytes"],
            "total_bytes": d["total_bytes"],
            "bytes_per_token": round(d["bytes_per_token"], 3),
            "arithmetic_intensity": round(d["arithmetic_intensity"], 3),
        })
    phase_cols = list(phase_rows[0].keys())
    _write_csv(out / "phase_model.csv", phase_cols, phase_rows)

    results: list[dict] = []
    for backend in ("cpu", "vulkan", "cuda"):
        is_cpu = backend == "cpu"
        bw = (cpu_bw_gbps if is_cpu else gpu_bw_gbps) * 1e9
        pflops = cpu_flops if is_cpu else gpu_flops
        device_name = "Ryzen 7 7745HX (CPU)" if is_cpu else "RTX 4060 Laptop (GPU)"
        for phase, phase_label in (("pp256", "prompt"), ("tg64", "decode")):
            pdata = phases[phase]
            observed_tps = observed[backend][phase]
            flops_per_token = pdata["flops_per_token"]
            bytes_per_token = pdata["bytes_per_token"]
            bw_bound = bw / bytes_per_token
            compute_bound = (pflops / flops_per_token) if pflops else None
            ceiling = min(compute_bound, bw_bound) if compute_bound is not None else bw_bound
            if compute_bound is None:
                limiting = "带宽边界（算力峰值缺口）"
                peak_note = "CPU 算力峰值缺口；仅带宽边界，非完整 Roofline 上界"
            elif compute_bound <= bw_bound:
                limiting = "算力上界（Roofline）"
                peak_note = "模型输入峰值，非实测"
            else:
                limiting = "带宽上界（Roofline）"
                peak_note = cpu_bw_status if is_cpu else gpu_bw_status
            achieved_flops = observed_tps * flops_per_token
            achieved_bw = observed_tps * bytes_per_token
            results.append({
                "backend": backend,
                "device": device_name,
                "phase": phase,
                "phase_label": phase_label,
                "tokens": pdata["tokens"],
                "flops_total": pdata["total_flops"],
                "bytes_total": pdata["total_bytes"],
                "arithmetic_intensity": round(pdata["arithmetic_intensity"], 3),
                "flops_per_token": round(flops_per_token, 3),
                "bytes_per_token": round(bytes_per_token, 3),
                "peak_flops_tflops_nominal": round(pflops / 1e12, 4) if pflops else "",
                "peak_bandwidth_gbps_nominal": "" if measured else round(bw / 1e9, 3),
                "bandwidth_gbps_input": round(bw / 1e9, 3),
                "bandwidth_status": cpu_bw_status if is_cpu else gpu_bw_status,
                "compute_bound_tokens_s": round(compute_bound, 3) if compute_bound is not None else "",
                "bandwidth_bound_tokens_s": round(bw_bound, 3),
                "roofline_ceiling_tokens_s": round(ceiling, 3),
                "limiting_bound": limiting,
                "observed_tokens_s": round(observed_tps, 3),
                "achieved_flops": achieved_flops,
                "achieved_effective_flops_tflops": round(achieved_flops / 1e12, 4),
                "achieved_bandwidth_gbps": round(achieved_bw / 1e9, 3),
                "percent_of_ceiling": round(observed_tps / ceiling * 100.0, 2),
                "peak_status_note": peak_note,
            })
    result_cols = [k for k in results[0].keys() if k not in ("achieved_flops", "phase_label")]
    _write_csv(out / "roofline_results.csv", result_cols, results)

    model_json = {
        "version": 1,
        "code_commit": code_commit,
        "source_throughput": BACKENDS_RELATIVE,
        "source_weight": MANIFEST_RELATIVE,
        "weight_quant": WEIGHT_QUANT,
        "model": MODEL,
        "weight_bytes": weight_bytes,
        "phase_model": phases,
        "peaks": {
            "gpu": {"flops_tflops": gpu_flops_tflops, "bandwidth_gbps": gpu_bw_gbps,
                    "status": f"{gpu_status} / {gpu_bw_status}"},
            "cpu": {"flops_tflops": cpu_flops_tflops or None, "bandwidth_gbps": cpu_bw_gbps,
                    "status": f"{cpu_status} / {cpu_bw_status}"},
        },
        "results": results,
    }
    (out / "roofline_model.json").write_text(
        json.dumps(model_json, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out / "roofline_gpu.svg").write_text(_roofline_svg(phases, results, gpu_flops, gpu_bw_gbps * 1e9), encoding="utf-8")
    (out / "bandwidth_boundary.svg").write_text(_boundary_svg(results, phases), encoding="utf-8")

    pp = phases["pp256"]
    tg = phases["tg64"]
    lines = [
        "# Qwen3-1.7B Q4_K_M · Roofline 估算与带宽边界",
        "",
        f"- 代码提交：`{code_commit or '未标注'}`",
        f"- 只读数据源：`{BACKENDS_RELATIVE}`（实验三三轮吞吐）、`{MANIFEST_RELATIVE}`（Q4_K_M 文件字节数）。",
        ("- 主存和显存采用同机读带宽中位数。PCIe 单向结果独立列出，不代入设备本地访存项。"
         if measured else "- 带宽为标称或自定义输入，未关联原始计时。"),
        "",
        "## 运算量与访存量假设",
        "",
        f"- 模型配置：L={MODEL['layers']} 层，d={MODEL['hidden']}，f={MODEL['intermediate']}，"
        f"H={MODEL['heads']}，H_kv={MODEL['kv_heads']}，D={MODEL['head_dim']}，V={MODEL['vocab']}，"
        f"tie_word_embeddings={MODEL['tie_word_embeddings']}。权重文件 {weight_bytes:,} 字节（{weight_bytes / 2**20:.1f} MiB）。",
        f"- 每层线性权重参数：2·d² + 2·d·d_kv + 3·d·f = {pp['params_per_layer']:,}；"
        f"lm_head 复用嵌入矩阵 d·V = {MODEL['hidden'] * MODEL['vocab']:,}。"
        "pp256 按 lm_head 对全部 256 个 token 计算计入；若实现只为最后一个 token 计算 logits，"
        "总 FLOPs 约减少 17.8%，算术强度仍远高于拐点，受限区域判断不变。",
        f"- 每 token 有效线性参数：{pp['linear_flops_per_token'] // 2:,}；按乘加 2 FLOPs 计，"
        f"线性部分 {pp['linear_flops_per_token']:,} FLOPs/token。未计 LayerNorm、RoPE、softmax、解量化等开销。",
        f"- 注意力：每层 QK^T + AV 共 4·S²·d（完整上界，未按因果掩码折半）。pp256 批量 {PROMPT_TOKENS} token "
        f"权重只读 1 次（{pp['weights_bytes']:,} 字节），体现批量复用；tg64 每生成 1 token 重读全部有效权重，"
        f"64 步共 {tg['weights_bytes']:,} 字节。",
        f"- KV cache 按 F16、每 token 每层 {2 * MODEL['kv_heads'] * MODEL['head_dim'] * KV_BYTES:,} 字节，"
        f"全部 {MODEL['layers']} 层每 token {pp['kv_bytes_per_token_all_layers']:,} 字节。"
        "pp256 计入 KV 写入与按因果长度累计的注意力 KV 读取（朴素逐查询上界，缓存分块复用会降低实际 DRAM 读取）；"
        "tg64 计入 64 步写入与上下文累计读取。",
        f"- 层间激活按读写各一次 F16 隐状态粗估（b_act={ACT_BYTES}）；忽略 FFN 中间激活、算子融合缓存、"
        "解量化中间量、采样与输出 logits 只算最终结果等。",
        "",
        "## 阶段模型结果",
        "",
        "|阶段|token 数|权重读取次数|线性 FLOPs|注意力 FLOPs|总 FLOPs|FLOPs/token|权重字节|KV 写|KV 读|激活粗估|总字节|字节/token|算术强度 I|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, d in (("pp256", pp), ("tg64", tg)):
        lines.append(
            f"|{name}|{d['tokens']}|{d['weight_reads']}|{d['linear_flops']:.3e}|{d['attention_flops']:.3e}|"
            f"{d['total_flops']:.3e}|{d['flops_per_token']:.3e}|{d['weights_bytes']:.3e}|{d['kv_write_bytes']:.3e}|"
            f"{d['kv_read_bytes']:.3e}|{d['activation_bytes']:.3e}|{d['total_bytes']:.3e}|"
            f"{d['bytes_per_token']:.3e}|{d['arithmetic_intensity']:.2f}|"
        )
    lines += [
        "",
        "## 带宽与算力输入",
        "",
        "|设备|用途|算力峰值|算力状态|输入带宽|带宽状态|拐点 FLOP/B|",
        "|---|---|---|---|---|---|---:|",
        f"|RTX 4060 Laptop|CUDA/Vulkan|{gpu_flops_tflops:g} TFLOP/s（FP32）|{gpu_status}|{gpu_bw_gbps:g} GB/s|{gpu_bw_status}|"
        + (f"{gpu_flops / (gpu_bw_gbps * 1e9):.1f}" if gpu_flops else "") + "|",
        f"|Ryzen 7 7745HX|CPU|{str(cpu_flops_tflops) + ' TFLOP/s' if cpu_flops else '缺口'}|{cpu_status}|{cpu_bw_gbps:g} GB/s|{cpu_bw_status}|{_fmt_num(cpu_ridge) if cpu_ridge else '—'}|",
        "",
        f"性能上界 `P = min(P_peak, B×I)`，GPU FP32 输入为 {gpu_flops_tflops:g} TFLOP/s，"
        "与本文 2×MAC 的 FLOP 口径一致。Q4_K_M 实际内核可能使用整数/张量指令，故该算力上界不等同于内核可达峰值。",
        "",
        "## 观测吞吐与上界对比",
        "",
        "|后端|阶段|算术强度 FLOP/B|上界 (tokens/s)|受限类型|观测 (tokens/s)|有效 TFLOP/s|有效 GB/s|占上界|说明|",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---|",
    ]
    for r in results:
        lines.append(
            f"|{r['backend']}|{r['phase']}|{r['arithmetic_intensity']:.2f}|{r['roofline_ceiling_tokens_s']:.1f}|"
            f"{r['limiting_bound']}|{r['observed_tokens_s']:.2f}|{r['achieved_effective_flops_tflops']:.3f}|"
            f"{r['achieved_bandwidth_gbps']:.1f}|{r['percent_of_ceiling']:.1f}%|{r['peak_status_note']}|"
        )
    lines += [
        "",
        "## 解读与局限",
        "",
        *[
            f"- {row['backend']} {row['phase']} 按当前参数取{row['limiting_bound']}，"
            f"观测吞吐 {row['observed_tokens_s']:.2f} token/s，占上界 {row['percent_of_ceiling']:.2f}%。"
            for row in results
        ],
        "差距可能来自解量化、内核效率、同步或 KV 访问。缺少硬件计数器，不能把某个原因写成已确认瓶颈。",
        "- 观测有效 FLOP/s 由 tokens/s × 估算 FLOPs/token 得到，不是把 token/s 直接当 FLOP/s；"
        "token/s 本身不能与 FLOP/s 比较。",
        "- 算力上限与读取带宽分别取值。CPU 单线程微基准可能低估多线程可用带宽，不宜视为硬件极限。",

        "- 其他局限：llama.cpp 的 Q4_K_M 内核与量化解包、Flash Attention/缓存复用、批处理分块、频率/功耗波动、"
        "驱动与运行包版本均未建模；KV 读取按朴素上界计入，可能高估 DRAM 流量；注意力 FLOPs 未折半。"
        "结论仅适用于实验三的 Qwen3-1.7B Q4_K_M、pp256 与 tg64、8 线程配置。",
        "",
        "## 图表",
        "",
        "![GPU roofline](roofline_gpu.svg)",
        "",
        "![带宽边界与观测吞吐](bandwidth_boundary.svg)",
        "",
        "复算命令：" + "`python -m optimizer.roofline --data-root <DATA_ROOT> --out <OUT_DIR> --code-commit <SHORT_SHA>"
        + (" --measurements <RAW_DIR>/" + Path(measurements).name if measured else "") + "`",

        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    metadata = {
        "code_commit": code_commit,
        "weight_bytes": weight_bytes,
        "pp256_ai": round(pp["arithmetic_intensity"], 3),
        "tg64_ai": round(tg["arithmetic_intensity"], 3),
        "gpu_ridge": round(gpu_flops / (gpu_bw_gbps * 1e9), 3) if gpu_flops else None,
        "results": len(results),
        "peaks_status": "measured_read_bandwidth_model_compute" if measured else "nominal_or_assumed_not_measured" if custom not in (gpu_status, cpu_status, gpu_bw_status, cpu_bw_status) else "custom_unverified",
    }
    (out / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m optimizer.roofline",
        description="实验三 Qwen3-1.7B Q4_K_M 的 Roofline 建模与 SVG 图表生成",
    )
    parser.add_argument("--data-root", required=True, help="资料仓库 data/ 目录")
    parser.add_argument("--out", required=True, help="输出目录（analysis/optimizer/roofline）")
    parser.add_argument("--measurements", help="measure_machine 原始 JSON，覆盖两个带宽参数")
    parser.add_argument("--gpu-flops-tflops", type=float, default=DEFAULT_GPU_FLOPS_TFLOPS,
                        help="RTX 4060 Laptop FP32 标称峰值 TFLOP/s（默认 14.56）")
    parser.add_argument("--gpu-bw-gbps", type=float, default=DEFAULT_GPU_BW_GBPS,
                        help="RTX 4060 Laptop 显存带宽 GB/s（默认 256，标称；可换成实测）")
    parser.add_argument("--cpu-bw-gbps", type=float, default=DEFAULT_CPU_BW_GBPS,
                        help="CPU 主存带宽 GB/s（默认 83.2 假设 DDR5-5200 双通道；可换成实测）")
    parser.add_argument("--cpu-flops-tflops", type=float, default=0.0,
                        help="CPU FP32 峰值 TFLOP/s；0 表示缺口，仅画带宽边界")
    parser.add_argument("--code-commit", default="", help="核心仓库代码提交号")
    args = parser.parse_args(argv)
    try:
        meta = build_roofline_outputs(
            args.data_root,
            args.out,
            gpu_flops_tflops=args.gpu_flops_tflops,
            measurements=args.measurements,
            gpu_bw_gbps=args.gpu_bw_gbps,
            cpu_bw_gbps=args.cpu_bw_gbps,
            cpu_flops_tflops=args.cpu_flops_tflops,
            code_commit=args.code_commit,
        )
    except (DataMissing, DataInvalid, ValueError, OSError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1
    print(json.dumps({"ok": True, **meta}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
