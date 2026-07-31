#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODEL_ORDER = ("ResNet-18", "ResNet-50", "DeiT-Small", "Swin-Tiny")
MODEL_COLORS = {
    "ResNet-18": "#0072B2",
    "ResNet-50": "#56B4E9",
    "DeiT-Small": "#D55E00",
    "Swin-Tiny": "#E69F00",
}
MODEL_FAMILIES = {
    "ResNet-18": "CNN",
    "ResNet-50": "CNN",
    "DeiT-Small": "Transformer",
    "Swin-Tiny": "Transformer",
}
MODEL_PATTERNS = {
    "ResNet-18": ("resnet-18", "resnet18"),
    "ResNet-50": ("resnet-50", "resnet50"),
    "DeiT-Small": ("deit-small",),
    "Swin-Tiny": ("swin-tiny",),
}
LEGACY_TRANSFORMER_ORDER = (
    "DeiT-Tiny",
    "DeiT-Small",
    "DeiT-Base",
    "Swin-Tiny",
)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build publication-ready figures for the challenge report."
    )
    parser.add_argument(
        "--evidence",
        type=Path,
        default=ROOT / "challenge/report_evidence.json",
    )
    parser.add_argument(
        "--distribution-root",
        type=Path,
        default=ROOT / "results/challenge/runs",
    )
    parser.add_argument(
        "--legacy-summary",
        type=Path,
        default=ROOT / "results/cnn_transformer_noise_summary.csv",
    )
    parser.add_argument(
        "--benchmark-root",
        type=Path,
        default=ROOT / "results/benchmarks",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "report/figures",
    )
    return parser


def cubic_compression_index(*, absmax: float, q99_9_abs: float) -> float:
    """Relative cubic shrink factor at the absolute 99.9th percentile."""
    if not math.isfinite(absmax) or absmax <= 0.0:
        raise ValueError("absmax must be finite and positive")
    if not math.isfinite(q99_9_abs) or q99_9_abs < 0.0:
        raise ValueError("q99_9_abs must be finite and nonnegative")
    ratio = min(q99_9_abs / absmax, 1.0)
    return 1.0 - ratio * ratio


def drift_group(model: str, layer: str) -> str:
    lower = layer.lower()
    if model.startswith("ResNet"):
        if "classifier" in lower:
            return "Classifier"
        if "shortcut" in lower:
            return "Shortcut"
        if "embedder" in lower:
            return "Stem"
        if ".layer.0." in lower:
            return "Block conv 1"
        if ".layer.1." in lower:
            return "Block conv 2"
        return "Other"
    if ".mlp.fc1" in lower:
        return "MLP fc1"
    if ".mlp.fc2" in lower:
        return "MLP fc2"
    if any(name in lower for name in (".q_proj", ".k_proj", ".v_proj")):
        return "Attention Q/K/V"
    if ".o_proj" in lower:
        return "Attention output"
    if "classifier" in lower:
        return "Classifier"
    if "embedding" in lower:
        return "Patch embedding"
    return "Other"


def _read_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return payload


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _model_name(model_id: str) -> str | None:
    lower = model_id.lower()
    for model, patterns in MODEL_PATTERNS.items():
        if any(pattern in lower for pattern in patterns):
            return model
    return None


def _load_distribution_rows(root: Path) -> tuple[list[dict], list[dict]]:
    activations = []
    weights = []
    seen = set()
    for manifest_path in sorted(root.rglob("distribution_manifest.json")):
        manifest = _read_json(manifest_path)
        model = _model_name(str(manifest.get("model_id", "")))
        if model is None:
            continue
        if model in seen:
            raise ValueError(f"duplicate distribution profile for {model}")
        seen.add(model)
        trace_dir = manifest_path.parent
        activation_path = trace_dir / "activation_distributions.csv"
        weight_path = trace_dir / "weight_distributions.csv"
        if not activation_path.is_file() or not weight_path.is_file():
            raise FileNotFoundError(f"incomplete distribution profile: {trace_dir}")

        for index, row in enumerate(_read_csv(activation_path), start=1):
            absmax = float(row["absmax"])
            q99_9_abs = float(row["q99_9_abs"])
            zero_fraction = float(row["zero_fraction"])
            activations.append(
                {
                    "model": model,
                    "family": MODEL_FAMILIES[model],
                    "layer_index": index,
                    "layer": row["layer_name"],
                    "kurtosis": float(row["kurtosis"]),
                    "active_fraction": 1.0 - zero_fraction,
                    "top_energy": float(row["top_1pct_energy_share"]),
                    "channel_cv": float(row["channel_range_cv"]),
                    "token_cv": (
                        float(row["token_range_cv"])
                        if row.get("token_range_cv", "") not in ("", None)
                        else math.nan
                    ),
                    "compression": cubic_compression_index(
                        absmax=absmax,
                        q99_9_abs=q99_9_abs,
                    ),
                }
            )
        for index, row in enumerate(_read_csv(weight_path), start=1):
            weights.append(
                {
                    "model": model,
                    "family": MODEL_FAMILIES[model],
                    "layer_index": index,
                    "layer": row["layer_name"],
                    "kurtosis": float(row["kurtosis"]),
                    "top_energy": float(row["top_1pct_energy_share"]),
                    "range_cv": float(row["group_range_cv"]),
                }
            )
    missing = set(MODEL_ORDER) - seen
    if missing:
        raise ValueError("missing distribution profiles: " + ", ".join(sorted(missing)))
    return activations, weights


def _configure_style() -> None:
    font_family = "DejaVu Sans"
    cjk_candidates = (
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path.home() / ".local/share/fonts/SimHei.ttf",
        Path.home() / ".local/share/fonts/fandol/FandolHei-Regular.otf",
    )
    for candidate in cjk_candidates:
        if candidate.is_file():
            font_manager.fontManager.addfont(candidate)
            font_family = font_manager.FontProperties(fname=candidate).get_name()
            break
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                font_family,
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.grid": True,
            "grid.color": "#D9D9D9",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _panel_label(ax, label: str) -> None:
    ax.text(
        -0.12,
        1.06,
        label,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
    )


def _save(fig, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _box_with_points(ax, grouped: dict[str, list[float]], *, percent: bool = False):
    positions = np.arange(1, len(MODEL_ORDER) + 1)
    scale = 100.0 if percent else 1.0
    values = [[value * scale for value in grouped[model]] for model in MODEL_ORDER]
    boxes = ax.boxplot(
        values,
        positions=positions,
        widths=0.55,
        showfliers=False,
        patch_artist=True,
        medianprops={"color": "#202020", "linewidth": 1.4},
        whiskerprops={"color": "#606060"},
        capprops={"color": "#606060"},
        boxprops={"edgecolor": "#606060"},
    )
    for model, box in zip(MODEL_ORDER, boxes["boxes"], strict=True):
        box.set_facecolor(MODEL_COLORS[model])
        box.set_alpha(0.28)
    for position, model, model_values in zip(
        positions, MODEL_ORDER, values, strict=True
    ):
        ordered = sorted(model_values)
        jitter = np.linspace(-0.16, 0.16, len(ordered))
        ax.scatter(
            position + jitter,
            ordered,
            s=10,
            color=MODEL_COLORS[model],
            alpha=0.55,
            edgecolors="none",
            zorder=3,
        )
    ax.set_xticks(positions, MODEL_ORDER, rotation=18, ha="right")
    return boxes


def plot_distribution_core(
    activations: list[dict],
    weights: list[dict],
    output: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.3))
    ax_a, ax_b, ax_c, ax_d = axes.flat

    weight_kurtosis = {
        model: [row["kurtosis"] for row in weights if row["model"] == model]
        for model in MODEL_ORDER
    }
    _box_with_points(ax_a, weight_kurtosis)
    ax_a.set_yscale("log")
    ax_a.set_ylabel("权重峰度（log）")
    ax_a.set_title("CNN 权重尾部更重，但层间差异同样显著")
    _panel_label(ax_a, "A")

    active_fraction = {
        model: [row["active_fraction"] for row in activations if row["model"] == model]
        for model in MODEL_ORDER
    }
    _box_with_points(ax_b, active_fraction, percent=True)
    ax_b.set_ylim(-3, 104)
    ax_b.set_ylabel("非零激活比例（%）")
    ax_b.set_title("ReLU CNN 只暴露部分元素；Transformer 几乎全稠密")
    _panel_label(ax_b, "B")

    compression = {
        model: [row["compression"] for row in activations if row["model"] == model]
        for model in MODEL_ORDER
    }
    _box_with_points(ax_c, compression, percent=True)
    ax_c.set_ylim(0, 103)
    ax_c.set_ylabel(r"$C_{99.9}=1-(q_{99.9}/s)^2$（%）")
    ax_c.set_title("CNN 的高分位仍远低于 absmax，范围稀释更强")
    _panel_label(ax_c, "C")

    for product in (0.4, 0.6, 0.8):
        x = np.linspace(0.35, 1.0, 300)
        y = product / x
        mask = (y >= 0.72) & (y <= 1.02)
        ax_d.plot(
            100.0 * x[mask],
            100.0 * y[mask],
            color="#B0B0B0",
            linewidth=0.7,
            linestyle="--",
        )
        if mask.any():
            ax_d.text(
                100.0 * x[mask][-1],
                100.0 * y[mask][-1],
                f"E×C={product:.1f}",
                color="#777777",
                fontsize=7,
                ha="right",
                va="bottom",
            )
    for model in MODEL_ORDER:
        rows = [row for row in activations if row["model"] == model]
        exposure = float(np.median([row["active_fraction"] for row in rows]))
        compressed = float(np.median([row["compression"] for row in rows]))
        energy = float(np.median([row["top_energy"] for row in rows]))
        marker = "o" if MODEL_FAMILIES[model] == "CNN" else "s"
        ax_d.scatter(
            100.0 * exposure,
            100.0 * compressed,
            s=160.0 + 900.0 * energy,
            marker=marker,
            color=MODEL_COLORS[model],
            edgecolor="white",
            linewidth=1.0,
            zorder=4,
        )
        label_positions = {
            "ResNet-18": ((9, 10), "left"),
            "ResNet-50": ((9, -23), "left"),
            "DeiT-Small": ((-10, 12), "right"),
            "Swin-Tiny": ((-10, -24), "right"),
        }
        offset, horizontal_alignment = label_positions[model]
        ax_d.annotate(
            f"{model}\nE×C={exposure * compressed:.2f}",
            (100.0 * exposure, 100.0 * compressed),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.5,
            ha=horizontal_alignment,
        )
    ax_d.set_xlim(35, 105)
    ax_d.set_ylim(72, 102)
    ax_d.set_xlabel("暴露比例 E：非零激活中位数（%）")
    ax_d.set_ylabel(r"范围稀释 C$_{99.9}$ 中位数（%）")
    ax_d.set_title("核心 insight：稀疏暴露与范围稀释是两条独立轴")
    _panel_label(ax_d, "D")

    fig.suptitle(
        "CNN 与 Transformer 的全训练集逐层分布：暴露、异常值与动态范围",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    _save(fig, output)


def _short_layer_name(layer: str) -> str:
    replacements = (
        ("resnet.encoder.stages.", "stage"),
        ("vit.layers.", "block"),
        (".layers.", "/block"),
        (".layer.0.convolution", "/conv1"),
        (".layer.1.convolution", "/conv2"),
        (".attention.", "/attn/"),
        (".mlp.", "/mlp/"),
    )
    result = layer
    for old, new in replacements:
        result = result.replace(old, new)
    return result


def plot_drift_hotspots(evidence: dict, output: Path) -> None:
    sensitivity = {row["model"]: row for row in evidence["cubic_sensitivity"]}
    fig = plt.figure(figsize=(11.2, 7.2))
    grid = fig.add_gridspec(2, 2, height_ratios=(2.0, 1.05), hspace=0.38, wspace=0.25)
    top_axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])]
    share_ax = fig.add_subplot(grid[1, :])

    group_colors = {
        "Classifier": "#CC3311",
        "Stem": "#E69F00",
        "Block conv 1": "#0072B2",
        "Block conv 2": "#56B4E9",
        "Shortcut": "#999999",
        "MLP fc1": "#D55E00",
        "MLP fc2": "#E69F00",
        "Attention Q/K/V": "#0072B2",
        "Attention output": "#009E73",
        "Patch embedding": "#999999",
        "Other": "#BBBBBB",
    }
    all_groups = {}
    for panel, (model, ax) in enumerate(zip(("ResNet-18", "DeiT-Small"), top_axes)):
        rows = sensitivity[model]["drift_curves"]["0.1"]
        x = np.asarray([row["layer_index"] for row in rows])
        y = np.asarray([max(float(row["mse"]), 1.0e-9) for row in rows])
        groups = [drift_group(model, row["layer"]) for row in rows]
        ax.plot(x, y, color="#B5B5B5", linewidth=0.8, zorder=1)
        for group in dict.fromkeys(groups):
            mask = np.asarray([item == group for item in groups])
            ax.scatter(
                x[mask],
                y[mask],
                s=25,
                color=group_colors[group],
                label=group,
                zorder=3,
            )
        ranked = sorted(rows, key=lambda row: float(row["mse"]), reverse=True)[:3]
        annotation_layouts = (
            (((-8, 7), "right"), ((-8, 17), "right"), ((5, 10), "left")),
            (((-6, -22), "right"), ((-6, 8), "right"), ((8, 8), "left")),
        )
        for rank, row in enumerate(ranked):
            offset, horizontal_alignment = annotation_layouts[panel][rank]
            ax.annotate(
                _short_layer_name(row["layer"]),
                (row["layer_index"], max(float(row["mse"]), 1.0e-9)),
                xytext=offset,
                textcoords="offset points",
                fontsize=7,
                ha=horizontal_alignment,
                arrowprops={"arrowstyle": "-", "color": "#666666", "linewidth": 0.5},
            )
        ax.set_yscale("log")
        ax.set_xlabel("可映射算子序号")
        ax.set_ylabel("直接输出 MSE")
        ax.set_title(
            f"{model}: " + ("分类头集中" if panel == 0 else "中后段 MLP fc1 集中")
        )
        ax.legend(frameon=False, ncol=2, loc="lower right")
        _panel_label(ax, chr(ord("A") + panel))
        totals = {}
        for row in rows:
            group = drift_group(model, row["layer"])
            totals[group] = totals.get(group, 0.0) + float(row["mse"])
        all_groups[model] = totals

    stack_order = (
        "Classifier",
        "MLP fc1",
        "Attention Q/K/V",
        "Attention output",
        "Block conv 1",
        "Block conv 2",
        "Stem",
        "Shortcut",
        "MLP fc2",
        "Patch embedding",
        "Other",
    )
    for y_pos, model in enumerate(("ResNet-18", "DeiT-Small")):
        total = sum(all_groups[model].values())
        left = 0.0
        for group in stack_order:
            value = 100.0 * all_groups[model].get(group, 0.0) / total
            if value <= 0.0:
                continue
            share_ax.barh(
                y_pos,
                value,
                left=left,
                height=0.5,
                color=group_colors[group],
                edgecolor="white",
                linewidth=0.5,
            )
            if value >= 8.0:
                share_ax.text(
                    left + value / 2.0,
                    y_pos,
                    f"{group}\n{value:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if group not in {"Other", "Shortcut"} else "#202020",
                )
            left += value
    share_ax.set_yticks((0, 1), ("ResNet-18", "DeiT-Small"))
    share_ax.set_xlim(0, 100)
    share_ax.set_xlabel("各算子类别占直接 MSE 总和的比例（%）")
    share_ax.set_title("相同整网精度下降下，误差在网络中的落点完全不同")
    _panel_label(share_ax, "C")
    handles = [
        Line2D([0], [0], color=group_colors[group], linewidth=6, label=group)
        for group in stack_order
        if any(group in values for values in all_groups.values())
    ]
    share_ax.legend(
        handles=handles,
        frameon=False,
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.32),
    )
    fig.suptitle(
        r"$\alpha=0.1$ 时的逐层热点：分布决定暴露方式，架构决定放大位置",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    _save(fig, output)


def plot_training_convergence(evidence: dict, output: Path) -> None:
    training = {
        (row["model"], row["init"]): row
        for row in evidence["nonlinearity_aware_training"]
    }
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.8), sharey=True)
    for index, (model, ax) in enumerate(zip(("ResNet-18", "DeiT-Small"), axes)):
        for init, label, color, linestyle in (
            ("pretrained", "Pretrained + clean teacher", "#0072B2", "-"),
            ("random", "Random initialization", "#D55E00", "--"),
        ):
            curve = training[(model, init)]["training_curve"]
            x = [row["samples_seen"] / 1_000_000.0 for row in curve]
            y = [row["running_train_loss"] for row in curve]
            ax.plot(
                x,
                y,
                color=color,
                linestyle=linestyle,
                linewidth=1.8,
                label=label,
            )
            ax.scatter(x[-1], y[-1], color=color, s=24, zorder=3)
            ax.annotate(
                f"{y[-1]:.3f}",
                (x[-1], y[-1]),
                xytext=(-4, 6),
                textcoords="offset points",
                ha="right",
                fontsize=7.5,
            )
        ax.set_yscale("log")
        ax.set_xlabel("已见训练样本（百万）")
        ax.set_title(model)
        ax.set_xlim(0, 1.32)
        ax.legend(frameon=False, loc="best")
        _panel_label(ax, chr(ord("A") + index))
    axes[0].set_ylabel("运行平均训练损失（log）")
    fig.suptitle(
        "一次完整 ImageNet 遍历的收敛轨迹",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    _save(fig, output)


def plot_nat_recovery(evidence: dict, output: Path) -> None:
    sensitivity = {row["model"]: row for row in evidence["cubic_sensitivity"]}
    training = {
        (row["model"], row["init"]): row
        for row in evidence["nonlinearity_aware_training"]
    }
    models = ("ResNet-18", "DeiT-Small")
    series = {
        "FP baseline": [
            next(
                item["top1"]
                for item in sensitivity[model]["alpha_results"]
                if float(item["alpha"]) == 0.0
            )
            for model in models
        ],
        "Raw α=0.1": [
            next(
                item["top1"]
                for item in sensitivity[model]["alpha_results"]
                if float(item["alpha"]) == 0.1
            )
            for model in models
        ],
        "NAT hardware": [
            training[(model, "pretrained")]["hardware_top1"] for model in models
        ],
        "NAT clean": [
            training[(model, "pretrained")]["clean_top1"] for model in models
        ],
    }
    colors = ("#333333", "#D55E00", "#009E73", "#56B4E9")
    x = np.arange(len(models))
    width = 0.18
    fig, ax = plt.subplots(figsize=(8.8, 4.1))
    for index, ((label, values), color) in enumerate(zip(series.items(), colors)):
        offset = (index - 1.5) * width
        bars = ax.bar(x + offset, values, width, label=label, color=color)
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=7.5)
    ax.set_xticks(x, models)
    ax.set_ylim(0, 86)
    ax.set_ylabel("Top-1（%）")
    ax.set_title("全路径 NAT 恢复目标硬件精度，但 clean 路径不再保持")
    ax.legend(frameon=False, ncol=4, loc="upper center")
    fig.tight_layout()
    _save(fig, output)


def _legacy_result_pairs(path: Path) -> dict[str, tuple[dict, dict]]:
    rows = _read_csv(path)
    pairs = {}
    for model in LEGACY_TRANSFORMER_ORDER:
        model_rows = [
            row
            for row in rows
            if row["model"] == model and int(row["samples"]) == 50_000
        ]
        clean = [
            row
            for row in model_rows
            if float(row["alpha"]) == 0.0 and "clean" in row["condition"].lower()
        ]
        mapped = [
            row
            for row in model_rows
            if float(row["alpha"]) == 0.1
            and "all-layer" in row["condition"].lower()
            and "no compensation" in row["condition"].lower()
            and "protected" not in row["condition"].lower()
        ]
        if len(clean) != 1 or len(mapped) != 1:
            raise ValueError(f"legacy full-validation pair is incomplete for {model}")
        pairs[model] = clean[0], mapped[0]
    return pairs


def plot_legacy_transformer_results(path: Path, output: Path) -> None:
    pairs = _legacy_result_pairs(path)
    clean = [float(pairs[model][0]["top1"]) for model in LEGACY_TRANSFORMER_ORDER]
    mapped = [float(pairs[model][1]["top1"]) for model in LEGACY_TRANSFORMER_ORDER]
    x = np.arange(len(LEGACY_TRANSFORMER_ORDER))
    width = 0.34
    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    clean_bars = ax.bar(
        x - width / 2,
        clean,
        width,
        color="#333333",
        label="Clean reference",
    )
    mapped_bars = ax.bar(
        x + width / 2,
        mapped,
        width,
        color="#D55E00",
        label=r"All-layer $\alpha=0.1$, no compensation",
    )
    ax.bar_label(clean_bars, fmt="%.1f", padding=2, fontsize=7.5)
    ax.bar_label(mapped_bars, fmt="%.1f", padding=2, fontsize=7.5)
    for index, (base, noisy) in enumerate(zip(clean, mapped)):
        ax.text(
            index,
            min(base, noisy) - 4.2,
            f"drop {base - noisy:.1f}",
            ha="center",
            fontsize=7.5,
            color="white",
            fontweight="bold",
        )
    ax.set_xticks(x, LEGACY_TRANSFORMER_ORDER)
    ax.set_ylim(0, 88)
    ax.set_ylabel("Top-1（%）")
    ax.set_title("已有四种 Transformer 的完整 50,000 张验证结果")
    ax.legend(frameon=False, ncol=2, loc="upper left")
    fig.tight_layout()
    _save(fig, output)


def plot_adc_telemetry(evidence: dict, output: Path) -> None:
    rows = evidence["accuracy_results"]
    methods = (
        ("layer_output_qat", "Output-QAT"),
        ("vanilla_graph_qat", "Graph-QAT"),
        ("raoq_g", "RAOQ-G"),
        ("gec_qat", "GEC-QAT"),
    )
    models = ("ResNet-18", "DeiT-Small")
    index = {(row["model"], row["method_id"]): row for row in rows}
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))
    x = np.arange(len(methods))
    width = 0.36
    for model_index, model in enumerate(models):
        color = MODEL_COLORS[model]
        values = [index[(model, method)]["hardware_top1"] for method, _ in methods]
        bars = axes[0].bar(
            x + (model_index - 0.5) * width,
            values,
            width,
            color=color,
            label=model,
        )
        axes[0].bar_label(bars, fmt="%.1f", padding=2, fontsize=7)
        saturation = [
            100.0 * index[(model, method)]["adc_saturation_ratio"]
            for method, _ in methods
        ]
        axes[1].plot(
            x,
            saturation,
            marker="o" if model_index == 0 else "s",
            color=color,
            linewidth=1.5,
            label=model,
        )
        for method_index, (method, _label) in enumerate(methods):
            sqnr = index[(model, method)]["conversion_weighted_layer_sqnr_db"]
            axes[1].annotate(
                f"{sqnr:.1f} dB",
                (method_index, saturation[method_index]),
                xytext=(3, 5 if model_index == 0 else -10),
                textcoords="offset points",
                fontsize=6.8,
                color=color,
            )
    labels = [label for _method, label in methods]
    axes[0].set_xticks(x, labels, rotation=18, ha="right")
    axes[0].set_ylabel("硬件 Top-1（%）")
    axes[0].set_title("同一 low-bit ADC 执行图上的精度")
    axes[0].legend(frameon=False)
    _panel_label(axes[0], "A")
    axes[1].set_xticks(x, labels, rotation=18, ha="right")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("ADC 饱和比例（%，log）")
    axes[1].set_title("饱和率与 SQNR 揭示量程失配")
    axes[1].legend(frameon=False)
    _panel_label(axes[1], "B")
    fig.suptitle(
        "low-bit ADCs：只看准确率会掩盖错误来源",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    _save(fig, output)


def plot_cuda_benchmarks(root: Path, output: Path) -> None:
    generic = _read_json(root / "generic_tile_cuda_w8a8_low_bit_adc.json")
    bpbs = _read_json(root / "bpbs_cuda_8x16x128x128_w8a8_adc6.json")
    exact = _read_json(root / "bpbs_cuda_exact_count_low_bit_adc.json")
    training = _read_json(root / "generic_qat_detached_ste_cuda.json")
    labels = (
        "Generic partial-sum\n+ Triton ADC",
        "BPBS vectorized\nCUDA",
        "BPBS exact-count\nCUDA",
        "Detached STE\ntrain step",
    )
    reference = (
        generic["reference_ms"],
        bpbs["reference_ms"],
        exact["reference_ms"],
        training["full_graph_ms"],
    )
    optimized = (
        generic["vectorized_ms"],
        bpbs["vectorized_ms"],
        exact["vectorized_ms"],
        training["detached_ste_ms"],
    )
    speedup = tuple(old / new for old, new in zip(reference, optimized))
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
    y = np.arange(len(labels))
    axes[0].scatter(reference, y, color="#777777", s=45, label="Reference")
    axes[0].scatter(optimized, y, color="#0072B2", s=45, label="Optimized")
    for index, (old, new) in enumerate(zip(reference, optimized)):
        axes[0].plot((new, old), (index, index), color="#BBBBBB", linewidth=1.2)
        if index == len(labels) - 1:
            axes[0].annotate(
                f"{new:.3f} ms",
                (new, index),
                xytext=(-4, 10),
                textcoords="offset points",
                fontsize=7,
                ha="right",
            )
            axes[0].annotate(
                f"{old:.3f} ms",
                (old, index),
                xytext=(4, 26),
                textcoords="offset points",
                fontsize=7,
                ha="left",
            )
        else:
            axes[0].text(new, index + 0.18, f"{new:.3f} ms", fontsize=7, ha="center")
            axes[0].text(old, index + 0.18, f"{old:.3f} ms", fontsize=7, ha="center")
    axes[0].set_xscale("log")
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("算子延迟（ms，log）")
    axes[0].set_title("参考实现与 CUDA 优化实现")
    axes[0].legend(frameon=False)
    _panel_label(axes[0], "A")

    bars = axes[1].bar(
        np.arange(len(labels)),
        speedup,
        color=("#009E73", "#56B4E9", "#0072B2", "#E69F00"),
    )
    axes[1].set_yscale("log")
    axes[1].set_xticks(np.arange(len(labels)), labels, rotation=18, ha="right")
    axes[1].set_ylabel("加速比（log）")
    axes[1].set_title("微基准加速；不是端到端训练加速")
    axes[1].bar_label(bars, labels=[f"{value:.2f}×" for value in speedup], padding=3)
    axes[1].axhline(1.0, color="#555555", linewidth=0.8)
    _panel_label(axes[1], "B")
    fig.suptitle(
        "CUDA/Triton 算子工程：先保持 code/梯度语义，再减少 kernel 与 Python 开销",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    _save(fig, output)


def main() -> None:
    args = build_argparser().parse_args()
    _configure_style()
    evidence = _read_json(args.evidence)
    activations, weights = _load_distribution_rows(args.distribution_root)
    outputs = {
        "distribution_core_insight": args.output_dir / "distribution_core_insight.png",
        "distribution_drift_hotspots": args.output_dir
        / "distribution_drift_hotspots.png",
        "training_convergence": args.output_dir / "training_convergence.png",
        "nat_recovery": args.output_dir / "nat_recovery.png",
        "legacy_transformer_results": args.output_dir
        / "legacy_transformer_results.png",
        "adc_telemetry": args.output_dir / "adc_telemetry.png",
        "cuda_triton_benchmarks": args.output_dir / "cuda_triton_benchmarks.png",
    }
    plot_distribution_core(activations, weights, outputs["distribution_core_insight"])
    plot_drift_hotspots(evidence, outputs["distribution_drift_hotspots"])
    plot_training_convergence(evidence, outputs["training_convergence"])
    plot_nat_recovery(evidence, outputs["nat_recovery"])
    plot_legacy_transformer_results(
        args.legacy_summary,
        outputs["legacy_transformer_results"],
    )
    plot_adc_telemetry(evidence, outputs["adc_telemetry"])
    plot_cuda_benchmarks(args.benchmark_root, outputs["cuda_triton_benchmarks"])
    print(json.dumps({key: str(path) for key, path in outputs.items()}, indent=2))


if __name__ == "__main__":
    main()
