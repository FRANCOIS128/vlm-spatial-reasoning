"""Generate all historical figures on CPU with the Matplotlib Agg canvas."""

from pathlib import Path
from typing import Literal

import numpy as np
from matplotlib import rc_context
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import Image

from ..evaluation.analysis import Tables
from ..evaluation.archive import MODELS, SEEDS, Row, TrialIndex

INK = "#182D43"
MUTED = "#51657B"
GRID = "#D9E1E8"
TEAL = "#007B75"
AMBER = "#C15B20"
BLUE = "#305C99"
COLORS = [INK, TEAL, AMBER]
NAMES = ["Frozen", "LoRA fixed", "LoRA shuffled"]


def _canvas(title: str, subtitle: str, height: float = 5.3) -> Figure:
    fig = Figure(figsize=(11, height), dpi=180, facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(0.04, 1 - 0.43 / height, title, fontsize=19, weight="bold", color=INK)
    fig.text(0.04, 1 - 0.78 / height, subtitle, fontsize=11, color=MUTED)
    return fig


def _axis(ax: Axes, axis: Literal["x", "y"] = "x") -> None:
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, linewidth=0.7)
    ax.tick_params(length=0, pad=7)


def _note(fig: Figure, text: str) -> None:
    fig.text(0.04, 0.042, text, fontsize=10, color=MUTED)


def _robustness(data: Tables) -> Figure:
    rows = [
        r
        for r in data["robustness"]
        if r["view"] == "direct" and r["model"] in MODELS[:3]
    ]
    fields = ["accuracy", "swapped_accuracy", "both_orders", "consistency"]
    fig = _canvas(
        "Does the answer survive an option swap?",
        "Qwen3.5-2B   /   Direct view   /   Same images and questions in both option orders",
        5.7,
    )
    ax = fig.add_axes((0.09, 0.2, 0.885, 0.52))
    _axis(ax, "y")
    x = np.arange(len(fields))
    for i, r in enumerate(rows):
        bars = ax.bar(
            x + (i - 1) * 0.235,
            [100 * r[k] for k in fields],
            0.212,
            color=COLORS[i],
            label=NAMES[i],
        )
        ax.bar_label(bars, fmt="%.1f", fontsize=10, weight="bold", padding=4)
    ax.set_xticks(
        x, ["Original accuracy", "Swapped accuracy", "Both correct", "Same content"]
    )
    ax.set_yticks(np.arange(0, 101, 25), [f"{n}%" for n in range(0, 101, 25)])
    ax.set_ylim(0, 113)
    ax.set_xlim(-0.48, 3.48)
    ax.legend(
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(-0.065, 1.01),
        ncols=3,
        handlelength=1.3,
    )
    _note(
        fig,
        f"{rows[0]['n']} matched question–seed pairs per model. An unchanged answer can be wrong in both orders.",
    )
    return fig


def _accuracy(data: Tables) -> Figure:
    rows = data["main"]
    draws = data["paired"][0]
    fig = _canvas(
        "Frozen performance across visual inputs",
        f"Question-weighted 95% intervals   /   {draws['groups']} connected groups   /   {draws['draws']:,} bootstrap draws",
        6.4,
    )
    ax = fig.add_axes((0.22, 0.172, 0.49, 0.64))
    _axis(ax)
    for i, r in enumerate(rows):
        color = INK if i == 0 else TEAL if i == 1 else BLUE
        y = len(rows) - i - 1
        ax.plot(
            [r["low"], r["high"]], [y, y], color=color, lw=2.6, solid_capstyle="round"
        )
        ax.scatter([r["accuracy"]], [y], s=83, c=color, ec="white", zorder=3)
        ax.text(
            1.075,
            y,
            f"{r['accuracy']:.1%}",
            ha="right",
            va="center",
            weight="bold",
            fontsize=11,
        )
        ax.text(
            1.122,
            y,
            f"[{r['low']:.1%},  {r['high']:.1%}]",
            va="center",
            color=MUTED,
            fontsize=10,
        )
    ax.set_yticks(
        range(len(rows)),
        [r["view"].replace("_", " ").capitalize() for r in reversed(rows)],
    )
    ax.set_xticks(np.arange(5, 11) / 10, [f"{p}%" for p in range(50, 101, 10)])
    ax.set_xlim(0.5, 1.0)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    _note(
        fig,
        "Intervals describe each condition separately. Use paired differences for comparisons between conditions.",
    )
    return fig


def _bias(data: Tables) -> Figure:
    rows = [
        r
        for r in data["swap_by_type"]
        if r["type"] == "relation" and r["model"] in MODELS[:2]
    ]
    fig = _canvas(
        "How often did the model choose B?",
        "Relation questions only   /   The dashed line shows how often B is correct in each order",
        5.5,
    )
    labels = [
        ("Frozen" if r["model"] == "frozen" else "Fixed")
        + "  ·  "
        + r["view"].capitalize()
        for r in rows
    ]
    for n, order in enumerate(("original", "swapped")):
        ax = fig.add_axes((0.19 + n * 0.415, 0.16, 0.34, 0.575))
        _axis(ax)
        k = order + "_B"
        total = rows[0]["n"]
        ax.set_title(
            ("Original     B means right", "Swapped     B means left")[n],
            loc="left",
            weight="bold",
            fontsize=12,
            pad=12,
        )
        y = np.arange(len(rows))[::-1]
        bars = ax.barh(
            y, [r[k] for r in rows], height=0.52, color=[INK] * 3 + [TEAL] * 3
        )
        ax.bar_label(bars, padding=8, fontsize=10)
        ax.set_yticks(y, labels if not n else [""] * len(rows))
        ax.set_xticks(np.linspace(0, total, 4))
        ax.set_xlim(0, total * 1.14)
        ax.axvline(rows[0][order + "_gold_B"], color=AMBER, ls="--", lw=1.7)
        ax.set_ylim(-0.6, len(rows) - 0.4)
    _note(
        fig,
        f"{total} answers in each row. B is correct {rows[0]['original_gold_B']} times before the swap and {rows[0]['swapped_gold_B']} times after it.",
    )
    return fig


def _latency(data: Tables) -> Figure:
    chosen = [
        r
        for r in data["main"]
        if r["view"] in ("direct", "target", "expanded", "pair", "thinking")
    ]
    fig = _canvas(
        "Accuracy and the cost of a second view",
        "Frozen inference on Apple M3 Pro   /   Mean seconds per response   /   Logarithmic time axis",
        5.1,
    )
    ax = fig.add_axes((0.175, 0.185, 0.525, 0.565))
    ax.set_xscale("log")
    _axis(ax)
    ax.tick_params(which="minor", length=0)
    ax.set_xlim(0.25, 40)
    ax.set_xticks(
        [0.3, 0.5, 1, 2, 5, 10, 20, 30], ["0.3", "0.5", "1", "2", "5", "10", "20", "30"]
    )
    ax.set_yticks(
        range(len(chosen)), [r["view"].capitalize() for r in reversed(chosen)]
    )
    ax.set_ylim(-0.65, len(chosen) - 0.35)
    for i, r in enumerate(reversed(chosen)):
        a, b = r["answer_s"], r["serial_s"]
        ax.plot([a, b], [i, i], lw=2, color=GRID)
        ax.scatter(b, i, s=110, marker="D", color=TEAL, zorder=2)
        ax.scatter(a, i, s=45, color=INK, ec="white", lw=0.7, zorder=3)
        ax.text(
            1.035,
            i,
            f"{a:.2f} s",
            transform=ax.get_yaxis_transform(),
            va="center",
            color=INK,
        )
        ax.text(
            1.21,
            i,
            f"{b:.2f} s",
            transform=ax.get_yaxis_transform(),
            va="center",
            color=TEAL,
        )
        ax.text(
            1.39,
            i,
            f"{r['accuracy']:.1%}",
            transform=ax.get_yaxis_transform(),
            va="center",
            weight="bold",
        )
    for offset, label, color in [
        (1.035, "Call", INK),
        (1.21, "Serial", TEAL),
        (1.39, "Accuracy", INK),
    ]:
        ax.text(
            offset, 1.045, label, transform=ax.transAxes, color=color, weight="bold"
        )
    _note(
        fig,
        "Serial adds localization and crop creation to each answer. The actual experiment reused cached boxes.",
    )
    return fig


def _ablation(data: Tables) -> Figure:
    fig = _canvas(
        "Learning rate and option order",
        "Two epochs per run   /   Direct view   /   The two higher-rate runs are retained as failure cases",
        5.45,
    )
    ax = fig.add_axes((0.095, 0.185, 0.4, 0.545))
    _axis(ax, "y")
    ax.set_title(
        "Training loss per report", loc="left", weight="bold", fontsize=12, pad=13
    )
    ax.set_yscale("log")
    ax.tick_params(which="minor", length=0)
    ax.set_xlabel("Optimizer step", labelpad=7)
    right = fig.add_axes((0.715, 0.185, 0.226, 0.545))
    _axis(right)
    right.set_title(
        "Both orders correct", loc="left", weight="bold", fontsize=12, pad=13
    )
    names = []
    for n, model in enumerate(MODELS[1:]):
        color = [TEAL, BLUE, AMBER, INK][n]
        trace = [
            r for r in data["losses"] if r["split"] == "train" and r["model"] == model
        ]
        ax.plot([r["step"] for r in trace], [r["loss"] for r in trace], lw=1.7, c=color)
        config = next(r for r in data["training"] if r["model"] == model)
        names.append(
            f"{model.split('_')[0].capitalize()}  {config['learning_rate']:.0e}"
        )
        row = next(
            r
            for r in data["robustness"]
            if r["model"] == model and r["view"] == "direct"
        )
        bars = right.barh(3 - n, 100 * row["both_orders"], height=0.45, color=color)
        right.bar_label(
            bars, labels=[f"{row['both_orders']:.1%}"], padding=4, fontsize=10
        )
    right.set_yticks([3, 2, 1, 0], names)
    right.set_xlim(0, 100)
    right.set_xticks([0, 50, 100], ["0%", "50%", "100%"])
    _note(
        fig,
        "Training loss uses a log scale. Each adapter was trained once, so the comparison excludes training-seed variability.",
    )
    return fig


def _failures(root: Path, items: list[Row], index: TrialIndex, data: Tables) -> Figure:
    cases = {
        c["id"]
        for c in data["cases"]
        if c["fixed_both"] == 0 and c["fixed_consistent"] == len(SEEDS)
    }
    selected: dict[str, Row] = {}
    for q in items:
        if q["id"] in cases and q["type"] == "relation":
            selected.setdefault(q["image_id"], q)
    fig = _canvas(
        "When consistency hides a mistake",
        f"LoRA fixed   /   Direct   /   {len(cases)} questions failed in both orders for every seed",
        5.05,
    )
    for i, q in enumerate(list(selected.values())[:3]):
        ax = fig.add_axes((0.043 + 0.323 * i, 0.294, 0.27, 0.49))
        ax.set_axis_off()
        with Image.open(root / q["image_path"]) as im:
            ax.imshow(im.convert("RGB"))
        for role, color in [("target", "#7DFFDD"), ("reference", "#FFB653")]:
            box = q["boxes"][role]
            if box:
                x, y, end, bottom = box
                ax.add_patch(
                    Rectangle((x, y), end - x, bottom - y, ec=color, fill=False, lw=2)
                )
        answers = [
            index["fixed", "direct", swap, q["id"], s].content
            for s in SEEDS
            for swap in (False, True)
        ]
        directions = {"A": "left", "B": "right", None: "invalid"}
        answer = directions[answers[0]] if len(set(answers)) == 1 else "mixed"
        ax.text(
            0,
            -0.12,
            f"{q['source_id']}  ·  {q['target']} vs {q['reference']}",
            transform=ax.transAxes,
            fontsize=9.25,
            weight="bold",
        )
        ax.text(
            0,
            -0.23,
            f"Predicted {answer}    /    Label {directions[q['answer']]}",
            transform=ax.transAxes,
            fontsize=10,
        )
    _note(
        fig,
        "One relation per affected image. The frozen localizer predicted the target (mint) and reference (orange) boxes.",
    )
    return fig


def render(root: Path, data: Tables, items: list[Row], index: TrialIndex) -> None:
    folder = root / "assets"
    folder.mkdir(exist_ok=True)
    with rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "text.color": INK,
            "axes.titlecolor": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": INK,
        }
    ):
        figures = {
            "robustness": _robustness(data),
            "accuracy": _accuracy(data),
            "bias": _bias(data),
            "latency": _latency(data),
            "ablation": _ablation(data),
            "failures": _failures(root, items, index, data),
        }
        for name, fig in figures.items():
            fig.savefig(folder / f"{name}.png", metadata={"Software": None})
            fig.clear()
