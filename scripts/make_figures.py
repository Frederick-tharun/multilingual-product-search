"""Draw the README charts from reports/*.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REP, OUT = ROOT / "reports", ROOT / "assets"
SERIES = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
})


def ndcg_by_locale() -> None:
    """Dot plot: the axis does not start at zero, so positions (not bar lengths) carry the values."""
    res = json.loads((REP / "results.json").read_text())
    systems = [("random", "Random order", "#9c9c9c"), ("bm25_all", "BM25", SERIES[0]),
               ("nn_gain", "Neural model", SERIES[1]), ("ltr_full", "LambdaMART: BM25 + neural", SERIES[2])]
    locales = ["us", "es", "jp"]
    names = {"us": "English (us)", "es": "Spanish (es)", "jp": "Japanese (jp)"}
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=160)
    for j, loc in enumerate(locales):
        y = len(locales) - 1 - j
        vals = [res["by_locale"][loc][k] for k, _, _ in systems]
        ax.hlines(y, min(vals), max(vals), colors=GRID, linewidth=2, zorder=1)
        for (key, label, color), v in zip(systems, vals):
            ax.scatter(v, y, s=70, color=color, edgecolors="white", linewidths=2, zorder=3,
                       label=label if j == 0 else None)
            if key in ("bm25_all", "ltr_full"):
                ax.text(v, y + 0.18, f"{v:.3f}", ha="center", va="bottom", fontsize=8, color=TEXT)
            if key == "nn_gain":
                ax.text(v, y - 0.2, f"{v:.3f}", ha="center", va="top", fontsize=8, color=TEXT)
    ax.set_yticks(range(len(locales)), [names[l] for l in locales[::-1]])
    ax.set_ylim(-0.6, len(locales) - 0.3)
    ax.set_xlabel("nDCG with ESCI gains (higher is better)")
    ax.xaxis.grid(True, color=GRID, zorder=0)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4, fontsize=9)
    ax.set_title("Ranking quality on the ESCI test split, by store", loc="left", color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "ndcg_by_locale.png")
    plt.close(fig)


def latency() -> None:
    b = json.loads((REP / "bench.json").read_text())["latency_ms_per_request"]
    rows = [("full_ltr_pandas", "Full ranker, first version (pandas)"),
            ("full_ltr_cold", "Full ranker, optimised, empty cache"),
            ("full_ltr_warm", "Full ranker, optimised, products cached"),
            ("naive_fp32", "Neural only: full model, fp32"),
            ("cached_fp32", "Neural only: cached product vectors"),
            ("cached_onnx_fp16_table", "Neural only: cached + ONNX Runtime")]
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=160)
    ys = range(len(rows))[::-1]
    for y, (k, label) in zip(ys, rows):
        p50, p95 = b[k]["p50"], b[k]["p95"]
        ax.barh(y, p95, height=0.5, color="#a8cdf3", zorder=2)
        ax.barh(y, p50, height=0.5, color=SERIES[0], zorder=3)
        ax.text(p95 + 0.15, y, f"p50 {p50:.2f} ms, p95 {p95:.2f} ms", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(list(ys), [r[1] for r in rows])
    ax.set_xlabel("milliseconds per request (one CPU thread, ~23 candidates)")
    ax.xaxis.grid(True, color=GRID, zorder=0)
    ax.set_xlim(0, max(b[k]["p95"] for k, _ in rows) * 1.45)
    ax.set_title("Latency per ranking request (dark: p50, light: p95)", loc="left", color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "latency.png")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    ndcg_by_locale()
    latency()
    print("figures written to", OUT)
