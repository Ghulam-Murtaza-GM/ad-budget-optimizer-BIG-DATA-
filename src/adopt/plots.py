"""Two charts: benchmark (time and memory vs rows) and the budget recommendation (shares + response curves)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import params as P

INK, MUTED, GRID = "#1f2933", "#6b7785", "#e5e8ec"
ENGINE_STYLE = {"pandas": ("#2a78d6", "o", "Pandas (chunked)"), "mapreduce": ("#eb6834", "s", "MapReduce (local)"), "spark": ("#1baf7a", "^", "Spark (local)")}
PLATFORM_COLOR = dict(Facebook="#2a78d6", Instagram="#e87ba4", Google="#eda100", TikTok="#1baf7a", YouTube="#eb6834")
PLATFORM_MARK = dict(Facebook="o", Instagram="s", Google="^", TikTok="D", YouTube="v")


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def benchmark_chart(summary: pd.DataFrame, out, machine: dict | None = None):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, col, title, unit in [(axes[0], "job_seconds", "Time to aggregate the file", "seconds (log scale)"),
                                 (axes[1], "peak_rss_mb", "Peak memory (all processes)", "MB (log scale)")]:
        for eng, (c, m, label) in ENGINE_STYLE.items():
            d = summary[summary["engine"] == eng].sort_values("rows")
            if d.empty:
                continue
            ax.plot(d["rows"], d[col], color=c, marker=m, lw=2, ms=7, mfc=c, mec="white", mew=1.2, label=label)
            ax.annotate(label.split(" ")[0], (d["rows"].iloc[-1], d[col].iloc[-1]), xytext=(8, 0), textcoords="offset points", color=INK, fontsize=9, va="center")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("records in the file (log scale)", color=MUTED, fontsize=9)
        ax.set_ylabel(unit, color=MUTED, fontsize=9)
        ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold")
        ax.set_xticks(sorted(summary["rows"].unique()))
        ax.set_xticklabels([f"{int(r):,}" if r < 1e6 else f"{int(r / 1e6)}M" for r in sorted(summary["rows"].unique())])
        ax.set_xlim(left=summary["rows"].min() * 0.8, right=summary["rows"].max() * 4)
        _style(ax)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    note = "Same aggregation (4 grouped views) on every engine; results checked identical."
    if machine:
        note += f"  Machine: {machine['cpu_count']} CPU cores, {machine['ram_gb']} GB RAM, local mode."
    fig.text(0.01, 0.01, note, color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def recommendation_chart(rec: dict, out):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw=dict(width_ratios=[1, 1.15]))
    plats = sorted(rec["platforms"], key=lambda p: p["share"])
    y = np.arange(len(plats))
    a1.barh(y + 0.19, [p["historical_share"] * 100 for p in plats], height=0.34, color="#b8c0ca", label="Historical split")
    a1.barh(y - 0.19, [p["share"] * 100 for p in plats], height=0.34, color="#2a78d6", label="Recommended")
    for i, p in enumerate(plats):
        a1.text(p["historical_share"] * 100 + 0.8, i + 0.19, f"{p['historical_share']:.0%}", va="center", fontsize=8.5, color=MUTED)
        a1.text(p["share"] * 100 + 0.8, i - 0.19, f"{p['share']:.0%}  (Rs {p['rupees'] / 1000:,.0f}k)", va="center", fontsize=8.5, color=INK)
    a1.set_yticks(y)
    a1.set_yticklabels([p["platform"] for p in plats], color=INK, fontsize=10)
    a1.set_xlim(0, 62)
    a1.set_xlabel(f"share of the Rs {rec['budget'] / 1e6:g}M budget (%)", color=MUTED, fontsize=9)
    a1.set_title("Where the next Rs 1M should go", loc="left", color=INK, fontsize=11, fontweight="bold")
    a1.legend(frameon=False, fontsize=9, loc="lower right")
    _style(a1)
    a1.grid(False, axis="y")

    H = rec["horizon_days"]
    for p in rec["platforms"]:
        name = p["platform"]
        c = rec["curves"][name]
        xs = np.linspace(1500, 14000, 120)
        a2.plot(xs / 1000, c["a"] * xs ** c["b"] / 1000, color=PLATFORM_COLOR[name], lw=2)
        xr = p["daily_budget"]
        a2.plot(xr / 1000, c["a"] * xr ** c["b"] / 1000, marker=PLATFORM_MARK[name], ms=8, color=PLATFORM_COLOR[name], mec="white", mew=1.4, ls="none")
        a2.annotate(name, (xs[-1] / 1000, c["a"] * xs[-1] ** c["b"] / 1000), xytext=(5, 0), textcoords="offset points", fontsize=9, color=INK, va="center")
    a2.set_xlim(1.5, 17)
    a2.set_xlabel("daily budget on the platform (Rs thousand)", color=MUTED, fontsize=9)
    a2.set_ylabel("revenue per day (Rs thousand)", color=MUTED, fontsize=9)
    a2.set_title("Fitted response curves (marker = recommended daily budget)", loc="left", color=INK, fontsize=11, fontweight="bold")
    _style(a2)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
