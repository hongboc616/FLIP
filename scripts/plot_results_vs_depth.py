#!/usr/bin/env python3
# plot_results_vs_depth.py


import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

METHOD_LABEL = {
    "naive-upper-bound": "Naive Upper",
    "FLIP": "FLIP (Ours)"
}

METHOD_STYLE = {
    "naive-upper-bound": {"color": "#7f7f7f", "marker": "o"},
    "SeqLip":            {"color": "#1f77b4", "marker": "s"},
    "LipSDP-layer":      {"color": "#9466bb", "marker": "^"},
    "LipSDP-neuron":     {"color": "#d73c3d", "marker": "*"},
    "ECLipsE":           {"color": "#e796ce", "marker": "v"},
    "ECLipsE-fast":      {"color": "#58b159", "marker": "P"},
    "LipDiff":           {"color": "#8c564b", "marker": "X"},
    "FLIP":              {"color": "#fe7e0f", "marker": "D"},
}

FALLBACK_COLORS = [
    "#17becf", "#bcbd22", "#636efa", "#ef553b",
    "#00cc96", "#ab63fa", "#ffa15a", "#19d3f3"
]
FALLBACK_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">"]


def load_jsonl(path: str) -> pd.DataFrame:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON at line {i}: {e}") from e

    if not rows:
        raise ValueError("Empty log file.")

    df = pd.DataFrame(rows)

    required = {"width", "layers", "method", "time", "result"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required fields: {sorted(missing)}")

    df["width"] = pd.to_numeric(df["width"], errors="coerce")
    df["layers"] = pd.to_numeric(df["layers"], errors="coerce")
    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    df["result"] = pd.to_numeric(df["result"], errors="coerce")
    return df


def get_uniform_width(df: pd.DataFrame):
    widths = sorted(df["width"].dropna().unique())
    if len(widths) != 1:
        raise ValueError(f"Expected one unique width, but found: {widths}")
    width = widths[0]
    return int(width) if float(width).is_integer() else width


def build_style_map(methods):
    style_map = {}
    used = set()

    for m in methods:
        if m in METHOD_STYLE:
            style_map[m] = METHOD_STYLE[m]
            used.add(m)

    c_idx, m_idx = 0, 0
    for m in methods:
        if m in style_map:
            continue
        style_map[m] = {
            "color": FALLBACK_COLORS[c_idx % len(FALLBACK_COLORS)],
            "marker": FALLBACK_MARKERS[m_idx % len(FALLBACK_MARKERS)],
        }
        c_idx += 1
        m_idx += 1

    return style_map


def plot_metric(df, value_col, ylabel, out_path, method_order=None):
    fig, ax = plt.subplots(figsize=(6.2, 4.2))

    stats = (
        df.groupby(["method", "layers"], as_index=False)[value_col]
        .agg(["mean", "std", "count"])
        .reset_index()
    )

    if method_order is None:
        method_order = list(df["method"].drop_duplicates())

    style_map = build_style_map(method_order)
    all_layers = sorted(df["layers"].dropna().unique())

    legend_handles = []
    legend_labels = []

    for method in method_order:
        sub = stats[stats["method"] == method].sort_values("layers")
        if sub.empty:
            continue

        style = style_map[method]
        yerr = sub["std"].where(sub["count"] > 1, 0.0)

        ax.errorbar(
            sub["layers"],
            sub["mean"],
            yerr=yerr,
            color=style["color"],
            marker=style["marker"],
            linestyle="-",
            linewidth=1.8,
            markersize=7,
            capsize=2.5,
            alpha=1.0,
        )

        legend_handles.append(
            Line2D(
                [0],
                [0],
                color=style["color"],
                marker=style["marker"],
                linestyle="-",
                linewidth=1.8,
                markersize=7,
            )
        )
        legend_labels.append(METHOD_LABEL.get(method, method))

    ax.set_xlabel("Number of layers",fontsize=13)
    ax.set_ylabel(ylabel,fontsize=13)
    ax.set_yscale("log")

    ax.set_xticks(all_layers)
    ax.set_xticklabels(
        [str(int(x)) if float(x).is_integer() else str(x) for x in all_layers]
    )

    ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.6)
    ax.legend(
        handles=legend_handles,
        labels=legend_labels,
        frameon=False,
        fontsize=10.5,
        ncol=2,
        columnspacing=0.4,
        handletextpad=0.2,
        borderaxespad=0.0,
    )

    fig.tight_layout(pad=0.1)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True, help="Path to JSONL log file.")
    parser.add_argument("--out-dir", default="./figures", help='Output directory, default "./figures".')
    parser.add_argument(
        "--methods",
        nargs="*",
        default=None,
        help="Optional subset/order of methods to plot."
    )
    parser.add_argument(
        "--include-failed-time",
        action="store_true",
        help="Include failed runs in time plot if time is valid. Default: only successful runs."
    )
    args = parser.parse_args()

    df = load_jsonl(args.log)
    width = get_uniform_width(df)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.methods is not None:
        df = df[df["method"].isin(args.methods)].copy()
        method_order = args.methods
    else:
        method_order = list(df["method"].drop_duplicates())

    success = df[
        df["layers"].notna()
        & df["time"].notna()
        & df["result"].notna()
        & (df["time"] > 0)
        & (df["result"] > 0)
    ].copy()

    if success.empty:
        raise ValueError("No successful records with positive time/result found.")

    log_name=args.log.split(".")[0].split("/")[-1]
    bound_path = out_dir / f"bound_{log_name}.pdf"
    time_path = out_dir / f"time_{log_name}.pdf"

    plot_metric(
        df=success,
        value_col="result",
        ylabel="Estimated Lipschitz upper bound",
        out_path=bound_path,
        method_order=method_order,
    )

    if args.include_failed_time:
        time_df = df[
            df["layers"].notna()
            & df["time"].notna()
            & (df["time"] > 0)
        ].copy()
    else:
        time_df = success

    plot_metric(
        df=time_df,
        value_col="time",
        ylabel="Time (s)",
        out_path=time_path,
        method_order=method_order,
    )

    print(f"Saved: {bound_path}")
    print(f"Saved: {time_path}")


if __name__ == "__main__":
    main()