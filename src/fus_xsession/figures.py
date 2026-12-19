"""Regenerate every figure and summary table from the CSVs in `results/`.

    python -m fus_xsession.figures            # same as `make figures`

Nothing here touches imaging data. Held-out results are used when present,
otherwise validation results, and each figure says which it shows.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

# One colour and marker per condition, fixed: a condition keeps its colour in every
# figure, whichever others are shown beside it. The order is a colour-blind-safe
# sequence; markers give a second cue for the lighter hues.
STYLE = {
    "scratch_linear": ("#257de0", "o"),
    "reuse_linear_classical": ("#f47230", "s"),
    "deep_pretrained": ("#00b894", "D"),
    "reuse_linear_learned": ("#f2a600", "^"),
    "deep_supervised": ("#ee7fac", "v"),
    "deep_pretrained_token": ("#008a17", "P"),
    "cross_animal": ("#6a4ce2", "X"),
    "reuse_linear_unaligned": ("#ec4647", "<"),
}
HEADLINE = ["scratch_linear", "reuse_linear_classical", "deep_pretrained"]
SPLIT_NAMES = {"val": "validation sessions", "heldout": "held-out sessions"}


def _style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 9, "text.color": INK,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlesize": 10,
        "axes.titleweight": "regular", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
        "grid.linestyle": "-", "xtick.color": INK_2, "ytick.color": INK_2,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "lines.linewidth": 2,
        "lines.markersize": 7, "legend.frameon": False, "legend.fontsize": 8,
        "figure.dpi": 150, "savefig.bbox": "tight", "figure.facecolor": "white",
    })


def load_calibration(results: Path) -> pd.DataFrame:
    files = sorted(results.glob("calibration_*.csv"))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f, dtype={"variant": str}) for f in files], ignore_index=True)
    df["variant"] = df["variant"].fillna("")
    # The final test supersedes validation results once it exists.
    split = "heldout" if (df["split"] == "heldout").any() else "val"
    return df[df["split"] == split]


def _pooled_curves(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Mean over seeds of the pooled-across-sessions metric and its bootstrap interval."""
    lo, hi = ("acc_ci_lo", "acc_ci_hi") if metric == "accuracy" else ("ang_ci_lo", "ang_ci_hi")
    pooled = df[df["session"] == "pooled"]
    return (pooled.groupby(["condition", "label", "variant", "k"])
            .agg(value=(metric, "mean"), lo=(lo, "mean"), hi=(hi, "mean"))
            .reset_index())


def _curve_panel(ax, curves: pd.DataFrame, series: list[tuple[str, str]], metric: str,
                 n_targets: int, direct_labels: bool) -> None:
    """Draw one panel. With `direct_labels` (few series) each line is named at its end
    and gets its interval band; otherwise the figure legend names the lines."""
    ks = sorted(curves["k"].unique())
    ends = []
    for key, name in series:
        part = curves[curves["_series"] == key].sort_values("k")
        if part.empty:
            continue
        color, marker = part["_color"].iloc[0], part["_marker"].iloc[0]
        if direct_labels:
            ax.fill_between(part["k"], part["lo"], part["hi"], color=color, alpha=0.12,
                            linewidth=0)
        ax.plot(part["k"], part["value"], color=color, marker=marker, markeredgecolor="white",
                markeredgewidth=1.2, label=name, solid_capstyle="round")
        ends.append((part["value"].iloc[-1], name))
    ax.set_xscale("symlog", linthresh=5, linscale=0.6)
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.minorticks_off()
    ax.set_xlim(-0.6, max(ks) * 1.15)
    ax.set_xlabel("calibration trials from the new session")
    if metric == "accuracy":
        chance = 1 / n_targets
        ax.axhline(chance, color=INK_2, linewidth=1.5, dashes=(6, 4), zorder=1)
        ax.set_ylim(min(0.3, chance - 0.1) if n_targets == 2 else 0, 1.0)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.set_ylabel("accuracy on test trials")
        ends.append((chance, f"chance {chance:.0%}"))
    else:
        ax.set_ylabel("mean angular error (degrees)")
        ax.set_ylim(0, None)
    # Names sit to the right of the plot, in the neutral ink, spaced so they never overlap.
    # Without direct labels only the chance line is named this way.
    shown = ends if direct_labels else [e for e in ends if e[1].startswith("chance")]
    lo, hi = ax.get_ylim()
    gap = 0.065 * (hi - lo)
    placed: list[float] = []
    for value, name in sorted(shown):
        y = value if not placed else max(value, placed[-1] + gap)
        placed.append(y)
        ax.annotate(name, xy=(1.0, value), xycoords=("axes fraction", "data"),
                    xytext=(1.03, y), textcoords=("axes fraction", "data"),
                    color=INK_2 if name.startswith("chance") else INK, fontsize=8, va="center",
                    annotation_clip=False,
                    arrowprops={"arrowstyle": "-", "color": AXIS, "linewidth": 0.8,
                                "shrinkA": 0, "shrinkB": 2})


def curve_figures(df: pd.DataFrame, out: Path, conditions: list[str], stem: str,
                  title: str, direct_labels: bool) -> list[Path]:
    """One figure per monkey, one panel per session group."""
    paths = []
    base = df[(df["variant"] == "") & df["condition"].isin(conditions)]
    split = SPLIT_NAMES[df["split"].iloc[0]]
    for monkey, mdf in base.groupby("monkey"):
        groups = sorted(mdf["group"].unique(), key=lambda g: ("-2-" not in g, g))
        fig, axes = plt.subplots(1, len(groups), figsize=(5.4 * len(groups), 3.6), squeeze=False)
        for ax, group in zip(axes[0], groups, strict=True):
            gdf = mdf[mdf["group"] == group]
            n_targets = int(gdf["n_targets"].iloc[0])
            metric = "accuracy" if n_targets == 2 else "mean_ang_err_deg"
            curves = _pooled_curves(gdf, metric)
            curves["_series"] = curves["condition"]
            curves["_color"] = curves["condition"].map(lambda c: STYLE[c][0])
            curves["_marker"] = curves["condition"].map(lambda c: STYLE[c][1])
            labels = dict(zip(curves["condition"], curves["label"], strict=False))
            series = [(c, labels[c]) for c in conditions if c in labels]
            _curve_panel(ax, curves, series, metric, n_targets, direct_labels)
            n_sessions = gdf.loc[gdf["session"] != "pooled", "session"].nunique()
            ax.set_title(f"{group}  ({n_sessions} session{'s' if n_sessions != 1 else ''})")
        note = "Lines: mean over seeds, pooled over sessions."
        if direct_labels:
            note += " Bands: 95% bootstrap interval over test trials."
        fig.suptitle(f"Monkey {monkey}: {title}, {split}", x=0.01, ha="left", fontsize=11)
        fig.text(0.01, -0.03, note, color=INK_2, fontsize=8)
        fig.tight_layout(w_pad=9 if direct_labels else 5)
        if not direct_labels:
            handles, names = axes[0][0].get_legend_handles_labels()
            fig.legend(handles, names, loc="upper left", bbox_to_anchor=(1.03, 0.9))
        path = out / f"{stem}_monkey{monkey}.png"
        fig.savefig(path)
        plt.close(fig)
        paths.append(path)
    return paths


def ablation_figure(df: pd.DataFrame, out: Path) -> list[Path]:
    """Pretrained-model variants against the default, for each monkey's two-target groups."""
    abl = df[(df["condition"] == "deep_pretrained") & (df["session"] == "pooled")]
    variants = [v for v in sorted(abl["variant"].unique()) if v]
    if not variants:
        return []
    if len(variants) > 7:
        raise ValueError("more ablation variants than distinguishable colours; plot them in sets")
    order = ["", *variants]
    color_of = {v: list(STYLE.values())[i][0] for i, v in enumerate(order)}
    marker_of = {v: list(STYLE.values())[i][1] for i, v in enumerate(order)}
    paths = []
    for monkey, mdf in abl.groupby("monkey"):
        groups = sorted(mdf["group"].unique())
        fig, axes = plt.subplots(1, len(groups), figsize=(5.4 * len(groups), 3.6), squeeze=False)
        for ax, group in zip(axes[0], groups, strict=True):
            gdf = mdf[mdf["group"] == group]
            n_targets = int(gdf["n_targets"].iloc[0])
            metric = "accuracy" if n_targets == 2 else "mean_ang_err_deg"
            curves = _pooled_curves(gdf, metric)
            curves["_series"] = curves["variant"]
            curves["_color"] = curves["variant"].map(color_of)
            curves["_marker"] = curves["variant"].map(marker_of)
            series = [("", "default"), *[(v, v) for v in variants]]
            _curve_panel(ax, curves, series, metric, n_targets, direct_labels=False)
            ax.set_title(group)
        fig.suptitle(f"Monkey {monkey}: ablations of the pretrained model, "
                     f"{SPLIT_NAMES[df['split'].iloc[0]]}", x=0.01, ha="left", fontsize=11)
        fig.tight_layout(w_pad=5)
        handles, names = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, names, loc="upper left", bbox_to_anchor=(1.03, 0.9))
        path = out / f"ablations_monkey{monkey}.png"
        fig.savefig(path)
        plt.close(fig)
        paths.append(path)
    return paths


def onset_figure(results: Path, out: Path) -> list[Path]:
    path = results / "onset.csv"
    if not path.exists():
        return []
    df = pd.read_csv(path)
    df = df[df["n_targets"] == 2]
    paths = []
    for monkey, mdf in df.groupby("monkey"):
        groups = sorted(mdf["group"].unique())
        fig, ax = plt.subplots(figsize=(5.6, 3.6))
        ends = []
        for (color, marker), group in zip(STYLE.values(), groups, strict=False):
            mean = mdf[mdf["group"] == group].groupby("time_s")[
                ["accuracy", "acc_ci_lo", "acc_ci_hi"]].mean()
            ax.fill_between(mean.index, mean["acc_ci_lo"], mean["acc_ci_hi"], color=color,
                            alpha=0.12, linewidth=0)
            ax.plot(mean.index, mean["accuracy"], color=color, marker=marker,
                    markeredgecolor="white", markeredgewidth=1.2, label=group)
            ends.append((mean.index[-1], mean["accuracy"].iloc[-1], group))
        ax.axhline(0.5, color=INK_2, linewidth=1.5, dashes=(6, 4), zorder=1)
        ax.annotate("chance 50%", xy=(1.0, 0.5), xycoords=("axes fraction", "data"),
                    xytext=(4, 0), textcoords="offset points", color=INK_2, fontsize=8,
                    va="center", annotation_clip=False)
        align = mdf["align"].iloc[0]
        event = "memory period starts" if align == "memory_start" else "last memory image"
        ax.axvline(0, color=AXIS, linewidth=0.8)
        ax.annotate(event, (0, 0.98), xytext=(4, 0), textcoords="offset points", color=INK_2,
                    fontsize=8, va="top")
        ax.set_ylim(0.3, 1.0)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.set_xlabel("time of the last image used (seconds)")
        ax.set_ylabel("cross-validated accuracy")
        ax.set_title(f"Monkey {monkey}: how early direction can be read (linear decoder)")
        if len(groups) > 1:
            ax.legend(loc="lower right")
        fig.tight_layout()
        path = out / f"onset_monkey{monkey}.png"
        fig.savefig(path)
        plt.close(fig)
        paths.append(path)
    return paths


def summary_tables(df: pd.DataFrame, results: Path, out: Path) -> list[Path]:
    """Markdown tables: zero-shot accuracy and trials to significance; the reproduction table."""
    paths = []
    tts_files = sorted(results.glob("tts_*.csv"))
    if tts_files and len(df):
        tts = pd.concat([pd.read_csv(f, dtype={"variant": str}) for f in tts_files],
                        ignore_index=True)
        tts = tts[(tts["split"] == df["split"].iloc[0]) & (tts["session"] == "pooled")]
        tts["variant"] = tts["variant"].fillna("")
        finite = tts["trials_to_significance"].replace(np.inf, np.nan)
        table = (tts.assign(tts=finite)
                 .groupby(["monkey", "group", "label", "variant"])
                 .agg(zero_shot_accuracy=("zero_shot_accuracy", "mean"),
                      trials_to_significance=("tts", "median"),
                      seeds_never_significant=("tts", lambda s: int(s.isna().sum())),
                      seeds=("seed", "nunique"))
                 .reset_index())
        path = out / "summary.md"
        path.write_text(
            f"Pooled over {SPLIT_NAMES[df['split'].iloc[0]]}. Trials to significance is the "
            "median over seeds of the smallest calibration size from which every larger size "
            "is significant (p < 0.05).\n\n" + table.round(3).to_markdown(index=False) + "\n")
        paths.append(path)
    for name in ("reproduction_table", "reproduction_agreement"):
        source = results / f"{name}.csv"
        if source.exists():
            path = out / f"{name}.md"
            path.write_text(pd.read_csv(source).round(3).to_markdown(index=False) + "\n")
            paths.append(path)
    return paths


def make_all(results: str | Path = "results", out: str | Path | None = None) -> list[Path]:
    results = Path(results)
    out = Path(out) if out else results / "figures"
    out.mkdir(parents=True, exist_ok=True)
    _style()
    df = load_calibration(results)
    paths: list[Path] = []
    if len(df):
        paths += curve_figures(df, out, HEADLINE, "headline",
                               "accuracy against calibration trials", direct_labels=True)
        paths += curve_figures(df, out, list(STYLE), "conditions", "all conditions",
                               direct_labels=False)
        paths += ablation_figure(df, out)
    paths += onset_figure(results, out)
    paths += summary_tables(df, results, out)
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", help="defaults to <results>/figures")
    args = parser.parse_args(argv)
    paths = make_all(args.results, args.out)
    if not paths:
        print(f"no result CSVs in {args.results} yet; run the experiments first")
    for path in paths:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
