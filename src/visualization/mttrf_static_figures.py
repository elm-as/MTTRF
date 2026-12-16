"""Static 300 DPI figures: missing hours per year, error by setting and day type, and the Thanksgiving week."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.core.mttrf_config import FEATURE_SETS, HONEST_SET, LGBM_NAME, NAIVE_NAME, PlotThemeConfig
from src.core.mttrf_contracts import MttrfEvaluationReport

FIGURE_FILES: tuple[str, ...] = ("mttrf_missing_hours.png", "mttrf_error_by_setting.png", "mttrf_thanksgiving_week.png")


def _style_axis(axis, theme: PlotThemeConfig) -> None:
    """Shared axis styling."""
    axis.set_facecolor(theme.surface_bg)
    axis.grid(axis="y", color="#E2E8F0", linewidth=0.8)
    axis.spines[["top", "right"]].set_visible(False)


def plot_missing_hours(report: MttrfEvaluationReport, theme: PlotThemeConfig) -> plt.Figure:
    """Share of hours with no record, per year."""
    table = report.gaps_df
    fig, axis = plt.subplots(figsize=(9, 4.4), facecolor=theme.page_bg)
    bars = axis.bar(table["year"].astype(str), table["missing_pct"], color=theme.amber)
    axis.bar_label(bars, fmt="%.1f%%", fontsize=8, padding=3)
    axis.set_ylabel("Hours with no record (%)")
    axis.set_ylim(0, 70)
    axis.set_title("Most of 2014 and 2015 is missing: lags and folds must respect the gaps", loc="left",
                   fontweight="bold", color=theme.navy, fontsize=11)
    _style_axis(axis, theme)
    return fig


def plot_error_by_setting(report: MttrfEvaluationReport, theme: PlotThemeConfig) -> plt.Figure:
    """Left: MAE of the honest LightGBM per validation. Right: final-year MAE on holidays vs other days."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8), facecolor=theme.page_bg)
    scores = report.scores_df[(report.scores_df["feature_set"] == HONEST_SET) & (report.scores_df["model"] == LGBM_NAME)]
    bars = left.bar([s.replace(", ", "\n") for s in scores["setting"]], scores["mae"], color=(theme.rose, theme.amber, theme.teal))
    left.bar_label(bars, fmt="%.0f", fontsize=8, padding=3)
    left.set_ylabel("MAE (vehicles per hour)")
    left.set_title("Same model, three validations", loc="left", fontweight="bold", color=theme.navy)
    left.tick_params(axis="x", labelsize=7)
    _style_axis(left, theme)
    table = report.holiday_df
    labels = [(fs, LGBM_NAME) for fs in FEATURE_SETS] + [(HONEST_SET, NAIVE_NAME)]
    names = [f"LightGBM\n{fs.replace('Calendar + lags, ', '')}" for fs in FEATURE_SETS] + [NAIVE_NAME.replace(" last", "\nlast")]
    for offset, (day, color) in zip((-0.2, 0.2), (("Other day", theme.slate), ("Holiday", theme.rose))):
        values = [table.loc[(table["feature_set"] == fs) & (table["model"] == m) & (table["day_type"] == day), "mae"].iloc[0]
                  for fs, m in labels]
        bars = right.bar([i + offset for i in range(len(labels))], values, width=0.38, color=color, label=day)
        right.bar_label(bars, fmt="%.0f", fontsize=7, padding=2)
    right.set_xticks(range(len(labels)), names, fontsize=7)
    right.set_title("Final year: holidays drive the error", loc="left", fontweight="bold", color=theme.navy)
    right.legend(frameon=False, fontsize=8)
    _style_axis(right, theme)
    return fig


def plot_thanksgiving_week(report: MttrfEvaluationReport, theme: PlotThemeConfig) -> plt.Figure:
    """Observed volume, the naive forecast and LightGBM with each holiday encoding over Thanksgiving 2017."""
    trace = report.trace_df
    fig, axis = plt.subplots(figsize=(11, 4.6), facecolor=theme.page_bg)
    observed = trace[trace["model"] == NAIVE_NAME]
    axis.plot(observed["date_time"], observed["observed"], color=theme.navy, linewidth=2, label="Observed")
    axis.plot(observed["date_time"], observed["forecast"], color=theme.slate, linewidth=1, linestyle=":", label=NAIVE_NAME)
    for fs, color in zip(list(FEATURE_SETS)[:2], (theme.rose, theme.teal)):
        part = trace[(trace["model"] == LGBM_NAME) & (trace["feature_set"] == fs)]
        axis.plot(part["date_time"], part["forecast"], color=color, linewidth=1.3, label=f"LightGBM, {fs.split(', ')[1]}")
    axis.set_ylabel("Vehicles per hour")
    axis.set_title("Thanksgiving 2017: last week's pattern puts a rush hour on the holiday, LightGBM does not",
                   loc="left", fontweight="bold", color=theme.navy, fontsize=10)
    axis.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    _style_axis(axis, theme)
    return fig


def render_mttrf_figures(report: MttrfEvaluationReport, images_dir: Path, theme: PlotThemeConfig) -> list[Path]:
    """Write the three figures and return their paths."""
    images_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, builder in zip(FIGURE_FILES, (plot_missing_hours, plot_error_by_setting, plot_thanksgiving_week)):
        fig = builder(report, theme)
        fig.tight_layout()
        fig.savefig(images_dir / name, dpi=theme.dpi, facecolor=fig.get_facecolor())
        plt.close(fig)
        paths.append(images_dir / name)
    return paths
