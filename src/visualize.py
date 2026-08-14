from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd


COLORS = {"actual": "#12355B", "model": "#E4572E", "baseline": "#7A8B99"}


def _finish(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_national_backtest(predictions: pd.DataFrame, path: Path) -> None:
    weekly = predictions.groupby("target_week")[["target_cases", "persistence", "mobility_boost"]].sum()
    fig, ax = plt.subplots(figsize=(8.2, 3.5))
    ax.plot(weekly.index, weekly["target_cases"] / 1_000, color=COLORS["actual"], lw=2.5, label="Actual")
    ax.plot(weekly.index, weekly["mobility_boost"] / 1_000, color=COLORS["model"], lw=2, label="Boosted model")
    ax.plot(weekly.index, weekly["persistence"] / 1_000, color=COLORS["baseline"], lw=1.5, ls="--", label="Persistence")
    ax.set(title="One-week-ahead backtest across India's second wave", ylabel="Weekly cases (thousands)")
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="upper right")
    _finish(fig, path)


def plot_state_error(state_metrics: pd.DataFrame, path: Path) -> None:
    top = (
        state_metrics[state_metrics["model"] == "mobility_boost"]
        .nlargest(12, "actual_cases")["state_name"]
    )
    shown = state_metrics[state_metrics["state_name"].isin(top)]
    values = shown.pivot(index="state_name", columns="model", values="wape_pct")
    values = values.sort_values("mobility_boost")

    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    y = np.arange(len(values))
    ax.hlines(y, values["mobility_boost"], values["persistence"], color="#C8D0D8", lw=2)
    ax.scatter(values["persistence"], y, color=COLORS["baseline"], s=30, label="Persistence")
    ax.scatter(values["mobility_boost"], y, color=COLORS["model"], s=34, label="Boosted model")
    ax.set(yticks=y, yticklabels=values.index, xlabel="WAPE (%)", title="Error across the 12 highest-burden states")
    ax.grid(axis="x", alpha=0.25)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(frameon=False, ncol=2, loc="lower right")
    _finish(fig, path)


def plot_spatiotemporal_cases(panel: pd.DataFrame, path: Path) -> None:
    top_states = (
        panel[["state", "state_name", "population_2011"]]
        .drop_duplicates()
        .nlargest(15, "population_2011")["state"]
    )
    shown = panel[panel["state"].isin(top_states)].copy()
    shown["cases_per_100k"] = 100_000 * shown["cases"] / shown["population_2011"]
    matrix = shown.pivot(index="state_name", columns="date", values="cases_per_100k")
    matrix = matrix.loc[matrix.max(axis=1).sort_values().index]

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    image = ax.imshow(np.log1p(matrix), aspect="auto", cmap="YlOrRd", interpolation="nearest")
    ticks = np.linspace(0, matrix.shape[1] - 1, 6, dtype=int)
    ax.set(yticks=np.arange(len(matrix)), yticklabels=matrix.index)
    ax.set(xticks=ticks, xticklabels=[matrix.columns[i].strftime("%b %Y") for i in ticks])
    ax.set_title("Reported cases shifted across states and time")
    colorbar = fig.colorbar(image, ax=ax, pad=0.02)
    colorbar.set_label("log(weekly cases per 100k + 1)")
    ax.tick_params(axis="both", length=0)
    _finish(fig, path)
