from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data import prepare_weekly_panel
from src.forecast import build_model_table, forecast_next_week, run_backtest
from src.visualize import plot_national_backtest, plot_spatiotemporal_cases, plot_state_error


ROOT = Path(__file__).resolve().parent


def main(refresh: bool = False) -> None:
    panel, quality = prepare_weekly_panel(ROOT, refresh=refresh)
    table = build_model_table(panel)
    predictions, summary, folds, states = run_backtest(table)
    next_week = forecast_next_week(table)

    data_dir = ROOT / "data/processed"
    result_dir = ROOT / "results"
    figure_dir = result_dir / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    panel.to_csv(data_dir / "weekly_panel.csv", index=False)
    table.to_csv(data_dir / "model_table.csv", index=False)
    predictions.to_csv(result_dir / "backtest_predictions.csv", index=False)
    summary.to_csv(result_dir / "metrics_summary.csv", index=False)
    folds.to_csv(result_dir / "metrics_by_fold.csv", index=False)
    states.to_csv(result_dir / "metrics_by_state.csv", index=False)
    next_week.to_csv(result_dir / "next_week_forecast.csv", index=False)
    (result_dir / "data_quality.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")

    plot_national_backtest(predictions, figure_dir / "national_backtest.png")
    plot_state_error(states, figure_dir / "state_error.png")
    plot_spatiotemporal_cases(panel, figure_dir / "spatiotemporal_cases.png")
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the state-level COVID-19 forecast workflow")
    parser.add_argument("--refresh", action="store_true", help="redownload cached source files")
    main(refresh=parser.parse_args().refresh)
