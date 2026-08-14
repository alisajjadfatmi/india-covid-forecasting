from __future__ import annotations

import json
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd


COVID_URL = "https://api.covid19india.org/v4/min/timeseries.min.json"
MOBILITY_URLS = {
    2020: "https://www.gstatic.com/covid19/mobility/2020_IN_Region_Mobility_Report.csv",
    2021: "https://www.gstatic.com/covid19/mobility/2021_IN_Region_Mobility_Report.csv",
}
MOBILITY_COLUMNS = {
    "retail_and_recreation_percent_change_from_baseline": "retail_mobility",
    "workplaces_percent_change_from_baseline": "workplace_mobility",
    "residential_percent_change_from_baseline": "residential_mobility",
}


def _download(url: str, path: Path, refresh: bool) -> Path:
    if path.exists() and not refresh:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=120) as response:
        path.write_bytes(response.read())
    return path


def _load_cases(path: Path, states: list[str]) -> tuple[pd.DataFrame, int]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for state in states:
        for date, values in raw[state]["dates"].items():
            confirmed = values.get("delta", {}).get("confirmed", 0)
            rows.append((state, date, confirmed))

    cases = pd.DataFrame(rows, columns=["state", "date", "cases"])
    cases["date"] = pd.to_datetime(cases["date"])
    start = pd.Timestamp("2020-03-01")
    last_date = cases["date"].max()
    last_sunday = last_date - pd.Timedelta(days=(last_date.weekday() + 1) % 7)

    full_index = pd.MultiIndex.from_product(
        [states, pd.date_range(start, last_sunday, freq="D")],
        names=["state", "date"],
    )
    daily = cases.groupby(["state", "date"])["cases"].sum().reindex(full_index, fill_value=0)
    weekly = daily.groupby(["state", pd.Grouper(level="date", freq="W-SUN")]).sum().reset_index()
    negative_weeks = int((weekly["cases"] < 0).sum())
    weekly["cases"] = weekly["cases"].clip(lower=0)
    return weekly, negative_weeks


def _load_mobility(paths: list[Path], reference: pd.DataFrame) -> pd.DataFrame:
    usecols = ["sub_region_1", "sub_region_2", "date", *MOBILITY_COLUMNS]
    daily = pd.concat((pd.read_csv(path, usecols=usecols) for path in paths), ignore_index=True)
    daily = daily[daily["sub_region_1"].notna() & daily["sub_region_2"].isna()].copy()
    name_to_code = dict(zip(reference["mobility_name"], reference["state"]))
    daily["state"] = daily["sub_region_1"].map(name_to_code)
    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily.rename(columns=MOBILITY_COLUMNS).dropna(subset=["state"])

    mobility = list(MOBILITY_COLUMNS.values())
    return (
        daily.groupby(["state", pd.Grouper(key="date", freq="W-SUN")])[mobility]
        .mean()
        .reset_index()
    )


def prepare_weekly_panel(root: Path, refresh: bool = False) -> tuple[pd.DataFrame, dict]:
    """Download, clean and join cases, mobility and population at state-week level."""
    reference = pd.read_csv(root / "data/reference/state_population_2011.csv")
    states = reference["state"].tolist()
    raw_dir = root / "data/raw"
    case_path = _download(COVID_URL, raw_dir / "covid_timeseries.json", refresh)
    mobility_paths = [
        _download(url, raw_dir / f"mobility_{year}.csv", refresh)
        for year, url in MOBILITY_URLS.items()
    ]

    cases, negative_weeks = _load_cases(case_path, states)
    mobility = _load_mobility(mobility_paths, reference)
    panel = cases.merge(mobility, on=["state", "date"], how="left")
    panel = panel.merge(
        reference[["state", "state_name", "population_2011"]],
        on="state",
        how="left",
        validate="many_to_one",
    )
    panel = panel.sort_values(["state", "date"]).reset_index(drop=True)

    expected_rows = len(states) * panel["date"].nunique()
    if len(panel) != expected_rows or panel["population_2011"].isna().any():
        raise ValueError("State-week panel is incomplete after integration")

    quality = {
        "states": len(states),
        "weeks": int(panel["date"].nunique()),
        "start_week": panel["date"].min().date().isoformat(),
        "end_week": panel["date"].max().date().isoformat(),
        "negative_weekly_totals_clipped": negative_weeks,
        "mobility_values_missing_pct": round(
            100 * panel[list(MOBILITY_COLUMNS.values())].isna().mean().mean(), 2
        ),
    }
    return panel, quality
