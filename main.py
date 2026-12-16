"""End-to-end CLI orchestrator for MTTRF: repeated hours, gaps, holiday flag, day-ahead forecasts on the final year."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.core.mttrf_config import HONEST_SET, LGBM_NAME, NAIVE_NAME, MttrfPipelineConfig
from src.core.mttrf_contracts import MttrfEvaluationReport
from src.evaluation.traffic_evaluation import build_mttrf_evaluation_report
from src.ingestion.traffic_loader import load_traffic_records
from src.modeling.traffic_models import (FORWARD_LABEL, SHUFFLED_RAW, SHUFFLED_UNIQUE, build_raw_frame,
                                         predict_forward, predict_shuffled)
from src.visualization.mttrf_static_figures import FIGURE_FILES, render_mttrf_figures


def _primary_kpis(report: MttrfEvaluationReport) -> dict:
    """Headline numbers quoted in the README and the hub."""
    scores = report.scores_df.set_index(["setting", "feature_set", "model"])["mae"]
    holidays = report.holiday_df.set_index(["feature_set", "model", "day_type"])["mae"]
    return {
        "mae_shuffled_raw_lgbm": round(float(scores[(SHUFFLED_RAW, HONEST_SET, LGBM_NAME)]), 1),
        "mae_final_year_lgbm": round(float(scores[(FORWARD_LABEL, HONEST_SET, LGBM_NAME)]), 1),
        "mae_final_year_naive": round(float(scores[(FORWARD_LABEL, HONEST_SET, NAIVE_NAME)]), 1),
        "holiday_mae_flag_as_given": round(float(holidays[("Calendar + lags, holiday as given", LGBM_NAME, "Holiday")]), 1),
        "holiday_mae_whole_day": round(float(holidays[(HONEST_SET, LGBM_NAME, "Holiday")]), 1),
    }


def _records(table: pd.DataFrame) -> list[dict]:
    """JSON-ready rows with rounded floats."""
    return json.loads(table.round(4).to_json(orient="records", date_format="iso"))


def execute_mttrf_pipeline(root_dir: Path) -> dict:
    """Run the full pipeline, write results.json and figures, and return the results dictionary."""
    config = MttrfPipelineConfig.create_default(root_dir)
    records = load_traffic_records(config.paths.raw_path)
    forecasts = pd.concat([
        predict_shuffled(build_raw_frame(records.raw_rows, records.hourly), SHUFFLED_RAW, config.model),
        predict_shuffled(records.hourly.reset_index(), SHUFFLED_UNIQUE, config.model),
        predict_forward(records.hourly, config.model),
    ], ignore_index=True)
    report = build_mttrf_evaluation_report(forecasts, records.hourly)
    results = {
        "dataset": {"raw_rows": len(records.raw_rows), "hours_in_range": len(records.hourly)},
        "audit": _records(records.audit_df),
        "kpis": _primary_kpis(report),
        "scores": _records(report.scores_df),
        "holiday_scores": _records(report.holiday_df),
        "missing_by_year": _records(report.gaps_df),
    }
    config.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    config.paths.results_json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    render_mttrf_figures(report, config.paths.images_dir, config.theme)
    return results


if __name__ == "__main__":
    output = execute_mttrf_pipeline(Path(__file__).parent)
    print(json.dumps({"dataset": output["dataset"], "kpis": output["kpis"]}, indent=2))
    print("Figures:", ", ".join(FIGURE_FILES))
