from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.private_firm_full_industry import build_full_industry_frame


ANCHOR_DATE = pd.Timestamp("2024-01-01")
HORIZON_DAYS = 365
DEFAULT_HORIZON_MONTHS = 12
MONTHLY_HORIZONS = tuple(range(1, 13))

FEATURE_PATH = Path("data/processed/private_firm_full_industry_training_frame.csv")
METRICS_PATH = Path("reports/private_firm_full_industry_metrics.json")
SUMMARY_PATH = Path("reports/private_firm_full_industry_summary_eval.md")
PREDICTIONS_PATH = Path("reports/private_firm_full_industry_predictions.csv")
MONTHLY_METRICS_PATH = Path("reports/private_firm_full_industry_monthly_metrics.json")
MONTHLY_SUMMARY_PATH = Path("reports/private_firm_full_industry_monthly_summary.md")
MONTHLY_SUMMARY_CSV_PATH = Path("reports/private_firm_full_industry_monthly_summary.csv")
MONTHLY_SCORES_PATH = Path("reports/private_firm_full_industry_monthly_scores.csv")

IDENTIFIER_COLS = [
    "source_dataset",
    "business_name",
    "road_address",
    "phone_number",
    "ksic10_section_code",
    "ksic10_division_code",
    "ksic10_division_name",
    "ksic10_full_code",
]

CATEGORICAL_FEATURE_COLS = [
    "source_dataset",
    "ksic10_section_code",
    "ksic10_section_name",
    "ksic10_full_code",
    "ksic10_mapping_level",
    "ksic10_mapping_status",
    "ksic10_detected_granularity",
    "ksic10_division_code",
    "ksic10_division_name",
    "ksic10_group_code",
    "ksic10_group_name",
    "ksic10_class_code",
    "ksic10_class_name",
    "ksic10_subclass_code",
    "ksic10_subclass_name",
    "region",
    "legal_form",
    "subtype",
    "status_name",
    "detail_status_name",
]

NUMERIC_FEATURE_COLS = [
    "permit_year",
    "permit_age_days_at_anchor",
    "name_len",
    "phone_missing",
    "road_address_missing",
    "coord_x",
    "coord_y",
    "employee_count",
    "capital_amount",
    "site_area",
]


@dataclass
class Artifacts:
    metrics: dict[str, Any]
    predictions: pd.DataFrame
    feature_frame: pd.DataFrame
    scores: pd.DataFrame


def _effective_nunique(series: pd.Series) -> int:
    cleaned = series.replace("MISSING", pd.NA).dropna()
    return int(cleaned.nunique(dropna=True))


def _target_col(horizon_months: int) -> str:
    return f"target_future_closure_{horizon_months}m"


def _score_col(horizon_months: int) -> str:
    return f"predicted_closure_probability_{horizon_months}m"


def build_future_label_frame(
    df: pd.DataFrame,
    horizon_months: int = DEFAULT_HORIZON_MONTHS,
    observation_months: int | None = None,
    feature_path: Path = FEATURE_PATH,
) -> pd.DataFrame:
    data = df.copy()
    data["permit_date"] = pd.to_datetime(data["permit_date"], errors="coerce")
    data["closure_date"] = pd.to_datetime(data["closure_date"], errors="coerce")
    data["last_modified_at"] = pd.to_datetime(data["last_modified_at"], errors="coerce")

    if observation_months is None:
        observation_months = horizon_months
    horizon_end = ANCHOR_DATE + pd.DateOffset(months=horizon_months) - pd.Timedelta(days=1)
    observation_end = ANCHOR_DATE + pd.DateOffset(months=observation_months) - pd.Timedelta(days=1)
    eligible = (
        data["permit_date"].notna()
        & (data["permit_date"] <= ANCHOR_DATE)
        & data["last_modified_at"].notna()
        & (data["last_modified_at"] >= observation_end)
        & (data["closure_date"].isna() | (data["closure_date"] >= ANCHOR_DATE))
    )
    data = data.loc[eligible].copy()

    target_col = _target_col(horizon_months)
    data[target_col] = (
        data["closure_date"].notna()
        & (data["closure_date"] >= ANCHOR_DATE)
        & (data["closure_date"] <= horizon_end)
    ).astype(int)
    data["permit_age_days_at_anchor"] = (ANCHOR_DATE - data["permit_date"]).dt.days

    keep_cols = [
        "source_dataset",
        "business_name",
        "road_address",
        "phone_number",
        "ksic10_section_code",
        "ksic10_section_name",
        "ksic10_full_code",
        "ksic10_mapping_level",
        "ksic10_mapping_status",
        "ksic10_detected_granularity",
        "ksic10_division_code",
        "ksic10_division_name",
        "ksic10_group_code",
        "ksic10_group_name",
        "ksic10_class_code",
        "ksic10_class_name",
        "ksic10_subclass_code",
        "ksic10_subclass_name",
        "region",
        "legal_form",
        "subtype",
        "status_name",
        "detail_status_name",
        "permit_year",
        "permit_age_days_at_anchor",
        "name_len",
        "road_address_missing",
        "phone_missing",
        "coord_x",
        "coord_y",
        "employee_count",
        "capital_amount",
        "site_area",
        target_col,
    ]
    feature_df = data[keep_cols].copy()
    for col in CATEGORICAL_FEATURE_COLS:
        feature_df[col] = feature_df[col].astype("string").fillna("MISSING")
    feature_path.parent.mkdir(parents=True, exist_ok=True)
    feature_df.to_csv(feature_path, index=False, encoding="utf-8-sig")
    return feature_df


def _build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERIC_FEATURE_COLS,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL_FEATURE_COLS,
            ),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )


def _metric_dict(y_true: pd.Series, y_pred: Any, y_prob: Any) -> dict[str, float | None]:
    roc_auc = None
    if y_true.nunique() >= 2:
        roc_auc = float(roc_auc_score(y_true, y_prob))
    return {
        "roc_auc": roc_auc,
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
    }


def _format_metric(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "NA"
    return f"{value:.4f}"


def train_and_evaluate(feature_df: pd.DataFrame, horizon_months: int = DEFAULT_HORIZON_MONTHS) -> Artifacts:
    target_col = _target_col(horizon_months)
    score_col = _score_col(horizon_months)
    target = feature_df[target_col]
    features = feature_df.drop(columns=[target_col])
    model = _build_pipeline()
    min_class_count = int(target.value_counts().min()) if target.nunique() >= 2 else 0
    if target.nunique() < 2 or min_class_count < 2:
        baseline_probability = float(target.mean()) if len(target) else 0.0
        predictions = features.copy()
        predictions[f"actual_future_closure_{horizon_months}m"] = target.values
        predictions[f"pred_future_closure_{horizon_months}m"] = 0
        predictions["pred_score"] = baseline_probability
        scores = features[IDENTIFIER_COLS].copy()
        scores[score_col] = baseline_probability
        metrics = {
            "label_definition": {
                "anchor_date": str(ANCHOR_DATE.date()),
                "horizon_months": horizon_months,
                "horizon_days": int((ANCHOR_DATE + pd.DateOffset(months=horizon_months) - pd.Timedelta(days=1) - ANCHOR_DATE).days),
                "target": f"closure within next {horizon_months} month(s)",
            },
            "dataset": {
                "rows": int(len(feature_df)),
                "positive_rate": float(target.mean()) if len(target) else 0.0,
                "positive_count": int(target.sum()),
                "negative_count": int((1 - target).sum()),
                "ksic10_division_count": _effective_nunique(features["ksic10_division_code"]),
                "ksic10_group_count": _effective_nunique(features["ksic10_group_code"]),
                "ksic10_class_count": _effective_nunique(features["ksic10_class_code"]),
                "ksic10_subclass_count": _effective_nunique(features["ksic10_subclass_code"]),
                "ksic10_full_code_count": _effective_nunique(features["ksic10_full_code"]),
                "ksic10_mapping_level_distribution": features["ksic10_mapping_level"].dropna().value_counts().to_dict(),
                "ksic10_mapping_status_distribution": features["ksic10_mapping_status"].dropna().value_counts().to_dict(),
                "by_division": feature_df.groupby(["ksic10_division_code", "ksic10_division_name"])[target_col].agg(["count", "mean", "sum"]).reset_index().to_dict("records"),
                "by_full_code": [],
            },
            "random_split": {"roc_auc": None, "pr_auc": None, "precision": None, "recall": None},
            "cross_validation": {"roc_auc": None, "pr_auc": None},
            "by_division_cv": {},
            "leave_one_division_out": {},
            "evaluation_note": "Not enough positive/negative samples to train a stratified model for this horizon.",
        }
        return Artifacts(metrics=metrics, predictions=predictions, feature_frame=feature_df, scores=scores)

    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.25, random_state=42, stratify=target
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]

    cv = StratifiedKFold(n_splits=min(5, min_class_count), shuffle=True, random_state=42)
    cv_prob = cross_val_predict(model, features, target, cv=cv, method="predict_proba")[:, 1]

    by_division_metrics: dict[str, Any] = {}
    for division in sorted(features["ksic10_division_code"].dropna().unique().tolist()):
        mask = features["ksic10_division_code"] == division
        if target.loc[mask].nunique() < 2:
            continue
        local_prob = cv_prob[mask]
        local_pred = (local_prob >= 0.5).astype(int)
        division_name = features.loc[mask, "ksic10_division_name"].iloc[0]
        by_division_metrics[str(division)] = {
            "division_name": division_name,
            "rows": int(mask.sum()),
            "positive_count": int(target.loc[mask].sum()),
            **_metric_dict(target.loc[mask], local_pred, local_prob),
        }

    by_full_code = (
        feature_df.groupby(["ksic10_full_code", "ksic10_mapping_level"])[target_col]
        .agg(["count", "mean", "sum"])
        .reset_index()
        .rename(columns={"count": "rows", "mean": "positive_rate", "sum": "positive_count"})
    )

    leave_one_division_out: dict[str, Any] = {}
    unique_divisions = sorted(features["ksic10_division_code"].dropna().unique().tolist())
    for division in unique_divisions:
        test_mask = features["ksic10_division_code"] == division
        train_mask = ~test_mask
        if target.loc[test_mask].nunique() < 2 or target.loc[train_mask].nunique() < 2:
            continue
        local_model = _build_pipeline()
        local_model.fit(features.loc[train_mask], target.loc[train_mask])
        local_pred = local_model.predict(features.loc[test_mask])
        local_prob = local_model.predict_proba(features.loc[test_mask])[:, 1]
        leave_one_division_out[str(division)] = {
            "division_name": features.loc[test_mask, "ksic10_division_name"].iloc[0],
            "rows": int(test_mask.sum()),
            "positive_count": int(target.loc[test_mask].sum()),
            **_metric_dict(target.loc[test_mask], local_pred, local_prob),
        }

    metrics = {
        "label_definition": {
            "anchor_date": str(ANCHOR_DATE.date()),
            "horizon_months": horizon_months,
            "horizon_days": int((ANCHOR_DATE + pd.DateOffset(months=horizon_months) - pd.Timedelta(days=1) - ANCHOR_DATE).days),
            "target": f"closure within next {horizon_months} month(s)",
        },
        "dataset": {
            "rows": int(len(feature_df)),
            "positive_rate": float(target.mean()),
            "positive_count": int(target.sum()),
            "negative_count": int((1 - target).sum()),
            "ksic10_division_count": _effective_nunique(features["ksic10_division_code"]),
            "ksic10_group_count": _effective_nunique(features["ksic10_group_code"]),
            "ksic10_class_count": _effective_nunique(features["ksic10_class_code"]),
            "ksic10_subclass_count": _effective_nunique(features["ksic10_subclass_code"]),
            "ksic10_full_code_count": _effective_nunique(features["ksic10_full_code"]),
            "ksic10_mapping_level_distribution": features["ksic10_mapping_level"].dropna().value_counts().to_dict(),
            "ksic10_mapping_status_distribution": features["ksic10_mapping_status"].dropna().value_counts().to_dict(),
            "by_division": feature_df.groupby(["ksic10_division_code", "ksic10_division_name"])[target_col].agg(["count", "mean", "sum"]).reset_index().to_dict("records"),
            "by_full_code": by_full_code.to_dict("records"),
        },
        "random_split": _metric_dict(y_test, pred, prob),
        "cross_validation": {
            "roc_auc": float(roc_auc_score(target, cv_prob)),
            "pr_auc": float(average_precision_score(target, cv_prob)),
        },
        "by_division_cv": by_division_metrics,
        "leave_one_division_out": leave_one_division_out,
    }

    predictions = X_test.copy()
    predictions[f"actual_future_closure_{horizon_months}m"] = y_test.values
    predictions[f"pred_future_closure_{horizon_months}m"] = pred
    predictions["pred_score"] = prob
    predictions = predictions.sort_values("pred_score", ascending=False)

    full_model = _build_pipeline()
    full_model.fit(features, target)
    scores = features[IDENTIFIER_COLS].copy()
    scores[score_col] = full_model.predict_proba(features)[:, 1]
    scores = scores.sort_values(score_col, ascending=False)
    return Artifacts(metrics=metrics, predictions=predictions, feature_frame=feature_df, scores=scores)


def write_reports(artifacts: Artifacts) -> None:
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(artifacts.metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    artifacts.predictions.to_csv(PREDICTIONS_PATH, index=False, encoding="utf-8-sig")

    dataset = artifacts.metrics["dataset"]
    random_split = artifacts.metrics["random_split"]
    cv = artifacts.metrics["cross_validation"]
    lines = [
        "# Full Industry KSIC10 Evaluation Summary",
        "",
        "## Label",
        f"- anchor date: {artifacts.metrics['label_definition']['anchor_date']}",
        f"- horizon: {artifacts.metrics['label_definition'].get('horizon_months', 12)} month(s) / {artifacts.metrics['label_definition']['horizon_days']} days",
        "",
        "## Dataset",
        f"- rows: {dataset['rows']}",
        f"- positive count: {dataset['positive_count']}",
        f"- negative count: {dataset['negative_count']}",
        f"- positive ratio: {dataset['positive_rate']:.4f}",
        f"- KSIC10 divisions: {dataset['ksic10_division_count']}",
        f"- KSIC10 groups: {dataset['ksic10_group_count']}",
        f"- KSIC10 classes: {dataset['ksic10_class_count']}",
        f"- KSIC10 subclasses: {dataset['ksic10_subclass_count']}",
        f"- KSIC10 full-code values: {dataset['ksic10_full_code_count']}",
        "",
        "## By KSIC10 Mapping Unit",
    ]
    for row in dataset["by_full_code"]:
        lines.append(
            f"- {row['ksic10_full_code']} | level={row['ksic10_mapping_level']} | rows={int(row['rows'])} | positives={int(row['positive_count'])} | rate={row['positive_rate']:.4f}"
        )
    lines.extend([
        "",
        "## Random Split",
        f"- ROC-AUC: {_format_metric(random_split['roc_auc'])}",
        f"- PR-AUC: {_format_metric(random_split['pr_auc'])}",
        f"- Precision: {_format_metric(random_split['precision'])}",
        f"- Recall: {_format_metric(random_split['recall'])}",
        "",
        "## Cross Validation",
        f"- ROC-AUC: {_format_metric(cv['roc_auc'])}",
        f"- PR-AUC: {_format_metric(cv['pr_auc'])}",
        "",
        "## By KSIC10 Division (CV-based)",
    ])
    for code, payload in artifacts.metrics["by_division_cv"].items():
        lines.append(
            f"- {code} | {payload['division_name']} | rows={payload['rows']} | positives={payload['positive_count']} | ROC-AUC={_format_metric(payload['roc_auc'])} | PR-AUC={_format_metric(payload['pr_auc'])}"
        )
    lines.extend(["", "## Leave-One-Division-Out"])
    if artifacts.metrics["leave_one_division_out"]:
        for code, payload in artifacts.metrics["leave_one_division_out"].items():
            lines.append(
                f"- {code} | {payload['division_name']} | rows={payload['rows']} | positives={payload['positive_count']} | ROC-AUC={_format_metric(payload['roc_auc'])} | PR-AUC={_format_metric(payload['pr_auc'])} | Precision={_format_metric(payload['precision'])} | Recall={_format_metric(payload['recall'])}"
            )
    else:
        lines.append("- Not enough label variation to run leave-one-division-out for every KSIC division.")
    SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run() -> Artifacts:
    harmonized = build_full_industry_frame()
    feature_df = build_future_label_frame(harmonized, horizon_months=DEFAULT_HORIZON_MONTHS)
    artifacts = train_and_evaluate(feature_df, horizon_months=DEFAULT_HORIZON_MONTHS)
    write_reports(artifacts)
    return artifacts


def run_monthly_horizons() -> dict[str, Any]:
    harmonized = build_full_industry_frame()
    monthly_metrics: list[dict[str, Any]] = []
    monthly_score_frames: list[pd.DataFrame] = []

    for horizon_months in MONTHLY_HORIZONS:
        feature_path = Path(f"data/processed/private_firm_full_industry_training_frame_{horizon_months}m.csv")
        feature_df = build_future_label_frame(
            harmonized,
            horizon_months=horizon_months,
            observation_months=max(MONTHLY_HORIZONS),
            feature_path=feature_path,
        )
        artifacts = train_and_evaluate(feature_df, horizon_months=horizon_months)
        metrics = artifacts.metrics
        monthly_metrics.append(metrics)

        score_col = _score_col(horizon_months)
        score_frame = artifacts.scores.copy()
        score_frame["horizon_months"] = horizon_months
        score_frame["score_column"] = score_col
        monthly_score_frames.append(score_frame)

    summary_rows = []
    for metrics in monthly_metrics:
        dataset = metrics["dataset"]
        cv = metrics["cross_validation"]
        random_split = metrics["random_split"]
        summary_rows.append(
            {
                "horizon_months": metrics["label_definition"]["horizon_months"],
                "horizon_days": metrics["label_definition"]["horizon_days"],
                "rows": dataset["rows"],
                "positive_count": dataset["positive_count"],
                "positive_rate": dataset["positive_rate"],
                "cv_roc_auc": cv["roc_auc"],
                "cv_pr_auc": cv["pr_auc"],
                "random_split_roc_auc": random_split["roc_auc"],
                "random_split_pr_auc": random_split["pr_auc"],
                "random_split_precision": random_split["precision"],
                "random_split_recall": random_split["recall"],
            }
        )
    summary = pd.DataFrame(summary_rows)

    MONTHLY_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    MONTHLY_METRICS_PATH.write_text(json.dumps(monthly_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    summary.to_csv(MONTHLY_SUMMARY_CSV_PATH, index=False, encoding="utf-8-sig")
    if monthly_score_frames:
        pd.concat(monthly_score_frames, ignore_index=True).to_csv(MONTHLY_SCORES_PATH, index=False, encoding="utf-8-sig")

    lines = [
        "# Monthly Closure Risk Evaluation Summary",
        "",
        f"- anchor date: {ANCHOR_DATE.date()}",
        "- horizons: 1 to 12 months",
        "",
        "## Horizon Metrics",
    ]
    for row in summary_rows:
        lines.append(
            "- "
            f"{row['horizon_months']}m | rows={row['rows']} | positives={row['positive_count']} "
            f"| positive_rate={row['positive_rate']:.4f} "
            f"| CV ROC-AUC={_format_metric(row['cv_roc_auc'])} "
            f"| CV PR-AUC={_format_metric(row['cv_pr_auc'])}"
        )
    lines.extend(
        [
            "",
            "## Output Files",
            f"- metrics: {MONTHLY_METRICS_PATH}",
            f"- summary csv: {MONTHLY_SUMMARY_CSV_PATH}",
            f"- scores: {MONTHLY_SCORES_PATH}",
        ]
    )
    MONTHLY_SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {"monthly_metrics": monthly_metrics, "summary": summary}
