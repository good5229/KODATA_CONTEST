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

FEATURE_PATH = Path("data/processed/private_firm_full_industry_training_frame.csv")
METRICS_PATH = Path("reports/private_firm_full_industry_metrics.json")
SUMMARY_PATH = Path("reports/private_firm_full_industry_summary_eval.md")
PREDICTIONS_PATH = Path("reports/private_firm_full_industry_predictions.csv")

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


def _effective_nunique(series: pd.Series) -> int:
    cleaned = series.replace("MISSING", pd.NA).dropna()
    return int(cleaned.nunique(dropna=True))


def build_future_label_frame(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["permit_date"] = pd.to_datetime(data["permit_date"], errors="coerce")
    data["closure_date"] = pd.to_datetime(data["closure_date"], errors="coerce")
    data["last_modified_at"] = pd.to_datetime(data["last_modified_at"], errors="coerce")

    horizon_end = ANCHOR_DATE + pd.Timedelta(days=HORIZON_DAYS)
    eligible = (
        data["permit_date"].notna()
        & (data["permit_date"] <= ANCHOR_DATE)
        & data["last_modified_at"].notna()
        & (data["last_modified_at"] >= horizon_end)
        & (data["closure_date"].isna() | (data["closure_date"] >= ANCHOR_DATE))
    )
    data = data.loc[eligible].copy()

    data["target_future_closure_1y"] = (
        data["closure_date"].notna()
        & (data["closure_date"] >= ANCHOR_DATE)
        & (data["closure_date"] <= horizon_end)
    ).astype(int)
    data["permit_age_days_at_anchor"] = (ANCHOR_DATE - data["permit_date"]).dt.days

    keep_cols = [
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
        "target_future_closure_1y",
    ]
    feature_df = data[keep_cols].copy()
    for col in CATEGORICAL_FEATURE_COLS:
        feature_df[col] = feature_df[col].astype("string").fillna("MISSING")
    FEATURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    feature_df.to_csv(FEATURE_PATH, index=False, encoding="utf-8-sig")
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


def _metric_dict(y_true: pd.Series, y_pred: Any, y_prob: Any) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
    }


def train_and_evaluate(feature_df: pd.DataFrame) -> Artifacts:
    target = feature_df["target_future_closure_1y"]
    features = feature_df.drop(columns=["target_future_closure_1y"])
    model = _build_pipeline()

    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.25, random_state=42, stratify=target
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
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
        feature_df.groupby(["ksic10_full_code", "ksic10_mapping_level"])["target_future_closure_1y"]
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
            "horizon_days": HORIZON_DAYS,
            "target": "closure within next 365 days",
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
            "by_division": feature_df.groupby(["ksic10_division_code", "ksic10_division_name"])["target_future_closure_1y"].agg(["count", "mean", "sum"]).reset_index().to_dict("records"),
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
    predictions["actual_future_closure_1y"] = y_test.values
    predictions["pred_future_closure_1y"] = pred
    predictions["pred_score"] = prob
    predictions = predictions.sort_values("pred_score", ascending=False)
    return Artifacts(metrics=metrics, predictions=predictions, feature_frame=feature_df)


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
        f"- horizon: {artifacts.metrics['label_definition']['horizon_days']} days",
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
        f"- ROC-AUC: {random_split['roc_auc']:.4f}",
        f"- PR-AUC: {random_split['pr_auc']:.4f}",
        f"- Precision: {random_split['precision']:.4f}",
        f"- Recall: {random_split['recall']:.4f}",
        "",
        "## Cross Validation",
        f"- ROC-AUC: {cv['roc_auc']:.4f}",
        f"- PR-AUC: {cv['pr_auc']:.4f}",
        "",
        "## By KSIC10 Division (CV-based)",
    ])
    for code, payload in artifacts.metrics["by_division_cv"].items():
        lines.append(
            f"- {code} | {payload['division_name']} | rows={payload['rows']} | positives={payload['positive_count']} | ROC-AUC={payload['roc_auc']:.4f} | PR-AUC={payload['pr_auc']:.4f}"
        )
    lines.extend(["", "## Leave-One-Division-Out"])
    if artifacts.metrics["leave_one_division_out"]:
        for code, payload in artifacts.metrics["leave_one_division_out"].items():
            lines.append(
                f"- {code} | {payload['division_name']} | rows={payload['rows']} | positives={payload['positive_count']} | ROC-AUC={payload['roc_auc']:.4f} | PR-AUC={payload['pr_auc']:.4f} | Precision={payload['precision']:.4f} | Recall={payload['recall']:.4f}"
            )
    else:
        lines.append("- Not enough label variation to run leave-one-division-out for every KSIC division.")
    SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run() -> Artifacts:
    harmonized = build_full_industry_frame()
    feature_df = build_future_label_frame(harmonized)
    artifacts = train_and_evaluate(feature_df)
    write_reports(artifacts)
    return artifacts
