from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RAW_PATH = Path("data/raw/public/logistics_warehouses_download.bin")
NORMALIZED_RAW_PATH = Path("data/raw/public/logistics_warehouses.csv")
PROCESSED_PATH = Path("data/processed/logistics_warehouses_features.csv")
METRICS_PATH = Path("reports/private_firm_mvp_metrics.json")
SUMMARY_PATH = Path("reports/private_firm_mvp_summary.md")
PREDICTIONS_PATH = Path("reports/private_firm_mvp_predictions.csv")
DOWNLOAD_URL = "https://file.localdata.go.kr/file/download/logistics_warehouses/info"
REFERER_URL = "https://file.localdata.go.kr/file/logistics_warehouses/info"


@dataclass
class ModelArtifacts:
    metrics: dict[str, Any]
    predictions: pd.DataFrame
    feature_frame: pd.DataFrame


def download_raw_if_needed() -> None:
    if RAW_PATH.exists():
        return

    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(
        DOWNLOAD_URL,
        headers={
            "User-Agent": "Mozilla/5.0",
            "Referer": REFERER_URL,
        },
        timeout=60,
    )
    response.raise_for_status()
    RAW_PATH.write_bytes(response.content)


def load_raw() -> pd.DataFrame:
    download_raw_if_needed()
    df = pd.read_csv(RAW_PATH, encoding="cp949")
    NORMALIZED_RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(NORMALIZED_RAW_PATH, index=False, encoding="utf-8-sig")
    return df


def _extract_region(address: str | float) -> str:
    if not isinstance(address, str) or not address.strip():
        return "UNKNOWN"
    parts = address.split()
    if len(parts) >= 2:
        return f"{parts[0]} {parts[1]}"
    return parts[0]


def _to_numeric(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series
    cleaned = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace(r"[^0-9\.\-]", "", regex=True)
        .replace("", pd.NA)
    )
    return pd.to_numeric(cleaned, errors="coerce")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

    data["인허가일자"] = pd.to_datetime(data["인허가일자"], errors="coerce")
    data["폐업일자"] = pd.to_datetime(data["폐업일자"], errors="coerce")
    data["최종수정시점"] = pd.to_datetime(data["최종수정시점"], errors="coerce")
    data["데이터갱신시점"] = pd.to_datetime(data["데이터갱신시점"], errors="coerce")

    data["target_inactive"] = (data["영업상태코드"] != 1).astype(int)
    data["region"] = data["도로명주소"].map(_extract_region)
    data["permit_year"] = data["인허가일자"].dt.year
    data["firm_age_days"] = (
        data["최종수정시점"] - data["인허가일자"]
    ).dt.days
    data["name_len"] = data["사업장명"].fillna("").str.len()
    data["is_corporation"] = (data["법인여부명"] == "법인").astype(int)
    data["road_address_missing"] = data["도로명주소"].isna().astype(int)
    data["phone_missing"] = data["전화번호"].isna().astype(int)
    data["cold_storage_total"] = (
        data["냉동냉장창고동수"].fillna(0) + data["냉동냉장창고면적"].fillna(0)
    )
    data["general_storage_total"] = (
        data["일반창고동수"].fillna(0) + data["일반창고면적"].fillna(0)
    )

    keep_columns = [
        "사업장명",
        "region",
        "법인여부명",
        "데이터갱신구분",
        "업태보관및창고업",
        "업태운송및택배업",
        "업태제조업",
        "업태판매업",
        "냉동냉장창고동수",
        "냉동냉장창고면적",
        "일반창고동수",
        "일반창고면적",
        "보관요율",
        "보관장소면적",
        "직원수",
        "좌표정보(X)",
        "좌표정보(Y)",
        "permit_year",
        "firm_age_days",
        "name_len",
        "is_corporation",
        "road_address_missing",
        "phone_missing",
        "cold_storage_total",
        "general_storage_total",
        "target_inactive",
    ]
    feature_df = data[keep_columns].copy()
    numeric_cols = [
        "업태보관및창고업",
        "업태운송및택배업",
        "업태제조업",
        "업태판매업",
        "냉동냉장창고동수",
        "냉동냉장창고면적",
        "일반창고동수",
        "일반창고면적",
        "보관요율",
        "보관장소면적",
        "직원수",
        "좌표정보(X)",
        "좌표정보(Y)",
        "permit_year",
        "firm_age_days",
        "name_len",
        "is_corporation",
        "road_address_missing",
        "phone_missing",
        "cold_storage_total",
        "general_storage_total",
        "target_inactive",
    ]
    for col in numeric_cols:
        feature_df[col] = _to_numeric(feature_df[col])
    feature_df.to_csv(PROCESSED_PATH, index=False, encoding="utf-8-sig")
    return feature_df


def run_training(feature_df: pd.DataFrame) -> ModelArtifacts:
    target = feature_df["target_inactive"]
    features = feature_df.drop(columns=["target_inactive"])

    numeric_cols = [
        "업태보관및창고업",
        "업태운송및택배업",
        "업태제조업",
        "업태판매업",
        "냉동냉장창고동수",
        "냉동냉장창고면적",
        "일반창고동수",
        "일반창고면적",
        "보관요율",
        "보관장소면적",
        "직원수",
        "좌표정보(X)",
        "좌표정보(Y)",
        "permit_year",
        "firm_age_days",
        "name_len",
        "is_corporation",
        "road_address_missing",
        "phone_missing",
        "cold_storage_total",
        "general_storage_total",
    ]
    categorical_cols = ["사업장명", "region", "법인여부명", "데이터갱신구분"]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_cols,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_cols,
            ),
        ]
    )

    baseline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", DummyClassifier(strategy="most_frequent")),
        ]
    )
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.25, random_state=42, stratify=target
    )

    baseline.fit(X_train, y_train)
    model.fit(X_train, y_train)

    baseline_pred = baseline.predict(X_test)
    baseline_prob = baseline.predict_proba(X_test)[:, 1]
    model_pred = model.predict(X_test)
    model_prob = model.predict_proba(X_test)[:, 1]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_prob = cross_val_predict(
        model, features, target, cv=cv, method="predict_proba"
    )[:, 1]

    metrics = {
        "dataset": {
            "rows": int(len(feature_df)),
            "positive_rate": float(target.mean()),
            "inactive_count": int(target.sum()),
            "active_count": int((1 - target).sum()),
        },
        "baseline": {
            "roc_auc": float(roc_auc_score(y_test, baseline_prob)),
            "pr_auc": float(average_precision_score(y_test, baseline_prob)),
            "precision": float(precision_score(y_test, baseline_pred, zero_division=0)),
            "recall": float(recall_score(y_test, baseline_pred, zero_division=0)),
        },
        "model": {
            "roc_auc": float(roc_auc_score(y_test, model_prob)),
            "pr_auc": float(average_precision_score(y_test, model_prob)),
            "precision": float(precision_score(y_test, model_pred, zero_division=0)),
            "recall": float(recall_score(y_test, model_pred, zero_division=0)),
            "confusion_matrix": confusion_matrix(y_test, model_pred).tolist(),
            "classification_report": classification_report(
                y_test, model_pred, output_dict=True, zero_division=0
            ),
            "cv_roc_auc": float(roc_auc_score(target, cv_prob)),
            "cv_pr_auc": float(average_precision_score(target, cv_prob)),
        },
    }

    predictions = X_test.copy()
    predictions["actual_inactive"] = y_test.values
    predictions["pred_inactive"] = model_pred
    predictions["pred_score"] = model_prob
    predictions = predictions.sort_values("pred_score", ascending=False)

    return ModelArtifacts(metrics=metrics, predictions=predictions, feature_frame=feature_df)


def write_reports(artifacts: ModelArtifacts) -> None:
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with METRICS_PATH.open("w", encoding="utf-8") as fh:
        json.dump(artifacts.metrics, fh, ensure_ascii=False, indent=2)

    artifacts.predictions.to_csv(PREDICTIONS_PATH, index=False, encoding="utf-8-sig")

    dataset = artifacts.metrics["dataset"]
    baseline = artifacts.metrics["baseline"]
    model = artifacts.metrics["model"]
    summary = f"""# Private-Firm MVP Summary

## Dataset

- rows: {dataset["rows"]}
- inactive count: {dataset["inactive_count"]}
- active count: {dataset["active_count"]}
- inactive ratio: {dataset["positive_rate"]:.3f}

## Baseline

- ROC-AUC: {baseline["roc_auc"]:.4f}
- PR-AUC: {baseline["pr_auc"]:.4f}
- Precision: {baseline["precision"]:.4f}
- Recall: {baseline["recall"]:.4f}

## Logistic Model

- ROC-AUC: {model["roc_auc"]:.4f}
- PR-AUC: {model["pr_auc"]:.4f}
- Precision: {model["precision"]:.4f}
- Recall: {model["recall"]:.4f}
- CV ROC-AUC: {model["cv_roc_auc"]:.4f}
- CV PR-AUC: {model["cv_pr_auc"]:.4f}

## Note

- This MVP validates the end-to-end workflow on a real public file dataset.
- The current label is `current inactive status`, not a full future-event panel label.
- Leakage-prone closure-date features were excluded from training.
- The contest-grade model should extend this pipeline to multi-source and time-based labels.
"""
    SUMMARY_PATH.write_text(summary, encoding="utf-8")


def main() -> None:
    df = load_raw()
    feature_df = build_features(df)
    artifacts = run_training(feature_df)
    write_reports(artifacts)
    print(json.dumps(artifacts.metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
