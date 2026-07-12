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

from src.private_firm_mvp_v2 import DOWNLOAD_SPECS, _extract_region, _load_one, _to_numeric


GENERAL_RESTAURANTS_RAW = Path("data/raw/public/general_restaurants_download.bin")
GENERAL_RESTAURANTS_SAMPLE = Path("data/raw/public/general_restaurants_sample.csv")
GENERAL_RESTAURANTS_NROWS = 50000

PROCESSED_PATH = Path("data/processed/private_firm_mvp_v4_features.csv")
METRICS_PATH = Path("reports/private_firm_mvp_v4_metrics.json")
SUMMARY_PATH = Path("reports/private_firm_mvp_v4_summary.md")
PREDICTIONS_PATH = Path("reports/private_firm_mvp_v4_predictions.csv")

ANCHOR_DATE = pd.Timestamp("2024-01-01")
HORIZON_DAYS = 365


@dataclass
class Artifacts:
    metrics: dict[str, Any]
    predictions: pd.DataFrame
    feature_frame: pd.DataFrame


def _load_base_frames() -> list[pd.DataFrame]:
    return [_load_one(name, spec) for name, spec in DOWNLOAD_SPECS.items()]


def _load_restaurant_sample() -> pd.DataFrame:
    if not GENERAL_RESTAURANTS_SAMPLE.exists():
        df = pd.read_csv(
            GENERAL_RESTAURANTS_RAW,
            encoding="cp949",
            nrows=GENERAL_RESTAURANTS_NROWS,
            low_memory=False,
            on_bad_lines="skip",
        )
        GENERAL_RESTAURANTS_SAMPLE.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(GENERAL_RESTAURANTS_SAMPLE, index=False, encoding="utf-8-sig")
    else:
        df = pd.read_csv(GENERAL_RESTAURANTS_SAMPLE, encoding="utf-8-sig", low_memory=False)
    df["source_dataset"] = "general_restaurants_sample"
    return df


def load_all() -> pd.DataFrame:
    frames = _load_base_frames()
    frames.append(_load_restaurant_sample())
    return pd.concat(frames, ignore_index=True, sort=False)


def build_future_label_frame(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

    legal_col = pd.Series(index=data.index, dtype="object")
    if "법인여부명" in data.columns:
        legal_col = data["법인여부명"]
    if "법인구분명" in data.columns:
        legal_col = legal_col.fillna(data["법인구분명"])

    category_col = pd.Series(index=data.index, dtype="object")
    for col in ["업체유형명", "구분명", "업태구분명", "위생업태명"]:
        if col in data.columns:
            category_col = category_col.fillna(data[col])

    data["인허가일자"] = pd.to_datetime(data["인허가일자"], errors="coerce")
    data["폐업일자"] = pd.to_datetime(data["폐업일자"], errors="coerce")
    data["최종수정시점"] = pd.to_datetime(data["최종수정시점"], errors="coerce")

    horizon_end = ANCHOR_DATE + pd.Timedelta(days=HORIZON_DAYS)
    eligible = (
        data["인허가일자"].notna()
        & (data["인허가일자"] <= ANCHOR_DATE)
        & data["최종수정시점"].notna()
        & (data["최종수정시점"] >= horizon_end)
        & (data["폐업일자"].isna() | (data["폐업일자"] >= ANCHOR_DATE))
    )
    data = data.loc[eligible].copy()

    data["target_future_closure_1y"] = (
        data["폐업일자"].notna()
        & (data["폐업일자"] >= ANCHOR_DATE)
        & (data["폐업일자"] <= horizon_end)
    ).astype(int)

    data["region"] = data["도로명주소"].map(_extract_region)
    data["legal_form"] = legal_col.loc[data.index].fillna("UNKNOWN")
    data["subtype"] = category_col.loc[data.index].fillna("UNKNOWN")
    data["permit_year"] = data["인허가일자"].dt.year
    data["permit_age_days_at_anchor"] = (ANCHOR_DATE - data["인허가일자"]).dt.days
    data["name_len"] = data["사업장명"].fillna("").str.len()
    data["phone_missing"] = data["전화번호"].isna().astype(int)
    data["road_address_missing"] = data["도로명주소"].isna().astype(int)

    numeric_candidates = [
        "좌표정보(X)",
        "좌표정보(Y)",
        "직원수",
        "자본금",
        "소재지면적",
        "냉동냉장창고동수",
        "냉동냉장창고면적",
        "일반창고동수",
        "일반창고면적",
        "보관요율",
        "보관장소면적",
        "업태보관및창고업",
        "업태운송및택배업",
        "업태제조업",
        "업태판매업",
        "공장사무직직원수",
        "공장생산직직원수",
        "공장판매직직원수",
        "남성종사자수",
        "여성종사자수",
        "보증액",
        "본사직원수",
        "시설총규모",
        "월세액",
    ]
    for col in numeric_candidates:
        if col not in data.columns:
            data[col] = pd.NA
        data[col] = _to_numeric(data[col])

    data["storage_area_total"] = data["냉동냉장창고면적"].fillna(0) + data["일반창고면적"].fillna(0)
    data["storage_building_total"] = data["냉동냉장창고동수"].fillna(0) + data["일반창고동수"].fillna(0)
    data["restaurant_staff_total"] = (
        data["공장사무직직원수"].fillna(0)
        + data["공장생산직직원수"].fillna(0)
        + data["공장판매직직원수"].fillna(0)
        + data["남성종사자수"].fillna(0)
        + data["여성종사자수"].fillna(0)
        + data["본사직원수"].fillna(0)
    )

    frame = data[
        [
            "source_dataset",
            "region",
            "legal_form",
            "subtype",
            "데이터갱신구분",
            "permit_year",
            "permit_age_days_at_anchor",
            "name_len",
            "phone_missing",
            "road_address_missing",
            "좌표정보(X)",
            "좌표정보(Y)",
            "직원수",
            "자본금",
            "소재지면적",
            "냉동냉장창고동수",
            "냉동냉장창고면적",
            "일반창고동수",
            "일반창고면적",
            "보관요율",
            "보관장소면적",
            "업태보관및창고업",
            "업태운송및택배업",
            "업태제조업",
            "업태판매업",
            "공장사무직직원수",
            "공장생산직직원수",
            "공장판매직직원수",
            "남성종사자수",
            "여성종사자수",
            "보증액",
            "본사직원수",
            "시설총규모",
            "월세액",
            "storage_area_total",
            "storage_building_total",
            "restaurant_staff_total",
            "target_future_closure_1y",
        ]
    ].copy()
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(PROCESSED_PATH, index=False, encoding="utf-8-sig")
    return frame


def _build_pipeline() -> Pipeline:
    numeric_cols = [
        "permit_year",
        "permit_age_days_at_anchor",
        "name_len",
        "phone_missing",
        "road_address_missing",
        "좌표정보(X)",
        "좌표정보(Y)",
        "직원수",
        "자본금",
        "소재지면적",
        "냉동냉장창고동수",
        "냉동냉장창고면적",
        "일반창고동수",
        "일반창고면적",
        "보관요율",
        "보관장소면적",
        "업태보관및창고업",
        "업태운송및택배업",
        "업태제조업",
        "업태판매업",
        "공장사무직직원수",
        "공장생산직직원수",
        "공장판매직직원수",
        "남성종사자수",
        "여성종사자수",
        "보증액",
        "본사직원수",
        "시설총규모",
        "월세액",
        "storage_area_total",
        "storage_building_total",
        "restaurant_staff_total",
    ]
    categorical_cols = ["source_dataset", "region", "legal_form", "subtype", "데이터갱신구분"]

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
            "by_source": feature_df.groupby("source_dataset")["target_future_closure_1y"].agg(["count", "mean", "sum"]).to_dict("index"),
        },
        "random_split": _metric_dict(y_test, pred, prob),
        "cross_validation": {
            "roc_auc": float(roc_auc_score(target, cv_prob)),
            "pr_auc": float(average_precision_score(target, cv_prob)),
        },
    }

    predictions = X_test.copy()
    predictions["actual_future_closure_1y"] = y_test.values
    predictions["pred_future_closure_1y"] = pred
    predictions["pred_score"] = prob
    predictions = predictions.sort_values("pred_score", ascending=False)
    return Artifacts(metrics=metrics, predictions=predictions, feature_frame=feature_df)


def write_reports(artifacts: Artifacts) -> None:
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with METRICS_PATH.open("w", encoding="utf-8") as fh:
        json.dump(artifacts.metrics, fh, ensure_ascii=False, indent=2)
    artifacts.predictions.to_csv(PREDICTIONS_PATH, index=False, encoding="utf-8-sig")

    dataset = artifacts.metrics["dataset"]
    rs = artifacts.metrics["random_split"]
    cv = artifacts.metrics["cross_validation"]
    lines = [
        "# Private-Firm MVP V4 Summary",
        "",
        "## Label",
        f"- anchor date: {artifacts.metrics['label_definition']['anchor_date']}",
        f"- horizon: {artifacts.metrics['label_definition']['horizon_days']} days",
        "",
        "## Dataset",
        f"- rows: {dataset['rows']}",
        f"- positive count: {dataset['positive_count']}",
        f"- negative count: {dataset['negative_count']}",
        f"- positive ratio: {dataset['positive_rate']:.3f}",
        "",
        "## Random Split",
        f"- ROC-AUC: {rs['roc_auc']:.4f}",
        f"- PR-AUC: {rs['pr_auc']:.4f}",
        f"- Precision: {rs['precision']:.4f}",
        f"- Recall: {rs['recall']:.4f}",
        "",
        "## Cross Validation",
        f"- ROC-AUC: {cv['roc_auc']:.4f}",
        f"- PR-AUC: {cv['pr_auc']:.4f}",
        "",
        "## Note",
        "- This V4 MVP adds a real general-restaurant public sample on top of the prior three-license datasets.",
        "- The restaurant dataset is a partial but actual download from the public source, not a fabricated mock sample.",
        "- The purpose of V4 is to verify whether adding a large, heterogeneous public source changes the future-closure setup.",
    ]
    SUMMARY_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    raw = load_all()
    frame = build_future_label_frame(raw)
    artifacts = train_and_evaluate(frame)
    write_reports(artifacts)
    print(json.dumps(artifacts.metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
