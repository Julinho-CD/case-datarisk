"""Generate portfolio diagnostics from the official public artifacts.

The script does not retrain models. It reconstructs the official validation
fold used by the current run, then adds business-facing diagnostics: baseline,
threshold operations, calibration, and segment stability.
"""

from __future__ import annotations

import json
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import (
    ARTIFACTS_DIR,
    METRICS_DIR,
    RANDOM_SEED,
    TARGET_COL,
    VAL_PREDICTIONS_BEST_ARTIFACT_PATH,
)
from src.data_access import load_processed_datasets
from src.features import build_features
from src.train import TEMPORAL_VALIDATION_PERIODS, metrics_at_threshold, temporal_holdout_split


BASELINE_COMPARISON_PATH = METRICS_DIR / "baseline_comparison.csv"
THRESHOLD_ANALYSIS_PATH = METRICS_DIR / "threshold_analysis.csv"
CALIBRATION_CURVE_PATH = METRICS_DIR / "calibration_curve.csv"
CALIBRATION_METRICS_PATH = METRICS_DIR / "calibration_metrics.json"
SEGMENT_METRICS_PATH = METRICS_DIR / "segment_metrics.csv"

ARTIFACT_BASELINE_COMPARISON_PATH = ARTIFACTS_DIR / "baseline_comparison.csv"
ARTIFACT_THRESHOLD_ANALYSIS_PATH = ARTIFACTS_DIR / "threshold_analysis.csv"
ARTIFACT_CALIBRATION_CURVE_PATH = ARTIFACTS_DIR / "calibration_curve.csv"
ARTIFACT_CALIBRATION_METRICS_PATH = ARTIFACTS_DIR / "calibration_metrics.json"
ARTIFACT_SEGMENT_METRICS_PATH = ARTIFACTS_DIR / "segment_metrics.csv"


def _safe_auc(metric_fn, y_true: pd.Series, score: pd.Series) -> float | None:
    y = y_true.astype(int)
    if y.nunique(dropna=True) < 2:
        return None
    try:
        return float(metric_fn(y, score.astype(float)))
    except ValueError:
        return None


def _classification_row(
    label: str,
    y_true: pd.Series,
    score: pd.Series,
    y_pred: np.ndarray,
    threshold_description: str,
) -> dict:
    y = y_true.astype(int)
    return {
        "name": label,
        "threshold_description": threshold_description,
        "n_samples": int(len(y)),
        "target_rate": float(y.mean()),
        "positive_rate": float(np.mean(y_pred)),
        "precision": float(precision_score(y, y_pred, zero_division=0)),
        "recall": float(recall_score(y, y_pred, zero_division=0)),
        "f1": float(f1_score(y, y_pred, zero_division=0)),
        "pr_auc": _safe_auc(average_precision_score, y, score),
        "roc_auc": _safe_auc(roc_auc_score, y, score),
    }


def _score_quantile_labels(score: pd.Series, q: int = 5) -> pd.Series:
    labels = [f"Q{i}" for i in range(1, q + 1)]
    try:
        return pd.qcut(score.rank(method="first"), q=q, labels=labels)
    except ValueError:
        return pd.Series(["Indefinido"] * len(score), index=score.index)


def _value_band(values: pd.Series) -> pd.Series:
    try:
        return pd.qcut(values, q=4, duplicates="drop").astype(str)
    except ValueError:
        return pd.Series(["Indefinido"] * len(values), index=values.index)


def _delay_band(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce").fillna(0)
    return pd.cut(
        numeric,
        bins=[-0.1, 0.0, 1.0, 3.0, np.inf],
        labels=["sem atraso previo", "1 atraso", "2-3 atrasos", "4+ atrasos"],
    ).astype(str)


def load_official_validation_frame() -> pd.DataFrame:
    val_pred = pd.read_csv(VAL_PREDICTIONS_BEST_ARTIFACT_PATH)
    labeled_raw, _ = load_processed_datasets()
    train_raw, test_raw = temporal_holdout_split(
        labeled_raw,
        target_col=TARGET_COL,
        n_validation_periods=TEMPORAL_VALIDATION_PERIODS,
    )
    _, test_fe = build_features(train_raw, test_raw)

    if len(test_fe) != len(val_pred):
        raise ValueError("Validation predictions and reconstructed holdout have different row counts.")

    out = test_fe.reset_index(drop=True).copy()
    out["y_true"] = val_pred["y_true"].astype(int).to_numpy()
    out["y_prob"] = val_pred["y_prob"].astype(float).to_numpy()
    out["score_band"] = _score_quantile_labels(out["y_prob"], q=5).astype(str)
    if "VALOR_A_PAGAR" in out.columns:
        out["VALOR_A_PAGAR_FAIXA"] = _value_band(pd.to_numeric(out["VALOR_A_PAGAR"], errors="coerce"))
    if "QTDE_ATRASOS_ANT" in out.columns:
        out["QTDE_ATRASOS_ANT_FAIXA"] = _delay_band(out["QTDE_ATRASOS_ANT"])
    if "SAFRA_REF" in out.columns:
        out["SAFRA_REF"] = pd.to_datetime(out["SAFRA_REF"], errors="coerce").dt.strftime("%Y-%m")
    return out


def build_threshold_analysis(df: pd.DataFrame, thresholds: Iterable[float] | None = None) -> pd.DataFrame:
    y_true = df["y_true"].astype(int).to_numpy()
    y_prob = df["y_prob"].astype(float).to_numpy()
    thresholds = thresholds or np.linspace(0.05, 0.95, 19)
    rows = []
    for threshold in thresholds:
        row = metrics_at_threshold(y_true, y_prob, float(threshold))
        row["threshold"] = float(threshold)
        row["estimated_queue_size"] = int(row["tp"] + row["fp"])
        row["true_positive_count"] = int(row["tp"])
        row["true_negative_count"] = int(row["tn"])
        row["false_positive_count"] = int(row["fp"])
        row["false_negative_count"] = int(row["fn"])
        rows.append(row)
    return pd.DataFrame(rows)[
        [
            "threshold",
            "precision",
            "recall",
            "f1",
            "positive_rate",
            "estimated_queue_size",
            "true_positive_count",
            "true_negative_count",
            "false_positive_count",
            "false_negative_count",
        ]
    ]


def build_baseline_comparison(df: pd.DataFrame, official_threshold: float, model_name: str) -> pd.DataFrame:
    y_true = df["y_true"].astype(int)
    model_score = df["y_prob"].astype(float)
    model_pred = (model_score >= official_threshold).astype(int).to_numpy()
    rows = [
        _classification_row(
            f"Modelo oficial - {model_name}",
            y_true,
            model_score,
            model_pred,
            f"score >= {official_threshold:.2f}",
        )
    ]

    if "QTDE_ATRASOS_ANT" in df.columns:
        baseline_score = pd.to_numeric(df["QTDE_ATRASOS_ANT"], errors="coerce").fillna(0)
        baseline_name = "Baseline de negocio - historico de atraso"
    else:
        baseline_score = pd.to_numeric(df.get("VALOR_A_PAGAR", model_score), errors="coerce").fillna(0)
        baseline_name = "Baseline de negocio - maior valor em aberto"

    queue_size = int(model_pred.sum())
    ranked = baseline_score.rank(method="first", ascending=False)
    baseline_pred = (ranked <= queue_size).astype(int).to_numpy()
    rows.append(
        _classification_row(
            baseline_name,
            y_true,
            baseline_score,
            baseline_pred,
            f"top {queue_size} casos para igualar o tamanho da fila oficial",
        )
    )

    prevalence_score = pd.Series([float(y_true.mean())] * len(y_true))
    rows.append(
        _classification_row(
            "Baseline estatistico - taxa media",
            y_true,
            prevalence_score,
            np.zeros(len(y_true), dtype=int),
            "sem ranking individual; score igual a taxa media",
        )
    )
    out = pd.DataFrame(rows)
    business_pr = float(out["pr_auc"].iloc[1])
    model_pr = float(out.iloc[0]["pr_auc"])
    out["pr_auc_lift_vs_business_baseline"] = model_pr / business_pr if business_pr else np.nan
    return out


def build_calibration(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    work = df[["y_true", "y_prob"]].copy()
    work["calibration_bin"] = _score_quantile_labels(work["y_prob"], q=10).astype(str)
    work["bin_order"] = work["calibration_bin"].str.extract(r"Q(\d+)").astype(int)
    curve = (
        work.groupby("calibration_bin", observed=False)
        .agg(
            n_samples=("y_true", "size"),
            mean_predicted_score=("y_prob", "mean"),
            observed_rate=("y_true", "mean"),
            bin_order=("bin_order", "min"),
        )
        .reset_index()
        .sort_values("bin_order")
        .drop(columns=["bin_order"])
    )
    metrics = {
        "brier_score": float(brier_score_loss(work["y_true"].astype(int), work["y_prob"].astype(float))),
        "interpretation": (
            "O score e util principalmente para ranking e priorizacao. A leitura como probabilidade "
            "absoluta deve ser feita com cautela e exigiria monitoramento e recalibracao em producao."
        ),
    }
    return curve, metrics


def _segment_frame(df: pd.DataFrame, segment_name: str, segment_col: str, official_threshold: float) -> pd.DataFrame:
    rows = []
    for value, group in df.groupby(segment_col, observed=False, dropna=False):
        note = "amostra pequena; interpretar com cautela" if len(group) < 50 else ""
        y_true = group["y_true"].astype(int)
        y_prob = group["y_prob"].astype(float)
        y_pred = (y_prob >= official_threshold).astype(int)
        rows.append(
            {
                "segment_name": segment_name,
                "segment_value": str(value),
                "n_samples": int(len(group)),
                "target_rate": float(y_true.mean()),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "f1": float(f1_score(y_true, y_pred, zero_division=0)),
                "pr_auc": _safe_auc(average_precision_score, y_true, y_prob),
                "roc_auc": _safe_auc(roc_auc_score, y_true, y_prob),
                "positive_rate": float(y_pred.mean()),
                "notes": note,
            }
        )
    return pd.DataFrame(rows)


def build_segment_metrics(df: pd.DataFrame, official_threshold: float) -> pd.DataFrame:
    candidates = [
        ("Safra de validacao", "SAFRA_REF"),
        ("Faixa de score", "score_band"),
        ("Faixa de valor", "VALOR_A_PAGAR_FAIXA"),
        ("Historico de atraso", "QTDE_ATRASOS_ANT_FAIXA"),
        ("Porte", "PORTE"),
        ("Segmento industrial", "SEGMENTO_INDUSTRIAL"),
    ]
    frames = [_segment_frame(df, name, col, official_threshold) for name, col in candidates if col in df.columns]
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["segment_name", "n_samples"], ascending=[True, False]).reset_index(drop=True)


def main() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    best_run = json.loads((METRICS_DIR / "best_run.json").read_text(encoding="utf-8"))
    official_threshold = float(best_run.get("best_threshold", 0.30))

    validation_df = load_official_validation_frame()
    threshold = build_threshold_analysis(validation_df)
    baseline = build_baseline_comparison(
        validation_df,
        official_threshold,
        model_name=str(best_run.get("model_name", "modelo")),
    )
    calibration_curve, calibration_metrics = build_calibration(validation_df)
    segment = build_segment_metrics(validation_df, official_threshold)

    outputs = {
        THRESHOLD_ANALYSIS_PATH: threshold,
        BASELINE_COMPARISON_PATH: baseline,
        CALIBRATION_CURVE_PATH: calibration_curve,
        SEGMENT_METRICS_PATH: segment,
        ARTIFACT_THRESHOLD_ANALYSIS_PATH: threshold,
        ARTIFACT_BASELINE_COMPARISON_PATH: baseline,
        ARTIFACT_CALIBRATION_CURVE_PATH: calibration_curve,
        ARTIFACT_SEGMENT_METRICS_PATH: segment,
    }
    for path, frame in outputs.items():
        frame.to_csv(path, index=False)

    CALIBRATION_METRICS_PATH.write_text(json.dumps(calibration_metrics, indent=2), encoding="utf-8")
    ARTIFACT_CALIBRATION_METRICS_PATH.write_text(json.dumps(calibration_metrics, indent=2), encoding="utf-8")

    print("OK: portfolio diagnostics generated")


if __name__ == "__main__":
    main()
