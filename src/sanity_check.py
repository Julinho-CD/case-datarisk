import importlib
import json
from py_compile import compile as py_compile

from src.config import (
    ARTIFACTS_DIR,
    BEST_MODEL_ARTIFACT_PATH,
    METRICS_DIR,
    MODEL_COMPARISON_PATH,
    PROJECT_ROOT,
    PUBLIC_TEST_SCORES_ARTIFACT_PATH,
    VAL_PREDICTIONS_BEST_ARTIFACT_PATH,
)
from src.data_access import check_official_data_availability, load_processed_datasets


def check_imports():
    for module_name in [
        "src.data_access",
        "src.make_dataset",
        "src.train",
        "src.evaluate",
        "src.predict",
        "src.portfolio_metrics",
        "app.loaders",
        "app.pages.stability",
    ]:
        importlib.import_module(module_name)


def check_official_data():
    check_official_data_availability()
    train, test = load_processed_datasets(source="remote", refresh=False, prefer_local_processed=False)
    if train.empty or test.empty:
        raise RuntimeError("Official data source is reachable, but the processed tables are empty.")


def check_artifacts():
    required_files = [
        METRICS_DIR / "model_info.json",
        METRICS_DIR / "best_run.json",
        METRICS_DIR / "validation_metrics.json",
        MODEL_COMPARISON_PATH,
        BEST_MODEL_ARTIFACT_PATH,
        VAL_PREDICTIONS_BEST_ARTIFACT_PATH,
        PUBLIC_TEST_SCORES_ARTIFACT_PATH,
        ARTIFACTS_DIR / "baseline_comparison.csv",
        ARTIFACTS_DIR / "threshold_analysis.csv",
        ARTIFACTS_DIR / "calibration_curve.csv",
        ARTIFACTS_DIR / "calibration_metrics.json",
        ARTIFACTS_DIR / "segment_metrics.csv",
    ]
    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(f"Required project artifact is missing: {path}")

    best_run = json.loads((METRICS_DIR / "best_run.json").read_text(encoding="utf-8"))
    if not str(best_run.get("run_id", "")).strip():
        raise ValueError("Best-run artifact does not include a run_id.")


def check_app_entrypoint():
    for path in [PROJECT_ROOT / "streamlit_app.py", PROJECT_ROOT / "app" / "streamlit_app.py"]:
        if not path.exists():
            raise FileNotFoundError(f"Streamlit entrypoint not found: {path}")
        py_compile(str(path), doraise=True)


def main():
    checks = [
        ("Imports", check_imports),
        ("Official Data", check_official_data),
        ("Artifacts", check_artifacts),
        ("App Entrypoint", check_app_entrypoint),
    ]

    failures: list[str] = []
    for label, fn in checks:
        try:
            fn()
            print(f"[OK] {label}")
        except Exception as exc:
            failures.append(f"[FAIL] {label}: {exc}")

    if failures:
        print("\n".join(failures))
        raise SystemExit(1)

    print("Sanity check passed. Repository is ready for public demo validation.")


if __name__ == "__main__":
    main()
