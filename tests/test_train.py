import pandas as pd

from src.config import TARGET_COL
from src.train import HOLDOUT_TEST_SIZE, split_summary, stratified_holdout_split, temporal_holdout_split


def test_stratified_holdout_split_uses_80_20_ratio():
    df = pd.DataFrame(
        {
            "row_id": range(100),
            TARGET_COL: [0] * 80 + [1] * 20,
        }
    )

    train_df, test_df = stratified_holdout_split(
        df,
        target_col=TARGET_COL,
        test_size=HOLDOUT_TEST_SIZE,
        seed=42,
    )

    assert len(train_df) == 80
    assert len(test_df) == 20
    assert abs(train_df[TARGET_COL].mean() - df[TARGET_COL].mean()) < 0.01
    assert abs(test_df[TARGET_COL].mean() - df[TARGET_COL].mean()) < 0.01


def test_split_summary_reports_expected_metadata():
    train_df = pd.DataFrame({TARGET_COL: [0, 1, 0, 0]})
    test_df = pd.DataFrame({TARGET_COL: [1]})

    summary = split_summary(train_df, test_df)

    assert summary["n_total_labeled"] == 5
    assert summary["n_train"] == 4
    assert summary["n_test"] == 1
    assert summary["train_share"] == 0.8
    assert summary["test_share"] == 0.2
    assert summary["train_positive_rate"] == 0.25
    assert summary["test_positive_rate"] == 1.0


def test_temporal_holdout_split_uses_latest_periods():
    df = pd.DataFrame(
        {
            "SAFRA_REF": pd.date_range("2021-01-01", periods=12, freq="MS").repeat(10),
            TARGET_COL: ([0] * 9 + [1]) * 12,
        }
    )

    train_df, test_df = temporal_holdout_split(
        df,
        target_col=TARGET_COL,
        n_validation_periods=3,
    )

    assert train_df["SAFRA_REF"].min() == pd.Timestamp("2021-01-01")
    assert train_df["SAFRA_REF"].max() == pd.Timestamp("2021-09-01")
    assert test_df["SAFRA_REF"].min() == pd.Timestamp("2021-10-01")
    assert test_df["SAFRA_REF"].max() == pd.Timestamp("2021-12-01")
    assert len(train_df) == 90
    assert len(test_df) == 30
