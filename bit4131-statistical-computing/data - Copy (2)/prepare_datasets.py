"""Prepare reproducible datasets for BIT 4131 Topics 3 and 6.

Exports:
1. breast_cancer_diagnostic.csv (Real open data: UCI Breast Cancer Wisconsin via scikit-learn)
2. diabetes_clinical.csv (Real open data: UCI Diabetes clinical dataset via scikit-learn)
3. network_monitoring_counts.csv (Synthetic discrete count data for Binomial/Poisson fitting, seed=4131)
4. paired_workshop_scores.csv (Synthetic pre/post assessment data for paired hypothesis testing, seed=4131)
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes


def clean_column_name(name: str) -> str:
    """Normalize feature names to snake_case."""
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def export_uci_breast_cancer(data_dir: Path) -> None:
    """Export UCI Breast Cancer Wisconsin (Diagnostic) dataset."""
    bunch = load_breast_cancer(as_frame=True)
    df = bunch.frame.copy()
    df.columns = [clean_column_name(c) for c in df.columns]
    # In sklearn, target 0 = malignant, 1 = benign
    df["diagnosis"] = df["target"].map({0: "malignant", 1: "benign"})
    out_path = data_dir / "breast_cancer_diagnostic.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {out_path.name}: shape={df.shape}")


def export_uci_diabetes(data_dir: Path) -> None:
    """Export unscaled UCI Diabetes clinical dataset."""
    bunch = load_diabetes(as_frame=True, scaled=False)
    df = bunch.frame.copy()
    df.columns = [clean_column_name(c) for c in df.columns]
    df["sex_label"] = df["sex"].map({1.0: "female", 2.0: "male"}).fillna("other")
    out_path = data_dir / "diabetes_clinical.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {out_path.name}: shape={df.shape}")


def export_synthetic_counts(data_dir: Path, seed: int = 4131) -> None:
    """Generate reproducible discrete count dataset for Binomial & Poisson analysis."""
    rng = np.random.default_rng(seed)
    n_hours = 200
    packets_inspected = 25
    true_drop_prob = 0.12
    true_arrival_rate = 4.6

    dropped_packets = rng.binomial(n=packets_inspected, p=true_drop_prob, size=n_hours)
    ticket_arrivals = rng.poisson(lam=true_arrival_rate, size=n_hours)
    df = pd.DataFrame(
        {
            "hour_id": np.arange(1, n_hours + 1),
            "packets_inspected": packets_inspected,
            "dropped_packets": dropped_packets,
            "ticket_arrivals": ticket_arrivals,
        }
    )
    out_path = data_dir / "network_monitoring_counts.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {out_path.name}: shape={df.shape}")


def export_synthetic_paired_scores(data_dir: Path, seed: int = 4131) -> None:
    """Generate reproducible pre/post workshop scores for paired t-test demonstration."""
    rng = np.random.default_rng(seed + 1)
    n_students = 36
    pre_score = np.clip(np.round(rng.normal(loc=61.5, scale=9.5, size=n_students), 1), 30, 95)
    gain = rng.normal(loc=8.2, scale=4.8, size=n_students)
    post_score = np.clip(np.round(pre_score + gain, 1), 35, 100)
    df = pd.DataFrame(
        {
            "student_id": [f"STU-{i:03d}" for i in range(1, n_students + 1)],
            "pre_test_score": pre_score,
            "post_test_score": post_score,
            "score_gain": np.round(post_score - pre_score, 1),
        }
    )
    out_path = data_dir / "paired_workshop_scores.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {out_path.name}: shape={df.shape}")


def main() -> None:
    data_dir = Path(__file__).resolve().parent
    export_uci_breast_cancer(data_dir)
    export_uci_diabetes(data_dir)
    export_synthetic_counts(data_dir)
    export_synthetic_paired_scores(data_dir)


if __name__ == "__main__":
    main()
