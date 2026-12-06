"""four-class response-function classifier.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline


PROJECT_DIR = Path("/Users/linyuxin/Desktop/IDS/term project")
WORKBOOK = PROJECT_DIR / "labeling_sample_200_12_5_final.xlsx"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "classifier"

SEED = 42
N_SPLITS = 5
LABEL_COL = "final_response_function"
TEXT_COL = "comment_text"
GROUP_COL = "thread_id"

LABEL_ORDER = [
    "informational_support",
    "reassurance_support",
    "personal_experience",
    "critical_evaluation",
]


def build_pipeline() -> Pipeline:
    """Create the course TF-IDF + logistic-regression pipeline."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    min_df=5,
                    max_df=0.9,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    n_jobs=1,
                    random_state=SEED,
                ),
            ),
        ]
    )


def metric_row(y_true: pd.Series, y_pred: np.ndarray, fold: int | str) -> dict:
    """Return fold-level multiclass metrics."""
    return {
        "fold": fold,
        "n_test": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(
            y_true, y_pred, labels=LABEL_ORDER, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(
            y_true, y_pred, labels=LABEL_ORDER, average="macro", zero_division=0
        ),
        "macro_f1": f1_score(
            y_true, y_pred, labels=LABEL_ORDER, average="macro", zero_division=0
        ),
        "weighted_precision": precision_score(
            y_true, y_pred, labels=LABEL_ORDER, average="weighted", zero_division=0
        ),
        "weighted_recall": recall_score(
            y_true, y_pred, labels=LABEL_ORDER, average="weighted", zero_division=0
        ),
        "weighted_f1": f1_score(
            y_true, y_pred, labels=LABEL_ORDER, average="weighted", zero_division=0
        ),
    }


def save_confusion_matrix(matrix: np.ndarray, path: Path) -> None:
    """Save a readable 4-by-4 confusion-matrix figure."""
    short_labels = [
        "information",
        "reassurance",
        "experience",
        "critical",
    ]
    fig, ax = plt.subplots(figsize=(8.5, 7.2))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(short_labels)),
        yticks=np.arange(len(short_labels)),
        xticklabels=short_labels,
        yticklabels=short_labels,
        xlabel="Predicted response function",
        ylabel="Human-coded response function",
        title="Four-class out-of-fold confusion matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(
                col,
                row,
                f"{matrix[row, col]:d}",
                ha="center",
                va="center",
                color="white" if matrix[row, col] > threshold else "black",
            )
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    raw = pd.read_excel(WORKBOOK, sheet_name="Labeling")
    data = raw.loc[
        raw["final_include_in_training"].astype(str).str.lower().eq("yes")
    ].copy()
    data[TEXT_COL] = data[TEXT_COL].fillna("").astype(str).str.strip()
    data[LABEL_COL] = data[LABEL_COL].fillna("").astype(str).str.strip()
    data[GROUP_COL] = data[GROUP_COL].astype(str)

    invalid_labels = sorted(set(data[LABEL_COL]) - set(LABEL_ORDER))
    if invalid_labels:
        raise ValueError(f"Unexpected final labels: {invalid_labels}")
    if data[TEXT_COL].eq("").any():
        raise ValueError("Included training rows contain blank comment_text.")
    if data["sample_id"].duplicated().any():
        raise ValueError("sample_id is not unique in the training data.")

    class_summary = (
        data.groupby(LABEL_COL, observed=True)
        .agg(n_comments=("sample_id", "size"), n_threads=(GROUP_COL, "nunique"))
        .reindex(LABEL_ORDER)
        .reset_index()
    )
    class_summary.to_csv(OUTPUT_DIR / "classifier_class_summary.csv", index=False)

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=SEED,
    )

    predictions = []
    fold_metrics = []
    fold_counts = []

    for fold, (train_index, test_index) in enumerate(
        splitter.split(data[TEXT_COL], data[LABEL_COL], groups=data[GROUP_COL]),
        start=1,
    ):
        train = data.iloc[train_index]
        test = data.iloc[test_index]

        train_threads = set(train[GROUP_COL])
        test_threads = set(test[GROUP_COL])
        if train_threads & test_threads:
            raise RuntimeError(f"Thread leakage detected in fold {fold}.")

        for partition, frame in [("train", train), ("test", test)]:
            counts = frame[LABEL_COL].value_counts().reindex(LABEL_ORDER, fill_value=0)
            if (counts == 0).any():
                missing = counts[counts == 0].index.tolist()
                raise RuntimeError(
                    f"Fold {fold} {partition} partition lacks categories: {missing}"
                )
            for label, count in counts.items():
                fold_counts.append(
                    {
                        "fold": fold,
                        "partition": partition,
                        "response_function": label,
                        "n_comments": int(count),
                        "n_threads": int(
                            frame.loc[frame[LABEL_COL].eq(label), GROUP_COL].nunique()
                        ),
                    }
                )

        model = build_pipeline()
        model.fit(train[TEXT_COL], train[LABEL_COL])
        predicted = model.predict(test[TEXT_COL])
        probabilities = model.predict_proba(test[TEXT_COL])
        class_positions = {
            label: position
            for position, label in enumerate(model.named_steps["classifier"].classes_)
        }

        fold_output = test[
            [
                "sample_id",
                "thread_id",
                "utterance_id",
                "thread_title",
                TEXT_COL,
                LABEL_COL,
            ]
        ].copy()
        fold_output["fold"] = fold
        fold_output["predicted_response_function"] = predicted
        fold_output["prediction_correct"] = (
            fold_output[LABEL_COL] == fold_output["predicted_response_function"]
        )
        for label in LABEL_ORDER:
            fold_output[f"prob_{label}"] = probabilities[:, class_positions[label]]
        predictions.append(fold_output)
        fold_metrics.append(metric_row(test[LABEL_COL], predicted, fold))

    oof = pd.concat(predictions, ignore_index=True).sort_values("sample_id")
    if len(oof) != len(data) or oof["sample_id"].nunique() != len(data):
        raise RuntimeError("Out-of-fold predictions do not cover every training case once.")

    oof.to_csv(OUTPUT_DIR / "classifier_oof_predictions.csv", index=False)
    pd.DataFrame(fold_counts).to_csv(
        OUTPUT_DIR / "classifier_fold_class_counts.csv", index=False
    )

    metrics_table = pd.DataFrame(fold_metrics)
    metrics_table = pd.concat(
        [
            metrics_table,
            pd.DataFrame(
                [
                    metric_row(
                        oof[LABEL_COL],
                        oof["predicted_response_function"],
                        "all_oof",
                    )
                ]
            ),
        ],
        ignore_index=True,
    )
    metrics_table.to_csv(OUTPUT_DIR / "classifier_fold_metrics.csv", index=False)

    report = classification_report(
        oof[LABEL_COL],
        oof["predicted_response_function"],
        labels=LABEL_ORDER,
        output_dict=True,
        zero_division=0,
    )
    report_table = pd.DataFrame(report).T.reset_index(names="category_or_average")
    report_table.to_csv(OUTPUT_DIR / "classifier_classification_report.csv", index=False)

    matrix = confusion_matrix(
        oof[LABEL_COL], oof["predicted_response_function"], labels=LABEL_ORDER
    )
    matrix_table = pd.DataFrame(
        matrix,
        index=[f"actual_{label}" for label in LABEL_ORDER],
        columns=[f"predicted_{label}" for label in LABEL_ORDER],
    )
    matrix_table.to_csv(OUTPUT_DIR / "classifier_confusion_matrix_counts.csv")

    row_totals = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(
        matrix,
        row_totals,
        out=np.zeros_like(matrix, dtype=float),
        where=row_totals != 0,
    )
    normalized_table = pd.DataFrame(
        normalized,
        index=[f"actual_{label}" for label in LABEL_ORDER],
        columns=[f"predicted_{label}" for label in LABEL_ORDER],
    )
    normalized_table.to_csv(OUTPUT_DIR / "classifier_confusion_matrix_normalized.csv")
    save_confusion_matrix(matrix, OUTPUT_DIR / "classifier_confusion_matrix.png")

    receipt = {
        "input_workbook": str(WORKBOOK),
        "input_sheet": "Labeling",
        "n_included_comments": int(len(data)),
        "n_threads": int(data[GROUP_COL].nunique()),
        "labels": LABEL_ORDER,
        "random_seed": SEED,
        "validation": "5-fold StratifiedGroupKFold grouped by thread_id",
        "tfidf": {"lowercase": True, "min_df": 5, "max_df": 0.9},
        "classifier": "LogisticRegression(max_iter=1000, n_jobs=1)",
        "python_version_note": "Run with the project virtual environment.",
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "scikit_learn_version": sklearn.__version__,
        "performance_source": "out-of-fold predictions only",
    }
    (OUTPUT_DIR / "classifier_run_receipt.json").write_text(
        json.dumps(receipt, indent=2), encoding="utf-8"
    )

    print(class_summary.to_string(index=False))
    print("\nOut-of-fold metrics")
    print(metrics_table.tail(1).to_string(index=False))
    print("\nConfusion matrix")
    print(matrix_table.to_string())
    print(f"\nOutputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
