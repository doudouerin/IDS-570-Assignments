"""Supplemental critical-evaluation training sensitivity 

The original 195 labeled comments remain the only evaluation cases. The 22
purposively selected critical-evaluation comments may enter a fold's training
set only when their thread is also in that fold's primary training partition.
Supplemental comments never enter a test fold.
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
PRIMARY_WORKBOOK = PROJECT_DIR / "labeling_sample_200_12_5_final.xlsx"
SUPPLEMENT_WORKBOOK = PROJECT_DIR / "supplemental_critical_labels_22.xlsx"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "classifier_supplemental_critical"

SEED = 42
N_SPLITS = 5
LABEL_COL = "final_response_function"
TEXT_COL = "comment_text"
GROUP_COL = "thread_id"
SUPPLEMENT_LABEL = "critical_evaluation"

LABEL_ORDER = [
    "informational_support",
    "reassurance_support",
    "personal_experience",
    "critical_evaluation",
]


def build_pipeline() -> Pipeline:
    """Return the unchanged course TF-IDF and logistic-regression pipeline."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(lowercase=True, min_df=5, max_df=0.9),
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


def metric_row(
    y_true: pd.Series,
    y_pred: np.ndarray,
    fold: int | str,
    model_variant: str,
) -> dict[str, object]:
    return {
        "model_variant": model_variant,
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
        "weighted_f1": f1_score(
            y_true, y_pred, labels=LABEL_ORDER, average="weighted", zero_division=0
        ),
        "critical_precision": precision_score(
            y_true,
            y_pred,
            labels=[SUPPLEMENT_LABEL],
            average="macro",
            zero_division=0,
        ),
        "critical_recall": recall_score(
            y_true,
            y_pred,
            labels=[SUPPLEMENT_LABEL],
            average="macro",
            zero_division=0,
        ),
        "critical_f1": f1_score(
            y_true,
            y_pred,
            labels=[SUPPLEMENT_LABEL],
            average="macro",
            zero_division=0,
        ),
        "n_predicted_critical": int(np.sum(y_pred == SUPPLEMENT_LABEL)),
    }


def prepare_primary() -> pd.DataFrame:
    raw = pd.read_excel(PRIMARY_WORKBOOK, sheet_name="Labeling", dtype=str)
    data = raw.loc[
        raw["final_include_in_training"].astype(str).str.lower().eq("yes")
    ].copy()
    data[TEXT_COL] = data[TEXT_COL].fillna("").astype(str).str.strip()
    data[LABEL_COL] = data[LABEL_COL].fillna("").astype(str).str.strip()
    data[GROUP_COL] = data[GROUP_COL].astype(str)
    data["data_source"] = "primary_195"
    return data


def prepare_supplement() -> pd.DataFrame:
    raw = pd.read_excel(
        SUPPLEMENT_WORKBOOK,
        sheet_name="Critical_candidates_30",
        dtype=str,
    ).dropna(subset=["sample_id"])
    data = raw.copy()
    data[TEXT_COL] = data[TEXT_COL].fillna("").astype(str).str.strip()
    data[GROUP_COL] = data[GROUP_COL].astype(str)
    data[LABEL_COL] = data["response_function"].fillna("").astype(str).str.strip()
    data["data_source"] = "supplemental_critical_22"
    return data


def validate_inputs(primary: pd.DataFrame, supplement: pd.DataFrame) -> None:
    if len(primary) != 195:
        raise ValueError(f"Expected 195 primary evaluation cases, found {len(primary)}.")
    if len(supplement) != 22:
        raise ValueError(f"Expected 22 supplemental cases, found {len(supplement)}.")
    if set(primary[LABEL_COL]) - set(LABEL_ORDER):
        raise ValueError("Primary data contain an unexpected response-function label.")
    if not supplement[LABEL_COL].eq(SUPPLEMENT_LABEL).all():
        raise ValueError("Every supplemental case must be labeled critical_evaluation.")
    for name, frame in [("primary", primary), ("supplement", supplement)]:
        if frame[TEXT_COL].eq("").any():
            raise ValueError(f"{name} data contain blank comment text.")
        if frame["sample_id"].duplicated().any():
            raise ValueError(f"{name} sample_id is not unique.")
        if frame["utterance_id"].duplicated().any():
            raise ValueError(f"{name} utterance_id is not unique.")
    if set(primary["sample_id"]) & set(supplement["sample_id"]):
        raise ValueError("Primary and supplemental sample IDs overlap.")
    if set(primary["utterance_id"]) & set(supplement["utterance_id"]):
        raise ValueError("Primary and supplemental utterance IDs overlap.")
    if not set(supplement[GROUP_COL]).issubset(set(primary[GROUP_COL])):
        raise ValueError("Supplemental cases contain a thread outside the primary corpus.")


def add_predictions(
    output: pd.DataFrame,
    model: Pipeline,
    predicted: np.ndarray,
    probabilities: np.ndarray,
    prefix: str,
) -> pd.DataFrame:
    result = output.copy()
    result[f"{prefix}_prediction"] = predicted
    result[f"{prefix}_correct"] = result[LABEL_COL].eq(predicted)
    positions = {
        label: position
        for position, label in enumerate(model.named_steps["classifier"].classes_)
    }
    for label in LABEL_ORDER:
        result[f"{prefix}_prob_{label}"] = probabilities[:, positions[label]]
    return result


def save_confusion_figure(
    baseline_matrix: np.ndarray,
    augmented_matrix: np.ndarray,
    path: Path,
) -> None:
    short_labels = ["information", "reassurance", "experience", "critical"]
    vmax = max(baseline_matrix.max(), augmented_matrix.max())
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2), constrained_layout=True)
    image = None
    for ax, matrix, title in zip(
        axes,
        [baseline_matrix, augmented_matrix],
        ["Original training only", "With supplemental critical training"],
    ):
        image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax)
        ax.set(
            xticks=np.arange(4),
            yticks=np.arange(4),
            xticklabels=short_labels,
            yticklabels=short_labels,
            xlabel="Predicted response function",
            ylabel="Human-coded response function",
            title=title,
        )
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
        threshold = vmax / 2
        for row in range(4):
            for col in range(4):
                ax.text(
                    col,
                    row,
                    f"{matrix[row, col]:d}",
                    ha="center",
                    va="center",
                    color="white" if matrix[row, col] > threshold else "black",
                )
    fig.colorbar(image, ax=axes, fraction=0.025, pad=0.02)
    fig.suptitle("Out-of-fold predictions on the same 195 primary cases", fontsize=14)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    primary = prepare_primary()
    supplement = prepare_supplement()
    validate_inputs(primary, supplement)

    audit_columns = [
        "sample_id",
        "thread_id",
        "utterance_id",
        "thread_title",
        "comment_text",
        "primary_label",
        "advice",
        "information",
        "experience",
        "support",
        "criticism_target",
        "response_function",
        "uncertain",
        "coder_note",
    ]
    supplement[audit_columns].to_csv(
        OUTPUT_DIR / "supplemental_critical_input_audit.csv", index=False
    )
    supplement.groupby(GROUP_COL, as_index=False).agg(
        n_supplemental_critical=("sample_id", "size"),
        n_uncertain=("uncertain", lambda x: x.astype(str).str.lower().eq("yes").sum()),
    ).to_csv(OUTPUT_DIR / "supplemental_critical_by_thread.csv", index=False)

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=SEED,
    )

    prediction_parts = []
    fold_metrics = []
    augmentation_rows = []

    for fold, (train_index, test_index) in enumerate(
        splitter.split(
            primary[TEXT_COL],
            primary[LABEL_COL],
            groups=primary[GROUP_COL],
        ),
        start=1,
    ):
        train_primary = primary.iloc[train_index].copy()
        test = primary.iloc[test_index].copy()
        train_threads = set(train_primary[GROUP_COL])
        test_threads = set(test[GROUP_COL])
        if train_threads & test_threads:
            raise RuntimeError(f"Thread leakage in primary fold {fold}.")

        train_supplement = supplement.loc[
            supplement[GROUP_COL].isin(train_threads)
        ].copy()
        if set(train_supplement[GROUP_COL]) & test_threads:
            raise RuntimeError(f"Supplemental leakage into fold {fold} test threads.")

        augmented_train = pd.concat(
            [train_primary, train_supplement], ignore_index=True, sort=False
        )
        augmentation_rows.append(
            {
                "fold": fold,
                "n_primary_train": len(train_primary),
                "n_primary_test": len(test),
                "n_supplemental_train": len(train_supplement),
                "n_supplemental_test": 0,
                "n_supplemental_threads": train_supplement[GROUP_COL].nunique(),
                "supplemental_train_threads": "|".join(
                    sorted(train_supplement[GROUP_COL].unique())
                ),
                "held_out_threads": "|".join(sorted(test_threads)),
            }
        )

        base_model = build_pipeline()
        base_model.fit(train_primary[TEXT_COL], train_primary[LABEL_COL])
        base_pred = base_model.predict(test[TEXT_COL])
        base_prob = base_model.predict_proba(test[TEXT_COL])

        augmented_model = build_pipeline()
        augmented_model.fit(augmented_train[TEXT_COL], augmented_train[LABEL_COL])
        augmented_pred = augmented_model.predict(test[TEXT_COL])
        augmented_prob = augmented_model.predict_proba(test[TEXT_COL])

        output = test[
            [
                "sample_id",
                "thread_id",
                "utterance_id",
                "thread_title",
                TEXT_COL,
                LABEL_COL,
            ]
        ].copy()
        output["fold"] = fold
        output = add_predictions(
            output, base_model, base_pred, base_prob, "baseline"
        )
        output = add_predictions(
            output,
            augmented_model,
            augmented_pred,
            augmented_prob,
            "augmented",
        )
        output["prediction_changed"] = output["baseline_prediction"].ne(
            output["augmented_prediction"]
        )
        output["correctness_change"] = np.select(
            [
                ~output["baseline_correct"] & output["augmented_correct"],
                output["baseline_correct"] & ~output["augmented_correct"],
            ],
            ["became_correct", "became_incorrect"],
            default="unchanged_correctness",
        )
        prediction_parts.append(output)

        fold_metrics.append(
            metric_row(test[LABEL_COL], base_pred, fold, "baseline_primary_only")
        )
        fold_metrics.append(
            metric_row(
                test[LABEL_COL],
                augmented_pred,
                fold,
                "augmented_training_only",
            )
        )

    oof = pd.concat(prediction_parts, ignore_index=True).sort_values("sample_id")
    if len(oof) != len(primary) or oof["sample_id"].nunique() != len(primary):
        raise RuntimeError("OOF predictions do not cover every primary case once.")
    oof.to_csv(OUTPUT_DIR / "classifier_supplemental_oof_comparison.csv", index=False)
    pd.DataFrame(augmentation_rows).to_csv(
        OUTPUT_DIR / "classifier_supplemental_fold_audit.csv", index=False
    )

    metrics = pd.DataFrame(fold_metrics)
    for variant, prediction_col in [
        ("baseline_primary_only", "baseline_prediction"),
        ("augmented_training_only", "augmented_prediction"),
    ]:
        metrics = pd.concat(
            [
                metrics,
                pd.DataFrame(
                    [
                        metric_row(
                            oof[LABEL_COL],
                            oof[prediction_col].to_numpy(),
                            "all_oof",
                            variant,
                        )
                    ]
                ),
            ],
            ignore_index=True,
        )
    metrics.to_csv(
        OUTPUT_DIR / "classifier_supplemental_metrics_comparison.csv", index=False
    )

    report_parts = []
    matrices = {}
    for variant, prediction_col in [
        ("baseline_primary_only", "baseline_prediction"),
        ("augmented_training_only", "augmented_prediction"),
    ]:
        report = classification_report(
            oof[LABEL_COL],
            oof[prediction_col],
            labels=LABEL_ORDER,
            output_dict=True,
            zero_division=0,
        )
        table = pd.DataFrame(report).T.reset_index(names="category_or_average")
        table.insert(0, "model_variant", variant)
        report_parts.append(table)
        matrix = confusion_matrix(
            oof[LABEL_COL], oof[prediction_col], labels=LABEL_ORDER
        )
        matrices[variant] = matrix

    pd.concat(report_parts, ignore_index=True).to_csv(
        OUTPUT_DIR / "classifier_supplemental_classification_report.csv",
        index=False,
    )
    matrix_rows = []
    for variant, matrix in matrices.items():
        for actual_index, actual_label in enumerate(LABEL_ORDER):
            for predicted_index, predicted_label in enumerate(LABEL_ORDER):
                matrix_rows.append(
                    {
                        "model_variant": variant,
                        "actual_label": actual_label,
                        "predicted_label": predicted_label,
                        "n": int(matrix[actual_index, predicted_index]),
                    }
                )
    pd.DataFrame(matrix_rows).to_csv(
        OUTPUT_DIR / "classifier_supplemental_confusion_matrix_counts.csv",
        index=False,
    )
    save_confusion_figure(
        matrices["baseline_primary_only"],
        matrices["augmented_training_only"],
        OUTPUT_DIR / "classifier_supplemental_confusion_matrix_comparison.png",
    )

    critical_changes = oof.loc[
        oof[LABEL_COL].eq(SUPPLEMENT_LABEL)
        | oof["baseline_prediction"].eq(SUPPLEMENT_LABEL)
        | oof["augmented_prediction"].eq(SUPPLEMENT_LABEL)
    ].copy()
    critical_changes.to_csv(
        OUTPUT_DIR / "classifier_supplemental_critical_case_changes.csv",
        index=False,
    )

    receipt = {
        "primary_input": str(PRIMARY_WORKBOOK),
        "supplemental_input": str(SUPPLEMENT_WORKBOOK),
        "n_primary_evaluation_cases": int(len(primary)),
        "n_supplemental_training_only_cases": int(len(supplement)),
        "n_supplemental_uncertain_yes": int(
            supplement["uncertain"].astype(str).str.lower().eq("yes").sum()
        ),
        "supplemental_label": SUPPLEMENT_LABEL,
        "evaluation_rule": (
            "The same 195 original cases are evaluated out of fold. Supplemental "
            "cases enter training only when their thread is in the training fold "
            "and never enter testing."
        ),
        "selection_caveat": (
            "Supplemental cases were purposively selected using a model informed "
            "by the original labeled data; this is an exploratory augmentation "
            "sensitivity, not a new unbiased generalization estimate or prevalence sample."
        ),
        "validation": "5-fold StratifiedGroupKFold on primary data, grouped by thread_id",
        "random_seed": SEED,
        "tfidf": {"lowercase": True, "min_df": 5, "max_df": 0.9},
        "classifier": "LogisticRegression(max_iter=1000, n_jobs=1)",
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "scikit_learn_version": sklearn.__version__,
    }
    (OUTPUT_DIR / "classifier_supplemental_run_receipt.json").write_text(
        json.dumps(receipt, indent=2), encoding="utf-8"
    )

    print("\nSupplemental fold audit")
    print(pd.DataFrame(augmentation_rows).to_string(index=False))
    print("\nPooled OOF metrics")
    print(metrics.loc[metrics["fold"].eq("all_oof")].to_string(index=False))
    print("\nConfusion matrices")
    for variant, matrix in matrices.items():
        print(f"\n{variant}")
        print(pd.DataFrame(matrix, index=LABEL_ORDER, columns=LABEL_ORDER).to_string())
    print(f"\nOutputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
