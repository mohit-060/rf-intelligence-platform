
"""
RF Intelligence Platform
SVM Training and Evaluation

Dataset split:
70% Training
15% Validation
15% Final Testing

Stratification is performed using modulation class
and requested SNR level.
"""

import json

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import StandardScaler

from sklearn.pipeline import make_pipeline

from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from src.machine_learning.dataset import DATASET_PATH

from src.machine_learning.features import (
    FEATURE_NAMES,
    extract_feature_matrix,
)

from src.rf_core.modulation import SUPPORTED_MODULATIONS


# -------------------------------------------------
# PROJECT PATHS
# -------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODELS_DIRECTORY = PROJECT_ROOT / "models"

REPORTS_DIRECTORY = PROJECT_ROOT / "reports"

MODEL_PATH = MODELS_DIRECTORY / "svm_model.joblib"

METRICS_PATH = REPORTS_DIRECTORY / "svm_metrics.json"

CONFUSION_PATH = REPORTS_DIRECTORY / "svm_confusion_matrix.csv"

SNR_REPORT_PATH = REPORTS_DIRECTORY / "svm_accuracy_by_snr.csv"

SPLIT_PATH = REPORTS_DIRECTORY / "svm_split_indices.npz"


# -------------------------------------------------
# MAIN TRAINING FUNCTION
# -------------------------------------------------

def main():

    print("\n======================================")
    print(" RF INTELLIGENCE - SVM TRAINING")
    print("======================================\n")

    MODELS_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORTS_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    # ---------------------------------------------
    # LOAD DATASET
    # ---------------------------------------------

    print("1. Loading RF dataset...")

    if not Path(DATASET_PATH).exists():

        raise FileNotFoundError(
            "Dataset not found. Generate it first."
        )

    with np.load(DATASET_PATH, allow_pickle=False) as data:

        X = data["X"]

        y = data["y"].astype(str)

        snr_values = data["snr_db"]

    print("   Dataset shape:", X.shape)

    print("   Number of examples:", len(y))

    # ---------------------------------------------
    # EXTRACT FEATURES
    # ---------------------------------------------

    print("\n2. Extracting signal features...")

    features = extract_feature_matrix(X)

    print("   Feature matrix shape:", features.shape)

    if not np.isfinite(features).all():

        raise ValueError(
            "Feature matrix contains invalid values."
        )

    # ---------------------------------------------
    # STRATIFIED DATA SPLITTING
    # ---------------------------------------------

    print("\n3. Splitting dataset...")

    # Preserve both modulation and SNR representation
    # in the training, validation and test sets.

    snr_integer = np.rint(snr_values).astype(int)

    stratification_labels = np.asarray(
        [
            f"{label}_{snr}"
            for label, snr in zip(y, snr_integer)
        ]
    )

    indices = np.arange(len(y))

    # First divide into 70% training and 30% temporary.
    train_indices, temporary_indices = train_test_split(
        indices,
        test_size=0.30,
        random_state=42,
        stratify=stratification_labels,
    )

    # Divide temporary set equally into validation and test.
    validation_indices, test_indices = train_test_split(
        temporary_indices,
        test_size=0.50,
        random_state=42,
        stratify=stratification_labels[temporary_indices],
    )

    print("   Training examples:", len(train_indices))

    print("   Validation examples:", len(validation_indices))

    print("   Test examples:", len(test_indices))

    np.savez_compressed(
        SPLIT_PATH,
        train_indices=train_indices,
        validation_indices=validation_indices,
        test_indices=test_indices,
    )

    # ---------------------------------------------
    # PREPARE TRAINING DATA
    # ---------------------------------------------

    X_train = features[train_indices]

    y_train = y[train_indices]

    X_validation = features[validation_indices]

    y_validation = y[validation_indices]

    X_test = features[test_indices]

    y_test = y[test_indices]

    # ---------------------------------------------
    # BUILD SVM PIPELINE
    # ---------------------------------------------

    print("\n4. Building SVM classifier...")

    svm_model = make_pipeline(
        StandardScaler(),

        SVC(
            kernel="rbf",
            C=10.0,
            gamma="scale",
            class_weight="balanced",
        )
    )

    # ---------------------------------------------
    # TRAIN INITIAL MODEL
    # ---------------------------------------------

    print("\n5. Training SVM model...")

    svm_model.fit(
        X_train,
        y_train
    )

    # ---------------------------------------------
    # VALIDATION
    # ---------------------------------------------

    print("\n6. Validation performance...")

    validation_predictions = svm_model.predict(
        X_validation
    )

    validation_accuracy = accuracy_score(
        y_validation,
        validation_predictions
    )

    print(
        f"   Validation accuracy: "
        f"{validation_accuracy * 100:.2f}%"
    )

    # ---------------------------------------------
    # REFIT USING TRAINING + VALIDATION DATA
    # ---------------------------------------------

    print("\n7. Training final model...")

    X_train_full = np.concatenate(
        [X_train, X_validation],
        axis=0
    )

    y_train_full = np.concatenate(
        [y_train, y_validation],
        axis=0
    )

    svm_model.fit(
        X_train_full,
        y_train_full
    )

    # ---------------------------------------------
    # FINAL HELD-OUT TEST
    # ---------------------------------------------

    print("\n8. Evaluating final test set...")

    test_predictions = svm_model.predict(
        X_test
    )

    test_accuracy = accuracy_score(
        y_test,
        test_predictions
    )

    classes = np.asarray(
        SUPPORTED_MODULATIONS
    )

    print("\n======================================")
    print(" FINAL TEST RESULTS")
    print("======================================")

    print(
        f"\nOverall test accuracy: "
        f"{test_accuracy * 100:.2f}%"
    )

    print("\nClassification report:\n")

    report_text = classification_report(
        y_test,
        test_predictions,
        labels=classes,
        zero_division=0,
    )

    print(report_text)

    # ---------------------------------------------
    # CONFUSION MATRIX
    # ---------------------------------------------

    matrix = confusion_matrix(
        y_test,
        test_predictions,
        labels=classes,
    )

    confusion_frame = pd.DataFrame(
        matrix,
        index=classes,
        columns=classes,
    )

    confusion_frame.index.name = "Actual"

    confusion_frame.to_csv(
        CONFUSION_PATH
    )

    # ---------------------------------------------
    # ACCURACY AT EACH SNR LEVEL
    # ---------------------------------------------

    print("\n9. Accuracy by SNR level...")

    snr_test = snr_values[test_indices]

    snr_results = []

    for snr in sorted(np.unique(snr_test)):

        mask = np.isclose(
            snr_test,
            snr
        )

        accuracy = accuracy_score(
            y_test[mask],
            test_predictions[mask]
        )

        count = int(np.sum(mask))

        snr_results.append(
            {
                "SNR_dB": float(snr),
                "Test_Examples": count,
                "Accuracy_Percent": float(accuracy * 100),
            }
        )

        print(
            f"   {snr:5.1f} dB : "
            f"{accuracy * 100:.2f}% "
            f"({count} examples)"
        )

    snr_frame = pd.DataFrame(snr_results)

    snr_frame.to_csv(
        SNR_REPORT_PATH,
        index=False,
    )

    # ---------------------------------------------
    # SAVE FINAL MODEL
    # ---------------------------------------------

    print("\n10. Saving final trained model...")

    model_bundle = {
        "pipeline": svm_model,
        "classes": classes.tolist(),
        "feature_names": FEATURE_NAMES,
        "modulation_count": len(classes),
        "feature_count": len(FEATURE_NAMES),
        "random_seed": 42,
        "kernel": "rbf",
        "C": 10.0,
        "gamma": "scale",
    }

    joblib.dump(
        model_bundle,
        MODEL_PATH
    )

    # ---------------------------------------------
    # SAVE EXPERIMENTAL METRICS
    # ---------------------------------------------

    metrics = {
        "model": "SVM with RBF kernel",
        "dataset_examples": int(len(y)),
        "training_examples": int(len(train_indices)),
        "validation_examples": int(len(validation_indices)),
        "test_examples": int(len(test_indices)),
        "feature_count": len(FEATURE_NAMES),
        "validation_accuracy": float(validation_accuracy),
        "test_accuracy": float(test_accuracy),
        "test_classification_report": classification_report(
            y_test,
            test_predictions,
            labels=classes,
            output_dict=True,
            zero_division=0,
        ),
        "accuracy_by_snr": snr_results,
    }

    with open(
        METRICS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4,
        )

    # ---------------------------------------------
    # FINAL SUMMARY
    # ---------------------------------------------

    print("\n======================================")
    print(" SVM TRAINING COMPLETED")
    print("======================================")

    print("Model saved:", MODEL_PATH)

    print("Metrics saved:", METRICS_PATH)

    print("Confusion matrix:", CONFUSION_PATH)

    print("SNR analysis:", SNR_REPORT_PATH)

    print("\nFINAL TEST ACCURACY:")

    print(f"{test_accuracy * 100:.2f}%")

    print("\nMODEL TRAINING SUCCESSFUL")


if __name__ == "__main__":
    main()
