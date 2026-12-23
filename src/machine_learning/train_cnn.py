
"""
RF Intelligence Platform
CNN Training and Experimental Evaluation

Uses the same train/validation/test indices as SVM.

Input:
    Complex baseband signal represented by I/Q channels.

Output:
    BPSK, QPSK, 8PSK or 16QAM.

Training:
    CPU-based PyTorch
    Adam optimizer
    Cross-entropy loss
    Early stopping using validation loss.
"""

import json
import os
import time

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from src.machine_learning.dataset import DATASET_PATH
from src.machine_learning.cnn_model import RFModulationCNN
from src.rf_core.modulation import SUPPORTED_MODULATIONS


# -------------------------------------------------
# PROJECT CONFIGURATION
# -------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODELS_DIRECTORY = PROJECT_ROOT / "models"
REPORTS_DIRECTORY = PROJECT_ROOT / "reports"

MODEL_PATH = MODELS_DIRECTORY / "cnn_model.pth"

METRICS_PATH = REPORTS_DIRECTORY / "cnn_metrics.json"

CONFUSION_PATH = REPORTS_DIRECTORY / "cnn_confusion_matrix.csv"

SNR_REPORT_PATH = REPORTS_DIRECTORY / "cnn_accuracy_by_snr.csv"

HISTORY_PATH = REPORTS_DIRECTORY / "cnn_training_history.csv"

SPLIT_PATH = REPORTS_DIRECTORY / "svm_split_indices.npz"

METADATA_PATH = MODELS_DIRECTORY / "cnn_metadata.json"

RANDOM_SEED = 42

BATCH_SIZE = 128

MAX_EPOCHS = 30

PATIENCE = 6

LEARNING_RATE = 0.001

DEVICE = torch.device("cpu")


# -------------------------------------------------
# REPRODUCIBILITY
# -------------------------------------------------

def set_random_seeds():

    np.random.seed(RANDOM_SEED)

    torch.manual_seed(RANDOM_SEED)

    torch.set_num_threads(
        max(1, min(4, os.cpu_count() or 1))
    )


# -------------------------------------------------
# EVALUATION FUNCTION
# -------------------------------------------------

def evaluate_model(model, loader, criterion):

    model.eval()

    total_loss = 0.0

    correct = 0

    total = 0

    with torch.no_grad():

        for inputs, labels in loader:

            outputs = model(inputs)

            loss = criterion(outputs, labels)

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += batch_size

    return (
        total_loss / total,
        correct / total,
    )


# -------------------------------------------------
# PREDICTION FUNCTION
# -------------------------------------------------

def predict_dataset(model, loader):

    model.eval()

    predictions = []

    actual_labels = []

    with torch.no_grad():

        for inputs, labels in loader:

            outputs = model(inputs)

            predicted = torch.argmax(
                outputs,
                dim=1
            )

            predictions.extend(
                predicted.cpu().numpy()
            )

            actual_labels.extend(
                labels.cpu().numpy()
            )

    return (
        np.asarray(predictions, dtype=np.int64),
        np.asarray(actual_labels, dtype=np.int64),
    )


# -------------------------------------------------
# MAIN TRAINING
# -------------------------------------------------

def main():

    start_time = time.perf_counter()

    set_random_seeds()

    MODELS_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORTS_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n======================================")
    print(" RF INTELLIGENCE - CNN TRAINING")
    print("======================================")

    print("\nProcessing device:", DEVICE)

    # ---------------------------------------------
    # LOAD DATASET
    # ---------------------------------------------

    print("\n1. Loading dataset...")

    if not Path(DATASET_PATH).exists():

        raise FileNotFoundError(
            "RF dataset not found."
        )

    with np.load(
        DATASET_PATH,
        allow_pickle=False
    ) as data:

        X = data["X"].astype(np.float32)

        y = data["y"].astype(str)

        snr_values = data["snr_db"].astype(np.float32)

    if X.shape != (4000, 2, 256):

        raise ValueError(
            f"Unexpected dataset shape: {X.shape}"
        )

    if not np.isfinite(X).all():

        raise ValueError(
            "Dataset contains invalid signal values."
        )

    print("   Dataset shape:", X.shape)

    print("   Number of examples:", len(y))

    # ---------------------------------------------
    # LOAD EXISTING DATA SPLITS
    # ---------------------------------------------

    print("\n2. Loading SVM experiment split indices...")

    if not SPLIT_PATH.exists():

        raise FileNotFoundError(
            "SVM split indices not found. "
            "Run SVM training first."
        )

    with np.load(
        SPLIT_PATH,
        allow_pickle=False
    ) as split_data:

        train_indices = split_data["train_indices"]

        validation_indices = split_data["validation_indices"]

        test_indices = split_data["test_indices"]

    all_indices = np.concatenate(
        [
            train_indices,
            validation_indices,
            test_indices,
        ]
    )

    if len(np.unique(all_indices)) != len(y):

        raise ValueError(
            "Dataset split contains overlapping indices."
        )

    if not np.array_equal(
        np.sort(all_indices),
        np.arange(len(y))
    ):

        raise ValueError(
            "Dataset split does not cover all examples."
        )

    print("   Training:", len(train_indices))

    print("   Validation:", len(validation_indices))

    print("   Testing:", len(test_indices))

    # ---------------------------------------------
    # LABEL ENCODING
    # ---------------------------------------------

    print("\n3. Encoding modulation labels...")

    classes = list(SUPPORTED_MODULATIONS)

    class_to_index = {
        name: index
        for index, name in enumerate(classes)
    }

    try:

        y_encoded = np.asarray(
            [class_to_index[label] for label in y],
            dtype=np.int64
        )

    except KeyError as exc:

        raise ValueError(
            f"Unknown modulation label: {exc}"
        ) from exc

    # ---------------------------------------------
    # CREATE PYTORCH TENSORS
    # ---------------------------------------------

    print("\n4. Preparing I/Q tensors...")

    X_tensor = torch.from_numpy(X)

    y_tensor = torch.from_numpy(y_encoded)

    train_dataset = TensorDataset(
        X_tensor[train_indices],
        y_tensor[train_indices]
    )

    validation_dataset = TensorDataset(
        X_tensor[validation_indices],
        y_tensor[validation_indices]
    )

    test_dataset = TensorDataset(
        X_tensor[test_indices],
        y_tensor[test_indices]
    )

    generator = torch.Generator()

    generator.manual_seed(RANDOM_SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=256,
        shuffle=False,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=256,
        shuffle=False,
        num_workers=0,
    )

    # ---------------------------------------------
    # BUILD CNN
    # ---------------------------------------------

    print("\n5. Creating CNN architecture...")

    model = RFModulationCNN(
        num_classes=len(classes)
    ).to(DEVICE)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("   Trainable parameters:", parameter_count)

    # ---------------------------------------------
    # OPTIMIZER AND LOSS
    # ---------------------------------------------

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.0001,
    )

    # ---------------------------------------------
    # TRAINING LOOP
    # ---------------------------------------------

    print("\n6. Starting CNN training...")

    print("--------------------------------------")

    best_validation_loss = float("inf")

    best_validation_accuracy = 0.0

    best_epoch = 0

    patience_counter = 0

    history = []

    for epoch in range(1, MAX_EPOCHS + 1):

        model.train()

        running_loss = 0.0

        total_examples = 0

        # Training batches.
        for inputs, labels in train_loader:

            inputs = inputs.to(DEVICE)

            labels = labels.to(DEVICE)

            optimizer.zero_grad(
                set_to_none=True
            )

            outputs = model(inputs)

            loss = criterion(
                outputs,
                labels
            )

            loss.backward()

            optimizer.step()

            batch_size = labels.size(0)

            running_loss += (
                loss.item() * batch_size
            )

            total_examples += batch_size

        train_loss = (
            running_loss / total_examples
        )

        # Evaluate on validation data.
        validation_loss, validation_accuracy = (
            evaluate_model(
                model,
                validation_loader,
                criterion,
            )
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "validation_accuracy_percent": (
                    validation_accuracy * 100
                ),
            }
        )

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {validation_loss:.4f} | "
            f"Val Accuracy: {validation_accuracy * 100:.2f}%"
        )

        # Save the best model using validation loss.
        if validation_loss < best_validation_loss - 0.0001:

            best_validation_loss = validation_loss

            best_validation_accuracy = validation_accuracy

            best_epoch = epoch

            patience_counter = 0

            torch.save(
                model.state_dict(),
                MODEL_PATH
            )

        else:

            patience_counter += 1

        # Early stopping.
        if patience_counter >= PATIENCE:

            print(
                f"\nEarly stopping activated at epoch {epoch}."
            )

            break

    print("\n--------------------------------------")

    print("BEST EPOCH:", best_epoch)

    print(
        "Best validation accuracy:",
        f"{best_validation_accuracy * 100:.2f}%"
    )

    # ---------------------------------------------
    # SAVE TRAINING HISTORY
    # ---------------------------------------------

    history_frame = pd.DataFrame(history)

    history_frame.to_csv(
        HISTORY_PATH,
        index=False
    )

    # ---------------------------------------------
    # LOAD BEST CHECKPOINT
    # ---------------------------------------------

    print("\n7. Loading best CNN checkpoint...")

    state_dict = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(state_dict)

    model.eval()

    # ---------------------------------------------
    # FINAL HELD-OUT TEST
    # ---------------------------------------------

    print("\n8. Evaluating held-out test set...")

    prediction_indices, actual_indices = predict_dataset(
        model,
        test_loader,
    )

    predictions = np.asarray(
        classes
    )[prediction_indices]

    actual_labels = np.asarray(
        classes
    )[actual_indices]

    test_accuracy = accuracy_score(
        actual_labels,
        predictions
    )

    print("\n======================================")
    print(" CNN FINAL TEST RESULTS")
    print("======================================")

    print(
        f"\nOverall CNN test accuracy: "
        f"{test_accuracy * 100:.2f}%"
    )

    report_text = classification_report(
        actual_labels,
        predictions,
        labels=classes,
        zero_division=0,
    )

    print("\nClassification report:\n")

    print(report_text)

    # ---------------------------------------------
    # CONFUSION MATRIX
    # ---------------------------------------------

    matrix = confusion_matrix(
        actual_labels,
        predictions,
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
    # ACCURACY BY SNR
    # ---------------------------------------------

    print("\n9. Classification accuracy by SNR...")

    snr_test = snr_values[test_indices]

    snr_results = []

    for snr in sorted(np.unique(snr_test)):

        mask = np.isclose(
            snr_test,
            snr
        )

        accuracy = accuracy_score(
            actual_labels[mask],
            predictions[mask]
        )

        count = int(np.sum(mask))

        snr_results.append(
            {
                "SNR_dB": float(snr),
                "Test_Examples": count,
                "Accuracy_Percent": float(
                    accuracy * 100
                ),
            }
        )

        print(
            f"   {snr:5.1f} dB: "
            f"{accuracy * 100:.2f}% "
            f"({count} examples)"
        )

    snr_frame = pd.DataFrame(
        snr_results
    )

    snr_frame.to_csv(
        SNR_REPORT_PATH,
        index=False
    )

    # ---------------------------------------------
    # SAVE MODEL METADATA
    # ---------------------------------------------

    metadata = {
        "model": "RFModulationCNN",
        "architecture": "1D CNN",
        "classes": classes,
        "input_channels": 2,
        "sequence_length": 256,
        "parameter_count": parameter_count,
        "best_epoch": best_epoch,
        "device": str(DEVICE),
    }

    with open(
        METADATA_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
        )

    # ---------------------------------------------
    # SAVE FINAL METRICS
    # ---------------------------------------------

    training_seconds = (
        time.perf_counter() - start_time
    )

    metrics = {
        "model": "1D CNN",
        "dataset_examples": int(len(y)),
        "training_examples": int(len(train_indices)),
        "validation_examples": int(len(validation_indices)),
        "test_examples": int(len(test_indices)),
        "validation_accuracy": float(
            best_validation_accuracy
        ),
        "test_accuracy": float(test_accuracy),
        "best_epoch": int(best_epoch),
        "training_seconds": float(training_seconds),
        "trainable_parameters": int(parameter_count),
        "classification_report": classification_report(
            actual_labels,
            predictions,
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
    print(" CNN TRAINING COMPLETED")
    print("======================================")

    print("Model:", MODEL_PATH)

    print("Metadata:", METADATA_PATH)

    print("Metrics:", METRICS_PATH)

    print("Confusion matrix:", CONFUSION_PATH)

    print("SNR report:", SNR_REPORT_PATH)

    print("Training history:", HISTORY_PATH)

    print(
        "\nCNN FINAL TEST ACCURACY:",
        f"{test_accuracy * 100:.2f}%"
    )

    print(
        "Training time:",
        f"{training_seconds:.2f} seconds"
    )

    print("\nCNN EXPERIMENT COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
