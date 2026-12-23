
"""
RF Intelligence Platform
SVM vs CNN Experimental Comparison

Reads saved metrics from both experiments and
generates thesis-ready comparison tables and figures.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]

REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

SVM_METRICS = REPORTS / "svm_metrics.json"
CNN_METRICS = REPORTS / "cnn_metrics.json"

SVM_CM = REPORTS / "svm_confusion_matrix.csv"
CNN_CM = REPORTS / "cnn_confusion_matrix.csv"


def load_json(path):

    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def main():

    print("\n======================================")
    print(" RF INTELLIGENCE - MODEL COMPARISON")
    print("======================================\n")

    FIGURES.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------
    # LOAD MODEL METRICS
    # -----------------------------------------

    svm = load_json(SVM_METRICS)
    cnn = load_json(CNN_METRICS)

    # Confirm both models use the same test size.
    if svm["test_examples"] != cnn["test_examples"]:
        raise ValueError("Models have different test-set sizes.")

    # -----------------------------------------
    # OVERALL ACCURACY COMPARISON
    # -----------------------------------------

    svm_accuracy = svm["test_accuracy"] * 100
    cnn_accuracy = cnn["test_accuracy"] * 100

    summary = pd.DataFrame([
        {
            "Model": "SVM",
            "Test_Examples": svm["test_examples"],
            "Accuracy_Percent": svm_accuracy,
        },
        {
            "Model": "CNN",
            "Test_Examples": cnn["test_examples"],
            "Accuracy_Percent": cnn_accuracy,
        },
    ])

    summary.to_csv(
        REPORTS / "model_comparison_summary.csv",
        index=False,
    )

    print("1. Overall accuracy comparison")
    print(summary.to_string(index=False))

    print(
        f"\nSVM advantage: "
        f"{svm_accuracy - cnn_accuracy:.2f} percentage points"
    )

    # -----------------------------------------
    # ACCURACY BY SNR
    # -----------------------------------------

    svm_snr = pd.DataFrame(svm["accuracy_by_snr"])

    cnn_snr = pd.DataFrame(cnn["accuracy_by_snr"])

    svm_snr = svm_snr.rename(
        columns={
            "Test_Examples": "SVM_Test_Examples",
            "Accuracy_Percent": "SVM_Accuracy_Percent",
        }
    )

    cnn_snr = cnn_snr.rename(
        columns={
            "Test_Examples": "CNN_Test_Examples",
            "Accuracy_Percent": "CNN_Accuracy_Percent",
        }
    )

    comparison = pd.merge(
        svm_snr,
        cnn_snr,
        on="SNR_dB",
        how="inner",
        validate="one_to_one",
    )

    if len(comparison) != len(svm_snr) or len(comparison) != len(cnn_snr):
        raise ValueError("SVM and CNN SNR levels do not match.")

    if not np.array_equal(
        comparison["SVM_Test_Examples"].to_numpy(),
        comparison["CNN_Test_Examples"].to_numpy(),
    ):
        raise ValueError("SVM and CNN SNR test counts do not match.")

    comparison["Difference_Percentage_Points"] = (
        comparison["SVM_Accuracy_Percent"]
        - comparison["CNN_Accuracy_Percent"]
    )

    comparison.to_csv(
        REPORTS / "model_comparison_by_snr.csv",
        index=False,
    )

    print("\n2. Accuracy by SNR")
    print(comparison.to_string(index=False))

    # -----------------------------------------
    # CLASS-WISE METRICS
    # -----------------------------------------

    svm_report = svm["test_classification_report"]

    cnn_report = cnn["classification_report"]

    class_names = ["BPSK", "QPSK", "8PSK", "16QAM"]

    class_rows = []

    for class_name in class_names:

        for model_name, report in [
            ("SVM", svm_report),
            ("CNN", cnn_report),
        ]:

            values = report[class_name]

            class_rows.append({
                "Model": model_name,
                "Modulation": class_name,
                "Precision": values["precision"],
                "Recall": values["recall"],
                "F1_Score": values["f1-score"],
                "Support": values["support"],
            })

    class_frame = pd.DataFrame(class_rows)

    class_frame.to_csv(
        REPORTS / "model_comparison_by_class.csv",
        index=False,
    )

    print("\n3. Class-wise performance")
    print(class_frame.to_string(index=False))

    # -----------------------------------------
    # OVERALL ACCURACY FIGURE
    # -----------------------------------------

    fig, ax = plt.subplots(figsize=(7, 5))

    bars = ax.bar(
        ["SVM", "CNN"],
        [svm_accuracy, cnn_accuracy],
    )

    ax.set_title("SVM vs CNN Test Accuracy")

    ax.set_ylabel("Accuracy (%)")

    ax.set_ylim(0, 100)

    ax.grid(
        axis="y",
        alpha=0.3,
    )

    for bar, value in zip(
        bars,
        [svm_accuracy, cnn_accuracy],
    ):

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{value:.2f}%",
            ha="center",
        )

    fig.tight_layout()

    fig.savefig(
        FIGURES / "overall_model_accuracy.png",
        dpi=200,
    )

    plt.close(fig)

    # -----------------------------------------
    # ACCURACY VERSUS SNR FIGURE
    # -----------------------------------------

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        comparison["SNR_dB"],
        comparison["SVM_Accuracy_Percent"],
        marker="o",
        label="SVM",
    )

    ax.plot(
        comparison["SNR_dB"],
        comparison["CNN_Accuracy_Percent"],
        marker="s",
        label="CNN",
    )

    ax.set_title("Modulation Classification Accuracy vs SNR")

    ax.set_xlabel("SNR (dB)")

    ax.set_ylabel("Accuracy (%)")

    ax.set_ylim(0, 105)

    ax.grid(True, alpha=0.3)

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES / "accuracy_vs_snr_comparison.png",
        dpi=200,
    )

    plt.close(fig)

    # -----------------------------------------
    # CONFUSION MATRIX FIGURES
    # -----------------------------------------

    for model_name, path in [
        ("SVM", SVM_CM),
        ("CNN", CNN_CM),
    ]:

        if not path.exists():
            raise FileNotFoundError(
                f"Missing confusion matrix: {path}"
            )

        matrix = pd.read_csv(
            path,
            index_col=0,
        )

        fig, ax = plt.subplots(figsize=(6, 5))

        image = ax.imshow(matrix.values, cmap="Blues")

        ax.set_xticks(range(len(matrix.columns)))
        ax.set_yticks(range(len(matrix.index)))

        ax.set_xticklabels(matrix.columns)
        ax.set_yticklabels(matrix.index)

        ax.set_xlabel("Predicted Modulation")

        ax.set_ylabel("Actual Modulation")

        ax.set_title(f"{model_name} Confusion Matrix")

        for row in range(matrix.shape[0]):

            for column in range(matrix.shape[1]):

                ax.text(
                    column,
                    row,
                    str(matrix.iloc[row, column]),
                    ha="center",
                    va="center",
                )

        fig.colorbar(
            image,
            ax=ax,
            label="Number of Examples",
        )

        fig.tight_layout()

        fig.savefig(
            FIGURES / f"{model_name.lower()}_confusion_matrix.png",
            dpi=200,
        )

        plt.close(fig)

    # -----------------------------------------
    # SUMMARY TEXT FOR THESIS
    # -----------------------------------------

    summary_text = f"""
RF INTELLIGENCE PLATFORM
SVM VS CNN EXPERIMENTAL COMPARISON

Test dataset size: {svm["test_examples"]}

SVM test accuracy: {svm_accuracy:.2f}%

CNN test accuracy: {cnn_accuracy:.2f}%

SVM advantage: {svm_accuracy - cnn_accuracy:.2f}
percentage points.

SVM validation accuracy:
{svm["validation_accuracy"] * 100:.2f}%

CNN best validation accuracy:
{cnn["validation_accuracy"] * 100:.2f}%

Both models used the same dataset and test indices.

See model_comparison_by_snr.csv and
model_comparison_by_class.csv for detailed results.

All accuracy values are taken from saved experimental
evaluation files.
"""

    with open(
        REPORTS / "model_comparison_summary.txt",
        "w",
        encoding="utf-8",
    ) as file:

        file.write(summary_text)

    # -----------------------------------------
    # FINAL SUMMARY
    # -----------------------------------------

    print("\n======================================")
    print(" MODEL COMPARISON COMPLETED")
    print("======================================")

    print("Summary CSV saved.")

    print("SNR comparison CSV saved.")

    print("Class comparison CSV saved.")

    print("Overall accuracy figure saved.")

    print("Accuracy-versus-SNR figure saved.")

    print("Both confusion matrices saved.")

    print("\nAll research comparison files generated.")


if __name__ == "__main__":
    main()
