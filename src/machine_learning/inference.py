from functools import lru_cache
"""
RF Intelligence Platform
Unified AI Inference Engine

Supports:
1. SVM classification
2. CNN classification

Input:
256 complex baseband I/Q symbol samples.

Output:
Predicted modulation and normalized model scores.

Note:
Scores are not calibrated probabilities.
"""

import json

from pathlib import Path

import joblib
import numpy as np
import torch

from src.machine_learning.cnn_model import RFModulationCNN
from src.machine_learning.features import extract_features

from src.rf_core.modulation import SUPPORTED_MODULATIONS


# -------------------------------------------------
# MODEL PATHS
# -------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODELS_DIRECTORY = PROJECT_ROOT / "models"

SVM_MODEL_PATH = MODELS_DIRECTORY / "svm_model.joblib"

CNN_MODEL_PATH = MODELS_DIRECTORY / "cnn_model.pth"

CNN_METADATA_PATH = MODELS_DIRECTORY / "cnn_metadata.json"

EXPECTED_SEQUENCE_LENGTH = 256


# -------------------------------------------------
# COMMON INPUT VALIDATION
# -------------------------------------------------

def validate_iq_signal(iq_samples):
    """
    Validate a complex I/Q signal.

    Expected shape: (256,)
    """

    try:

        iq_samples = np.asarray(
            iq_samples,
            dtype=np.complex128
        )

    except (TypeError, ValueError) as exc:

        raise ValueError(
            "Input must contain numeric I/Q samples."
        ) from exc

    if iq_samples.ndim != 1:

        raise ValueError(
            "I/Q input must be one-dimensional."
        )

    if len(iq_samples) != EXPECTED_SEQUENCE_LENGTH:

        raise ValueError(
            f"Expected exactly {EXPECTED_SEQUENCE_LENGTH} samples."
        )

    if not np.isfinite(iq_samples.real).all():

        raise ValueError("Invalid in-phase samples.")

    if not np.isfinite(iq_samples.imag).all():

        raise ValueError("Invalid quadrature samples.")

    power = np.mean(
        np.abs(iq_samples) ** 2
    )

    if not np.isfinite(power) or power <= 1e-12:

        raise ValueError("Input signal power is invalid.")

    return iq_samples


# -------------------------------------------------
# MODEL LOADING
# -------------------------------------------------

@lru_cache(maxsize=1)
def load_svm_model():
    """
    Load the trained SVM model.
    """

    if not SVM_MODEL_PATH.exists():

        raise FileNotFoundError(
            "SVM model file not found."
        )

    # Only load locally generated, trusted model files.
    bundle = joblib.load(
        SVM_MODEL_PATH
    )

    if "pipeline" not in bundle:

        raise ValueError("Invalid SVM model bundle.")

    return bundle


@lru_cache(maxsize=1)
def load_cnn_model():
    """
    Load the trained CNN and its class metadata.
    """

    if not CNN_MODEL_PATH.exists():

        raise FileNotFoundError(
            "CNN model file not found."
        )

    if not CNN_METADATA_PATH.exists():

        raise FileNotFoundError(
            "CNN metadata file not found."
        )

    with open(
        CNN_METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    classes = metadata["classes"]

    if len(classes) != 4:

        raise ValueError("Unexpected CNN class configuration.")

    if set(classes) != set(SUPPORTED_MODULATIONS):

        raise ValueError("CNN classes do not match supported modulations.")

    model = RFModulationCNN(
        num_classes=len(classes)
    )

    state_dict = torch.load(
        CNN_MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(
        state_dict
    )

    model.eval()

    return model, classes


# -------------------------------------------------
# NORMALIZE MODEL SCORES
# -------------------------------------------------

def normalize_scores(scores):
    """
    Convert numerical model scores into percentages.

    These percentages are normalized relative scores,
    not calibrated probabilities.
    """

    scores = np.asarray(
        scores,
        dtype=np.float64
    )

    if scores.ndim != 1:

        raise ValueError("Scores must be one-dimensional.")

    if not np.isfinite(scores).all():

        raise ValueError("Model produced invalid scores.")

    shifted = scores - np.max(scores)

    exponential = np.exp(
        np.clip(shifted, -700, 0)
    )

    percentages = (
        exponential / np.sum(exponential)
    ) * 100.0

    return percentages


# -------------------------------------------------
# SVM PREDICTION
# -------------------------------------------------

def predict_svm(iq_samples):
    """
    Predict modulation using the trained SVM.
    """

    iq_samples = validate_iq_signal(
        iq_samples
    )

    bundle = load_svm_model()

    pipeline = bundle["pipeline"]

    # Convert complex signal into two I/Q channels.
    iq_matrix = np.stack(
        [
            iq_samples.real,
            iq_samples.imag,
        ],
        axis=0,
    )

    # Extract the same 20 features used during training.
    features = extract_features(
        iq_matrix
    )

    feature_input = features.reshape(
        1,
        -1
    )

    prediction = pipeline.predict(
        feature_input
    )[0]

    # Get actual class order from the trained SVC.
    svc = pipeline.named_steps["svc"]

    classes = svc.classes_.tolist()

    if hasattr(pipeline, "decision_function"):

        decision_scores = pipeline.decision_function(
            feature_input
        )

        decision_scores = np.asarray(
            decision_scores
        ).reshape(-1)

        if len(decision_scores) != len(classes):

            raise ValueError(
                "Unexpected SVM decision-score dimensions."
            )

    else:

        raise ValueError(
            "SVM decision function is unavailable."
        )

    percentages = normalize_scores(
        decision_scores
    )

    return {
        "model": "SVM",
        "predicted_modulation": str(prediction),
        "scores": {
            class_name: float(score)
            for class_name, score in zip(
                classes,
                percentages,
            )
        },
        "score_description": (
            "Normalized SVM decision scores; "
            "not calibrated probabilities."
        ),
    }


# -------------------------------------------------
# CNN PREDICTION
# -------------------------------------------------

def predict_cnn(iq_samples):
    """
    Predict modulation using the trained CNN.
    """

    iq_samples = validate_iq_signal(
        iq_samples
    )

    model, classes = load_cnn_model()

    # Arrange the signal into I/Q channels.
    iq_matrix = np.stack(
        [
            iq_samples.real,
            iq_samples.imag,
        ],
        axis=0,
    ).astype(np.float32)

    # Add batch dimension.
    input_tensor = torch.from_numpy(
        iq_matrix
    ).unsqueeze(0)

    model.eval()

    with torch.inference_mode():

        output = model(
            input_tensor
        )

        softmax_scores = torch.softmax(
            output,
            dim=1
        )

        score_array = softmax_scores[0].cpu().numpy()

        predicted_index = int(
            np.argmax(score_array)
        )

    percentages = normalize_scores(
        score_array
    )

    return {
        "model": "CNN",
        "predicted_modulation": classes[predicted_index],
        "scores": {
            class_name: float(score)
            for class_name, score in zip(
                classes,
                percentages,
            )
        },
        "score_description": (
            "CNN softmax scores; "
            "not independently calibrated probabilities."
        ),
    }


# -------------------------------------------------
# UNIFIED PREDICTION INTERFACE
# -------------------------------------------------

def predict_modulation(
    iq_samples,
    model_name="SVM"
):
    """
    Unified entry point for AI classification.
    """

    model_name = model_name.strip().upper()

    if model_name == "SVM":

        return predict_svm(
            iq_samples
        )

    elif model_name == "CNN":

        return predict_cnn(
            iq_samples
        )

    else:

        raise ValueError(
            "Choose either SVM or CNN."
        )
