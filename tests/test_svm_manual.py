
"""
RF Intelligence Platform
SVM Model Verification

Checks that the trained model can load and
classify newly generated noisy I/Q signals.
"""

from pathlib import Path

import joblib
import numpy as np

from src.machine_learning.train_svm import MODEL_PATH

from src.machine_learning.features import extract_features

from src.rf_core.modulation import (
    generate_symbols,
    SUPPORTED_MODULATIONS,
)

from src.rf_core.noise import add_awgn


def main():

    print("\n======================================")
    print(" RF INTELLIGENCE - SVM MODEL TEST")
    print("======================================\n")

    # Check model file.
    assert Path(MODEL_PATH).exists(), (
        "SVM model not found. Train it first."
    )

    print("1. Model file existence: PASS")

    # Load the saved model.
    bundle = joblib.load(MODEL_PATH)

    model = bundle["pipeline"]

    classes = bundle["classes"]

    print("2. Model loading: PASS")

    print("3. Feature count:", bundle["feature_count"])

    print("\nTesting newly generated signals:\n")

    for modulation in SUPPORTED_MODULATIONS:

        clean_signal, _ = generate_symbols(
            modulation=modulation,
            num_symbols=256,
            seed=2027,
        )

        noisy_signal, noise = add_awgn(
            signal=clean_signal,
            snr_db=10,
            seed=2028,
        )

        iq_sample = np.vstack(
            [
                noisy_signal.real,
                noisy_signal.imag,
            ]
        )

        features = extract_features(
            iq_sample
        )

        prediction = model.predict(
            features.reshape(1, -1)
        )[0]

        assert prediction in classes, (
            f"Unexpected prediction: {prediction}"
        )

        print(f"Actual class     : {modulation}")

        print(f"Predicted class  : {prediction}")

        print("Prediction interface: PASS\n")

    print("======================================")
    print(" ALL SVM INTEGRATION TESTS PASSED")
    print("======================================")


if __name__ == "__main__":
    main()
