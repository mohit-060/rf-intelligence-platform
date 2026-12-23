
"""
RF Intelligence Platform
Unified SVM and CNN Inference Test
"""

import numpy as np

from src.machine_learning.inference import (
    predict_modulation,
)

from src.rf_core.modulation import (
    SUPPORTED_MODULATIONS,
    generate_symbols,
)

from src.rf_core.noise import add_awgn


def main():

    print("\n======================================")
    print(" RF INTELLIGENCE - AI INFERENCE TEST")
    print("======================================\n")

    all_models = ["SVM", "CNN"]

    for model_name in all_models:

        print(f"\nTesting {model_name} classifier")

        print("--------------------------------------")

        for modulation in SUPPORTED_MODULATIONS:

            # Generate new signal data.
            clean_signal, _ = generate_symbols(
                modulation=modulation,
                num_symbols=256,
                seed=5000,
            )

            # Add 10 dB AWGN.
            noisy_signal, noise = add_awgn(
                clean_signal,
                snr_db=10,
                seed=5001,
            )

            # Perform AI inference.
            result = predict_modulation(
                noisy_signal,
                model_name=model_name,
            )

            predicted = result[
                "predicted_modulation"
            ]

            scores = result["scores"]

            # Validate prediction interface.
            assert predicted in SUPPORTED_MODULATIONS

            assert set(scores) == set(
                SUPPORTED_MODULATIONS
            )

            assert all(
                np.isfinite(value)
                for value in scores.values()
            )

            assert abs(
                sum(scores.values()) - 100.0
            ) < 1e-5

            print("\nActual modulation:", modulation)

            print("Predicted modulation:", predicted)

            print("Model:", model_name)

            print("Normalized scores:")

            for label, value in scores.items():

                print(f"  {label}: {value:.2f}%")

            print("RESULT: PASS")

    print("\n======================================")
    print(" ALL AI INFERENCE TESTS PASSED")
    print("======================================")


if __name__ == "__main__":
    main()
