
"""
RF Intelligence Platform
CNN Model Integration Test
"""

from pathlib import Path

import numpy as np
import torch

from src.machine_learning.cnn_model import RFModulationCNN

from src.machine_learning.train_cnn import (
    MODEL_PATH,
    METADATA_PATH,
)

from src.rf_core.modulation import (
    generate_symbols,
    SUPPORTED_MODULATIONS,
)

from src.rf_core.noise import add_awgn


def main():

    print("\n======================================")
    print(" RF INTELLIGENCE - CNN MODEL TEST")
    print("======================================\n")

    assert Path(MODEL_PATH).exists(), (
        "CNN model not found. Train the model first."
    )

    assert Path(METADATA_PATH).exists(), (
        "CNN metadata not found."
    )

    print("1. Model files: PASS")

    # Load the trained architecture.
    model = RFModulationCNN(
        num_classes=len(SUPPORTED_MODULATIONS)
    )

    # Load trained weights.
    state_dict = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state_dict)

    model.eval()

    print("2. Trained model loading: PASS")

    print("\nTesting newly generated noisy signals:\n")

    for modulation in SUPPORTED_MODULATIONS:

        # Generate previously unseen signals.
        clean_signal, _ = generate_symbols(
            modulation=modulation,
            num_symbols=256,
            seed=2027,
        )

        # Introduce AWGN.
        noisy_signal, noise = add_awgn(
            signal=clean_signal,
            snr_db=10,
            seed=2028,
        )

        # Convert complex samples into I/Q channels.
        iq_sample = np.stack(
            [
                noisy_signal.real,
                noisy_signal.imag,
            ],
            axis=0,
        ).astype(np.float32)

        # Add batch dimension.
        input_tensor = torch.from_numpy(
            iq_sample
        ).unsqueeze(0)

        assert input_tensor.shape == (1, 2, 256)

        # Perform inference.
        with torch.inference_mode():

            output = model(input_tensor)

            probabilities = torch.softmax(
                output,
                dim=1,
            )

            predicted_index = int(
                torch.argmax(
                    probabilities,
                    dim=1
                ).item()
            )

            confidence = float(
                probabilities[0, predicted_index].item()
            )

        predicted_class = SUPPORTED_MODULATIONS[
            predicted_index
        ]

        assert output.shape == (1, 4)

        assert torch.isfinite(output).all()

        assert 0.0 <= confidence <= 1.0

        assert abs(
            probabilities.sum().item() - 1.0
        ) < 1e-5

        print("Actual modulation:", modulation)

        print("Predicted modulation:", predicted_class)

        print(
            "Model confidence:",
            f"{confidence * 100:.2f}%"
        )

        print("Inference interface: PASS\n")

    print("======================================")
    print(" ALL CNN INTEGRATION TESTS PASSED")
    print("======================================")


if __name__ == "__main__":
    main()
