
from pathlib import Path

import numpy as np

from src.machine_learning.dataset import (
    DATASET_PATH,
    DEFAULT_SNR_LEVELS,
    SUPPORTED_MODULATIONS,
)


def main():

    print("\n======================================")
    print(" RF INTELLIGENCE - DATASET TEST")
    print("======================================\n")

    # Check that dataset exists.
    assert Path(DATASET_PATH).exists(), (
        "Dataset file was not found."
    )

    print("1. Dataset file existence: PASS")

    # Load dataset safely.
    with np.load(DATASET_PATH, allow_pickle=False) as data:

        X = data["X"]
        y = data["y"]
        snr_db = data["snr_db"]
        measured_snr_db = data["measured_snr_db"]

        # Check dataset shape.
        assert X.shape == (4000, 2, 256), (
            f"Unexpected dataset shape: {X.shape}"
        )

        print("2. Dataset dimensions: PASS")

        # Check modulation labels.
        assert set(np.unique(y)) == set(
            SUPPORTED_MODULATIONS
        )

        print("3. Modulation labels: PASS")

        # Check balanced classes.
        for modulation in SUPPORTED_MODULATIONS:

            count = int(np.sum(y == modulation))

            assert count == 1000, (
                f"{modulation} count is {count}, expected 1000."
            )

        print("4. Class balance: PASS")

        # Check SNR levels.
        assert np.isin(
            snr_db,
            DEFAULT_SNR_LEVELS,
        ).all()

        print("5. SNR labels: PASS")

        # Check finite numerical values.
        assert np.isfinite(X).all()

        assert np.isfinite(snr_db).all()

        assert np.isfinite(measured_snr_db).all()

        print("6. Numerical validity: PASS")

        # Check measured SNR values are reasonably
        # close to their requested values.
        errors = np.abs(
            measured_snr_db - snr_db
        )

        assert np.mean(errors) < 0.5, (
            "Average SNR measurement error is unexpectedly high."
        )

        print("7. Measured SNR consistency: PASS")

        print("\nDataset shape:", X.shape)

        print("Data type:", X.dtype)

        print("Average measured SNR error:", f"{np.mean(errors):.4f} dB")

    print("\n======================================")
    print(" ALL DATASET TESTS PASSED")
    print("======================================")


if __name__ == "__main__":
    main()
