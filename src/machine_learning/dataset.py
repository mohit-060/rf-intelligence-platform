
"""
RF Intelligence Platform
Synthetic RF Dataset Generation Module

Generates labelled complex I/Q samples for:
1. BPSK
2. QPSK
3. 8PSK
4. 16QAM

Each example contains independently generated symbols
and independently generated AWGN.

Dataset format:
X: (number_of_examples, 2, sequence_length)
y: modulation labels
snr_db: requested SNR
measured_snr_db: measured SNR using known noise
"""

from pathlib import Path

import numpy as np

from src.rf_core.modulation import (
    SUPPORTED_MODULATIONS,
    generate_symbols,
)

from src.rf_core.noise import (
    add_awgn,
    measure_snr_db,
)


# -------------------------------------------------
# DATASET CONFIGURATION
# -------------------------------------------------

DEFAULT_SNR_LEVELS = (-5, 0, 5, 10, 15, 20)

DEFAULT_EXAMPLES_PER_CLASS = 1000

DEFAULT_SEQUENCE_LENGTH = 256

RANDOM_SEED = 2026

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIRECTORY = PROJECT_ROOT / "data"

DATASET_PATH = DATA_DIRECTORY / "rf_modulation_dataset.npz"


# -------------------------------------------------
# DATASET GENERATION
# -------------------------------------------------

def generate_dataset(
    examples_per_class=DEFAULT_EXAMPLES_PER_CLASS,
    sequence_length=DEFAULT_SEQUENCE_LENGTH,
    snr_levels=DEFAULT_SNR_LEVELS,
    seed=RANDOM_SEED,
):
    """
    Generate a balanced RF modulation dataset.

    Returns
    -------
    X : numpy.ndarray
        Shape: (N, 2, sequence_length)
        Channel 0 contains I samples.
        Channel 1 contains Q samples.

    y : numpy.ndarray
        Modulation labels.

    snr_values : numpy.ndarray
        Requested SNR for each signal.

    measured_snr_values : numpy.ndarray
        Measured SNR for each signal.
    """

    if isinstance(examples_per_class, bool) or not isinstance(
        examples_per_class, (int, np.integer)
    ):
        raise TypeError("examples_per_class must be an integer.")

    if examples_per_class <= 0:
        raise ValueError("examples_per_class must be positive.")

    if isinstance(sequence_length, bool) or not isinstance(
        sequence_length, (int, np.integer)
    ):
        raise TypeError("sequence_length must be an integer.")

    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive.")

    if isinstance(seed, bool) or not isinstance(
        seed, (int, np.integer)
    ):
        raise TypeError("seed must be an integer.")

    snr_levels = np.asarray(snr_levels, dtype=float)

    if snr_levels.ndim != 1 or snr_levels.size == 0:
        raise ValueError("At least one SNR level is required.")

    if not np.isfinite(snr_levels).all():
        raise ValueError("SNR levels must be finite.")

    if np.any((snr_levels < -100) | (snr_levels > 100)):
        raise ValueError("SNR levels must be between -100 and 100 dB.")

    total_examples = (
        len(SUPPORTED_MODULATIONS) * examples_per_class
    )

    rng = np.random.default_rng(int(seed))

    # I/Q data stored as float32 to reduce memory.
    X = np.empty(
        (total_examples, 2, sequence_length),
        dtype=np.float32,
    )

    y = np.empty(
        total_examples,
        dtype="U5",
    )

    snr_values = np.empty(
        total_examples,
        dtype=np.float32,
    )

    measured_snr_values = np.empty(
        total_examples,
        dtype=np.float32,
    )

    index = 0

    print("\nGenerating RF modulation dataset...")
    print("--------------------------------------")

    # Generate an equal number of examples for each class.
    for modulation in SUPPORTED_MODULATIONS:

        print(f"Generating {modulation} signals...")

        for _ in range(examples_per_class):

            # Randomly select the target channel SNR.
            target_snr = float(rng.choice(snr_levels))

            # Independent seeds for symbols and noise.
            symbol_seed = int(
                rng.integers(0, 2**32, dtype=np.uint32)
            )

            noise_seed = int(
                rng.integers(0, 2**32, dtype=np.uint32)
            )

            # Generate clean complex modulation symbols.
            clean_symbols, _ = generate_symbols(
                modulation=modulation,
                num_symbols=sequence_length,
                seed=symbol_seed,
            )

            # Add AWGN.
            noisy_symbols, noise = add_awgn(
                signal=clean_symbols,
                snr_db=target_snr,
                seed=noise_seed,
            )

            # Calculate actual SNR from known noise.
            measured_snr = measure_snr_db(
                clean_symbols,
                noise,
            )

            # Store I and Q components separately.
            X[index, 0, :] = noisy_symbols.real.astype(
                np.float32
            )

            X[index, 1, :] = noisy_symbols.imag.astype(
                np.float32
            )

            # Store labels and metadata.
            y[index] = modulation

            snr_values[index] = target_snr

            measured_snr_values[index] = measured_snr

            index += 1

    # Shuffle all generated examples.
    permutation = rng.permutation(total_examples)

    X = X[permutation]

    y = y[permutation]

    snr_values = snr_values[permutation]

    measured_snr_values = measured_snr_values[permutation]

    return (
        X,
        y,
        snr_values,
        measured_snr_values,
    )


# -------------------------------------------------
# DATASET SAVING
# -------------------------------------------------

def save_dataset(
    X,
    y,
    snr_values,
    measured_snr_values,
    output_path=DATASET_PATH,
):
    """
    Validate and save the dataset in compressed NPZ format.
    """

    X = np.asarray(X, dtype=np.float32)

    y = np.asarray(y)

    snr_values = np.asarray(
        snr_values,
        dtype=np.float32,
    )

    measured_snr_values = np.asarray(
        measured_snr_values,
        dtype=np.float32,
    )

    if X.ndim != 3 or X.shape[1] != 2:
        raise ValueError("X must have shape (N, 2, L).")

    if X.shape[0] == 0 or X.shape[2] == 0:
        raise ValueError("Dataset cannot be empty.")

    number_of_examples = X.shape[0]

    if any(
        len(array) != number_of_examples
        for array in (y, snr_values, measured_snr_values)
    ):
        raise ValueError("Dataset arrays have inconsistent lengths.")

    if not np.isfinite(X).all():
        raise ValueError("Dataset contains invalid I/Q samples.")

    if not np.isfinite(snr_values).all():
        raise ValueError("Dataset contains invalid SNR values.")

    if not np.isfinite(measured_snr_values).all():
        raise ValueError("Dataset contains invalid measured SNR values.")

    if not set(np.unique(y)).issubset(set(SUPPORTED_MODULATIONS)):
        raise ValueError("Dataset contains an unsupported modulation label.")

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        output_path,
        X=X,
        y=y,
        snr_db=snr_values,
        measured_snr_db=measured_snr_values,
        modulation_names=np.asarray(
            SUPPORTED_MODULATIONS,
            dtype="U5",
        ),
        snr_levels=np.asarray(
            DEFAULT_SNR_LEVELS,
            dtype=np.float32,
        ),
        sequence_length=np.asarray(
            X.shape[2],
            dtype=np.int32,
        ),
    )

    print(f"\nDataset saved successfully:")
    print(output_path)

    return output_path


# -------------------------------------------------
# MAIN EXECUTION
# -------------------------------------------------

def main():

    X, y, snr_values, measured_snr_values = generate_dataset()

    save_dataset(
        X,
        y,
        snr_values,
        measured_snr_values,
    )

    print("\n======================================")
    print(" RF DATASET GENERATION SUMMARY")
    print("======================================")

    print("Total examples:", len(y))

    print("Dataset shape:", X.shape)

    print("Sequence length:", X.shape[2])

    print("Number of features per sample:", X.shape[1])

    print("\nClass distribution:")

    for modulation in SUPPORTED_MODULATIONS:

        count = int(np.sum(y == modulation))

        print(f"{modulation}: {count}")

    print("\nSNR distribution:")

    for level in DEFAULT_SNR_LEVELS:

        count = int(np.sum(snr_values == level))

        print(f"{level} dB: {count}")

    print("\nDATASET GENERATION COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
