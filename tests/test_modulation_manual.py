
import numpy as np

from src.rf_core.modulation import (
    SUPPORTED_MODULATIONS,
    generate_baseband_signal,
)


EXPECTED_POINTS = {
    "BPSK": 2,
    "QPSK": 4,
    "8PSK": 8,
    "16QAM": 16,
}


def main():

    print("\n======================================")
    print(" RF INTELLIGENCE - MODULATION TEST")
    print("======================================\n")

    all_passed = True

    for modulation in SUPPORTED_MODULATIONS:

        print(f"Testing {modulation}...")

        # Generate 4096 symbols.
        samples, symbols, bits = generate_baseband_signal(
            modulation=modulation,
            num_symbols=4096,
            samples_per_symbol=8,
            seed=42,
        )

        # Calculate average signal power.
        average_power = np.mean(np.abs(symbols) ** 2)

        # Count unique constellation points.
        unique_points = np.unique(
            np.round(symbols, decimals=6)
        ).size

        # Check expected constellation size.
        expected = EXPECTED_POINTS[modulation]

        assert unique_points == expected, (
            f"{modulation}: Expected {expected} points, "
            f"but found {unique_points}"
        )

        # Check samples.
        assert len(samples) == 4096 * 8

        # Check digital bit count.
        assert bits.shape[0] == 4096

        # Check numerical validity.
        assert np.isfinite(samples.real).all()
        assert np.isfinite(samples.imag).all()

        # Check average power.
        assert abs(average_power - 1.0) < 0.05, (
            f"{modulation}: Unexpected average power "
            f"{average_power}"
        )

        print(f"  Constellation points : {unique_points}")
        print(f"  Number of symbols    : {len(symbols)}")
        print(f"  Number of samples    : {len(samples)}")
        print(f"  Bits per symbol      : {bits.shape[1]}")
        print(f"  Average power        : {average_power:.4f}")
        print("  RESULT               : PASS\n")

    print("======================================")
    print(" ALL FOUR MODULATION TESTS PASSED")
    print("======================================")


if __name__ == "__main__":
    main()
