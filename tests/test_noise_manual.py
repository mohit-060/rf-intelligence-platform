
import numpy as np

from src.rf_core.modulation import generate_baseband_signal
from src.rf_core.noise import add_awgn, measure_snr_db


def main():

    print("\n======================================")
    print(" RF INTELLIGENCE - AWGN CHANNEL TEST")
    print("======================================\n")

    # Generate a QPSK test signal.
    clean_signal, symbols, bits = generate_baseband_signal(
        modulation="QPSK",
        num_symbols=4096,
        samples_per_symbol=8,
        seed=42,
    )

    test_snr_values = [-5, 0, 5, 10, 20, 30]

    all_passed = True

    for target_snr in test_snr_values:

        print(f"Testing target SNR: {target_snr} dB")

        # Add controlled AWGN.
        noisy_signal, noise = add_awgn(
            signal=clean_signal,
            snr_db=target_snr,
            seed=123,
        )

        # Measure actual SNR.
        measured_snr = measure_snr_db(
            clean_signal,
            noise,
        )

        # Confirm that the output is valid.
        assert noisy_signal.shape == clean_signal.shape
        assert np.isfinite(noisy_signal.real).all()
        assert np.isfinite(noisy_signal.imag).all()

        # Check actual SNR against requested SNR.
        error = abs(measured_snr - target_snr)

        assert error < 0.20, (
            f"SNR mismatch: target={target_snr}, "
            f"measured={measured_snr:.3f}"
        )

        print(f"  Target SNR   : {target_snr:.2f} dB")
        print(f"  Measured SNR : {measured_snr:.3f} dB")
        print(f"  Error        : {error:.3f} dB")
        print("  RESULT       : PASS\n")

    print("======================================")
    print(" ALL AWGN CHANNEL TESTS PASSED")
    print("======================================")


if __name__ == "__main__":
    main()
