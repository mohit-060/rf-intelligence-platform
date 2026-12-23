
import matplotlib.pyplot as plt

from src.rf_core.modulation import generate_baseband_signal
from src.rf_core.noise import add_awgn

from src.visualization.plots import (
    plot_constellation,
    plot_time_domain,
    plot_frequency_spectrum,
)


def main():

    print("\n======================================")
    print(" RF INTELLIGENCE - VISUALIZATION TEST")
    print("======================================\n")

    # Generate a QPSK baseband signal.
    clean_signal, symbols, bits = generate_baseband_signal(
        modulation="QPSK",
        num_symbols=4096,
        samples_per_symbol=8,
        seed=42,
    )

    # Add AWGN at 10 dB.
    noisy_signal, noise = add_awgn(
        clean_signal,
        snr_db=10,
        seed=123,
    )

    # Select one noisy sample per symbol for
    # a clear noisy constellation diagram.
    noisy_symbol_samples = noisy_signal[::8]

    figures = []

    try:

        print("1. Testing constellation diagram...")

        fig1 = plot_constellation(
            symbols,
            title="Clean QPSK Constellation"
        )

        figures.append(fig1)

        print("   CLEAN CONSTELLATION: PASS")

        print("2. Testing noisy constellation diagram...")

        fig2 = plot_constellation(
            noisy_symbol_samples,
            title="Noisy QPSK Constellation (10 dB)"
        )

        figures.append(fig2)

        print("   NOISY CONSTELLATION: PASS")

        print("3. Testing time-domain waveform...")

        fig3 = plot_time_domain(
            noisy_signal,
            sample_count=1000
        )

        figures.append(fig3)

        print("   TIME-DOMAIN PLOT: PASS")

        print("4. Testing FFT frequency spectrum...")

        fig4 = plot_frequency_spectrum(
            noisy_signal,
            sample_rate=1_000_000
        )

        figures.append(fig4)

        print("   FREQUENCY SPECTRUM: PASS")

        for fig in figures:

            assert len(fig.axes) > 0

        print("\nALL FOUR VISUALIZATION TESTS PASSED")

    finally:

        for fig in figures:
            plt.close(fig)


if __name__ == "__main__":
    main()
