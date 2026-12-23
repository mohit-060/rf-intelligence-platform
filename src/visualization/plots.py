
"""
RF Intelligence Platform
Signal Visualization Module

Provides:
1. Constellation diagrams
2. Time-domain I/Q waveforms
3. Frequency spectrum using FFT
"""

import numpy as np
import matplotlib.pyplot as plt


# -------------------------------------------------
# COMMON SIGNAL VALIDATION
# -------------------------------------------------

def validate_plot_signal(signal):

    signal = np.asarray(signal, dtype=np.complex128)

    if signal.ndim != 1:
        raise ValueError("Signal must be one-dimensional.")

    if signal.size == 0:
        raise ValueError("Signal cannot be empty.")

    if not np.isfinite(signal.real).all():
        raise ValueError("Invalid real signal samples.")

    if not np.isfinite(signal.imag).all():
        raise ValueError("Invalid imaginary signal samples.")

    return signal


# -------------------------------------------------
# 1. CONSTELLATION DIAGRAM
# -------------------------------------------------

def plot_constellation(
    samples,
    title="Constellation Diagram",
    max_points=5000
):
    """
    Plot the in-phase and quadrature components.

    Parameters
    ----------
    samples : array-like
        Complex I/Q samples.

    title : str
        Plot title.

    max_points : int
        Maximum number of points to display.
    """

    samples = validate_plot_signal(samples)

    if isinstance(max_points, bool) or not isinstance(
        max_points, (int, np.integer)
    ):
        raise TypeError("max_points must be an integer.")

    if max_points <= 0:
        raise ValueError("max_points must be positive.")

    if len(samples) > max_points:

        indices = np.linspace(
            0,
            len(samples) - 1,
            max_points,
            dtype=int
        )

        samples = samples[indices]

    fig, ax = plt.subplots(figsize=(6, 5))

    ax.scatter(
        samples.real,
        samples.imag,
        s=12,
        alpha=0.55
    )

    ax.set_title(title)
    ax.set_xlabel("In-Phase (I)")
    ax.set_ylabel("Quadrature (Q)")

    ax.axhline(0, linewidth=0.8)
    ax.axvline(0, linewidth=0.8)

    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal", adjustable="box")

    fig.tight_layout()

    return fig


# -------------------------------------------------
# 2. TIME-DOMAIN WAVEFORM
# -------------------------------------------------

def plot_time_domain(
    samples,
    sample_count=1000
):
    """
    Plot I and Q components against sample index.
    """

    samples = validate_plot_signal(samples)

    if isinstance(sample_count, bool) or not isinstance(
        sample_count, (int, np.integer)
    ):
        raise TypeError("sample_count must be an integer.")

    if sample_count <= 0:
        raise ValueError("sample_count must be positive.")

    count = min(sample_count, len(samples))

    data = samples[:count]

    indices = np.arange(count)

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(10, 6),
        sharex=True
    )

    axes[0].plot(
        indices,
        data.real,
        linewidth=1
    )

    axes[0].set_title("In-Phase Signal (I)")
    axes[0].set_ylabel("Amplitude")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(
        indices,
        data.imag,
        linewidth=1
    )

    axes[1].set_title("Quadrature Signal (Q)")
    axes[1].set_xlabel("Sample Index")
    axes[1].set_ylabel("Amplitude")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()

    return fig


# -------------------------------------------------
# 3. FREQUENCY SPECTRUM USING FFT
# -------------------------------------------------

def plot_frequency_spectrum(
    samples,
    sample_rate=1_000_000
):
    """
    Calculate and plot the relative amplitude spectrum.

    Parameters
    ----------
    samples : array-like
        Complex I/Q samples.

    sample_rate : float
        Sampling frequency in samples per second.
    """

    samples = validate_plot_signal(samples)

    if isinstance(sample_rate, bool):
        raise TypeError("Sample rate must be numeric.")

    try:
        sample_rate = float(sample_rate)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            "Sample rate must be numeric."
        ) from exc

    if not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError(
            "Sample rate must be positive and finite."
        )

    if len(samples) < 2:
        raise ValueError(
            "At least two samples are required for FFT."
        )

    number_of_samples = len(samples)

    # Apply a Hann window to reduce spectral leakage.
    window = np.hanning(number_of_samples)

    windowed_signal = samples * window

    # Calculate the Fourier transform.
    fft_values = np.fft.fft(windowed_signal)

    # Shift zero frequency to the center.
    fft_values = np.fft.fftshift(fft_values)

    # Calculate frequency bins.
    frequencies = np.fft.fftshift(
        np.fft.fftfreq(
            number_of_samples,
            d=1.0 / sample_rate
        )
    )

    # Calculate relative amplitude in decibels.
    amplitude = (
        np.abs(fft_values)
        / np.sum(window)
    )

    spectrum_db = 20.0 * np.log10(
        amplitude + 1e-12
    )

    # Convert frequency to MHz.
    frequencies_mhz = frequencies / 1e6

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        frequencies_mhz,
        spectrum_db,
        linewidth=1
    )

    ax.set_title("RF Signal Frequency Spectrum")
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel("Relative Amplitude (dB)")

    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    return fig
