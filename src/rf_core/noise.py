
"""
RF Intelligence Platform
AWGN Channel Simulation Module

Functions:
1. Add complex AWGN to a digital baseband signal.
2. Measure the actual SNR of a transmitted signal and noise.
"""

import numpy as np


def _validate_signal(signal):
    """
    Validate an input complex baseband signal.

    Returns
    -------
    signal : numpy.ndarray
        Validated complex signal.
    power : float
        Average signal power.
    """

    try:
        signal = np.asarray(signal, dtype=np.complex128)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Signal must contain numeric samples."
        ) from exc

    if signal.ndim != 1:
        raise ValueError(
            "Signal must be a one-dimensional array."
        )

    if signal.size == 0:
        raise ValueError("Signal cannot be empty.")

    if not np.isfinite(signal.real).all():
        raise ValueError("Signal contains invalid real samples.")

    if not np.isfinite(signal.imag).all():
        raise ValueError("Signal contains invalid imaginary samples.")

    power = float(np.mean(np.abs(signal) ** 2))

    if not np.isfinite(power) or power <= 0:
        raise ValueError("Signal power must be positive and finite.")

    return signal, power


def add_awgn(signal, snr_db, seed=None):
    """
    Add complex Additive White Gaussian Noise.

    Parameters
    ----------
    signal : array-like
        Transmitted complex baseband signal.

    snr_db : float
        Desired theoretical SNR in decibels.

    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    noisy_signal : numpy.ndarray
        Received signal containing AWGN.

    noise : numpy.ndarray
        Generated complex noise samples.
    """

    signal, signal_power = _validate_signal(signal)

    if isinstance(snr_db, bool):
        raise TypeError("SNR must be a numeric value.")

    try:
        snr_db = float(snr_db)
    except (TypeError, ValueError) as exc:
        raise TypeError("SNR must be a numeric value.") from exc

    if not np.isfinite(snr_db):
        raise ValueError("SNR must be finite.")

    if not -100 <= snr_db <= 100:
        raise ValueError("SNR must be between -100 and 100 dB.")

    if seed is not None:
        if isinstance(seed, bool) or not isinstance(
            seed, (int, np.integer)
        ):
            raise TypeError("Seed must be an integer.")

    # Convert SNR from dB to a linear power ratio.
    snr_linear = 10.0 ** (snr_db / 10.0)

    # Calculate required noise power.
    noise_power = signal_power / snr_linear

    # For complex AWGN, divide power equally
    # between real and imaginary components.
    standard_deviation = np.sqrt(noise_power / 2.0)

    rng = np.random.default_rng(seed)

    noise = standard_deviation * (
        rng.standard_normal(signal.shape)
        + 1j * rng.standard_normal(signal.shape)
    )

    noisy_signal = signal + noise

    return noisy_signal, noise


def measure_snr_db(signal, noise):
    """
    Calculate measured SNR using actual signal
    and noise samples.

    Parameters
    ----------
    signal : array-like
        Original transmitted signal.

    noise : array-like
        Actual generated noise samples.

    Returns
    -------
    float
        Measured SNR in decibels.
    """

    signal, signal_power = _validate_signal(signal)

    try:
        noise = np.asarray(noise, dtype=np.complex128)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Noise must contain numeric samples."
        ) from exc

    if noise.ndim != 1 or noise.shape != signal.shape:
        raise ValueError(
            "Noise and signal must have the same one-dimensional shape."
        )

    if not np.isfinite(noise.real).all():
        raise ValueError("Noise contains invalid real samples.")

    if not np.isfinite(noise.imag).all():
        raise ValueError("Noise contains invalid imaginary samples.")

    noise_power = float(np.mean(np.abs(noise) ** 2))

    if not np.isfinite(noise_power) or noise_power <= 0:
        raise ValueError("Noise power must be positive and finite.")

    measured_snr = 10.0 * np.log10(
        signal_power / noise_power
    )

    return float(measured_snr)
