
"""
RF Intelligence Platform
Statistical I/Q Feature Extraction

Extracts rotation-invariant features from complex
digital baseband signals for modulation classification.
"""

import numpy as np


FEATURE_NAMES = [
    "amplitude_mean",
    "amplitude_std",
    "amplitude_skewness",
    "amplitude_kurtosis",
    "amplitude_q10",
    "amplitude_q25",
    "amplitude_median",
    "amplitude_q75",
    "amplitude_q90",
    "amplitude_moment_3",
    "amplitude_moment_4",
    "phase_moment_2",
    "phase_moment_4",
    "phase_moment_6",
    "phase_moment_8",
    "phase_moment_12",
    "phase_moment_16",
    "cumulant_20",
    "cumulant_40",
    "cumulant_60",
]


def extract_features(iq_sample):
    """
    Extract statistical features from one I/Q example.

    Parameters
    ----------
    iq_sample : numpy.ndarray
        Shape (2, N), where channel 0 is I and
        channel 1 is Q.

    Returns
    -------
    numpy.ndarray
        One-dimensional feature vector.
    """

    iq_sample = np.asarray(iq_sample, dtype=np.float64)

    if iq_sample.ndim != 2:
        raise ValueError("I/Q sample must be two-dimensional.")

    if iq_sample.shape[0] != 2:
        raise ValueError("I/Q sample must have exactly two channels.")

    if iq_sample.shape[1] < 16:
        raise ValueError("At least 16 I/Q samples are required.")

    if not np.isfinite(iq_sample).all():
        raise ValueError("I/Q sample contains invalid values.")

    # Reconstruct the complex signal.
    z = iq_sample[0] + 1j * iq_sample[1]

    # Calculate average signal power.
    power = float(np.mean(np.abs(z) ** 2))

    if not np.isfinite(power) or power <= 1e-12:
        raise ValueError("Signal power must be positive.")

    # Normalize average power.
    z = z / np.sqrt(power)

    # Calculate signal amplitude.
    amplitude = np.abs(z)

    amp_mean = float(np.mean(amplitude))

    amp_std = float(np.std(amplitude))

    centered = amplitude - amp_mean

    # Handle nearly constant amplitudes safely.
    if amp_std > 1e-12:

        amp_skewness = float(
            np.mean(centered ** 3) / amp_std ** 3
        )

        amp_kurtosis = float(
            np.mean(centered ** 4) / amp_std ** 4
        )

    else:

        amp_skewness = 0.0
        amp_kurtosis = 0.0

    # Amplitude quantiles.
    quantiles = np.quantile(
        amplitude,
        [0.10, 0.25, 0.50, 0.75, 0.90]
    )

    # Higher-order amplitude moments.
    amplitude_moment_3 = float(
        np.mean(amplitude ** 3)
    )

    amplitude_moment_4 = float(
        np.mean(amplitude ** 4)
    )

    # Complex phase-related moments.
    phase_moments = []

    for order in [2, 4, 6, 8, 12, 16]:

        moment = abs(
            np.mean(z ** order)
        )

        phase_moments.append(float(moment))

    # Complex cumulants.
    m2 = np.mean(z ** 2)

    m4 = np.mean(z ** 4)

    m6 = np.mean(z ** 6)

    c20 = m2

    c40 = m4 - 3.0 * (m2 ** 2)

    c60 = (
        m6
        - 15.0 * m4 * m2
        + 30.0 * (m2 ** 3)
    )

    features = [
        amp_mean,
        amp_std,
        amp_skewness,
        amp_kurtosis,

        *quantiles,

        amplitude_moment_3,
        amplitude_moment_4,

        *phase_moments,

        abs(c20),
        abs(c40),
        abs(c60),
    ]

    features = np.asarray(
        features,
        dtype=np.float64
    )

    if features.shape[0] != len(FEATURE_NAMES):
        raise RuntimeError("Unexpected feature-vector length.")

    if not np.isfinite(features).all():
        raise ValueError("Feature extraction produced invalid values.")

    return features


def extract_feature_matrix(X):
    """
    Extract features from an entire dataset.

    Parameters
    ----------
    X : numpy.ndarray
        Shape (N, 2, L).

    Returns
    -------
    numpy.ndarray
        Shape (N, number_of_features).
    """

    X = np.asarray(X)

    if X.ndim != 3 or X.shape[1] != 2:
        raise ValueError("Dataset must have shape (N, 2, L).")

    feature_matrix = np.empty(
        (X.shape[0], len(FEATURE_NAMES)),
        dtype=np.float64
    )

    for index in range(X.shape[0]):

        feature_matrix[index] = extract_features(
            X[index]
        )

    return feature_matrix
