
"""
RF Intelligence Platform
Digital Baseband Modulation Generator

Supported modulation schemes:
1. BPSK
2. QPSK
3. 8PSK
4. 16-QAM

The module generates complex baseband I/Q samples.
"""

import numpy as np


# -------------------------------------------------
# SUPPORTED MODULATION SCHEMES
# -------------------------------------------------

SUPPORTED_MODULATIONS = (
    "BPSK",
    "QPSK",
    "8PSK",
    "16QAM",
)

BITS_PER_SYMBOL = {
    "BPSK": 1,
    "QPSK": 2,
    "8PSK": 3,
    "16QAM": 4,
}


# -------------------------------------------------
# INPUT VALIDATION
# -------------------------------------------------

def validate_modulation(modulation: str) -> str:
    """
    Validate and normalize modulation name.
    """

    if not isinstance(modulation, str):
        raise TypeError("Modulation must be a string.")

    name = (
        modulation.strip()
        .upper()
        .replace("-", "")
        .replace("_", "")
        .replace(" ", "")
    )

    if name not in SUPPORTED_MODULATIONS:
        raise ValueError(
            f"Unsupported modulation: {modulation}. "
            f"Choose from {SUPPORTED_MODULATIONS}."
        )

    return name


def validate_num_symbols(num_symbols: int) -> None:
    """
    Validate the number of symbols.
    """

    if isinstance(num_symbols, bool) or not isinstance(
        num_symbols, (int, np.integer)
    ):
        raise TypeError("Number of symbols must be an integer.")

    if num_symbols <= 0:
        raise ValueError("Number of symbols must be positive.")


# -------------------------------------------------
# DIGITAL SYMBOL GENERATION
# -------------------------------------------------

def generate_symbols(
    modulation: str,
    num_symbols: int,
    seed: int | None = None,
):
    """
    Generate digital modulation symbols.

    Parameters
    ----------
    modulation : str
        BPSK, QPSK, 8PSK or 16QAM.

    num_symbols : int
        Number of symbols to generate.

    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    symbols : numpy.ndarray
        Complex constellation symbols.

    bits : numpy.ndarray
        Original digital input bits.
    """

    modulation = validate_modulation(modulation)

    validate_num_symbols(num_symbols)

    rng = np.random.default_rng(seed)

    bits_per_symbol = BITS_PER_SYMBOL[modulation]

    # Generate random input bits.
    bits = rng.integers(
        0,
        2,
        size=(num_symbols, bits_per_symbol),
        dtype=np.uint8,
    )

    # ---------------------------------------------
    # BPSK MODULATION
    # ---------------------------------------------

    if modulation == "BPSK":

        # Bit 0 -> +1
        # Bit 1 -> -1

        symbols = 1.0 - 2.0 * bits[:, 0]

        symbols = symbols.astype(np.complex128)

    # ---------------------------------------------
    # QPSK MODULATION
    # ---------------------------------------------

    elif modulation == "QPSK":

        # In-phase component
        i_component = 1.0 - 2.0 * bits[:, 0]

        # Quadrature component
        q_component = 1.0 - 2.0 * bits[:, 1]

        # Normalize average power to 1.
        symbols = (
            i_component + 1j * q_component
        ) / np.sqrt(2.0)

    # ---------------------------------------------
    # 8PSK MODULATION
    # ---------------------------------------------

    elif modulation == "8PSK":

        # Convert three bits into an integer.
        symbol_indices = (
            4 * bits[:, 0]
            + 2 * bits[:, 1]
            + bits[:, 2]
        )

        # Map integer values to eight phase positions.
        phase = (
            2.0 * np.pi * symbol_indices / 8.0
        )

        symbols = np.exp(1j * phase)

    # ---------------------------------------------
    # 16-QAM MODULATION
    # ---------------------------------------------

    elif modulation == "16QAM":

        # Gray-coded levels:
        # 00 -> -3
        # 01 -> -1
        # 11 -> +1
        # 10 -> +3

        gray_levels = np.array(
            [-3.0, -1.0, 3.0, 1.0]
        )

        # Convert first two bits into I-axis indices.
        i_indices = (
            2 * bits[:, 0] + bits[:, 1]
        )

        # Convert last two bits into Q-axis indices.
        q_indices = (
            2 * bits[:, 2] + bits[:, 3]
        )

        i_component = gray_levels[i_indices]

        q_component = gray_levels[q_indices]

        # Average constellation power = 10.
        # Normalize average power to 1.
        symbols = (
            i_component + 1j * q_component
        ) / np.sqrt(10.0)

    else:

        raise ValueError("Modulation implementation missing.")

    return (
        np.asarray(symbols, dtype=np.complex128),
        bits,
    )


# -------------------------------------------------
# BASEBAND WAVEFORM GENERATION
# -------------------------------------------------

def generate_baseband_signal(
    modulation: str,
    num_symbols: int,
    samples_per_symbol: int = 8,
    seed: int | None = None,
):
    """
    Generate an oversampled complex baseband waveform.

    Rectangular pulse shaping is used by repeating
    each modulation symbol.

    Returns
    -------
    samples : numpy.ndarray
        Oversampled complex I/Q waveform.

    symbols : numpy.ndarray
        Original constellation symbols.

    bits : numpy.ndarray
        Original digital input bits.
    """

    if isinstance(samples_per_symbol, bool) or not isinstance(
        samples_per_symbol, (int, np.integer)
    ):
        raise TypeError(
            "Samples per symbol must be an integer."
        )

    if samples_per_symbol <= 0:
        raise ValueError(
            "Samples per symbol must be positive."
        )

    symbols, bits = generate_symbols(
        modulation=modulation,
        num_symbols=num_symbols,
        seed=seed,
    )

    # Rectangular pulse shaping.
    samples = np.repeat(
        symbols,
        samples_per_symbol,
    )

    return (
        samples.astype(np.complex128),
        symbols,
        bits,
    )
