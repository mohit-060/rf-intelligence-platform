
# RF Intelligence Platform

## AI-Based RF Signal Intelligence and Digital Modulation Classification

A software-based Electronics and Telecommunication Engineering
major project combining Digital Signal Processing, Machine
Learning, Deep Learning and interactive web application development.

## Project Overview

RF Intelligence is designed to generate and analyse simulated
digital communication signals and identify their modulation schemes
using trained machine learning and deep learning models.

## Supported Modulation Schemes

- BPSK
- QPSK
- 8PSK
- 16-QAM

## Main Features

1. Digital baseband signal generation.
2. AWGN channel simulation.
3. Signal-to-noise ratio calculation.
4. Constellation diagram visualization.
5. Time-domain I/Q analysis.
6. FFT frequency spectrum visualization.
7. Synthetic labelled dataset generation.
8. SVM-based modulation classification.
9. CNN-based modulation classification.
10. SVM and CNN performance comparison.
11. Downloadable signal and research reports.

## Technology Stack

- Python
- Streamlit
- NumPy
- SciPy
- Pandas
- Matplotlib
- Scikit-learn
- PyTorch
- Git and GitHub

## Experimental Results

Dataset size: 4,000 examples.

Number of modulation classes: 4.

Signal representation: Complex baseband I/Q.

Sequence length: 256 symbols.

Held-out test dataset: 600 examples.

Experimental results:

| Model | Test Accuracy |
|---|---:|
| SVM | 82.00% |
| CNN | 77.17% |

These results are from controlled simulated signals and
are not claims of real-world RF receiver performance.

## Project Architecture

RF-INTELLIGENCE/
- app.py
- data/
- models/
- pages/
- reports/
- src/
  - rf_core/
  - machine_learning/
  - visualization/
- tests/
- requirements.txt

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd RF-INTELLIGENCE
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python -m streamlit run app.py
```

## Hardware Requirements

No RF hardware is required for the core implementation.

The system works using software-generated complex baseband
communication signals.

## Research Limitations

- The platform analyses simulated signals, not live RF reception.
- The initial classifier assumes symbol timing is already known.
- SNR is evaluated using controlled simulation data.
- Model performance may differ on real-world recordings.

## Future Scope

- SDR hardware integration.
- Real-time RF spectrum analysis.
- Advanced modulation schemes.
- Improved classification under low-SNR conditions.
- Advanced channel and fading models.

## Academic Project

Branch: Electronics and Telecommunication Engineering.

Project category: Software-based AI and Digital Communication.

Academic year: 2026-2027.
