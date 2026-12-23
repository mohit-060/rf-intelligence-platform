
"""
RF INTELLIGENCE PLATFORM
Integrated AI-Based RF Signal Analysis Application

Modules:
1. Home Dashboard
2. Signal Lab
3. AI Classification
4. Model Comparison
5. Performance Analysis
6. Analysis Reports
7. System Information
"""

import json
import sys
import platform

from pathlib import Path
from importlib.metadata import version, PackageNotFoundError

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from src.rf_core.modulation import generate_baseband_signal
from src.rf_core.noise import add_awgn, measure_snr_db

from src.visualization.plots import (
    plot_constellation,
    plot_time_domain,
    plot_frequency_spectrum,
)

from src.machine_learning.inference import predict_modulation


# =================================================
# PATH CONFIGURATION
# =================================================

ROOT = Path(__file__).resolve().parent

REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
MODELS = ROOT / "models"

SVM_METRICS = REPORTS / "svm_metrics.json"
CNN_METRICS = REPORTS / "cnn_metrics.json"

# =================================================
# PAGE CONFIGURATION
# =================================================

st.set_page_config(
    page_title="RF Intelligence Platform",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =================================================
# CUSTOM STYLING
# =================================================

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b1120;
    }

    .main-title {
        color: #60a5fa;
        font-size: 36px;
        font-weight: 800;
    }

    .subtitle {
        color: #94a3b8;
        font-size: 15px;
        margin-bottom: 20px;
    }

    .info-box {
        background-color: #172033;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 18px;
        margin-bottom: 12px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# =================================================
# HELPER FUNCTIONS
# =================================================

def load_json(path):

    if not path.exists():
        return None

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def display_modulation(name):

    if name == "16QAM":
        return "16-QAM"

    return name


def normalize_modulation(name):

    return (
        str(name)
        .upper()
        .replace("-", "")
        .replace("_", "")
        .replace(" ", "")
    )


def render_page_title(title, subtitle):

    st.markdown(
        f'<div class="main-title">{title}</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f'<div class="subtitle">{subtitle}</div>',
        unsafe_allow_html=True,
    )


def show_figure(fig):

    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


# =================================================
# LOAD AVAILABLE RESEARCH METRICS
# =================================================

svm_metrics = load_json(SVM_METRICS)

cnn_metrics = load_json(CNN_METRICS)


# =================================================
# SIDEBAR
# =================================================

st.sidebar.title("📡 RF INTELLIGENCE")

st.sidebar.caption(
    "AI-Based RF Signal Intelligence Platform"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "MAIN NAVIGATION",
    [
        "Home Dashboard",
        "Signal Lab",
        "AI Classification",
        "Model Comparison",
        "Performance Analysis",
        "Analysis Reports",
        "System Information",
    ],
)

st.sidebar.divider()

st.sidebar.markdown(
    """
    **PROJECT INFORMATION**
    
    Name: Mohit Choudhary
    
    Branch: ET&T

    Category: Software + AI/ML

    Hardware: Not required

    Academic Year: 2026–27
    """
)

st.sidebar.divider()

st.sidebar.caption(
    "RF Intelligence | Major Project"
)


# =================================================
# PAGE 1: HOME DASHBOARD
# =================================================

if page == "Home Dashboard":

    render_page_title(
        "RF Intelligence Platform",
        "AI-Based Digital Modulation Recognition and Signal Quality Analysis",
    )

    st.success(
        "RF Intelligence system is running successfully."
    )

    st.header("Project Overview")

    st.write(
        """
        RF Intelligence is a software-based platform for
        analysing simulated digital communication signals
        using Digital Signal Processing and Artificial Intelligence.

        The platform generates digital baseband signals,
        simulates noisy communication channels, analyses
        signal characteristics and identifies modulation schemes
        using trained machine learning models.
        """
    )

    st.divider()

    # ---------------------------------------------
    # PERFORMANCE CARDS
    # ---------------------------------------------

    col1, col2, col3, col4 = st.columns(4)

    svm_accuracy = (
        svm_metrics["test_accuracy"] * 100
        if svm_metrics else None
    )

    cnn_accuracy = (
        cnn_metrics["test_accuracy"] * 100
        if cnn_metrics else None
    )

    with col1:
        st.metric(
            "Modulation Classes",
            "04",
        )

    with col2:
        st.metric(
            "Training Examples",
            "4,000",
        )

    with col3:
        st.metric(
            "SVM Test Accuracy",
            f"{svm_accuracy:.2f}%" if svm_accuracy is not None else "N/A",
        )

    with col4:
        st.metric(
            "CNN Test Accuracy",
            f"{cnn_accuracy:.2f}%" if cnn_accuracy is not None else "N/A",
        )

    st.divider()

    st.header("Core System Modules")

    c1, c2 = st.columns(2)

    with c1:

        st.markdown(
            """
            <div class="info-box">
                <h3>📶 Signal Generation</h3>
                <p>BPSK, QPSK, 8PSK and 16-QAM digital
                communication signal generation.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="info-box">
                <h3>📡 Channel Simulation</h3>
                <p>AWGN noise injection and SNR measurement.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="info-box">
                <h3>📊 Signal Visualization</h3>
                <p>Constellation, time-domain and FFT analysis.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:

        st.markdown(
            """
            <div class="info-box">
                <h3>🧠 AI Classification</h3>
                <p>Automatic digital modulation identification
                through SVM and CNN.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="info-box">
                <h3>📈 Model Comparison</h3>
                <p>Compare model accuracy and performance
                under different noise conditions.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="info-box">
                <h3>📄 Research Reports</h3>
                <p>Download model performance, signal data
                and experimental reports.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()

    st.info(
        "Use the sidebar to explore the different engineering "
        "and AI modules."
    )


# =================================================
# PAGE 2: SIGNAL LAB
# =================================================

elif page == "Signal Lab":

    render_page_title(
        "Digital RF Signal Laboratory",
        "Generate, simulate and analyse complex baseband signals.",
    )

    st.subheader("Signal Configuration")

    with st.form("signal_configuration"):

        col1, col2 = st.columns(2)

        with col1:

            modulation = st.selectbox(
                "Modulation Scheme",
                [
                    "BPSK",
                    "QPSK",
                    "8PSK",
                    "16-QAM",
                ],
            )

            num_symbols = st.selectbox(
                "Number of Symbols",
                [
                    512,
                    1024,
                    2048,
                    4096,
                    8192,
                ],
                index=2,
            )

        with col2:

            samples_per_symbol = st.selectbox(
                "Samples Per Symbol",
                [
                    4,
                    8,
                    16,
                ],
                index=1,
            )

            target_snr = st.slider(
                "Channel SNR (dB)",
                min_value=-10,
                max_value=30,
                value=10,
                step=1,
            )

        random_seed = st.number_input(
            "Random Seed",
            min_value=0,
            max_value=999999,
            value=42,
            step=1,
        )

        generate_button = st.form_submit_button(
            "🚀 Generate and Analyse Signal",
            use_container_width=True,
        )

    # ---------------------------------------------
    # GENERATE SIGNAL
    # ---------------------------------------------

    if generate_button:

        try:

            with st.spinner("Processing RF signal..."):

                clean_signal, symbols, bits = (
                    generate_baseband_signal(
                        modulation=modulation,
                        num_symbols=num_symbols,
                        samples_per_symbol=samples_per_symbol,
                        seed=int(random_seed),
                    )
                )

                noisy_signal, noise = add_awgn(
                    clean_signal,
                    target_snr,
                    seed=int(random_seed) + 1,
                )

                measured_snr = measure_snr_db(
                    clean_signal,
                    noise,
                )

                st.session_state["rf_analysis"] = {
                    "modulation": modulation,
                    "clean_signal": clean_signal,
                    "noisy_signal": noisy_signal,
                    "symbols": symbols,
                    "bits": bits,
                    "noise": noise,
                    "target_snr": target_snr,
                    "measured_snr": measured_snr,
                    "samples_per_symbol": samples_per_symbol,
                    "num_symbols": num_symbols,
                }

                # Clear prediction from an older signal.
                st.session_state.pop(
                    "last_ai_result",
                    None,
                )

            st.success(
                "Signal generated successfully."
            )

        except (ValueError, TypeError) as error:

            st.error(f"Signal generation error: {error}")

    # ---------------------------------------------
    # DISPLAY SIGNAL RESULTS
    # ---------------------------------------------

    result = st.session_state.get("rf_analysis")

    if result is not None:

        st.divider()

        st.header("Signal Analysis Results")

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.metric(
                "Modulation",
                result["modulation"],
            )

        with c2:
            st.metric(
                "Target SNR",
                f'{result["target_snr"]} dB',
            )

        with c3:
            st.metric(
                "Measured SNR",
                f'{result["measured_snr"]:.3f} dB',
            )

        with c4:
            st.metric(
                "Total Samples",
                f'{len(result["clean_signal"]):,}',
            )

        st.caption(
            "Measured SNR uses the known generated noise samples. "
            "It is not an unknown-signal SNR estimator."
        )

        st.subheader("Signal Information")

        info1, info2, info3 = st.columns(3)

        info1.write(
            f'Symbols: {result["num_symbols"]}'
        )

        info2.write(
            f'Samples/symbol: {result["samples_per_symbol"]}'
        )

        info3.write(
            f'Total bits: {result["bits"].size}'
        )

        tab1, tab2, tab3 = st.tabs(
            [
                "Constellation",
                "Time Domain",
                "Frequency Spectrum",
            ]
        )

        # -----------------------------------------
        # CONSTELLATION
        # -----------------------------------------

        with tab1:

            col1, col2 = st.columns(2)

            noisy_symbols = result["noisy_signal"][
                ::result["samples_per_symbol"]
            ]

            with col1:

                st.write("Clean Constellation")

                fig = plot_constellation(
                    result["symbols"],
                    title=f'Clean {result["modulation"]} Constellation',
                )

                show_figure(fig)

            with col2:

                st.write("Received Noisy Constellation")

                fig = plot_constellation(
                    noisy_symbols,
                    title="Noisy Constellation",
                )

                show_figure(fig)

        # -----------------------------------------
        # TIME DOMAIN
        # -----------------------------------------

        with tab2:

            fig = plot_time_domain(
                result["noisy_signal"],
                sample_count=1000,
            )

            show_figure(fig)

        # -----------------------------------------
        # FREQUENCY SPECTRUM
        # -----------------------------------------

        with tab3:

            col1, col2 = st.columns(2)

            with col1:

                st.write("Transmitted Signal")

                fig = plot_frequency_spectrum(
                    result["clean_signal"],
                    sample_rate=1_000_000,
                )

                show_figure(fig)

            with col2:

                st.write("Received Noisy Signal")

                fig = plot_frequency_spectrum(
                    result["noisy_signal"],
                    sample_rate=1_000_000,
                )

                show_figure(fig)

        # -----------------------------------------
        # SIGNAL CSV DOWNLOAD
        # -----------------------------------------

        signal_data = pd.DataFrame(
            {
                "Sample_Index": np.arange(
                    len(result["clean_signal"])
                ),
                "Clean_I": result["clean_signal"].real,
                "Clean_Q": result["clean_signal"].imag,
                "Noise_I": result["noise"].real,
                "Noise_Q": result["noise"].imag,
                "Received_I": result["noisy_signal"].real,
                "Received_Q": result["noisy_signal"].imag,
            }
        )

        st.download_button(
            "⬇ Download Signal Data CSV",
            data=signal_data.to_csv(index=False),
            file_name="rf_signal_analysis.csv",
            mime="text/csv",
            use_container_width=True,
        )

    else:

        st.info(
            "Configure the signal parameters and click "
            "'Generate and Analyse Signal' to start."
        )


# =================================================
# PAGE 3: AI CLASSIFICATION
# =================================================

elif page == "AI Classification":

    render_page_title(
        "AI Modulation Classification",
        "Identify digital modulation using trained SVM and CNN models.",
    )

    result = st.session_state.get("rf_analysis")

    if result is None:

        st.warning(
            "No signal is available. First generate a signal "
            "in the Signal Lab."
        )

    else:

        st.subheader("Input Signal")

        st.write(
            f'Available signal: {result["modulation"]}'
        )

        st.write(
            f'SNR setting: {result["target_snr"]} dB'
        )

        st.info(
            "The classifier receives only 256 complex I/Q "
            "symbol samples. The known simulation label is "
            "used afterward for evaluation, not as model input."
        )

        model_choice = st.selectbox(
            "Select AI Classification Model",
            [
                "SVM",
                "CNN",
            ],
        )

        if st.button(
            "🧠 Run AI Classification",
            use_container_width=True,
        ):

            try:

                with st.spinner("Running AI inference..."):

                    # Recover symbol-rate samples.
                    symbol_samples = result["noisy_signal"][
                        ::result["samples_per_symbol"]
                    ]

                    # Classifier requires exactly 256 samples.
                    iq_input = symbol_samples[:256]

                    if len(iq_input) != 256:

                        raise ValueError(
                            "At least 256 symbol samples are required."
                        )

                    prediction = predict_modulation(
                        iq_input,
                        model_name=model_choice,
                    )

                    prediction["ground_truth"] = normalize_modulation(
                        result["modulation"]
                    )

                    prediction["target_snr"] = result["target_snr"]

                    st.session_state["last_ai_result"] = prediction

                st.success("AI classification completed.")

            except Exception as error:

                st.error(
                    f"AI classification failed: {error}"
                )

        # -----------------------------------------
        # DISPLAY PREDICTION
        # -----------------------------------------

        prediction = st.session_state.get("last_ai_result")

        if prediction is not None:

            st.divider()

            st.subheader("Classification Result")

            predicted = prediction["predicted_modulation"]

            ground_truth = prediction["ground_truth"]

            is_correct = (
                normalize_modulation(predicted)
                == ground_truth
            )

            c1, c2, c3 = st.columns(3)

            with c1:
                st.metric(
                    "Selected Model",
                    prediction["model"],
                )

            with c2:
                st.metric(
                    "Predicted Modulation",
                    display_modulation(predicted),
                )

            with c3:
                highest_score = max(
                    prediction["scores"].values()
                )

                st.metric(
                    "Highest Normalized Score",
                    f"{highest_score:.2f}%",
                )

            if is_correct:

                st.success(
                    "Prediction matches the known simulated modulation."
                )

            else:

                st.warning(
                    "Prediction differs from the known simulated modulation."
                )

            st.write(
                "Known simulation class:",
                display_modulation(ground_truth),
            )

            st.subheader("Model Scores")

            score_frame = pd.DataFrame(
                [
                    {
                        "Modulation": display_modulation(name),
                        "Score (%)": value,
                    }
                    for name, value in prediction["scores"].items()
                ]
            ).sort_values(
                "Score (%)",
                ascending=False,
            )

            st.bar_chart(
                score_frame.set_index("Modulation")
            )

            st.dataframe(
                score_frame,
                use_container_width=True,
            )

            st.caption(
                prediction["score_description"]
            )

            st.caption(
                "This is one simulated-signal prediction. "
                "It must not be interpreted as the model's "
                "overall classification accuracy."
            )


# =================================================
# PAGE 4: MODEL COMPARISON
# =================================================

elif page == "Model Comparison":

    render_page_title(
        "SVM vs CNN Model Comparison",
        "Compare the experimental performance of both trained classifiers.",
    )

    if svm_metrics is None or cnn_metrics is None:

        st.warning(
            "Model metrics are missing. Train both models first."
        )

    else:

        svm_accuracy = svm_metrics["test_accuracy"] * 100

        cnn_accuracy = cnn_metrics["test_accuracy"] * 100

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric(
                "SVM Accuracy",
                f"{svm_accuracy:.2f}%",
            )

        with c2:
            st.metric(
                "CNN Accuracy",
                f"{cnn_accuracy:.2f}%",
            )

        with c3:
            st.metric(
                "SVM Advantage",
                f"{svm_accuracy - cnn_accuracy:.2f} pp",
            )

        st.divider()

        st.subheader("Overall Performance")

        summary_path = REPORTS / "model_comparison_summary.csv"

        if summary_path.exists():

            summary = pd.read_csv(summary_path)

            st.dataframe(
                summary,
                use_container_width=True,
            )

        st.subheader("Accuracy versus SNR")

        snr_path = REPORTS / "model_comparison_by_snr.csv"

        if snr_path.exists():

            snr_data = pd.read_csv(snr_path)

            chart = snr_data.set_index("SNR_dB")[
                [
                    "SVM_Accuracy_Percent",
                    "CNN_Accuracy_Percent",
                ]
            ]

            chart.columns = ["SVM", "CNN"]

            st.line_chart(chart)

            st.dataframe(
                snr_data,
                use_container_width=True,
            )

        st.subheader("Class-wise F1-score")

        class_path = REPORTS / "model_comparison_by_class.csv"

        if class_path.exists():

            class_data = pd.read_csv(class_path)

            pivot = class_data.pivot(
                index="Modulation",
                columns="Model",
                values="F1_Score",
            )

            st.bar_chart(pivot)

            st.dataframe(
                class_data,
                use_container_width=True,
            )

        st.subheader("Confusion Matrices")

        c1, c2 = st.columns(2)

        with c1:

            path = FIGURES / "svm_confusion_matrix.png"

            if path.exists():

                st.image(
                    str(path),
                    caption="SVM Confusion Matrix",
                    use_container_width=True,
                )

        with c2:

            path = FIGURES / "cnn_confusion_matrix.png"

            if path.exists():

                st.image(
                    str(path),
                    caption="CNN Confusion Matrix",
                    use_container_width=True,
                )


# =================================================
# PAGE 5: PERFORMANCE ANALYSIS
# =================================================

elif page == "Performance Analysis":

    render_page_title(
        "Model Performance Analysis",
        "Training behaviour, classification performance and experimental results.",
    )

    history_path = REPORTS / "cnn_training_history.csv"

    if history_path.exists():

        history = pd.read_csv(history_path)

        st.subheader("CNN Training Loss")

        loss_chart = history.set_index("epoch")[
            [
                "train_loss",
                "validation_loss",
            ]
        ]

        st.line_chart(loss_chart)

        st.subheader("CNN Validation Accuracy")

        accuracy_chart = history.set_index("epoch")[
            ["validation_accuracy_percent"]
        ]

        st.line_chart(accuracy_chart)

    snr_path = REPORTS / "model_comparison_by_snr.csv"

    if snr_path.exists():

        snr_data = pd.read_csv(snr_path)

        st.subheader("Classification Accuracy at Different SNR Levels")

        chart = snr_data.set_index("SNR_dB")[
            [
                "SVM_Accuracy_Percent",
                "CNN_Accuracy_Percent",
            ]
        ]

        chart.columns = ["SVM", "CNN"]

        st.line_chart(chart)

        st.dataframe(
            snr_data,
            use_container_width=True,
        )

    class_path = REPORTS / "model_comparison_by_class.csv"

    if class_path.exists():

        st.subheader("Classification Performance by Modulation")

        class_data = pd.read_csv(class_path)

        st.dataframe(
            class_data,
            use_container_width=True,
        )

    st.info(
        "All experimental figures are generated from saved "
        "held-out test results and training logs."
    )


# =================================================
# PAGE 6: ANALYSIS REPORTS
# =================================================

elif page == "Analysis Reports":

    render_page_title(
        "Analysis Reports",
        "Download experimental results, model metrics and signal data.",
    )

    st.subheader("Research Files")

    report_files = [
        "svm_metrics.json",
        "cnn_metrics.json",
        "svm_confusion_matrix.csv",
        "cnn_confusion_matrix.csv",
        "svm_accuracy_by_snr.csv",
        "cnn_accuracy_by_snr.csv",
        "model_comparison_summary.csv",
        "model_comparison_by_snr.csv",
        "model_comparison_by_class.csv",
        "model_comparison_summary.txt",
        "cnn_training_history.csv",
        "svm_split_indices.npz",
    ]

    available_files = [
        name
        for name in report_files
        if (REPORTS / name).exists()
    ]

    if available_files:

        selected_file = st.selectbox(
            "Select research file",
            available_files,
        )

        file_path = REPORTS / selected_file

        st.write(
            "Selected file:",
            selected_file,
        )

        if selected_file.lower().endswith(".json"):

            try:

                st.json(
                    json.loads(
                        file_path.read_text(
                            encoding="utf-8"
                        )
                    )
                )

            except (ValueError, OSError) as error:

                st.error(f"Unable to preview JSON: {error}")

        elif selected_file.lower().endswith(".txt"):

            st.text(
                file_path.read_text(
                    encoding="utf-8"
                )
            )

        elif selected_file.lower().endswith(".csv"):

            st.dataframe(
                pd.read_csv(file_path),
                use_container_width=True,
            )

        st.download_button(
            label="⬇ Download Selected Report",
            data=file_path.read_bytes(),
            file_name=selected_file,
            mime="application/octet-stream",
            use_container_width=True,
        )

    else:

        st.warning(
            "No research reports found."
        )

    st.divider()

    st.subheader("Signal Data Export")

    signal_result = st.session_state.get("rf_analysis")

    if signal_result is not None:

        clean = signal_result["clean_signal"]

        noisy = signal_result["noisy_signal"]

        noise = signal_result["noise"]

        export_frame = pd.DataFrame(
            {
                "Sample_Index": np.arange(len(clean)),
                "Clean_I": clean.real,
                "Clean_Q": clean.imag,
                "Noise_I": noise.real,
                "Noise_Q": noise.imag,
                "Received_I": noisy.real,
                "Received_Q": noisy.imag,
            }
        )

        st.download_button(
            "⬇ Download Generated RF Signal CSV",
            data=export_frame.to_csv(index=False),
            file_name="rf_signal_analysis.csv",
            mime="text/csv",
            use_container_width=True,
        )

    else:

        st.info(
            "Generate a signal in Signal Lab to enable signal export."
        )


# =================================================
# PAGE 7: SYSTEM INFORMATION
# =================================================

elif page == "System Information":

    render_page_title(
        "System Information",
        "Software environment and trained model availability.",
    )

    st.subheader("Python Environment")

    st.write(
        "Python Version:",
        platform.python_version(),
    )

    st.write(
        "Python Executable:",
        sys.executable,
    )

    st.write(
        "Operating System:",
        platform.platform(),
    )

    st.divider()

    st.subheader("Installed Libraries")

    packages = [
        "numpy",
        "scipy",
        "pandas",
        "matplotlib",
        "plotly",
        "scikit-learn",
        "streamlit",
        "joblib",
        "pytest",
        "torch",
    ]

    for package in packages:

        try:

            package_version = version(package)

            st.success(
                f"{package}: {package_version}"
            )

        except PackageNotFoundError:

            st.error(
                f"{package}: Not installed"
            )

    st.divider()

    st.subheader("AI Model Availability")

    model_files = [
        MODELS / "svm_model.joblib",
        MODELS / "cnn_model.pth",
        MODELS / "cnn_metadata.json",
    ]

    for path in model_files:

        if path.exists():

            st.success(
                f"{path.name}: Available"
            )

        else:

            st.warning(
                f"{path.name}: Missing"
            )

    st.divider()

    st.subheader("Dataset")

    dataset_path = ROOT / "data" / "rf_modulation_dataset.npz"

    if dataset_path.exists():

        size_mb = dataset_path.stat().st_size / (1024 ** 2)

        st.success(
            f"RF dataset available ({size_mb:.2f} MB)"
        )

    else:

        st.warning(
            "RF dataset not found."
        )


# =================================================
# FOOTER
# =================================================

st.divider()

st.caption(
    "RF Intelligence Platform | B.Tech ET&T Major Project "
    "| Software-Based RF Signal Simulation and AI Analysis"
)
