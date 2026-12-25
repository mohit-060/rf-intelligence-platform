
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
from sklearn.metrics import classification_report, confusion_matrix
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
    "RF Intelligence"
)


# =================================================
# PAGE 1: HOME DASHBOARD
# =================================================

if page == "Home Dashboard":

    render_page_title(
        "RF Intelligence Platform",
        "AI-Based Digital Modulation Recognition and Signal Quality Analysis",
    )

    st.success("RF Intelligence system is running successfully.")

    st.header("Project Overview")
    st.write(
        """
        RF Intelligence is a software-based platform for analysing simulated
        digital communication signals using Digital Signal Processing and
        Artificial Intelligence. It generates digital baseband signals,
        models channel impairments, extracts signal characteristics and
        classifies modulation schemes using trained machine-learning models.
        """
    )

    st.divider()

    # -------------------------------------------------
    # LOAD LATEST INDEPENDENT-EVALUATION REPORTS
    # -------------------------------------------------

    SUMMARY_PATH = REPORTS / "independent_model_comparison_v21.csv"
    SNR_PATH = REPORTS / "independent_model_comparison_v21_by_snr.csv"
    CHANNEL_PATH = REPORTS / "independent_model_comparison_v21_by_channel.csv"
    PREDICTIONS_PATH = REPORTS / "independent_model_comparison_v21_predictions.csv"

    # These recorded values are fallbacks for deployments where a report CSV
    # has not been included. When the report exists, its values take priority.
    latest_model_metrics = {
        "SVM V2": {"accuracy": 62.5125, "macro_f1": 0.6280},
        "CNN V2": {"accuracy": 54.1750, "macro_f1": 0.4823},
        "Hybrid CNN V2.1": {"accuracy": 70.4000, "macro_f1": 0.6993},
    }

    summary_loaded = False
    if SUMMARY_PATH.exists():
        try:
            summary_data = pd.read_csv(SUMMARY_PATH)
            required_summary_columns = {"model", "accuracy_percent", "macro_f1"}
            if required_summary_columns.issubset(summary_data.columns):
                for model_name in latest_model_metrics:
                    model_rows = summary_data[
                        summary_data["model"].astype(str) == model_name
                    ]
                    if not model_rows.empty:
                        latest_model_metrics[model_name]["accuracy"] = float(
                            model_rows.iloc[0]["accuracy_percent"]
                        )
                        latest_model_metrics[model_name]["macro_f1"] = float(
                            model_rows.iloc[0]["macro_f1"]
                        )
                summary_loaded = True
        except (OSError, ValueError, KeyError, TypeError) as error:
            st.warning(f"Could not read the independent model summary: {error}")

    # -------------------------------------------------
    # TOP-LEVEL PROJECT KPIs
    # -------------------------------------------------

    st.subheader("Project at a Glance")
    best_model_name = max(
        latest_model_metrics,
        key=lambda name: latest_model_metrics[name]["accuracy"],
    )
    best_accuracy = latest_model_metrics[best_model_name]["accuracy"]

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        st.metric("V2 Development Dataset", "8,000", help="Generated examples used for model development and the shared train/validation/test split.")
    with kpi2:
        st.metric("Independent Evaluation", "8,000", help="Separate independently generated signals used for the V2 model comparison.")
    with kpi3:
        st.metric("Modulation Classes", "4", help="BPSK, QPSK, 8PSK and 16QAM.")
    with kpi4:
        st.metric("Best Independent Accuracy", f"{best_accuracy:.2f}%", help=f"Highest reported accuracy: {best_model_name}.")

    st.caption(
        "The 8,000-signal development dataset and the separate 8,000-signal "
        "independent evaluation dataset are different datasets. All reported "
        "results are from synthetic simulation, not real SDR captures."
    )

    st.divider()

    # -------------------------------------------------
    # LATEST MODEL COMPARISON
    # -------------------------------------------------

    st.subheader("Latest Model Performance — Independent Evaluation")
    model_columns = st.columns(3)
    for column, model_name in zip(model_columns, latest_model_metrics):
        with column:
            st.metric(
                f"{model_name} Accuracy",
                f"{latest_model_metrics[model_name]['accuracy']:.2f}%",
            )
            st.caption(
                f"Macro F1: {latest_model_metrics[model_name]['macro_f1']:.4f}"
            )

    model_chart_data = pd.DataFrame(
        {
            "Accuracy (%)": {
                name: values["accuracy"]
                for name, values in latest_model_metrics.items()
            }
        }
    )
    st.bar_chart(model_chart_data, y="Accuracy (%)", use_container_width=True)

    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Model": name,
                    "Accuracy (%)": values["accuracy"],
                    "Macro F1": values["macro_f1"],
                }
                for name, values in latest_model_metrics.items()
            ]
        ).sort_values("Accuracy (%)", ascending=False),
        use_container_width=True,
        hide_index=True,
    )

    if summary_loaded:
        st.caption("Source: reports/independent_model_comparison_v21.csv")
    else:
        st.caption(
            "Using the recorded independent-evaluation results as fallback values "
            "because the summary CSV is not available in this deployment."
        )

    # -------------------------------------------------
    # ACCURACY VERSUS SNR
    # -------------------------------------------------

    st.divider()
    st.subheader("Model Accuracy versus SNR")

    snr_data = None
    if SNR_PATH.exists():
        try:
            candidate_snr = pd.read_csv(SNR_PATH)
            if {"snr_db", "model", "accuracy_percent"}.issubset(candidate_snr.columns):
                snr_data = candidate_snr
        except (OSError, ValueError, KeyError) as error:
            st.warning(f"Could not read the SNR report: {error}")

    if snr_data is not None and not snr_data.empty:
        snr_pivot = snr_data.pivot_table(
            index="snr_db",
            columns="model",
            values="accuracy_percent",
            aggfunc="mean",
        ).sort_index()
        st.line_chart(snr_pivot, use_container_width=True)
        st.dataframe(snr_data, use_container_width=True, hide_index=True)
        st.caption("Source: reports/independent_model_comparison_v21_by_snr.csv")
    else:
        fallback_snr = pd.DataFrame(
            {"Hybrid CNN V2.1": [36.53, 52.18, 69.69, 86.64, 88.02, 89.60]},
            index=[-5, 0, 5, 10, 15, 20],
        )
        fallback_snr.index.name = "SNR (dB)"
        st.line_chart(fallback_snr, use_container_width=True)
        st.caption(
            "Fallback data: Hybrid CNN V2.1 independent-evaluation accuracy. "
            "Add the SNR report CSV to display all three models dynamically."
        )

    st.info(
        "The Hybrid CNN V2.1 accuracy increases substantially as SNR improves. "
        "At low SNR, classification remains challenging."
    )

    # -------------------------------------------------
    # CHANNEL ROBUSTNESS
    # -------------------------------------------------

    st.divider()
    st.subheader("Performance across Simulated Channels")

    channel_data = None
    if CHANNEL_PATH.exists():
        try:
            candidate_channel = pd.read_csv(CHANNEL_PATH)
            if {"channel", "model", "accuracy_percent"}.issubset(candidate_channel.columns):
                channel_data = candidate_channel
        except (OSError, ValueError, KeyError) as error:
            st.warning(f"Could not read the channel report: {error}")

    if channel_data is not None and not channel_data.empty:
        channel_pivot = channel_data.pivot_table(
            index="channel",
            columns="model",
            values="accuracy_percent",
            aggfunc="mean",
        )
        st.bar_chart(channel_pivot, use_container_width=True)
        st.dataframe(channel_data, use_container_width=True, hide_index=True)
        st.caption("Source: reports/independent_model_comparison_v21_by_channel.csv")
    else:
        fallback_channels = pd.DataFrame(
            {"Hybrid CNN V2.1 Accuracy (%)": [72.26, 70.05, 68.88]},
            index=["AWGN", "Rayleigh", "Rician"],
        )
        st.bar_chart(fallback_channels, use_container_width=True)
        st.caption(
            "Fallback values: Hybrid CNN V2.1 independent-evaluation accuracy "
            "for AWGN, Rayleigh and Rician simulation channels."
        )

    # -------------------------------------------------
    # CLASS-WISE PERFORMANCE AND CONFUSION MATRIX
    # -------------------------------------------------

    st.divider()
    st.subheader("Class-wise Classification Performance")

    class_names = ["BPSK", "QPSK", "8PSK", "16QAM"]
    model_prediction_columns = {
        "SVM V2": "predicted_svm_v2",
        "CNN V2": "predicted_cnn_v2",
        "Hybrid CNN V2.1": "predicted_hybrid_cnn_v21",
    }

    prediction_data = None
    if PREDICTIONS_PATH.exists():
        try:
            candidate_predictions = pd.read_csv(PREDICTIONS_PATH)
            required_prediction_columns = {"actual", *model_prediction_columns.values()}
            if required_prediction_columns.issubset(candidate_predictions.columns):
                prediction_data = candidate_predictions
        except (OSError, ValueError, KeyError) as error:
            st.warning(f"Could not read the independent prediction report: {error}")

    if prediction_data is not None and not prediction_data.empty:
        class_rows = []
        for model_name, prediction_column in model_prediction_columns.items():
            class_report = classification_report(
                prediction_data["actual"].astype(str).str.upper(),
                prediction_data[prediction_column].astype(str).str.upper(),
                labels=class_names,
                output_dict=True,
                zero_division=0,
            )
            for class_name in class_names:
                class_rows.append(
                    {
                        "Model": model_name,
                        "Modulation": class_name,
                        "Precision (%)": class_report[class_name]["precision"] * 100,
                        "Recall (%)": class_report[class_name]["recall"] * 100,
                        "F1 Score (%)": class_report[class_name]["f1-score"] * 100,
                        "Support": int(class_report[class_name]["support"]),
                    }
                )

        class_frame = pd.DataFrame(class_rows)
        selected_class_metric = st.selectbox(
            "Choose class-wise metric",
            ["Recall (%)", "F1 Score (%)", "Precision (%)"],
            index=0,
            key="home_dashboard_class_metric",
        )
        class_pivot = class_frame.pivot(
            index="Modulation",
            columns="Model",
            values=selected_class_metric,
        )
        st.bar_chart(class_pivot, use_container_width=True)
        st.dataframe(class_frame, use_container_width=True, hide_index=True)

        st.subheader("Confusion Matrix Preview")
        selected_confusion_model = st.selectbox(
            "Select model for confusion matrix",
            list(model_prediction_columns),
            index=2,
            key="home_dashboard_confusion_model",
        )
        selected_prediction_column = model_prediction_columns[selected_confusion_model]
        confusion = confusion_matrix(
            prediction_data["actual"].astype(str).str.upper(),
            prediction_data[selected_prediction_column].astype(str).str.upper(),
            labels=class_names,
        )
        confusion_frame = pd.DataFrame(
            confusion,
            index=class_names,
            columns=class_names,
        )
        confusion_frame.index.name = "Actual / Predicted"
        st.dataframe(confusion_frame, use_container_width=True)

        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        image = ax.imshow(confusion, interpolation="nearest", cmap="Blues")
        ax.set_title(f"{selected_confusion_model} — Confusion Matrix")
        ax.set_xlabel("Predicted modulation")
        ax.set_ylabel("Actual modulation")
        ax.set_xticks(range(len(class_names)), class_names)
        ax.set_yticks(range(len(class_names)), class_names)
        threshold = confusion.max() / 2 if confusion.size and confusion.max() else 0
        for row_index in range(confusion.shape[0]):
            for column_index in range(confusion.shape[1]):
                ax.text(
                    column_index,
                    row_index,
                    f"{confusion[row_index, column_index]:,}",
                    ha="center",
                    va="center",
                    color="white" if confusion[row_index, column_index] > threshold else "black",
                )
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        show_figure(fig)
        st.caption("Class-wise metrics and confusion matrices are calculated from the saved independent prediction file.")
    else:
        st.info(
            "Class-wise charts and confusion matrices require "
            "reports/independent_model_comparison_v21_predictions.csv. "
            "This report is generated by the independent model comparison workflow."
        )
        hybrid_recall_fallback = pd.DataFrame(
            {"Hybrid CNN V2.1 Recall (%)": [94, 59, 67, 62]},
            index=class_names,
        )
        st.write("Previously recorded rounded Hybrid CNN V2.1 class recalls")
        st.bar_chart(hybrid_recall_fallback, use_container_width=True)
        st.caption(
            "Rounded fallback values only. The exact class-wise table and "
            "confusion matrix appear when the prediction CSV is available."
        )

    # -------------------------------------------------
    # MULTI-WINDOW EXPERIMENT
    # -------------------------------------------------

    st.divider()
    st.subheader("Single-Window vs Multi-Window Experiment")
    st.write(
        "A paired 350-signal AWGN experiment compared single-window inference "
        "with aggregation across multiple signal windows."
    )

    multi_col1, multi_col2, multi_col3, multi_col4 = st.columns(4)
    with multi_col1:
        st.metric("Single-Window Accuracy", "50.57%")
    with multi_col2:
        st.metric("Multi-Window Accuracy", "60.29%", delta="+9.71 pp")
    with multi_col3:
        st.metric("McNemar p-value", "0.000509")
    with multi_col4:
        st.metric("Inference Time", "2.38 ms → 18.60 ms")

    multiwindow_chart = pd.DataFrame(
        {"Accuracy (%)": [50.57, 60.29]},
        index=["Single-window", "Multi-window"],
    )
    st.bar_chart(multiwindow_chart, use_container_width=True)
    st.caption(
        "Scope limitation: this 350-trial experiment covered selected AWGN "
        "conditions for 8PSK and 16QAM only. It does not establish that "
        "multi-window inference improves every modulation, channel or SNR. "
        "Multi-window inference was approximately 7.8× slower in this experiment."
    )

    # -------------------------------------------------
    # LEGACY V1 BASELINE
    # -------------------------------------------------

    with st.expander("View Original V1 Baseline Results"):
        legacy_col1, legacy_col2 = st.columns(2)
        legacy_svm_accuracy = (
            svm_metrics.get("test_accuracy") * 100
            if svm_metrics and svm_metrics.get("test_accuracy") is not None
            else None
        )
        legacy_cnn_accuracy = (
            cnn_metrics.get("test_accuracy") * 100
            if cnn_metrics and cnn_metrics.get("test_accuracy") is not None
            else None
        )
        with legacy_col1:
            st.metric(
                "Original SVM V1 Test Accuracy",
                f"{legacy_svm_accuracy:.2f}%" if legacy_svm_accuracy is not None else "N/A",
            )
        with legacy_col2:
            st.metric(
                "Original CNN V1 Test Accuracy",
                f"{legacy_cnn_accuracy:.2f}%" if legacy_cnn_accuracy is not None else "N/A",
            )
        st.caption(
            "Legacy V1 training dataset: 4,000 examples. These results are shown "
            "separately because they came from an earlier evaluation setup and "
            "should not be directly compared with the V2/V2.1 independent-evaluation results."
        )

    # -------------------------------------------------
    # CORE SYSTEM MODULES
    # -------------------------------------------------

    st.divider()
    st.header("Core System Modules")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown(
            """
            <div class="info-box">
                <h3>📶 Signal Generation</h3>
                <p>BPSK, QPSK, 8PSK and 16-QAM digital communication signal generation.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="info-box">
                <h3>📡 Channel Simulation</h3>
                <p>AWGN signal generation and simulated AWGN, Rayleigh and Rician channel evaluation.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="info-box">
                <h3>📊 Signal Visualization</h3>
                <p>Constellation, time-domain and frequency-spectrum analysis.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            """
            <div class="info-box">
                <h3>🧠 AI Classification</h3>
                <p>SVM, CNN and hybrid CNN-based digital modulation identification.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="info-box">
                <h3>📈 Model Comparison</h3>
                <p>Independent model comparison, SNR analysis, channel analysis and class-wise metrics.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="info-box">
                <h3>📄 Research Reports</h3>
                <p>Download model performance, signal data and experimental reports.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # -------------------------------------------------
    # RESEARCH SCOPE AND LIMITATIONS
    # -------------------------------------------------

    st.divider()
    st.header("Research Scope and Limitations")
    scope_col1, scope_col2 = st.columns(2)
    with scope_col1:
        st.markdown(
            chr(10).join(
                [
                    "**Implemented**",
                    "- Four digital modulation classes: BPSK, QPSK, 8PSK and 16QAM.",
                    "- SVM V2, CNN V2 and Hybrid CNN V2.1 model configurations.",
                    "- Synthetic channel evaluation across AWGN, Rayleigh and Rician conditions.",
                    "- SNR-wise and class-wise performance analysis.",
                ]
            )
        )
    with scope_col2:
        st.markdown(
            chr(10).join(
                [
                    "**Limitations**",
                    "- Results are based on synthetic signals generated by the project simulator.",
                    "- No real SDR or over-the-air hardware validation has been completed.",
                    "- Performance can change with real-world hardware, propagation and interference.",
                    "- Multi-window results are limited to the conditions stated above.",
                ]
            )
        )

    st.info(
        "Use the sidebar to explore Signal Lab, AI Classification, Model Comparison, "
        "Performance Analysis and the research reports."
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
        "Identify digital modulation using five trained model configurations.",
    )

    result = st.session_state.get("rf_analysis")

    if result is None:

        st.warning(
            "No signal is available. First generate a signal in the Signal Lab."
        )

    else:

        st.subheader("Input Signal")

        st.write(f'Available signal: {result["modulation"]}')
        st.write(f'SNR setting: {result["target_snr"]} dB')

        st.info(
            "The classifier receives only 256 complex I/Q symbol samples. "
            "The known simulation label is used only afterward for evaluation."
        )

        model_options = [
            "SVM V1",
            "CNN V1",
            "SVM V2",
            "CNN V2",
            "Hybrid CNN V2.1",
        ]

        model_choice = st.selectbox(
            "Select AI Classification Model",
            model_options,
            index=4,
            key="classification_model_choice",
        )

        if st.button(
            "Run AI Classification",
            use_container_width=True,
        ):

            try:

                with st.spinner("Running AI inference..."):

                    symbol_samples = result["noisy_signal"][
                        ::result["samples_per_symbol"]
                    ]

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
                    prediction["model_choice"] = model_choice

                    st.session_state["last_ai_result"] = prediction

                st.success("AI classification completed.")

            except Exception as error:

                st.error(f"AI classification failed: {error}")

        # Display only results belonging to the currently selected model.
        stored_prediction = st.session_state.get("last_ai_result")

        prediction = None

        if (
            stored_prediction is not None
            and stored_prediction.get("model_choice") == model_choice
        ):
            prediction = stored_prediction

        if prediction is not None:

            st.divider()
            st.subheader("Classification Result")

            predicted = prediction["predicted_modulation"]
            ground_truth = prediction["ground_truth"]

            is_correct = (
                normalize_modulation(predicted) == ground_truth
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
                highest_score = max(prediction["scores"].values())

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

            score_frame = pd.DataFrame([
                {
                    "Modulation": display_modulation(name),
                    "Score (%)": value,
                }
                for name, value in prediction["scores"].items()
            ]).sort_values("Score (%)", ascending=False)

            st.bar_chart(
                score_frame.set_index("Modulation")
            )

            st.dataframe(
                score_frame,
                use_container_width=True,
            )

            st.caption(prediction["score_description"])

            st.caption(
                "These are individual model scores, not calibrated "
                "probabilities or overall model accuracy."
            )

# =================================================
# PAGE 4: MODEL COMPARISON
# =================================================


elif page == "Model Comparison":

    render_page_title(
        "Independent Model Comparison",
        "Comparison of SVM V2, CNN V2 and Hybrid CNN V2.1 "
        "on 8,000 independently generated synthetic signals.",
    )

    SUMMARY_PATH = REPORTS / "independent_model_comparison_v21.csv"
    SNR_PATH = REPORTS / "independent_model_comparison_v21_by_snr.csv"
    CHANNEL_PATH = REPORTS / "independent_model_comparison_v21_by_channel.csv"
    PREDICTIONS_PATH = REPORTS / "independent_model_comparison_v21_predictions.csv"
    STATS_PATH = REPORTS / "statistical_comparison_v21_pairwise.csv"

    MODEL_COLUMNS = {
        "SVM V2": "predicted_svm_v2",
        "CNN V2": "predicted_cnn_v2",
        "Hybrid CNN V2.1": "predicted_hybrid_cnn_v21",
    }

    CLASSES = ["BPSK", "QPSK", "8PSK", "16QAM"]

    required_files = [
        SUMMARY_PATH,
        SNR_PATH,
        CHANNEL_PATH,
        PREDICTIONS_PATH,
    ]

    if not all(path.exists() for path in required_files):

        st.warning(
            "Independent evaluation reports are missing. "
            "Run compare_models_independent_v21.py first."
        )

    else:

        summary = pd.read_csv(SUMMARY_PATH)
        snr_data = pd.read_csv(SNR_PATH)
        channel_data = pd.read_csv(CHANNEL_PATH)
        prediction_data = pd.read_csv(PREDICTIONS_PATH)

        required_columns = [
            "model",
            "accuracy_percent",
            "balanced_accuracy_percent",
            "macro_f1",
        ]

        if not set(required_columns).issubset(summary.columns):
            st.error("Model comparison summary has an unexpected format.")

        elif not all(
            column in prediction_data.columns
            for column in MODEL_COLUMNS.values()
        ):

            st.error("Prediction report is missing model prediction columns.")

        else:

            st.subheader("Evaluation Configuration")

            c1, c2, c3 = st.columns(3)

            c1.metric("Evaluation Samples", f"{len(prediction_data):,}")
            c2.metric("Modulation Classes", "4")
            c3.metric("Independent Seed", "20261224")

            st.divider()

            # -------------------------------------------------
            # OVERALL PERFORMANCE
            # -------------------------------------------------

            st.subheader("Overall Model Performance")

            summary = summary.sort_values(
                "accuracy_percent",
                ascending=False,
            )

            st.dataframe(
                summary,
                use_container_width=True,
                hide_index=True,
            )

            hybrid_row = summary[
                summary["model"] == "Hybrid CNN V2.1"
            ]

            svm_row = summary[
                summary["model"] == "SVM V2"
            ]

            cnn_row = summary[
                summary["model"] == "CNN V2"
            ]

            if not hybrid_row.empty:

                hybrid_accuracy = float(
                    hybrid_row.iloc[0]["accuracy_percent"]
                )

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Hybrid CNN V2.1 Accuracy",
                    f"{hybrid_accuracy:.2f}%",
                )

                if not svm_row.empty:
                    c2.metric(
                        "Advantage over SVM V2",
                        f"+{hybrid_accuracy - float(svm_row.iloc[0]['accuracy_percent']):.2f} pp",
                    )

                if not cnn_row.empty:
                    c3.metric(
                        "Advantage over CNN V2",
                        f"+{hybrid_accuracy - float(cnn_row.iloc[0]['accuracy_percent']):.2f} pp",
                    )

            st.bar_chart(
                summary.set_index("model")[["accuracy_percent"]]
            )

            st.divider()

            # -------------------------------------------------
            # SNR PERFORMANCE
            # -------------------------------------------------

            st.subheader("Accuracy versus SNR")

            snr_pivot = snr_data.pivot(
                index="snr_db",
                columns="model",
                values="accuracy_percent",
            )

            st.line_chart(snr_pivot)

            st.dataframe(
                snr_data,
                use_container_width=True,
                hide_index=True,
            )

            st.divider()

            # -------------------------------------------------
            # CHANNEL PERFORMANCE
            # -------------------------------------------------

            st.subheader("Accuracy by Channel")

            channel_pivot = channel_data.pivot(
                index="channel",
                columns="model",
                values="accuracy_percent",
            )

            st.bar_chart(channel_pivot)

            st.dataframe(
                channel_data,
                use_container_width=True,
                hide_index=True,
            )

            st.divider()

            # -------------------------------------------------
            # CLASS-WISE PERFORMANCE
            # -------------------------------------------------

            st.subheader("Class-wise Classification Performance")

            class_rows = []

            for model_name, prediction_column in MODEL_COLUMNS.items():

                report = classification_report(
                    prediction_data["actual"],
                    prediction_data[prediction_column],
                    labels=CLASSES,
                    output_dict=True,
                    zero_division=0,
                )

                for class_name in CLASSES:

                    class_rows.append({
                        "Model": model_name,
                        "Modulation": class_name,
                        "Precision": report[class_name]["precision"],
                        "Recall": report[class_name]["recall"],
                        "F1 Score": report[class_name]["f1-score"],
                        "Support": report[class_name]["support"],
                    })

            class_frame = pd.DataFrame(class_rows)

            selected_metric = st.selectbox(
                "Select classification metric",
                ["F1 Score", "Recall", "Precision"],
                key="comparison_class_metric",
            )

            class_pivot = class_frame.pivot(
                index="Modulation",
                columns="Model",
                values=selected_metric,
            )

            st.bar_chart(class_pivot)

            st.dataframe(
                class_frame,
                use_container_width=True,
                hide_index=True,
            )

            st.divider()

            # -------------------------------------------------
            # CONFUSION MATRICES
            # -------------------------------------------------

            st.subheader("Confusion Matrices")

            tabs = st.tabs(list(MODEL_COLUMNS.keys()))

            for tab, (model_name, prediction_column) in zip(
                tabs,
                MODEL_COLUMNS.items(),
            ):

                with tab:

                    matrix = confusion_matrix(
                        prediction_data["actual"],
                        prediction_data[prediction_column],
                        labels=CLASSES,
                    )

                    matrix_frame = pd.DataFrame(
                        matrix,
                        index=CLASSES,
                        columns=CLASSES,
                    )

                    matrix_frame.index.name = "Actual"

                    st.dataframe(
                        matrix_frame,
                        use_container_width=True,
                    )

            st.divider()

            # -------------------------------------------------
            # STATISTICAL SIGNIFICANCE
            # -------------------------------------------------

            st.subheader("Statistical Significance")

            if STATS_PATH.exists():

                stats = pd.read_csv(STATS_PATH)

                st.dataframe(
                    stats,
                    use_container_width=True,
                    hide_index=True,
                )

                st.caption(
                    "Paired exact McNemar tests with Holm correction "
                    "and paired-bootstrap confidence intervals. "
                    "The reported p-values are not measures of practical importance."
                )

            else:

                st.info(
                    "Statistical comparison report is not available yet."
                )

            st.divider()

            st.info(
                "All three models were evaluated on identical, "
                "independently generated synthetic signals. "
                "This validates generalization to new realizations "
                "within the same simulation environment, not real-world SDR performance."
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


    # -------------------------------------------------
    # HYBRID CNN V2.1 TRAINING ANALYSIS
    # -------------------------------------------------

    hybrid_history_path = (
        REPORTS / "cnn_training_history_v21.csv"
    )

    if hybrid_history_path.exists():

        hybrid_history = pd.read_csv(
            hybrid_history_path
        )

        st.divider()
        st.subheader("Hybrid CNN V2.1 Training Analysis")

        loss_columns = [
            "train_loss",
            "validation_loss",
        ]

        if set(loss_columns).issubset(hybrid_history.columns):

            st.write("Training and validation loss")

            st.line_chart(
                hybrid_history.set_index("epoch")[loss_columns]
            )

        if "validation_accuracy_percent" in hybrid_history.columns:

            st.write("Validation accuracy")

            st.line_chart(
                hybrid_history.set_index("epoch")[
                    ["validation_accuracy_percent"]
                ]
            )

    independent_snr_path = (
        REPORTS / "independent_model_comparison_v21_by_snr.csv"
    )

    if independent_snr_path.exists():

        independent_snr = pd.read_csv(
            independent_snr_path
        )

        st.subheader("Independent Evaluation by SNR")

        independent_snr_pivot = independent_snr.pivot(
            index="snr_db",
            columns="model",
            values="accuracy_percent",
        )

        st.line_chart(independent_snr_pivot)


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
        "cnn_metrics_v21.json",
        "cnn_confusion_matrix_v21.csv",
        "cnn_training_history_v21.csv",
        "cnn_accuracy_by_snr_v21.csv",
        "cnn_accuracy_by_channel_v21.csv",
        "cnn_accuracy_by_snr_channel_v21.csv",
        "cnn_v21_independent_eval_metrics.json",
        "cnn_v21_independent_eval_confusion_matrix.csv",
        "cnn_v21_independent_eval_accuracy_by_snr.csv",
        "cnn_v21_independent_eval_accuracy_by_channel.csv",
        "cnn_v21_independent_eval_predictions.csv",
        "independent_model_comparison_v21.csv",
        "independent_model_comparison_v21.json",
        "independent_model_comparison_v21_by_snr.csv",
        "independent_model_comparison_v21_by_channel.csv",
        "independent_model_comparison_v21_by_snr_channel.csv",
        "independent_model_comparison_v21_predictions.csv",
        "statistical_comparison_v21.csv",
        "statistical_comparison_v21_pairwise.csv",
        "statistical_comparison_v21_by_snr.csv",
        "statistical_comparison_v21_by_channel.csv",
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

        MODELS / "svm_model_v2.joblib",
        MODELS / "cnn_model_v2.pth",
        MODELS / "cnn_metadata_v2.json",

        MODELS / "cnn_model_v21.pth",
        MODELS / "cnn_v21_feature_scaler.joblib",
        MODELS / "cnn_metadata_v21.json",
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
