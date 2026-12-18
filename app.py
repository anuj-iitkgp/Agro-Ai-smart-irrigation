"""
Smart Irrigation & Crop Prediction Web App
------------------------------------------
A clean, beginner-friendly Streamlit app that:
1. Predicts the best crop from soil and weather inputs using saved ML models.
2. Compares the accuracies of Random Forest, Logistic Regression, and Decision Tree.
3. Explores the dataset and lets users view or download the ydata-profiling EDA report.
"""

from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

# ---------------------------------------------------------------------------
# 1. App Configuration & Constants
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Agro AI - Smart Irrigation & Crop Prediction",
    page_icon="🌱",
    layout="wide",
)

# Resolve paths relative to this script so the app works from any folder
# (including local runs and Streamlit Community Cloud).
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "combined_crop_dataset.csv"
EDA_REPORT_PATH = BASE_DIR / "smart_irrigation_EDA_report.html"

# Feature columns in the exact order used during model training
FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

# Model metadata: display name -> pickle file path and reported test accuracy
MODEL_INFO = {
    "Random Forest": {
        "file": BASE_DIR / "RandomForest.pkl",
        "accuracy": 99.55,
        "params": "n_estimators=20, random_state=5",
        "notes": "Best model. Ensemble of 20 decision trees that captures non-linear patterns with low overfitting.",
    },
    "Logistic Regression": {
        "file": BASE_DIR / "LogisticRegression.pkl",
        "accuracy": 95.23,
        "params": "random_state=2",
        "notes": "Strong linear baseline. Fast and interpretable, though slightly less accurate on overlapping crops.",
    },
    "Decision Tree": {
        "file": BASE_DIR / "DecisionTree.pkl",
        "accuracy": 90.00,
        "params": "criterion='entropy', max_depth=5, random_state=2",
        "notes": "Simple, easy-to-visualize tree. Depth limit prevents overfitting but misses finer boundaries.",
    },
}


# ---------------------------------------------------------------------------
# 2. Cached Helper Functions (Models, Dataset, EDA Report)
# ---------------------------------------------------------------------------

@st.cache_resource
def load_model(model_path_str: str):
    """Load a trained scikit-learn model from a pickle file.

    Using @st.cache_resource keeps the loaded model in memory across reruns
    so predictions stay instant.
    Returns (model, error_message).
    """
    model_path = Path(model_path_str)
    if not model_path.exists():
        return None, f"Model file not found: `{model_path.name}`. Please place it in the project folder."

    try:
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        return model, None
    except Exception as exc:
        return None, f"Could not load `{model_path.name}`: {exc}"


@st.cache_data
def load_dataset(csv_path_str: str):
    """Load the crop dataset CSV into a pandas DataFrame.

    Returns (df, error_message).
    """
    csv_path = Path(csv_path_str)
    if not csv_path.exists():
        return None, f"Dataset file not found: `{csv_path.name}`. Please place it in the project folder."

    try:
        df = pd.read_csv(csv_path)
        return df, None
    except Exception as exc:
        return None, f"Could not read `{csv_path.name}`: {exc}"


@st.cache_data
def load_html_report(html_path_str: str):
    """Read the pre-generated ydata-profiling HTML report.

    Returns (html_content, error_message).
    """
    html_path = Path(html_path_str)
    if not html_path.exists():
        return None, f"EDA report not found: `{html_path.name}`."

    try:
        return html_path.read_text(encoding="utf-8"), None
    except Exception as exc:
        return None, f"Could not read `{html_path.name}`: {exc}"


def make_prediction(model, input_values: dict):
    """Run prediction on a single row of soil & weather inputs.

    Returns (predicted_label, top_probabilities_df_or_None).
    """
    # Wrap inputs in a DataFrame with matching column names to avoid
    # scikit-learn feature-name warnings.
    input_df = pd.DataFrame([input_values], columns=FEATURE_COLUMNS)
    prediction = model.predict(input_df)[0]

    # Show top-3 class probabilities if the model supports predict_proba
    top_probs = None
    if hasattr(model, "predict_proba") and hasattr(model, "classes_"):
        probs = model.predict_proba(input_df)[0]
        top_probs = (
            pd.DataFrame({"Crop": model.classes_, "Confidence (%)": probs * 100})
            .sort_values("Confidence (%)", ascending=False)
            .head(3)
            .reset_index(drop=True)
        )

    return str(prediction), top_probs


# ---------------------------------------------------------------------------
# 3. Sidebar Styling & Navigation
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
    .prediction-card {
        background: linear-gradient(135deg, #e8f5e9 0%, #f1f8e9 100%);
        border: 1px solid #a5d6a7;
        border-left: 6px solid #2e7d32;
        border-radius: 12px;
        padding: 1.5rem;
        margin-top: 1rem;
        margin-bottom: 1rem;
    }
    .prediction-card h2 {
        color: #1b5e20;
        margin: 0.2rem 0 0.4rem 0;
        font-size: 2rem;
    }
    .prediction-card p {
        color: #33691e;
        margin: 0;
        font-size: 0.95rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.title("🌱 Agro AI")
st.sidebar.caption("Smart Irrigation & Crop Recommendation")

page = st.sidebar.radio(
    "Navigate",
    ["Predict Crop", "Model Comparison", "Dataset & EDA"],
    index=0,
)

st.sidebar.divider()
st.sidebar.markdown(
    """
    **Project Snapshot**
    - Dataset: 2,200 rows, 22 crops
    - Features: N, P, K, Temp, Humidity, pH, Rainfall
    - Best Model: Random Forest (99.55%)
    """
)


# ---------------------------------------------------------------------------
# 4. Page 1 — Predict Crop
# ---------------------------------------------------------------------------

def render_predict_page():
    st.title("🌾 Crop Prediction")
    st.write(
        "Enter your soil nutrient levels and local weather conditions to get a "
        "data-driven crop recommendation."
    )

    # Model selector (defaults to Random Forest — index 0)
    model_names = list(MODEL_INFO.keys())
    selected_model_name = st.selectbox(
        "Choose a Machine Learning Model",
        options=model_names,
        index=0,
        help="Random Forest is selected by default because it achieved the highest test accuracy (99.55%).",
    )

    selected_info = MODEL_INFO[selected_model_name]
    st.caption(
        f"**Selected model accuracy:** {selected_info['accuracy']:.2f}%  |  "
        f"{selected_info['notes']}"
    )

    # Load selected model with graceful error handling
    model, model_error = load_model(str(selected_info["file"]))
    if model_error:
        st.error(model_error)
        st.info("Tip: Verify that the `.pkl` file is in the same folder as `app.py` and `scikit-learn` is installed.")
        return

    # Optional quick hint with realistic ranges from the dataset
    with st.expander("ℹ️ Typical Input Ranges (from dataset)"):
        st.markdown(
            """
            | Parameter | Unit | Range in Dataset |
            | :--- | :--- | :--- |
            | **Nitrogen (N)** | kg/ha | 0 – 140 |
            | **Phosphorus (P)** | kg/ha | 5 – 145 |
            | **Potassium (K)** | kg/ha | 5 – 205 |
            | **Temperature** | °C | 8.8 – 43.7 |
            | **Humidity** | % | 14.3 – 100.0 |
            | **Soil pH** | pH | 3.5 – 9.9 |
            | **Rainfall** | mm | 20.2 – 298.6 |
            """
        )

    # Input form — prevents rerunning the model on every single keystroke
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("🧪 Soil Nutrients & pH")
            nitrogen = st.number_input("Nitrogen (N)", min_value=0.0, max_value=200.0, value=90.0, step=1.0)
            phosphorus = st.number_input("Phosphorus (P)", min_value=0.0, max_value=200.0, value=42.0, step=1.0)
            potassium = st.number_input("Potassium (K)", min_value=0.0, max_value=250.0, value=43.0, step=1.0)
            ph = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=6.5, step=0.1)

        with col2:
            st.subheader("🌦️ Weather Conditions")
            temperature = st.number_input("Temperature (°C)", min_value=-10.0, max_value=60.0, value=20.9, step=0.1)
            humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=82.0, step=0.1)
            rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=500.0, value=202.9, step=0.1)

        submitted = st.form_submit_button("🌱 Predict Best Crop", type="primary", use_container_width=True)

    if submitted:
        input_values = {
            "N": nitrogen,
            "P": phosphorus,
            "K": potassium,
            "temperature": temperature,
            "humidity": humidity,
            "ph": ph,
            "rainfall": rainfall,
        }

        try:
            predicted_crop, top_probs = make_prediction(model, input_values)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            return

        # Display recommended crop clearly
        st.markdown(
            f"""
            <div class="prediction-card">
                <p>Recommended Crop ({selected_model_name})</p>
                <h2>🌿 {predicted_crop.title()}</h2>
                <p>Based on N={nitrogen:.0f}, P={phosphorus:.0f}, K={potassium:.0f},
                Temp={temperature:.1f}°C, Humidity={humidity:.1f}%, pH={ph:.1f}, Rainfall={rainfall:.1f} mm</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Show top-3 predicted probabilities for extra transparency
        if top_probs is not None:
            st.subheader("Top 3 Crop Probabilities")
            top_probs["Crop"] = top_probs["Crop"].str.title()
            st.dataframe(
                top_probs.style.format({"Confidence (%)": "{:.2f}%"}),
                use_container_width=True,
                hide_index=True,
            )


# ---------------------------------------------------------------------------
# 5. Page 2 — Model Comparison
# ---------------------------------------------------------------------------

def render_comparison_page():
    st.title("📊 Model Comparison")
    st.write(
        "Comparison of all three trained classifiers evaluated on the same "
        "80/20 train-test split (`random_state=2`) of `combined_crop_dataset.csv`."
    )

    # Top KPI cards
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Random Forest (Best)", "99.55%", delta="+4.32% vs LogReg")
    with col2:
        st.metric("Logistic Regression", "95.23%", delta="+5.23% vs DT")
    with col3:
        st.metric("Decision Tree", "90.00%", delta="Baseline")

    st.divider()

    # Build accuracy DataFrame for plotting and table display
    comparison_df = pd.DataFrame(
        [
            {
                "Model": name,
                "Accuracy (%)": info["accuracy"],
                "Key Hyperparameters": info["params"],
                "Summary": info["notes"],
            }
            for name, info in MODEL_INFO.items()
        ]
    )

    # Order bars as: Logistic Regression, Random Forest, Decision Tree
    plot_order = ["Logistic Regression", "Random Forest", "Decision Tree"]
    plot_df = comparison_df.set_index("Model").loc[plot_order].reset_index()

    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = ["#42a5f5", "#2e7d32", "#ffa726"]
    bars = ax.bar(plot_df["Model"], plot_df["Accuracy (%)"], color=colors, width=0.55)

    ax.set_ylim(0, 108)
    ax.set_ylabel("Test Accuracy (%)", fontsize=11)
    ax.set_title("Model Accuracy Comparison on Crop Dataset", fontsize=13, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Label each bar with its exact percentage
    for bar, acc in zip(bars, plot_df["Accuracy (%)"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.5,
            f"{acc:.2f}%",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    st.pyplot(fig)
    plt.close(fig)

    # Summary table & takeaway
    st.subheader("Detailed Summary")
    st.dataframe(
        comparison_df.style.format({"Accuracy (%)": "{:.2f}%"}),
        use_container_width=True,
        hide_index=True,
    )

    st.success(
        "**Takeaway:** **Random Forest (99.55%)** is the best-performing model because it "
        "combines 20 decision trees to reduce variance and capture complex interactions among "
        "soil nutrients and climate features. **Logistic Regression (95.23%)** provides a strong "
        "linear baseline, while the single depth-limited **Decision Tree (90.00%)** is easy to "
        "interpret but less accurate on closely related crops."
    )


# ---------------------------------------------------------------------------
# 6. Page 3 — Dataset & EDA
# ---------------------------------------------------------------------------

def render_dataset_page():
    st.title("🗂️ Dataset & EDA Report")
    st.write(
        "Explore `combined_crop_dataset.csv` and inspect or download the full "
        "ydata-profiling exploratory data analysis report."
    )

    df, data_error = load_dataset(str(DATASET_PATH))
    if data_error:
        st.error(data_error)
    else:
        # Quick dataset KPIs
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Rows", f"{len(df):,}")
        c2.metric("Input Features", len(df.columns) - 1 if "label" in df.columns else len(df.columns))
        c3.metric("Unique Crops", df["label"].nunique() if "label" in df.columns else "N/A")
        c4.metric("Missing Values", int(df.isna().sum().sum()))

        st.divider()

        # Preview with optional crop filter
        st.subheader("Dataset Preview")
        if "label" in df.columns:
            crops = ["All Crops"] + sorted(df["label"].unique().tolist())
            selected_crop = st.selectbox("Filter by Crop", crops)
            filtered_df = df if selected_crop == "All Crops" else df[df["label"] == selected_crop]
        else:
            filtered_df = df

        st.dataframe(filtered_df.head(50), use_container_width=True)
        st.caption(f"Showing first {min(50, len(filtered_df))} of {len(filtered_df):,} matching rows.")

        # Basic summary statistics
        st.subheader("Summary Statistics")
        st.dataframe(df.describe().round(2), use_container_width=True)

        # Crop distribution bar chart
        if "label" in df.columns:
            st.subheader("Samples per Crop")
            crop_counts = df["label"].value_counts().sort_index()
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.bar(crop_counts.index, crop_counts.values, color="#43a047")
            ax.set_ylabel("Row Count")
            ax.set_title("Class Distribution Across Crops", fontsize=12, fontweight="bold")
            plt.xticks(rotation=45, ha="right")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    st.divider()

    # EDA Report download & optional embedded viewer
    st.subheader("ydata-profiling EDA Report")
    html_content, html_error = load_html_report(str(EDA_REPORT_PATH))

    if html_error:
        st.warning(html_error)
    else:
        st.download_button(
            label="📥 Download smart_irrigation_EDA_report.html",
            data=html_content,
            file_name="smart_irrigation_EDA_report.html",
            mime="text/html",
            type="primary",
        )

        # Render inside an expander/toggle so the 3+ MB report doesn't slow initial page load
        show_report = st.checkbox("View EDA report interactively inside this page")
        if show_report:
            st.info("Loading the interactive report below — scroll inside the frame to explore.")
            components.html(html_content, height=800, scrolling=True)


# ---------------------------------------------------------------------------
# 7. Route to Selected Page
# ---------------------------------------------------------------------------

if page == "Predict Crop":
    render_predict_page()
elif page == "Model Comparison":
    render_comparison_page()
else:
    render_dataset_page()
