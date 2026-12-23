import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import plotly.express as px
from huggingface_hub import hf_hub_download

@st.cache_data
def load_data():

    dataset_path = hf_hub_download(
    repo_id="jignasha179/asteroid-datasets",
    filename="pha_asteroid_clean_dataset.csv",
    repo_type="dataset"
    )
    df = pd.read_csv(dataset_path)
    #df = pd.read_csv("data/raw/pha_dataset.csv")
    return df

df = load_data()

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "pha_classification_model.pkl"

pha_artifact = joblib.load(MODEL_PATH)

pha_model = pha_artifact["model"]
pha_features = pha_artifact["feature_columns"]
target_mapping = pha_artifact["target_mapping"]

# REGRESSION_MODEL_PATH = (
#     PROJECT_DIR / "models" / "diameter_regression_model.pkl"
# )

# regression_artifact = joblib.load(REGRESSION_MODEL_PATH)

model_path = hf_hub_download(
    repo_id="jignasha179/asteroid-models",
    filename="diameter_regression_model.pkl",
    repo_type="model"
)

regression_artifact = joblib.load(model_path)

regression_model = regression_artifact["model"]
regression_features = regression_artifact["feature_columns"]
regression_unit = regression_artifact["target_unit"]
regression_model_name = regression_artifact["best_model_name"]

st.set_page_config(
    page_title="Planetary Defense Analytics",
    page_icon="🪐",
    layout="wide"
)

def show_dashboard(df):
    st.title("🌌 Planetary Defense Analytics")
    st.markdown(
        "Explore NASA asteroid data, understand potential "
        "hazards, and analyze asteroid properties using ML."
    )

    st.divider()

    total_asteroids = len(df)
    pha_count = (df["pha"] == "Y").sum()
    non_pha_count = (df["pha"] == "N").sum()
    diameter_count = df["diameter"].notna().sum()
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Asteroids", f"{total_asteroids:,}")
    col2.metric("Potentially Hazardous", f"{pha_count:,}")
    col3.metric("Non-Hazardous", f"{non_pha_count:,}")
    col4.metric("Diameter Available", f"{diameter_count:,}")

    st.divider()
    st.subheader("☄️ Asteroid Hazard Distribution")
    col1, col2 = st.columns(2)

    with col1:
        pha_data = df["pha"].value_counts().reset_index()
        pha_data.columns = ["PHA Status", "Count"]
        fig = px.pie(
            pha_data,
            names="PHA Status",
            values="Count",
            title="PHA vs Non-PHA Distribution",
            hole=0.4
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        diameter_data = df["diameter"].dropna()
        fig = px.histogram(
            diameter_data,
            x="diameter",
            nbins=50,
            title="Asteroid Diameter Distribution",
            labels={"diameter": "Diameter (km)"}
        )
        st.plotly_chart(fig, use_container_width=True)
    st.divider()

    st.subheader("🪐 Asteroid Orbital Classification")
    if "class" in df.columns:
        class_data = (
            df["class"]
            .value_counts()
            .reset_index()
        )
        class_data.columns = ["Orbital Class", "Count"]
        fig = px.bar(
            class_data,
            x="Orbital Class",
            y="Count",
            title="Asteroids by Orbital Class"
        )
        st.plotly_chart(fig, use_container_width=True)
    st.divider()

    st.subheader("🌍 Near Earth Objects")
    if "neo" in df.columns:
        neo_data = df["neo"].value_counts().reset_index()
        neo_data.columns = ["NEO Status", "Count"]
        fig = px.bar(
            neo_data,
            x="NEO Status",
            y="Count",
            title="Near Earth Object Distribution"
        )
        st.plotly_chart(fig, use_container_width=True)
    st.divider()
    
page = st.sidebar.selectbox(
    "Navigation",
    [
        "Dashboard",
        "PHA Classification",
        "Diameter Regression"
    ]
)


if page == "Dashboard":
   # st.header("Asteroid Analytics Dashboard")
    #st.write("Explore NASA asteroid data and model predictions.")
    show_dashboard(df)


elif page == "PHA Classification":

    import math

    st.header("🪐 Potentially Hazardous Asteroid Classification")

    st.write(
        "Adjust the asteroid properties below to predict "
        "whether it is potentially hazardous."
    )

    st.subheader("Asteroid Properties")

    with st.form("pha_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### Physical and Orbital Properties")

            albedo = st.slider(
                "Albedo", 0.0, 1.0, 0.15, 0.01
            )

            a = st.slider(
                "Semi-major Axis (AU)", 0.0, 10.0, 2.0, 0.01
            )

            e = st.slider(
                "Eccentricity", 0.0, 1.0, 0.2, 0.01
            )

            q = st.slider(
                "Perihelion Distance (AU)", 0.0, 10.0, 1.6, 0.01
            )

            i = st.slider(
                "Inclination (degrees)", 0.0, 180.0, 5.0, 0.1
            )

            ad = st.slider(
                "Aphelion Distance (AU)", 0.0, 20.0, 2.4, 0.01
            )

            n = st.slider(
                "Mean Motion", 0.0, 10.0, 0.2, 0.01
            )

        with col2:
            st.markdown("### Orbital Angles and Period")

            om = st.slider(
                "Longitude of Ascending Node (degrees)",
                0.0, 360.0, 100.0, 0.1
            )

            w = st.slider(
                "Argument of Perihelion (degrees)",
                0.0, 360.0, 150.0, 0.1
            )

            ma = st.slider(
                "Mean Anomaly (degrees)",
                0.0, 360.0, 120.0, 0.1
            )

            per = st.slider(
                "Orbital Period (days)",
                0.0, 10000.0, 1800.0, 1.0
            )

            per_y = st.slider(
                "Orbital Period (years)",
                0.0, 30.0, 4.9, 0.1
            )

            st.markdown("### Categorical Properties")

            neo = st.selectbox(
                "Near Earth Object (NEO)",
                ["N", "Y"]
            )

            asteroid_class = st.selectbox(
                "Asteroid Class",
                ["MBA", "APO", "AMO", "ATE", "IEO", "Other"]
            )

        predict_button = st.form_submit_button(
            "🔍 Predict PHA Status",
            use_container_width=True
        )

    if predict_button:

        input_values = {
            "albedo": albedo,
            "a": a,
            "e": e,
            "q": q,
            "i": i,
            "om_sin": math.sin(math.radians(om)),
            "om_cos": math.cos(math.radians(om)),
            "w_sin": math.sin(math.radians(w)),
            "w_cos": math.cos(math.radians(w)),
            "ma_sin": math.sin(math.radians(ma)),
            "ma_cos": math.cos(math.radians(ma)),
            "ad": ad,
            "n": n,
            "per": per,
            "per_y": per_y,
            "neo": neo,
            "class": asteroid_class
        }

        input_df = pd.DataFrame([input_values])
        input_df = input_df[pha_features]

        try:
            prediction = pha_model.predict(input_df)[0]

            reverse_mapping = {
                value: key
                for key, value in target_mapping.items()
            }

            prediction_label = reverse_mapping.get(
                prediction, prediction
            )

            st.divider()
            st.subheader("Prediction Result")

            if str(prediction_label).upper() == "Y":
                st.error("⚠️ Potentially Hazardous Asteroid")
            else:
                st.success("✅ Non-Potentially Hazardous Asteroid")

            if hasattr(pha_model, "predict_proba"):

                probabilities = pha_model.predict_proba(input_df)[0]

                classes = pha_model.named_steps[
                    "classifier"
                ].classes_

                positive_index = next(
                    (
                        idx for idx, cls in enumerate(classes)
                        if str(cls).upper() in ["1", "Y"]
                    ),
                    None
                )

                if positive_index is not None:

                    probability = probabilities[positive_index]

                    st.metric(
                        "PHA Probability",
                        f"{probability * 100:.2f}%"
                    )

                    st.progress(float(probability))

        except Exception as error:
            st.error("Prediction failed.")
            st.exception(error)


elif page == "Diameter Regression":

    st.header("📏 Asteroid Diameter Prediction")

    st.write(
        "Predict the diameter of an asteroid using its "
        "physical and orbital properties."
    )

    st.caption(
        f"Model: {regression_model_name} | "
        f"Target: Asteroid Diameter ({regression_unit})"
    )

    st.subheader("Asteroid Properties")

    with st.form("diameter_prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("### Physical Properties")

            H = st.slider(
                "Absolute Magnitude (H)",
                0.0, 35.0, 18.0, 0.1
            )

            albedo = st.slider(
                "Albedo",
                0.0, 1.0, 0.15, 0.01
            )

            st.markdown("### Orbital Properties")

            e = st.slider(
                "Eccentricity",
                0.0, 1.0, 0.2, 0.01
            )

            a = st.slider(
                "Semi-major Axis (AU)",
                0.0, 10.0, 2.0, 0.01
            )

            q = st.slider(
                "Perihelion Distance (AU)",
                0.0, 10.0, 1.6, 0.01
            )

            i = st.slider(
                "Inclination (degrees)",
                0.0, 180.0, 5.0, 0.1
            )

            om = st.slider(
                "Longitude of Ascending Node (degrees)",
                0.0, 360.0, 100.0, 0.1
            )

        with col2:

            st.markdown("### Orbital Angles")

            w = st.slider(
                "Argument of Perihelion (degrees)",
                0.0, 360.0, 150.0, 0.1
            )

            ma = st.slider(
                "Mean Anomaly (degrees)",
                0.0, 360.0, 120.0, 0.1
            )

            st.markdown("### Additional Orbital Properties")

            ad = st.slider(
                "Aphelion Distance (AU)",
                0.0, 20.0, 2.4, 0.01
            )

            n = st.slider(
                "Mean Motion",
                0.0, 10.0, 0.2, 0.01
            )

            per = st.slider(
                "Orbital Period (days)",
                0.0, 10000.0, 1800.0, 1.0
            )

            moid = st.slider(
                "Minimum Orbit Intersection Distance (AU)",
                0.0, 1.0, 0.05, 0.001
            )

            moid_ld = st.slider(
                "Minimum Orbit Intersection Distance (Lunar Distance)",
                0.0, 500.0, 20.0, 0.1
            )

        predict_button = st.form_submit_button(
            "🔍 Predict Asteroid Diameter",
            use_container_width=True
        )

    if predict_button:

        input_values = {
            "H": H,
            "albedo": albedo,
            "e": e,
            "a": a,
            "q": q,
            "i": i,
            "om": om,
            "w": w,
            "ma": ma,
            "ad": ad,
            "n": n,
            "per": per,
            "moid": moid,
            "moid_ld": moid_ld
        }

        input_df = pd.DataFrame([input_values])

        # Match the exact feature order used during training.
        input_df = input_df[regression_features]

        try:

            predicted_diameter = regression_model.predict(input_df)[0]

            st.divider()

            st.subheader("Prediction Result")

            if predicted_diameter < 0:

                st.warning(
                    "The model predicted a negative diameter. "
                    "Please review the input values and model."
                )

            else:

                st.success(
                    "Asteroid Diameter Predicted Successfully!"
                )

                st.metric(
                    label="Predicted Asteroid Diameter",
                    value=f"{predicted_diameter:.4f} km"
                )

                st.info(
                    f"Predicted asteroid diameter: "
                    f"{predicted_diameter:.4f} kilometres"
                )

        except Exception as error:

            st.error("Diameter prediction failed.")
            st.exception(error)

