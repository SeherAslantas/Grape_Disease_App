


import streamlit as st
import numpy as np
import tensorflow as tf
import plotly.express as px
import pandas as pd
from PIL import Image

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Grape AI | Disease Detection",
    page_icon="🍇",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

/* MAIN BACKGROUND */
.stApp {
    background: linear-gradient(135deg, #101d19, #172a22);
}

/* MAIN TEXT */
.stApp p,
.stApp label,
.stApp li,
.stApp .stMarkdown {
    color: #edf5ef;
}

h1, h2, h3, h4 {
    color: #e5f5e9 !important;
}

/* SIDEBAR */
[data-testid="stSidebar"] {
    background-color: #13251e;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] .stMarkdown {
    color: #f1f5f2 !important;
}

/* SIDEBAR CAPTIONS */
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: #a9c4b2 !important;
}

/* SELECTBOX */
[data-baseweb="select"] > div {
    background-color: #203b2e !important;
    border-color: #52745d !important;
}

[data-baseweb="select"] div,
[data-baseweb="select"] span {
    color: #ffffff !important;
}

/* DROPDOWN MENU */
[data-baseweb="popover"],
[data-baseweb="menu"] {
    background-color: #203b2e !important;
}

[role="option"] {
    background-color: #203b2e !important;
    color: white !important;
}

/* METRICS */
[data-testid="stMetric"] {
    background-color: #203b2e;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #345a43;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricValue"],
[data-testid="stMetricDelta"] {
    color: #ffffff !important;
}

/* BUTTON */
.stButton > button {
    background: linear-gradient(90deg, #3c8c55, #65b978);
    color: white !important;
    border: none;
    border-radius: 10px;
    height: 48px;
    font-weight: bold;
    width: 100%;
}

.stButton > button:hover {
    background: #70c987;
    color: white !important;
}

/* UPLOADER */
[data-testid="stFileUploader"] {
    background-color: #203b2e;
    border-radius: 12px;
    padding: 15px;
}

[data-testid="stFileUploader"] * {
    color: #ffffff !important;
}

/* ALERTS */
[data-testid="stAlert"] p {
    color: inherit !important;
}

/* RESULT CARD */
.result-card {
    background: linear-gradient(135deg, #203b2e, #315b42);
    padding: 25px;
    border-radius: 16px;
    border: 1px solid #65a978;
    margin-bottom: 15px;
}

.result-card h2 {
    color: #b8efc4 !important;
}

.result-card p {
    color: #ffffff !important;
}

/* DIVIDER */
hr {
    border-color: #45634e !important;
}

/* FOOTER */
.footer {
    text-align: center;
    color: #a9c4b2;
    padding: 30px;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LABELS ----------------

labels = [
    "Black Rot",
    "ESCA",
    "Healthy",
    "Leaf Blight"
]


# ---------------- MODEL LOADING ----------------

@st.cache_resource
def load_models():

    cnn = tf.keras.models.load_model("Grape_modell.keras")
    vgg = tf.keras.models.load_model("Grape_ModelTL.keras")

    return cnn, vgg


try:
    cnn_model, vgg_model = load_models()

except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown("## 🍇 GRAPE AI")

    st.caption("Intelligent Plant Disease Detection")

    st.divider()

    st.markdown("### ⚙️ Model Settings")

    model_choice = st.selectbox(
        "Select AI Model",
        ["CNN", "VGG16 (Transfer Learning)"]
    )

    st.divider()

    st.markdown("### 🧠 Available Models")

    st.success("CNN Model")
    st.success("VGG16 Transfer Learning")

    st.divider()

    st.markdown("### 📋 Disease Classes")

    for label in labels:
        st.write(f"🍃 {label}")

    st.divider()

    st.caption("AI Powered Grape Leaf Analysis")


# ---------------- HEADER ----------------

st.markdown("# 🍇 Grape Disease Detection AI")

st.markdown(
    '<p style="color:#a9c4b2; font-size:17px;">'
    'Advanced Deep Learning System for Grape Leaf Disease Classification'
    '</p>',
    unsafe_allow_html=True
)

st.divider()


# ---------------- INTRO METRICS ----------------

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("AI Models", "2")

with col2:
    st.metric("Disease Classes", "4")

with col3:
    st.metric("Image Analysis", "Real-Time")

st.write("")


# ---------------- IMAGE UPLOAD ----------------

st.markdown("## 📸 Upload Grape Leaf Image")

uploaded_file = st.file_uploader(
    "Upload a grape leaf image for analysis",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns([1, 1.2], gap="large")

    with col1:

        st.markdown("### 🖼️ Uploaded Image")

        st.image(
            image,
            use_container_width=True
        )

        st.caption("Image ready for AI analysis.")

    # IMAGE PREPROCESSING

    img = image.resize((128, 128))

    img_array = np.array(img).astype(np.float32) / 255.0

    if model_choice == "CNN":
        img_array = img_array[..., ::-1]

    img_array = np.expand_dims(img_array, axis=0)

    st.write("")

    if st.button("🔍 Analyze Leaf Image"):

        with st.spinner("AI model is analyzing the image..."):

            selected_model = (
                cnn_model if model_choice == "CNN"
                else vgg_model
            )

            prediction = selected_model.predict(
                img_array,
                verbose=0
            )[0]

            predicted_index = np.argmax(prediction)

            predicted_class = labels[predicted_index]

            confidence = float(prediction[predicted_index] * 100)

            st.session_state["prediction"] = prediction
            st.session_state["predicted_class"] = predicted_class
            st.session_state["confidence"] = confidence
            st.session_state["analyzed_model"] = model_choice

    # ---------------- RESULTS ----------------

    if "prediction" in st.session_state:

        prediction = st.session_state["prediction"]
        predicted_class = st.session_state["predicted_class"]
        confidence = st.session_state["confidence"]

        with col2:

            st.markdown("### 📊 Analysis Results")

            st.markdown(
                f"""
                <div class="result-card">
                    <h2>🍃 {predicted_class}</h2>
                    <p>Predicted Disease Class</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

            st.progress(confidence / 100)

            if predicted_class == "Healthy":
                st.success("The model classified the leaf as Healthy.")

            else:
                st.warning(
                    f"The model classified the leaf as {predicted_class}."
                )

        st.divider()

        # ---------------- PROBABILITY CHART ----------------

        st.markdown("## 📈 Class Probability Analysis")

        results_df = pd.DataFrame({
            "Disease": labels,
            "Probability": prediction * 100
        }).sort_values(
            by="Probability",
            ascending=True
        )

        fig = px.bar(
            results_df,
            x="Probability",
            y="Disease",
            orientation="h",
            text=results_df["Probability"].map(
                lambda x: f"{x:.2f}%"
            ),
            color="Probability",
            color_continuous_scale=[
                "#315b42",
                "#55a66b",
                "#a5d6a7"
            ],
            template="plotly_dark"
        )

        fig.update_layout(
            paper_bgcolor="#172a22",
            plot_bgcolor="#172a22",
            font_color="#ffffff",
            xaxis_title="Probability (%)",
            yaxis_title="",
            coloraxis_showscale=False,
            height=350,
            margin=dict(l=20, r=20, t=30, b=30)
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # ---------------- DETAILED RESULTS ----------------

        st.markdown("## 📋 Detailed Prediction Results")

        st.dataframe(
            results_df.sort_values(
                by="Probability",
                ascending=False
            ).style.format({
                "Probability": "{:.2f}%"
            }),
            use_container_width=True,
            hide_index=True
        )

        st.info(
            "Predictions are generated by the selected deep learning model. "
            "Results should be verified by a plant disease specialist."
        )

        st.caption(
            f"Model used: {st.session_state['analyzed_model']}"
        )

else:

    st.info(
        "Please upload a grape leaf image to start the AI analysis."
    )


# ---------------- FOOTER ----------------

st.markdown(
    """
    <div class="footer">
        🍇 Grape Disease Detection AI<br>
        Powered by CNN & VGG16 Transfer Learning
    </div>
    """,
    unsafe_allow_html=True
)
