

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

/* Genel arka plan ve yazılar */
.stApp {
    background: linear-gradient(135deg, #101d19, #172a22);
    color: #ffffff !important;
}

html, body, [class*="css"] {
    color: #f1f5f2 !important;
}

/* Başlıklar */
h1, h2, h3, h4, p, span, label, li {
    color: #f1f5f2 !important;
}

/* Normal metinler */
.stMarkdown, .stMarkdown p, .stMarkdown span {
    color: #f1f5f2 !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #13251e;
}

[data-testid="stSidebar"] * {
    color: #f1f5f2 !important;
}

/* Input alanları */
.stSelectbox div,
.stTextInput input,
.stFileUploader,
[data-testid="stFileUploader"] section {
    color: #ffffff !important;
}

/* Selectbox */
[data-baseweb="select"] * {
    color: #ffffff !important;
}

/* Metric kartları */
[data-testid="stMetric"] {
    background-color: #203b2e;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #345a43;
}

[data-testid="stMetric"] label,
[data-testid="stMetricValue"],
[data-testid="stMetricDelta"] {
    color: #ffffff !important;
}

/* Buton */
.stButton button {
    background: #3c8c55;
    color: white !important;
    border-radius: 10px;
    border: none;
}

/* Grafik ve tablo */
[data-testid="stDataFrame"] {
    color: #ffffff;
}

/* Bilgilendirme kutuları */
[data-testid="stAlert"] * {
    color: inherit;
}

</style>
""", unsafe_allow_html=True)



# ---------------- LABELS ----------------

labels = [
    'Black Rot',
    'ESCA',
    'Healthy',
    'Leaf Blight'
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
        st.write(f"• {label}")

    st.divider()

    st.caption("AI Powered Grape Leaf Analysis")


# ---------------- HEADER ----------------

st.markdown("# 🍇 Grape Disease Detection AI")

st.markdown(
    '<p class="subtitle">Advanced Deep Learning System for Grape Leaf Disease Classification</p>',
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

    # ---------------- PREPROCESSING ----------------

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

        # ---------------- PROBABILITY CHART ----------------

        st.divider()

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
            xaxis_title="Probability (%)",
            yaxis_title="",
            coloraxis_showscale=False,
            height=350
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
            "Note: Predictions are based on the selected deep learning model. "
            "Results should be verified by a plant disease specialist."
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
