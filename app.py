
import streamlit as st
import joblib
from pathlib import Path

st.set_page_config(
    page_title="ToxiCheck",
    page_icon="🛡️",
    layout="centered"
)

@st.cache_resource
def load_model():
    return joblib.load(
        Path(__file__).parent / "toxic_comment_model.pkl"
    )

model = load_model()

st.title("🛡️ ToxiCheck")
st.subheader("AI-Powered Toxic Comment Detection")
st.write("Analyze comments using Machine Learning.")

st.divider()

comment = st.text_area(
    "Enter your comment:",
    placeholder="Type or paste your comment here...",
    height=150
)

if st.button("Analyze Comment", type="primary"):

    if comment.strip():

        prediction = model.predict([comment])[0]
        scores = model.predict_proba([comment])[0]

        if prediction == "safe":
            st.success("🟢 SAFE COMMENT")
        elif prediction == "abusive":
            st.warning("🟠 ABUSIVE COMMENT")
        else:
            st.error("🔴 TOXIC COMMENT")

        st.subheader("Model Score Distribution")

        for label, score in zip(model.classes_, scores):
            st.write(f"**{label.upper()}** — {score:.2%}")
            st.progress(float(score))

    else:
        st.warning("Please enter a comment first.")

st.divider()
st.caption("ToxiCheck | Toxic Comment Detection System")
