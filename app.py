import streamlit as st
import pickle
import time

st.set_page_config(
    page_title="Am I Overthinking?",
    page_icon="🧠",
    layout="centered"
)

# Load CSS
with open("assets/style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Load model
with open("model/classifier.pkl", "rb") as f:
    model = pickle.load(f)

st.markdown("<h1 class='title'>🧠 Am I Overthinking?</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>A tiny AI that gently checks your thoughts.</p>", unsafe_allow_html=True)

user_text = st.text_area(
    "",
    placeholder="It's 1:43 AM and I keep replaying that one conversation...",
    height=150
)

if st.button("Analyze my brain 🧠"):
    if user_text.strip() == "":
        st.warning("Say something first 💭")
    else:
        with st.spinner("Reading your thoughts..."):
            time.sleep(1.5)

        prediction = model.predict([user_text])[0]
        proba = model.predict_proba([user_text])[0]
        confidence = int(max(proba) * 100)

        if prediction == "normal":
            st.success(f"😌 Normal Thought\n\nConfidence: {confidence}%")
            st.write("You’re okay. Breathe. This thought is harmless 🌱")

        elif prediction == "overthinking":
            st.info(f"🧠 Overthinking Detected\n\nConfidence: {confidence}%")
            st.write("You’re spiraling a little. It’s okay — pause, hydrate, continue 💜")

        else:
            st.error(f"🌙 Midnight Crisis\n\nConfidence: {confidence}%")
            st.write("Hey. It’s late. Your brain is tired, not broken. Please rest 🤍")
