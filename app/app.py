import streamlit as st
import pickle
import re
import string

# Load saved files
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'\w*\d\w*', '', text)
    text = re.sub(r'\s+', ' ', text).strip()   # FIX: was missing in original app.py
    return text


st.title("Fake News Detection System")
news = st.text_area("Enter News Article")

if st.button("Predict"):
    if not news.strip():
        st.warning("Please enter some news text before predicting.")
        st.stop()

    cleaned_news = clean_text(news)
    vector_input = vectorizer.transform([cleaned_news])

    prediction = model.predict(vector_input)[0]
    proba = model.predict_proba(vector_input)[0]  # [prob_fake, prob_real]
    confidence = max(proba) * 100

    if prediction == 0:
        st.error(f"🔴 Fake News  ({confidence:.1f}% confidence)")
    else:
        st.success(f"🟢 Real News  ({confidence:.1f}% confidence)")

    if confidence < 65:
        st.info("⚠️ Low confidence — the model is uncertain. Consider verifying manually.")
