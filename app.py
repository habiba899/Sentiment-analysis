"""
Tweet Sentiment Analysis - Streamlit app

Models (all trained in NLP.ipynb on the Corona NLP tweet dataset):
  * LSTM (Bidirectional)  : text -> preprocess -> Keras tokenizer -> padding -> model
  * Simple RNN            : text -> preprocess -> Keras tokenizer -> padding -> model
  * DistilBERT            : text -> BERT tokenizer -> transformer model

No TF-IDF is used anywhere in this app.

Run with:  streamlit run app.py
Expected layout (next to this file):
  saved_models/
    lstm_model.keras
    rnn_model.keras
    keras_tokenizer.pkl
    label_encoder.pkl
    sequence_config.json
    bert_label_config.json
    bert_sentiment_model/   (config.json, model.safetensors, tokenizer files)
"""

import json
import os
import pickle
import re

import emoji
import contractions
import nltk
import numpy as np
import pandas as pd
import streamlit as st

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "saved_models")

BERT_DIR = os.path.join(MODELS_DIR, "bert_sentiment_model")
BERT_MAX_LENGTH = 128  # same value used in tokenize_function in the notebook

MODEL_OPTIONS = {
    "LSTM (Bidirectional)": "lstm",
    "Simple RNN": "rnn",
    "DistilBERT (BERT)": "bert",
}

EMOJI = {"Negative": "😠", "Neutral": "😐", "Positive": "😊"}

st.set_page_config(page_title="Tweet Sentiment Analysis", page_icon="💬", layout="centered")


# --------------------------------------------------------------------------
# NLTK resources (needed by the preprocessing used for LSTM / RNN)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def ensure_nltk():
    for resource, path in [
        ("punkt_tab", "tokenizers/punkt_tab"),
        ("stopwords", "corpora/stopwords"),
        ("wordnet", "corpora/wordnet"),
    ]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(resource, quiet=True)

    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer

    negations = {"not", "no", "nor", "never"}
    stop_words = set(stopwords.words("english")) - negations
    return stop_words, WordNetLemmatizer()


# --------------------------------------------------------------------------
# Preprocessing - identical to preprocess_text() in the notebook.
# Used ONLY for LSTM / RNN. BERT receives the raw text.
# --------------------------------------------------------------------------
def preprocess_text(text: str) -> str:
    from nltk.tokenize import word_tokenize

    stop_words, lemmatizer = ensure_nltk()

    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)       # URLs
    text = re.sub(r"<.*?>", "", text)                          # HTML tags
    text = re.sub(r"@\w+", "", text)                           # mentions
    text = emoji.demojize(text, delimiters=(" ", " "))         # emojis -> text
    text = contractions.fix(text)                              # expand contractions
    text = text.replace("#", "")                               # hashtag symbol
    text = re.sub(r"[^a-zA-Z\s]", " ", text)                   # non-alphabetic
    text = re.sub(r"\s+", " ", text).strip()                   # extra spaces

    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in stop_words]        # keeps negations
    tokens = [lemmatizer.lemmatize(w) for w in tokens]
    return " ".join(tokens)


# --------------------------------------------------------------------------
# Loaders (cached so each model is loaded once, only when first selected)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_sequence_assets():
    """Keras tokenizer, label encoder and sequence settings for LSTM / RNN."""
    with open(os.path.join(MODELS_DIR, "keras_tokenizer.pkl"), "rb") as f:
        tokenizer = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "label_encoder.pkl"), "rb") as f:
        encoder = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "sequence_config.json")) as f:
        cfg = json.load(f)
    return tokenizer, list(encoder.classes_), int(cfg["max_len"])


@st.cache_resource(show_spinner=False)
def load_keras_model(name: str):
    import keras

    path = os.path.join(MODELS_DIR, f"{name}_model.keras")
    return keras.models.load_model(path, compile=False)


@st.cache_resource(show_spinner=False)
def load_bert():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BERT_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(BERT_DIR)
    model.eval()

    with open(os.path.join(MODELS_DIR, "bert_label_config.json")) as f:
        id2label = {int(k): v for k, v in json.load(f)["id2label"].items()}
    labels = [id2label[i] for i in range(len(id2label))]
    return tokenizer, model, labels


# --------------------------------------------------------------------------
# Prediction functions - each returns (class_names, probabilities, extra_info)
# --------------------------------------------------------------------------
def predict_sequence_model(text: str, model_key: str):
    """LSTM / RNN: preprocessing -> Keras tokenizer -> padding -> model."""
    from keras.preprocessing.sequence import pad_sequences

    tokenizer, classes, max_len = load_sequence_assets()
    model = load_keras_model(model_key)

    processed = preprocess_text(text)
    seq = tokenizer.texts_to_sequences([processed])
    # padding / truncating are 'post', exactly as in the notebook
    padded = pad_sequences(seq, maxlen=max_len, padding="post", truncating="post")

    probs = model.predict(padded, verbose=0)[0]
    info = {
        "Preprocessed text": processed if processed else "(empty after preprocessing)",
        "Token ids (first 30)": [int(t) for t in seq[0][:30]],
    }
    return classes, np.asarray(probs, dtype=float), info


def predict_bert(text: str):
    """DistilBERT: BERT tokenizer -> transformer model (raw text, no preprocessing)."""
    import torch

    tokenizer, model, classes = load_bert()
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=BERT_MAX_LENGTH,
    )
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0].numpy()
    info = {
        "BERT tokens (first 30)": tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])[:30],
    }
    return classes, probs.astype(float), info


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------
st.title("💬 Tweet Sentiment Analysis")
st.caption("Classifies text as Negative, Neutral or Positive using LSTM, Simple RNN or DistilBERT.")

text_input = st.text_area(
    "Enter a tweet or any text",
    height=150,
    placeholder="e.g. Grocery stores are doing an amazing job keeping shelves stocked during lockdown!",
)

model_label = st.selectbox("Choose a model", list(MODEL_OPTIONS.keys()))
model_key = MODEL_OPTIONS[model_label]

if st.button("Predict", type="primary"):
    if not text_input.strip():
        st.warning("Please enter some text first.")
    else:
        try:
            with st.spinner(f"Running {model_label}..."):
                if model_key == "bert":
                    classes, probs, info = predict_bert(text_input)
                else:
                    classes, probs, info = predict_sequence_model(text_input, model_key)
        except FileNotFoundError as e:
            st.error(
                f"Could not find a required model file: `{e.filename or e}`. "
                "Make sure the `saved_models/` folder sits next to `app.py`."
            )
            st.stop()
        except Exception as e:  # noqa: BLE001
            st.error(f"Prediction failed: {e}")
            st.stop()

        best = int(np.argmax(probs))
        predicted = classes[best]
        confidence = float(probs[best])

        st.subheader("Result")
        col1, col2 = st.columns(2)
        col1.metric("Predicted sentiment", f"{EMOJI.get(predicted, '')} {predicted}")
        col2.metric("Confidence", f"{confidence * 100:.2f}%")

        st.markdown("**Class probabilities**")
        prob_df = pd.DataFrame(
            {"Class": classes, "Probability": probs}
        ).set_index("Class")
        st.bar_chart(prob_df, horizontal=True)
        table = prob_df.copy()
        table["Probability"] = (table["Probability"] * 100).map("{:.2f}%".format)
        st.table(table)

        if model_key != "bert" and info["Preprocessed text"].startswith("(empty"):
            st.info(
                "Nothing was left after preprocessing (e.g. only a link or mention), "
                "so this prediction is not meaningful."
            )

        with st.expander("Show how the text was processed"):
            for k, v in info.items():
                st.write(f"**{k}:**", v)

with st.sidebar:
    st.header("About")
    st.markdown(
        "- **LSTM / RNN**: preprocessing → Keras tokenizer → padding → model\n"
        "- **DistilBERT**: BERT tokenizer → transformer model\n"
        "- No TF-IDF is used in this app."
    )
