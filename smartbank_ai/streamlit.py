import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from text_preprocessing import normalize_text  # noqa: E402

MODELS = ROOT / "models"


@st.cache_resource
def load_assets():
    card = json.loads((ROOT / "model_card.json").read_text(encoding="utf-8"))
    encoder = SentenceTransformer(str(MODELS / "sentence_encoder"))
    tfidf_path = MODELS / "intent_pipeline.joblib"
    sbert_path = MODELS / "intent_classifier.joblib"
    # FIX 2: load the model chosen in the latest run, not whichever file happens to exist
    kind = "sbert" if card["selected_model"].startswith("Sentence-BERT") else "tfidf"
    classifier = joblib.load(sbert_path if kind == "sbert" else tfidf_path)
    examples = pd.read_csv(ROOT / "training_examples.csv")
    embeddings = np.load(MODELS / "train_embeddings.npy")
    index = NearestNeighbors(n_neighbors=5, metric="cosine").fit(embeddings)
    return card, encoder, kind, classifier, examples, index


# Frame-based chatbot: intent -> required slots -> ask for whatever is missing
DATE = r"\b(today|yesterday|sunday|monday|tuesday|wednesday|thursday|friday|saturday|\d{1,2}[/-]\d{1,2}([/-]\d{2,4})?)\b"
MONEY = r"\b\d+([.,]\d+)?\s*(egp|usd|eur|gbp|pounds?|dollars?|euros?)\b"
NUMBER = r"\b\d+([.,]\d+)?(\s*(egp|usd|eur|gbp|pounds?|dollars?|euros?))?\b"
NAME = r"[^\W\d_][\w .&'-]{1,40}"

# slot name: (question, pattern of a valid answer)
FRAMES = {
    "lost_or_stolen_card": {
        "last4": ("What are the last 4 digits of the card?", r"\b\d{4}\b"),
        "date": ("When did you lose it? (e.g. today, 20/12)", DATE),
        "place": ("Where did you last use it?", NAME)},
    "transfer_not_received_by_recipient": {
        "amount": ("How much did you transfer?", NUMBER),
        "date": ("On which date did you send it?", DATE),
        "recipient": ("What is the recipient's name?", NAME)},
    "declined_card_payment": {
        "amount": ("What was the payment amount?", NUMBER),
        "merchant": ("Which shop or website was it?", NAME),
        "country": ("In which country were you paying?", NAME)},
    "card_payment_not_recognised": {
        "amount": ("What is the amount of the payment?", NUMBER),
        "date": ("On which date did it appear?", DATE),
        "merchant": ("What merchant name is shown?", NAME)},
}

def new_state():
    return {"intent": None, "slots": {}}

def is_off_topic(message, pattern):
    """True if the user changed the subject instead of answering."""
    if "?" in message or re.match(r"(?i)\s*(why|what|how|can|could|who|where|when|is|do|does|tell|i want|i need)\b", message):
        return True
    if pattern == NAME:  # free text: also reject long sentences and confident banking queries
        return len(message.split()) > 5 or (len(message.split()) > 2 and predict_intent(message)["confidence"] >= 0.6)
    return False

def missing_slot(state):
    return next((s for s in FRAMES[state["intent"]] if s not in state["slots"]), None)

def bot_reply(state, message):
    message = message.strip()
    if message.lower() == "cancel":
        state.update(new_state())
        return "Request cancelled. How else can I help?"

    if state["intent"] is None:                      # 1) detect the intent
        result = predict_intent(message)
        if result["confidence"] < 0.45:
            return "Sorry, I did not understand. Could you rephrase your problem?"
        if result["intent"] not in FRAMES:
            return f"This is about '{result['intent']}'. I will transfer you to a human agent."
        state["intent"] = result["intent"]
        for slot, (_, pattern) in FRAMES[state["intent"]].items():   # take details already given
            found = re.search(MONEY if pattern == NUMBER else pattern, message, re.I)
            if pattern in (NUMBER, DATE) and found:
                state["slots"][slot] = found.group()
        prefix = f"I can help with: {state['intent'].replace('_', ' ')}. "
    else:                                            # 2) fill the missing slot
        slot = missing_slot(state)
        question, pattern = FRAMES[state["intent"]][slot]
        found = None if is_off_topic(message, pattern) else (
            re.fullmatch(pattern, message, re.I) if pattern == NAME else re.search(pattern, message, re.I))
        if not found:                                # stay on the same question
            return f"Let's finish your request first (or type 'cancel'). {question}"
        state["slots"][slot] = found.group()
        prefix = ""

    slot = missing_slot(state)
    if slot:
        return prefix + FRAMES[state["intent"]][slot][0]
    summary = ", ".join(f"{k}: {v}" for k, v in state["slots"].items())
    state.update(new_state())                        # 3) frame is complete
    return prefix + f"Thank you. Your request is recorded ({summary}). An agent will follow up."


st.set_page_config(page_title="SmartBank AI", page_icon="💬", layout="wide")
st.title("💬 SmartBank AI")
st.caption("Banking customer-query intent classification — educational demo only.")

try:
    card, encoder, kind, classifier, examples, index = load_assets()
except Exception as error:
    st.error(f"Could not load project assets: {error}")
    st.stop()

def predict_intent(text):
    cleaned = normalize_text(text)
    if kind == "sbert":
        features = encoder.encode([cleaned], convert_to_numpy=True, normalize_embeddings=True)
    else:
        features = [cleaned]
    probabilities = classifier.predict_proba(features)[0]
    best = int(np.argmax(probabilities))
    return {"intent": str(classifier.classes_[best]), "confidence": float(probabilities[best])}


chat_tab, analyze_tab = st.tabs(["Chatbot", "Analyze query"])

with chat_tab:
    if "bot_state" not in st.session_state:
        st.session_state.bot_state = new_state()
        st.session_state.history = [("assistant", "Hello, how can I help you?")]

    if st.button("New chat"):
        st.session_state.bot_state = new_state()
        st.session_state.history = [("assistant", "Hello, how can I help you?")]

    messages = st.container(height=420)
    message = st.chat_input("Type your message")
    if message and message.strip():
        st.session_state.history.append(("user", message))
        st.session_state.history.append(("assistant", bot_reply(st.session_state.bot_state, message)))

    for role, text in st.session_state.history:
        messages.chat_message(role).text(text)

with analyze_tab:
    st.write("Selected model:", card["selected_model"])
    query = st.text_area("Enter a customer query")
    threshold = st.slider("Human-review confidence threshold", 0.10, 0.90,
                          float(card.get("default_review_threshold", 0.45)), 0.05)

    if st.button("Analyze query", type="primary", disabled=not query.strip()):
        cleaned = normalize_text(query)
        embedding = encoder.encode([cleaned], convert_to_numpy=True, normalize_embeddings=True)
        if kind == "sbert":
            probabilities = classifier.predict_proba(embedding)[0]
        else:
            probabilities = classifier.predict_proba([cleaned])[0]

        order = np.argsort(probabilities)[::-1]
        best = int(order[0])

        col1, col2 = st.columns(2)
        col1.metric("Predicted intent", str(classifier.classes_[best]))
        col2.metric("Confidence", f"{probabilities[best]:.1%}")

        if probabilities[best] < threshold:
            st.warning("Low confidence — human review recommended.")
        else:
            st.success("Suggested intent — verify before taking action.")

        st.subheader("Top alternative intents")
        st.dataframe(pd.DataFrame({
            "Intent": [str(classifier.classes_[i]) for i in order[:5]],
            "Probability": [float(probabilities[i]) for i in order[:5]]}))

        st.subheader("Similar training examples")
        distances, indices = index.kneighbors(embedding, n_neighbors=5)
        similar = examples.iloc[indices[0]][["intent", "text"]].copy()
        similar.insert(0, "Similarity", 1 - distances[0])
        st.dataframe(similar)

with st.expander("About this model"):
    st.json(card["official_test_metrics"])
    st.write("Limitations:")
    for item in card["limitations"]:
        st.write("•", item)