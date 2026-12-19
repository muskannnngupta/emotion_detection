"""EmotionAI - simple Streamlit frontend for the trained emotion classifier.

Label mapping (from realtrain.txt order in model_training.ipynb):
    0: sadness, 1: anger, 2: love, 3: surprise, 4: fear, 5: joy
"""

from pathlib import Path
import re
import string

import joblib
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "emotion_model.pkl"
COUNT_VECTORIZER_PATH = BASE_DIR / "count_vectorizer.pkl"
TFIDF_VECTORIZER_PATH = BASE_DIR / "tfidf_vectorizer.pkl"

EMOTION_LABELS = {
    0: "sadness",
    1: "anger",
    2: "love",
    3: "surprise",
    4: "fear",
    5: "joy",
}

# Muted pastel tones and plain, natural copy for each emotion
EMOTION_STYLES = {
    "sadness": {
        "emoji": "😢",
        "bg": "#EFF3F6",
        "accent": "#6E8EA8",
        "text": "#2B3E4E",
        "message": "This reads a bit heavy. Hopefully things feel lighter soon.",
    },
    "anger": {
        "emoji": "😠",
        "bg": "#F8EFEA",
        "accent": "#BE7563",
        "text": "#592D23",
        "message": "That sounds frustrating. Might be worth taking a breather for a minute.",
    },
    "love": {
        "emoji": "❤️",
        "bg": "#F7EFF2",
        "accent": "#B97888",
        "text": "#562B37",
        "message": "Warm and heartfelt — easy to read the affection in this.",
    },
    "surprise": {
        "emoji": "😲",
        "bg": "#F9F3E6",
        "accent": "#C79F52",
        "text": "#554017",
        "message": "Didn't see that one coming. Sounds like quite a moment.",
    },
    "fear": {
        "emoji": "😨",
        "bg": "#F2EFF6",
        "accent": "#8D79A0",
        "text": "#3C2E4A",
        "message": "Sounds a little uneasy or anxious. Take it one step at a time.",
    },
    "joy": {
        "emoji": "😊",
        "bg": "#EDF4EF",
        "accent": "#6A9779",
        "text": "#23402D",
        "message": "Good mood coming through clearly here. Nice to read.",
    },
}

SAMPLE_TEXTS = {
    "Joy": "I am feeling so happy and blessed today!",
    "Sadness": "I feel completely hopeless and lonely after the bad news.",
    "Anger": "I am so angry and frustrated about this rude behavior!",
    "Love": "I feel so romantic and affectionate when I am with you.",
    "Fear": "I am terrified and anxious about tomorrow's exam.",
    "Surprise": "Wow, I feel so shocked and amazed by this surprise!",
}


@st.cache_resource(show_spinner=False)
def load_nltk_stopwords() -> set[str]:
    for resource_path, package_name in [
        ("corpora/stopwords", "stopwords"),
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
    ]:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(package_name, quiet=True)
    return set(stopwords.words("english"))


@st.cache_resource(show_spinner=False)
def load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Couldn't find emotion_model.pkl at {MODEL_PATH}")

    # Prefer tfidf_vectorizer.pkl if the user exports it later; otherwise keep
    # using the existing count_vectorizer.pkl without touching any saved files.
    if TFIDF_VECTORIZER_PATH.exists():
        vectorizer_path = TFIDF_VECTORIZER_PATH
    elif COUNT_VECTORIZER_PATH.exists():
        vectorizer_path = COUNT_VECTORIZER_PATH
    else:
        raise FileNotFoundError(
            f"Couldn't find count_vectorizer.pkl at {COUNT_VECTORIZER_PATH}"
        )

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer, vectorizer_path.name


def preprocess_text(text: str, stop_words: set[str]) -> str:
    # Same steps as model_training.ipynb: lowercase, strip punctuation,
    # digits, and special chars, then drop English stopwords.
    cleaned = text.lower()
    cleaned = cleaned.translate(str.maketrans("", "", string.punctuation))
    cleaned = "".join(ch for ch in cleaned if not ch.isdigit())
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", "", cleaned)
    tokens = word_tokenize(cleaned)
    return " ".join(word for word in tokens if word not in stop_words)


def predict_emotion(text: str, model, vectorizer, stop_words: set[str]) -> dict:
    cleaned = preprocess_text(text, stop_words)
    if not cleaned.strip():
        raise ValueError(
            "Not enough words left after cleaning (numbers, punctuation, and "
            "common stopwords are removed). Try writing a short sentence."
        )

    features = vectorizer.transform([cleaned])
    pred_id = int(model.predict(features)[0])
    probs = model.predict_proba(features)[0]

    scores = {
        EMOTION_LABELS.get(int(cid), f"unknown ({cid})"): float(p) * 100.0
        for cid, p in zip(model.classes_, probs)
    }
    emotion = EMOTION_LABELS.get(pred_id, f"unknown ({pred_id})")
    confidence = scores.get(emotion, float(max(probs)) * 100.0)

    return {
        "label_id": pred_id,
        "emotion": emotion,
        "confidence": confidence,
        "scores": sorted(scores.items(), key=lambda x: x[1], reverse=True),
        "cleaned_text": cleaned,
    }


def clear_input():
    st.session_state["user_text"] = ""
    st.session_state["prediction_result"] = None
    st.session_state["last_error"] = None


def use_sample(sentence: str):
    st.session_state["user_text"] = sentence
    st.session_state["prediction_result"] = None
    st.session_state["last_error"] = None


def apply_styles():
    st.markdown(
        """<style>
[data-testid="stAppViewContainer"] {
    background-color: #FAF8F4;
    color: #272522;
}
[data-testid="stHeader"] {
    background: transparent;
}
.block-container {
    max-width: 680px;
    padding-top: 2.8rem;
    padding-bottom: 3rem;
}

.app-header {
    border-bottom: 1px solid #E3DDD2;
    padding-bottom: 1.1rem;
    margin-bottom: 1.6rem;
}
.app-title {
    font-family: Georgia, "Times New Roman", serif;
    font-size: 2.05rem;
    font-weight: 600;
    color: #22201D;
    margin: 0 0 0.35rem 0;
    letter-spacing: -0.01em;
}
.app-subtitle {
    font-size: 0.96rem;
    color: #635D55;
    margin: 0;
    line-height: 1.5;
}

div[data-testid="stTextArea"] label {
    color: #3D3933 !important;
    font-weight: 500 !important;
    font-size: 0.9rem !important;
    margin-bottom: 0.25rem !important;
}
div[data-testid="stTextArea"] textarea {
    background-color: #FFFFFF !important;
    color: #22201D !important;
    border: 1px solid #D5CEC2 !important;
    border-radius: 8px !important;
    padding: 0.8rem 0.95rem !important;
    font-size: 0.96rem !important;
    line-height: 1.55 !important;
    box-shadow: none !important;
}
div[data-testid="stTextArea"] textarea:focus {
    border-color: #5C7280 !important;
    box-shadow: 0 0 0 2px rgba(92, 114, 128, 0.14) !important;
}

div[data-testid="stButton"] button[kind="primary"] {
    background-color: #334752 !important;
    color: #FAF8F4 !important;
    border: 1px solid #334752 !important;
    border-radius: 7px !important;
    padding: 0.55rem 1.2rem !important;
    font-weight: 500 !important;
    font-size: 0.92rem !important;
    box-shadow: none !important;
}
div[data-testid="stButton"] button[kind="primary"]:hover {
    background-color: #273740 !important;
    border-color: #273740 !important;
}
div[data-testid="stButton"] button[kind="secondary"] {
    background-color: transparent !important;
    color: #4D4841 !important;
    border: 1px solid #D5CEC2 !important;
    border-radius: 7px !important;
    font-weight: 500 !important;
    font-size: 0.88rem !important;
    box-shadow: none !important;
}
div[data-testid="stButton"] button[kind="secondary"]:hover {
    background-color: #F2EEE6 !important;
    border-color: #BDB4A5 !important;
    color: #22201D !important;
}

.result-box {
    border-radius: 6px;
    padding: 1.25rem 1.4rem;
    margin: 1.4rem 0 0.9rem 0;
}
.result-top {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 1rem;
    margin-bottom: 0.7rem;
}
.result-kicker {
    font-size: 0.76rem;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    opacity: 0.72;
    margin-bottom: 0.15rem;
}
.result-name {
    font-family: Georgia, "Times New Roman", serif;
    font-size: 1.55rem;
    font-weight: 600;
    line-height: 1.2;
}
.result-pct {
    font-variant-numeric: tabular-nums;
    font-size: 1.15rem;
    font-weight: 600;
}
.bar-bg {
    width: 100%;
    height: 6px;
    background: rgba(255, 255, 255, 0.78);
    border-radius: 3px;
    overflow: hidden;
    margin-bottom: 0.85rem;
}
.bar-fg {
    height: 100%;
    border-radius: 3px;
}
.result-note {
    font-size: 0.93rem;
    line-height: 1.5;
    margin: 0;
}

.prob-item {
    display: grid;
    grid-template-columns: 92px 1fr 50px;
    align-items: center;
    gap: 0.7rem;
    margin-bottom: 0.48rem;
    font-size: 0.86rem;
    color: #3D3933;
}
.prob-bar-bg {
    width: 100%;
    height: 6px;
    background: #EAE4D9;
    border-radius: 3px;
    overflow: hidden;
}
.prob-bar-fg {
    height: 100%;
    border-radius: 3px;
}
.prob-num {
    text-align: right;
    font-variant-numeric: tabular-nums;
    color: #5E584F;
}

.footer-line {
    border-top: 1px solid #E8E2D7;
    margin-top: 2.2rem;
    padding-top: 0.9rem;
    font-size: 0.8rem;
    color: #7D766C;
}
</style>""",
        unsafe_allow_html=True,
    )


def render_result(result: dict):
    emotion = result["emotion"]
    confidence = result["confidence"]
    style = EMOTION_STYLES.get(
        emotion,
        {
            "emoji": "",
            "bg": "#F2EFEA",
            "accent": "#8D8579",
            "text": "#2B2926",
            "message": "Prediction complete.",
        },
    )
    width = max(0.0, min(100.0, confidence))
    label_text = f"{style['emoji']} {emotion.capitalize()}".strip()

    html = (
        f'<div class="result-box" style="background:{style["bg"]}; border-left:4px solid {style["accent"]}; color:{style["text"]};">'
        f'<div class="result-top">'
        f'<div><div class="result-kicker">Detected emotion</div>'
        f'<div class="result-name">{label_text}</div></div>'
        f'<div class="result-pct">{confidence:.1f}%</div>'
        f'</div>'
        f'<div class="bar-bg"><div class="bar-fg" style="width:{width:.1f}%; background:{style["accent"]};"></div></div>'
        f'<p class="result-note">{style["message"]}</p>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)

    with st.expander("Full score breakdown"):
        rows = []
        for emo_name, score in result["scores"]:
            accent = EMOTION_STYLES.get(emo_name, {}).get("accent", "#9A9185")
            w = max(0.0, min(100.0, score))
            rows.append(
                f'<div class="prob-item">'
                f'<span>{emo_name.capitalize()}</span>'
                f'<div class="prob-bar-bg"><div class="prob-bar-fg" style="width:{w:.1f}%; background:{accent};"></div></div>'
                f'<span class="prob-num">{score:.1f}%</span>'
                f'</div>'
            )
        st.markdown("".join(rows), unsafe_allow_html=True)
        st.caption(f"Cleaned input: `{result['cleaned_text']}`")


def render_about(vectorizer_filename: str):
    with st.expander("How it works"):
        st.markdown(
            "Input text goes through the same cleanup used when training the model: "
            "lowercasing, stripping punctuation/digits/special characters, and removing "
            "common English stopwords via NLTK.\n\n"
            "From there, the saved vectorizer converts the words into features and your "
            "**Logistic Regression** model (`emotion_model.pkl`, 88% accuracy / 0.88 weighted F1 "
            "in the notebook) predicts probabilities across six emotions: "
            "sadness, anger, love, surprise, fear, and joy."
        )
        if vectorizer_filename == "count_vectorizer.pkl":
            st.caption(
                "Note: Using `count_vectorizer.pkl` right now. In `model_training.ipynb`, "
                "`model_lr` was actually fit on `x_train_tf` (`TfidfVectorizer`, 88.26% accuracy), "
                "so saving `joblib.dump(tf, 'tfidf_vectorizer.pkl')` will improve accuracy "
                "and soften probabilities automatically."
            )
        else:
            st.caption(f"Loaded matching vectorizer: `{vectorizer_filename}`.")


def main():
    st.set_page_config(
        page_title="EmotionAI – Emotion Detection System",
        page_icon="💭",
        layout="centered",
    )
    apply_styles()

    st.session_state.setdefault("user_text", "")
    st.session_state.setdefault("prediction_result", None)
    st.session_state.setdefault("last_error", None)

    st.markdown(
        '<div class="app-header">'
        '<h1 class="app-title">EmotionAI – Emotion Detection System</h1>'
        '<p class="app-subtitle">Write a sentence or short paragraph below to see which emotion it carries.</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    try:
        model, vectorizer, vectorizer_filename = load_artifacts()
        stop_words = load_nltk_stopwords()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()
    except Exception as exc:
        st.error(f"Couldn't load the model or NLTK data: {exc}")
        st.stop()

    user_text = st.text_area(
        "Your text",
        key="user_text",
        height=135,
        placeholder="Type how you're feeling, or paste a note here...",
    )

    col_run, col_reset, _ = st.columns([1.4, 0.9, 1.7])
    with col_run:
        detect_clicked = st.button(
            "Detect Emotion",
            type="primary",
            use_container_width=True,
        )
    with col_reset:
        st.button(
            "Clear",
            type="secondary",
            on_click=clear_input,
            use_container_width=True,
        )

    if detect_clicked:
        st.session_state["last_error"] = None
        if not user_text.strip():
            st.session_state["prediction_result"] = None
            st.warning("Type something first before clicking Detect Emotion.")
        else:
            try:
                st.session_state["prediction_result"] = predict_emotion(
                    user_text, model, vectorizer, stop_words
                )
            except ValueError as exc:
                st.session_state["prediction_result"] = None
                st.warning(str(exc))
            except Exception as exc:
                st.session_state["prediction_result"] = None
                st.session_state["last_error"] = f"Prediction failed: {exc}"

    if st.session_state["last_error"]:
        st.error(st.session_state["last_error"])

    if st.session_state["prediction_result"] is not None:
        render_result(st.session_state["prediction_result"])

    st.write("")
    with st.expander("Try a sample sentence"):
        cols = st.columns(3)
        for i, (name, sentence) in enumerate(SAMPLE_TEXTS.items()):
            with cols[i % 3]:
                st.button(
                    name,
                    key=f"sample_{i}",
                    on_click=use_sample,
                    args=(sentence,),
                    use_container_width=True,
                )

    render_about(vectorizer_filename)

    st.markdown(
        '<div class="footer-line">EmotionAI &middot; Logistic Regression on 6 emotion classes &middot; Streamlit</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
