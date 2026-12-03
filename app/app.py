"""Streamlit application for simple text emotion recognition (multi-model)."""

import json
import pickle
import re
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st


EMOTIONS = ("anger", "fear", "joy", "sadness", "surprise")
MODEL_OPTIONS = {
    "BERT CLS pooling (logistic regression)": "bert_logreg/logreg_cls.joblib",
    "BERT mean pooling (logistic regression)": "bert_logreg/logreg_mean.joblib",
    "BERT fine-tuned": "bert_encoder",
    "RoBERTa fine-tuned (.pt)": "pytorch/model.pt",
}
BERT_MAX_LENGTH = 128
BERT_MODEL_NAME = "bert-base-uncased"
BERT_MODEL_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"

EMOTION_EMOJIS = {
    "anger": "😠",
    "fear": "😨",
    "joy": "😊",
    "sadness": "😢",
    "surprise": "😮",
}
EMOTION_LABELS = {
    "anger": "Anger",
    "fear": "Fear",
    "joy": "Joy",
    "sadness": "Sadness",
    "surprise": "Surprise",
}

# Dependency-free fallback used when no trained model is available.
EMOTION_KEYWORDS = {
    "anger": {
        "angry", "anger", "annoyed", "furious", "hate", "hated",
        "irritated", "mad", "rage", "rude", "upset",
    },
    "fear": {
        "afraid", "anxious", "danger", "fear", "frightened", "horror",
        "nervous", "panic", "scared", "terrified", "worry", "worried",
    },
    "joy": {
        "amazing", "enjoy", "excited", "fun", "glad", "good", "happy",
        "joy", "laugh", "love", "loved", "smile", "wonderful",
    },
    "sadness": {
        "alone", "cry", "depressed", "disappointed", "grief", "lonely",
        "miss", "sad", "sorry", "tear", "unhappy",
    },
    "surprise": {
        "astonished", "unexpected", "surprise", "surprised", "shocked",
        "suddenly", "unbelievable", "wow",
    },
}


def get_models_dir() -> Path:
    """Return the repository's models directory from app/app.py."""
    return Path(__file__).resolve().parent / "models"


@st.cache_resource
def load_trained_model(model_path: str) -> Any | None:
    """Load a serialized model if one has been provided."""
    path = Path(model_path)
    if not path.is_file():
        return None
    with path.open("rb") as model_file:
        if path.suffix.lower() == ".joblib":
            return joblib.load(model_file)
        return pickle.load(model_file)


@st.cache_resource
def load_bert_encoder() -> tuple[Any, Any, Any]:
    """Load the pinned base encoder used to train the logistic regressors."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        BERT_MODEL_NAME,
        revision=BERT_MODEL_REVISION,
    )
    encoder = AutoModel.from_pretrained(
        BERT_MODEL_NAME,
        revision=BERT_MODEL_REVISION,
    )
    encoder.eval()
    return tokenizer, encoder, torch


@st.cache_resource
def load_finetuned_bert_model(model_dir: str) -> dict[str, Any]:
    """Load the local BERT encoder, linear emotion head, and thresholds."""
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer

    directory = Path(model_dir)
    config = json.loads((directory / "emotion_config.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    encoder = AutoModel.from_pretrained(directory, local_files_only=True)
    head = torch.nn.Linear(encoder.config.hidden_size, len(config["emotions"]))
    head.load_state_dict(load_file(str(directory / "head.safetensors"), device="cpu"))
    encoder.eval()
    head.eval()
    return {
        "model_type": "finetuned_bert",
        "tokenizer": tokenizer,
        "encoder": encoder,
        "head": head,
        "torch": torch,
        "emotions": config["emotions"],
        "thresholds": config["thresholds"],
        "max_length": config.get("max_length", BERT_MAX_LENGTH),
        "pooling": config.get("pooling", "mean"),
    }


@st.cache_resource
def load_pytorch_checkpoint(model_path: str) -> dict[str, Any]:
    """Load the saved RoBERTa encoder and emotion head from a .pt checkpoint."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("state"), dict):
        raise ValueError("The .pt checkpoint must contain a state dictionary.")

    base_model = checkpoint.get("model", "FacebookAI/roberta-base")
    emotions = list(EMOTIONS)
    state = checkpoint["state"]
    if tuple(state["head.weight"].shape) != (len(emotions), 768):
        raise ValueError("The .pt checkpoint has an unexpected emotion head shape.")

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    encoder = AutoModel.from_pretrained(base_model, add_pooling_layer=True)
    encoder_state = {
        key.removeprefix("bert."): value
        for key, value in state.items()
        if key.startswith("bert.")
    }
    encoder.load_state_dict(encoder_state, strict=True)

    head = torch.nn.Linear(768, len(emotions))
    head.load_state_dict({
        "weight": state["head.weight"],
        "bias": state["head.bias"],
    }, strict=True)
    encoder.eval()
    head.eval()
    return {
        "model_type": "roberta_checkpoint",
        "tokenizer": tokenizer,
        "encoder": encoder,
        "head": head,
        "torch": torch,
        "emotions": emotions,
        "thresholds": checkpoint.get("thresholds", [0.5] * len(emotions)),
        "max_length": checkpoint.get("max_length", BERT_MAX_LENGTH),
        "pooling": checkpoint.get("pooling", "mean"),
    }


def classify_with_bert_model(
    texts: list[str], model: dict[str, Any]
) -> list[list[str]]:
    """Apply the saved per-emotion classifiers to BERT text embeddings."""
    if model.get("model_type") in {"finetuned_bert", "roberta_checkpoint"}:
        tokenizer = model["tokenizer"]
        tokens = tokenizer(
            texts,
            max_length=model["max_length"],
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        with model["torch"].inference_mode():
            token_embeddings = model["encoder"](**tokens).last_hidden_state
            attention_mask = tokens["attention_mask"].unsqueeze(-1)
            if model["pooling"] == "mean":
                embeddings = (token_embeddings * attention_mask).sum(dim=1)
                embeddings = embeddings / attention_mask.sum(dim=1).clamp(min=1)
            else:
                embeddings = token_embeddings[:, 0, :]
            probabilities = model["head"](embeddings).sigmoid().cpu().numpy()
        return [
            [
                emotion
                for emotion, probability, threshold in zip(
                    model["emotions"], row, model["thresholds"]
                )
                if probability >= threshold
            ] or [model["emotions"][int(np.argmax(row))]]
            for row in probabilities
        ]

    model_emotions = model.get("emotions")
    classifiers = model.get("models")
    thresholds = model.get("thresholds")
    metadata = model.get("meta")
    pooling = metadata.get("pooling") if isinstance(metadata, dict) else None
    if (
        model_emotions != list(EMOTIONS)
        or not isinstance(classifiers, list)
        or len(classifiers) != len(EMOTIONS)
        or not isinstance(thresholds, list)
        or len(thresholds) != len(EMOTIONS)
        or pooling not in {"cls", "mean"}
        or "scaler" not in model
    ):
        raise ValueError("The saved BERT model has an unsupported format.")

    tokenizer, encoder, torch = load_bert_encoder()
    tokens = tokenizer(
        texts,
        max_length=BERT_MAX_LENGTH,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )
    with torch.inference_mode():
        token_embeddings = encoder(**tokens).last_hidden_state

    if pooling == "cls":
        embeddings = token_embeddings[:, 0, :]
    else:
        attention_mask = tokens["attention_mask"].unsqueeze(-1)
        masked_embeddings = token_embeddings * attention_mask
        embeddings = masked_embeddings.sum(dim=1) / attention_mask.sum(
            dim=1
        ).clamp(min=1)

    scaled_embeddings = model["scaler"].transform(embeddings.cpu().numpy())
    emotion_probabilities = np.column_stack(
        [
            classifier.predict_proba(scaled_embeddings)[
                :, list(classifier.classes_).index(1)
            ]
            for classifier in classifiers
        ]
    )

    predictions: list[list[str]] = []
    for probabilities in emotion_probabilities:
        positive_emotions = [
            index
            for index, (probability, threshold) in enumerate(
                zip(probabilities, thresholds)
            )
            if probability >= threshold
        ]
        if not positive_emotions:
            positive_emotions = [int(np.argmax(probabilities))]
        predictions.append([EMOTIONS[index] for index in positive_emotions])
    return predictions


def classify_with_keywords(text: str) -> str:
    """Classify text with the dependency-free fallback classifier."""
    words = set(re.findall(r"[A-Za-z]+", text.lower()))
    scores = {
        emotion: len(words.intersection(keywords))
        for emotion, keywords in EMOTION_KEYWORDS.items()
    }

    highest_score = max(scores.values())
    if highest_score == 0:
        return "joy"
    return max(EMOTIONS, key=lambda emotion: scores[emotion])


def normalize_prediction(prediction: Any) -> str:
    """Validate a model prediction against the emotions supported by the UI."""
    emotion = str(prediction).strip().lower()
    if emotion not in EMOTIONS:
        raise ValueError(
            f"Model returned {prediction!r}; expected one of {', '.join(EMOTIONS)}."
        )
    return emotion


def classify_texts(texts: list[str], model: Any | None = None) -> list[list[str]]:
    """Classify multiple texts in one model call when possible."""
    if model is None:
        return [[classify_with_keywords(text)] for text in texts]
    if isinstance(model, dict):
        return classify_with_bert_model(texts, model)
    if not hasattr(model, "predict"):
        raise TypeError("The loaded model must provide a predict() method.")
    predictions = model.predict(texts)
    if len(predictions) != len(texts):
        raise ValueError("The model must return one prediction per text.")
    normalized_predictions = []
    for prediction in predictions:
        labels = [prediction] if isinstance(prediction, str) else prediction
        normalized_labels = list(dict.fromkeys(
            normalize_prediction(label) for label in labels
        ))
        if not normalized_labels:
            raise ValueError("The model must return at least one emotion per text.")
        normalized_predictions.append(normalized_labels)
    return normalized_predictions


def load_model_by_name(name: str) -> tuple[Any | None, Path]:
    """Load one model from MODEL_OPTIONS by its display name."""
    model_path = get_models_dir() / MODEL_OPTIONS[name]
    if name == "BERT fine-tuned":
        return load_finetuned_bert_model(str(model_path)), model_path
    if name == "RoBERTa fine-tuned (.pt)":
        return load_pytorch_checkpoint(str(model_path)), model_path
    return load_trained_model(str(model_path)), model_path


def show_multi_model_results(text: str, model_names: list[str]) -> None:
    """Run the text through every selected model and show results + comparison."""
    all_predictions: dict[str, list[str]] = {}
    errors: dict[str, str] = {}

    with st.spinner("Running the selected models..."):
        for name in model_names:
            try:
                model, model_path = load_model_by_name(name)
                if model is None:
                    errors[name] = f"Model file not found: `{model_path}`"
                    continue
                all_predictions[name] = classify_texts([text], model)[0]
            except (
                AttributeError,
                EOFError,
                ImportError,
                KeyError,
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
                pickle.UnpicklingError,
            ) as error:
                errors[name] = str(error)

    st.subheader("Model results")
    for name in model_names:
        if name in errors:
            st.error(f"**{name}**: {errors[name]}")
        else:
            result = ", ".join(
                f"{EMOTION_EMOJIS[e]} {EMOTION_LABELS[e]}"
                for e in all_predictions[name]
            )
            st.success(f"**{name}**: {result}")

    if not all_predictions:
        return

    st.divider()
    st.subheader("Summary statistics")
    total_models = len(all_predictions)
    votes = Counter(
        emotion for labels in all_predictions.values() for emotion in set(labels)
    )

    overall = pd.DataFrame({
        "Emotion": [EMOTION_LABELS[e] for e in EMOTIONS],
        "Models (%)": [votes[e] / total_models * 100 for e in EMOTIONS],
    })
    st.info(
        f"Models completed successfully: {total_models}. "
        "Models that failed are excluded from the statistics."
    )
    st.markdown(
        "**Share of models** is the percentage of successful models that "
        "predicted each emotion. A model can predict multiple emotions, so "
        "the percentages may add up to more than 100%."
    )
    st.bar_chart(overall, x="Emotion", y="Models (%)")

    st.markdown(
        "**Number of models** is how many successful models predicted each "
        "emotion. It is a count, not a model confidence score."
    )
    columns = st.columns(len(EMOTIONS))
    for column, emotion in zip(columns, EMOTIONS):
        column.metric(
            f"{EMOTION_EMOJIS[emotion]} {EMOTION_LABELS[emotion]}",
            f"{votes[emotion]} of {total_models}",
            help="Number of successful models that predicted this emotion.",
        )

    st.divider()
    st.subheader("Model comparison")
    st.caption(
        "🟢 Predicted · ⚪ Not predicted. The table does not show "
        "probability or confidence."
    )
    comparison = pd.DataFrame(
        [
            {
                "Model": name,
                **{
                    EMOTION_LABELS[emotion]: (
                        "🟢" if emotion in labels else "⚪"
                    )
                    for emotion in EMOTIONS
                },
            }
            for name, labels in all_predictions.items()
        ]
    )
    st.dataframe(comparison, hide_index=True, width="stretch")


st.set_page_config(page_title="Emotion Detection", page_icon="🔍", layout="wide")
st.markdown(
    """
    <style>
    .block-container {
        max-width: 1100px;
        padding-top: 2.5rem;
        padding-bottom: 3rem;
    }
    [data-testid="stMetric"] {
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 0.75rem;
        padding: 0.85rem 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("🔍 Emotion Detection")
st.write(
    "Detect one or more emotions in text and compare predictions from "
    "different models. Models can predict multiple emotions."
)

model_names = st.multiselect(
    "Models to compare",
    list(MODEL_OPTIONS),
    default=[list(MODEL_OPTIONS)[0]],
)

tab1 = st.tabs(["✍️ Enter text"])[0]

with tab1:
    text_input = st.text_area(
        "Text to analyze",
        placeholder="For example: I am so happy to see you!",
        height=140,
    )

if st.button("Detect emotions", type="primary"):
    if not text_input.strip():
        st.warning("Enter text to analyze.")
    elif not model_names:
        st.warning("Select at least one model.")
    else:
        show_multi_model_results(text_input.strip(), model_names)
