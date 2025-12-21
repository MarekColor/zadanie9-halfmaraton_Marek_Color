import os
print("OPENAI_API_KEY:", bool(os.getenv("OPENAI_API_KEY")))

import json
import re
from io import BytesIO

import boto3
import joblib
import numpy as np
import streamlit as st

# OpenAI (nowe SDK)
from openai import OpenAI

# Langfuse
from langfuse import Langfuse


# -----------------------------
# Helpers
# -----------------------------
def hhmmss_to_seconds(s: str) -> float:
    if s is None:
        return np.nan
    s = str(s).strip()
    if not s:
        return np.nan
    parts = s.split(":")
    try:
        parts = [int(p) for p in parts]
    except ValueError:
        return np.nan

    if len(parts) == 3:
        h, m, sec = parts
        return h * 3600 + m * 60 + sec
    if len(parts) == 2:
        m, sec = parts
        return m * 60 + sec
    return np.nan


def seconds_to_hhmmss(seconds: float) -> str:
    seconds = int(round(seconds))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def parse_json_from_text(text: str) -> dict:
    """Try to find JSON object in text and parse it."""
    # najpierw spróbuj wprost
    try:
        return json.loads(text)
    except Exception:
        pass

    # spróbuj wyciągnąć {...}
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            return {}
    return {}


# -----------------------------
# DO Spaces client
# -----------------------------
def make_s3_client():
    required = ["DO_SPACES_KEY", "DO_SPACES_SECRET", "DO_SPACES_REGION", "DO_SPACES_ENDPOINT", "DO_SPACES_BUCKET"]
    missing = [v for v in required if not os.getenv(v)]
    if missing:
        raise RuntimeError(f"Missing env vars: {missing}")

    s3 = boto3.client(
        "s3",
        region_name=os.getenv("DO_SPACES_REGION"),
        endpoint_url=os.getenv("DO_SPACES_ENDPOINT"),
        aws_access_key_id=os.getenv("DO_SPACES_KEY"),
        aws_secret_access_key=os.getenv("DO_SPACES_SECRET"),
    )
    return s3, os.getenv("DO_SPACES_BUCKET")


@st.cache_resource
def load_model_from_spaces():
    s3, bucket = make_s3_client()
    key = "models/halfmarathon/latest/model.joblib"

    bio = BytesIO()
    s3.download_fileobj(bucket, key, bio)
    bio.seek(0)
    model = joblib.load(bio)
    return model


# -----------------------------
# LLM extraction
# -----------------------------
def extract_features_with_llm(user_text: str, client: OpenAI, langfuse: Langfuse) -> dict:
    prompt = f"""
Wyciągnij z tekstu dane do predykcji czasu półmaratonu. Zwróć TYLKO JSON.
Wymagane pola:
- age: liczba całkowita (wiek w latach)
- gender: "M" albo "K"
- time_5k: czas 5 km w formacie "MM:SS" albo "HH:MM:SS"

Tekst użytkownika:
{user_text}
""".strip()

    trace = langfuse.trace(name="halfmarathon_feature_extraction")

    # nowy OpenAI SDK: responses API
    resp = client.responses.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        input=prompt,
        temperature=0,
    )

    # resp.output_text powinno zawierać tekst odpowiedzi
    output_text = getattr(resp, "output_text", "") or ""
    trace.generation(
        name="extract_json",
        model=getattr(resp, "model", "unknown"),
        input=prompt,
        output=output_text,
    )

    data = parse_json_from_text(output_text)
    trace.event(name="parsed_json", payload=data)
    return data


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Halfmarathon predictor", layout="centered")
st.title("Predykcja czasu półmaratonu (Moduł 9)")

st.write("Wpisz opis w dowolnej formie (wiek, płeć, czas 5 km).")

user_text = st.text_area(
    "Opis:",
    placeholder='Np. "Mam 34 lata, mężczyzna, 5 km biegam w 19:30."',
    height=120,
)

col1, col2 = st.columns(2)
with col1:
    run = st.button("Oszacuj czas")
with col2:
    show_debug = st.checkbox("Pokaż debug", value=False)

if run:
    # 1) init clients
    if not os.getenv("OPENAI_API_KEY"):
        st.error("Brak OPENAI_API_KEY w zmiennych środowiskowych.")
        st.stop()

    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY") and os.getenv("LANGFUSE_HOST")):
        st.error("Brak konfiguracji Langfuse (LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY / LANGFUSE_HOST).")
        st.stop()

    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    langfuse = Langfuse(
        public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
        secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
        host=os.getenv("LANGFUSE_HOST"),
    )

    # 2) load model
    try:
        model = load_model_from_spaces()
    except Exception as e:
        st.error(f"Nie mogę pobrać modelu z Spaces: {e}")
        st.stop()

    # 3) LLM extraction
    data = extract_features_with_llm(user_text, client, langfuse)

    # 4) validate
    age = data.get("age")
    gender = data.get("gender")
    time_5k = data.get("time_5k")

    missing = []
    if age is None:
        missing.append("age")
    if gender not in ["M", "K"]:
        missing.append("gender")
    if time_5k is None:
        missing.append("time_5k")

    if missing:
        st.warning(f"Brakuje danych lub są niepoprawne: {missing}. Dopisz je w tekście i spróbuj ponownie.")
        if show_debug:
            st.json(data)
        st.stop()

    time_5k_sec = hhmmss_to_seconds(time_5k)
    if np.isnan(time_5k_sec):
        st.warning("Nie rozpoznaję formatu czasu 5 km. Użyj np. 19:30 albo 00:19:30.")
        if show_debug:
            st.json(data)
        st.stop()

    gender_bin = 1 if gender == "M" else 0

    # 5) predict
    X = np.array([[age, gender_bin, time_5k_sec]], dtype=float)
    pred_sec = float(model.predict(X)[0])

    st.success(f"Szacowany czas półmaratonu: **{seconds_to_hhmmss(pred_sec)}**")

    if show_debug:
        st.json(
            {
                "extracted": data,
                "features": {"age": age, "gender_bin": gender_bin, "time_5k_sec": time_5k_sec},
                "pred_sec": pred_sec,
            }
        )
