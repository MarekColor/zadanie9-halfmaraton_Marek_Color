import os
import json
import re
from io import BytesIO

import boto3
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

# OpenAI (nowe SDK)
from openai import OpenAI

# Langfuse (opcjonalnie)
from langfuse import Langfuse

load_dotenv()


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
    seconds = int(round(float(seconds)))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def parse_json_from_text(text: str) -> dict:
    """Try to find JSON object in text and parse it."""
    # 1) spróbuj bezpośrednio
    try:
        return json.loads(text)
    except Exception:
        pass

    # 2) spróbuj wyciągnąć pierwsze {...}
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            return {}
    return {}


def normalize_llm_output(data: dict) -> dict:
    """
    Normalizuje różne możliwe klucze (PL/EN) do wymaganych:
    age (int), gender ("M"/"K"), time_5k (str "MM:SS" lub "HH:MM:SS")
    """
    if not isinstance(data, dict):
        return {"age": None, "gender": None, "time_5k": None}

    age = data.get("age", data.get("wiek"))
    gender = data.get("gender", data.get("plec", data.get("Płeć", data.get("Plec"))))
    time_5k = data.get("time_5k", data.get("czas_5k", data.get("czas_5km", data.get("time5k"))))

    # age -> int jeśli się da
    try:
        age = int(age) if age is not None else None
    except Exception:
        age = None

    # gender -> "M"/"K"
    if isinstance(gender, str):
        g = gender.strip().upper()
        if g in ("M", "K"):
            gender = g
        elif "MEZ" in g or "MĘŻ" in g or "MAN" in g or "MALE" in g:
            gender = "M"
        elif "KOB" in g or "WOM" in g or "FEM" in g:
            gender = "K"
        else:
            gender = None
    else:
        gender = None

    # time_5k -> string
    time_5k = str(time_5k).strip() if time_5k is not None else None

    return {"age": age, "gender": gender, "time_5k": time_5k}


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
    """Pobiera model z DigitalOcean Spaces."""
    s3, bucket = make_s3_client()
    key = "models/halfmarathon/latest/model.joblib"

    bio = BytesIO()
    s3.download_fileobj(bucket, key, bio)
    bio.seek(0)
    return joblib.load(bio)


# -----------------------------
# LLM extraction
# -----------------------------
def extract_features_with_llm(user_text: str, client: OpenAI, langfuse=None) -> dict:
    prompt = f"""
Wyciągnij z tekstu dane do predykcji czasu półmaratonu. Zwróć TYLKO JSON.
Wymagane pola:
- age: liczba całkowita (wiek w latach)
- gender: "M" albo "K"
- time_5k: czas 5 km w formacie "MM:SS" albo "HH:MM:SS"

Tekst użytkownika:
{user_text}
""".strip()

    resp = client.responses.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        input=prompt,
        temperature=0,
    )

    output_text = getattr(resp, "output_text", "") or ""

    # Langfuse (opcjonalnie, best-effort)
    if langfuse is not None:
        try:
            if hasattr(langfuse, "generation"):
                langfuse.generation(
                    name="halfmarathon_feature_extraction",
                    model=getattr(resp, "model", "unknown"),
                    input=prompt,
                    output=output_text,
                )
        except Exception as e:
            print("Langfuse logging skipped:", e)

    raw = parse_json_from_text(output_text)
    normalized = normalize_llm_output(raw)

    return {
        "age": normalized.get("age"),
        "gender": normalized.get("gender"),
        "time_5k": normalized.get("time_5k"),
        "_raw_llm": raw,
    }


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
    # 1) OpenAI
    if not os.getenv("OPENAI_API_KEY"):
        st.error("Brak OPENAI_API_KEY w zmiennych środowiskowych.")
        st.stop()
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    # 2) Langfuse (opcjonalny)
    langfuse = None
    if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY") and os.getenv("LANGFUSE_HOST"):
        try:
            langfuse = Langfuse(
                public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
                secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
                host=os.getenv("LANGFUSE_HOST"),
            )
        except Exception as e:
            print("Langfuse init skipped:", e)
            langfuse = None

    # 3) Model z Spaces
    try:
        model = load_model_from_spaces()
    except Exception as e:
        st.error(f"Nie mogę pobrać modelu z Spaces: {e}")
        st.stop()

    # 4) LLM -> cechy
    data = extract_features_with_llm(user_text, client, langfuse)

    age = data.get("age")
    gender = data.get("gender")
    time_5k = data.get("time_5k")

    missing = []
    if age is None:
        missing.append("age")
    if gender not in ("M", "K"):
        missing.append("gender")
    if not time_5k:
        missing.append("time_5k")

    if missing:
        st.warning(f"Brakuje danych lub są niepoprawne: {missing}. Dopisz je w tekście i spróbuj ponownie.")
        if show_debug:
            st.json(
                {
                    "extracted_normalized": {"age": age, "gender": gender, "time_5k": time_5k},
                    "raw_llm": data.get("_raw_llm"),
                }
            )
        st.stop()

    time_5k_sec = hhmmss_to_seconds(time_5k)
    if np.isnan(time_5k_sec):
        st.warning("Nie rozpoznaję formatu czasu 5 km. Użyj np. 19:30 albo 00:19:30.")
        if show_debug:
            st.json(
                {
                    "extracted_normalized": {"age": age, "gender": gender, "time_5k": time_5k},
                    "raw_llm": data.get("_raw_llm"),
                }
            )
        st.stop()

    gender_bin = 1 if gender == "M" else 0

    # 5) Predict — DataFrame (eliminuje warning o nazwach cech)
    if hasattr(model, "feature_names_in_"):
        X = pd.DataFrame([[age, gender_bin, time_5k_sec]], columns=list(model.feature_names_in_))
    else:
        X = pd.DataFrame([{"age": age, "gender_bin": gender_bin, "time_5k_sec": time_5k_sec}])

    pred_sec = float(model.predict(X)[0])

    st.success(f"Szacowany czas półmaratonu: **{seconds_to_hhmmss(pred_sec)}**")

    if show_debug:
        st.json(
            {
                "extracted_normalized": {"age": age, "gender": gender, "time_5k": time_5k},
                "raw_llm": data.get("_raw_llm"),
                "features": {"age": age, "gender_bin": gender_bin, "time_5k_sec": time_5k_sec},
                "pred_sec": pred_sec,
            }
        )
