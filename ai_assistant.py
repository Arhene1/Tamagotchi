
import os
import json
from io import BytesIO

import streamlit as st
from google import genai
from google.genai import types


# -----------------------------------------
# GEMINI KONFIGURATION
# -----------------------------------------

DEFAULT_MODEL = "gemini-3.8-flash"


class GeminiConfigurationError(Exception):
    """Fehler bei der Gemini-Konfiguration."""
    pass


# Kompatibilität mit deiner bisherigen app.py
QwenConfigurationError = GeminiConfigurationError


def get_secret(name, default=None):
    """Liest einen Wert aus Streamlit Secrets oder Umgebungsvariablen."""
    try:
        value = st.secrets.get(name)
        if value:
            return value
    except Exception:
        pass

    return os.getenv(name, default)


def get_gemini_client():
    """Erstellt die Verbindung zur Gemini API."""

    api_key = get_secret("GEMINI_API_KEY")

    if not api_key:
        raise GeminiConfigurationError(
            "GEMINI_API_KEY fehlt. "
            "Bitte trage deinen Schlüssel in Streamlit Secrets ein."
        )

    try:
        return genai.Client(api_key=api_key)
    except Exception as error:
        raise GeminiConfigurationError(
            f"Gemini-Verbindung konnte nicht eingerichtet werden: {error}"
        )


def get_model():
    return get_secret("GEMINI_MODEL", DEFAULT_MODEL)


# -----------------------------------------
# SPIELSTAND UND CHATVERLAUF
# -----------------------------------------

def build_context(game_state=None, chat_history=None):
    """Bereitet den Spielstand und Chatverlauf für Gemini auf."""

    context = {
        "spielstand": game_state or {},
        "chatverlauf": chat_history or []
    }

    return json.dumps(
        context,
        ensure_ascii=False,
        default=str
    )


# -----------------------------------------
# ALLGEMEINE GEMINI ANFRAGE
# -----------------------------------------

def ask_gemini(prompt, game_state=None, chat_history=None):
    """Sendet eine Textanfrage an Gemini."""

    client = get_gemini_client()

    context = build_context(game_state, chat_history)

    full_prompt = f"""
Du bist der freundliche, motivierende KI-Begleiter
eines digitalen Tamagotchis namens Mein Tamagotchi.

Deine Aufgaben:
- Sprich freundlich, verständlich und motivierend.
- Antworte auf Deutsch und verwende keine Emojis.
- Berücksichtige den Spielstand und bisherige Aktivitäten.
- Gib realistische und kleine Alltagstipps.
- Sei nicht belehrend.
- Vermeide medizinische Diagnosen.
- Ermutige den Nutzer zu gesunden Gewohnheiten.

SPIELSTAND UND CHATVERLAUF:
{context}

AKTUELLE ANFRAGE:
{prompt}
"""

    try:
        response = client.models.generate_content(
            model=get_model(),
            contents=full_prompt
        )

        answer = response.text

        if not answer:
            raise RuntimeError("Gemini hat keine Textantwort zurückgegeben.")

        return answer.strip()

    except GeminiConfigurationError:
        raise
    except Exception as error:
        raise RuntimeError(
            f"Fehler bei der Gemini-Anfrage: {error}"
        ) from error


# -----------------------------------------
# KOMPATIBILITÄT MIT DEINER ALTEN APP
# -----------------------------------------

def ask_qwen(prompt, game_state=None, chat_history=None):
    """
    Alter Funktionsname für deine bestehende app.py.
    Im Hintergrund wird jetzt Gemini verwendet.
    """

    return ask_gemini(
        prompt=prompt,
        game_state=game_state,
        chat_history=chat_history
    )


# -----------------------------------------
# BILDER ANALYSIEREN
# -----------------------------------------

def analyze_health_image(
    image,
    prompt="Analysiere dieses Bild im Zusammenhang mit meinem Gesundheitstracker.",
    game_state=None
):
    """
    Analysiert ein Bild mit Gemini.

    Unterstützt:
    - Streamlit UploadedFile
    - Bilddaten als Bytes
    - PIL-Bilder
    """

    client = get_gemini_client()

    try:
        # Bilddaten aus Streamlit UploadedFile lesen
        if hasattr(image, "getvalue"):
            image_bytes = image.getvalue()

        # Bereits vorhandene Bilddaten
        elif isinstance(image, bytes):
            image_bytes = image

        # PIL-Bild
        elif hasattr(image, "save"):
            buffer = BytesIO()
            image.save(buffer, format="PNG")
            image_bytes = buffer.getvalue()

        else:
            raise ValueError(
                "Das Bildformat wird nicht unterstützt."
            )

        if not image_bytes:
            raise ValueError("Das Bild ist leer.")

        context = build_context(game_state, [])

        image_prompt = f"""
Du bist der freundliche KI-Gesundheitsbegleiter
meines Tamagotchis.

Analysiere das hochgeladene Bild anhand der folgenden Anfrage.

Wichtig:
- Antworte auf Deutsch und verwende keine Emojis.
- Beschreibe nur, was tatsächlich erkennbar ist.
- Gib freundliche und praktische Hinweise.
- Stelle keine medizinischen Diagnosen.
- Wenn Informationen fehlen, sage das offen.
- Sei motivierend und verständlich.

SPIELSTAND:
{context}

ANFRAGE:
{prompt}
"""

        image_part = types.Part.from_bytes(
            data=image_bytes,
            mime_type="image/jpeg"
        )

        response = client.models.generate_content(
            model=get_model(),
            contents=[
                image_prompt,
                image_part
            ]
        )

        if not response.text:
            raise RuntimeError("Gemini hat keine Bildanalyse zurückgegeben.")

        return response.text.strip()

    except GeminiConfigurationError:
        raise
    except Exception as error:
        raise RuntimeError(
            f"Fehler bei der Bildanalyse: {error}"
        ) from error
