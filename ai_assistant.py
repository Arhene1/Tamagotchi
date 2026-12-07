
import base64
import mimetypes

import streamlit as st
from openai import OpenAI


class QwenConfigurationError(Exception):
    pass


def get_client():
    """Stellt die Verbindung zu Alibaba Cloud Model Studio her."""

    required = ["DASHSCOPE_API_KEY", "WORKSPACE_ID"]

    missing = [
        key for key in required
        if not st.secrets.get(key)
    ]

    if missing:
        raise QwenConfigurationError(
            "Qwen ist nicht eingerichtet. Bitte ergänze "
            + ", ".join(missing)
            + " in .streamlit/secrets.toml."
        )

    workspace = st.secrets["WORKSPACE_ID"]
    api_key = st.secrets["DASHSCOPE_API_KEY"]

    region = st.secrets.get(
        "REGION",
        "ap-southeast-1"
    )

    base_url = (
        f"https://{workspace}.{region}.maas.aliyuncs.com/"
        "compatible-mode/v1"
    )

    return OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=90.0
    )


def get_model():
    return st.secrets.get(
        "QWEN_MODEL",
        "qwen3.5-plus"
    )


def ask_qwen(user_message, game_state, previous_messages=None):
    """Beantwortet Fragen unter Berücksichtigung des Spielstands."""

    client = get_client()

    system_prompt = f"""
    Du bist der freundliche deutschsprachige
    KI-Assistent der App Mein Tamagotchi.

    Du hilfst bei folgenden Themen:

    - Ernährung
    - Fitness und Bewegung
    - Schlaf
    - Haushalt
    - Selfcare
    - Motivation und Routinen

    Berücksichtige diesen aktuellen Spielstand:

    {game_state}

    Regeln:

    1. Antworte freundlich und verständlich.
    2. Beziehe dich auf die tatsächlichen Nutzereingaben.
    3. Erfinde keine Aktivitäten oder Messwerte.
    4. Gib praktische und individuelle Vorschläge.
    5. Verurteile den Nutzer nicht.
    6. Stelle keine medizinischen Diagnosen.
    7. Die Spielpunkte sind keine medizinische Bewertung.
    8. Bei fehlenden Informationen frage nach.
    """

    messages = [
        {
            "role": "system",
            "content": system_prompt
        }
    ]

    # Die letzten Nachrichten als Gesprächskontext übernehmen.
    for message in (previous_messages or [])[-12:]:

        if message.get("role") in ("user", "assistant"):

            messages.append({
                "role": message["role"],
                "content": message["content"]
            })

    messages.append({
        "role": "user",
        "content": user_message
    })

    response = client.chat.completions.create(
        model=get_model(),
        messages=messages,
        temperature=0.5,
        max_tokens=700
    )

    return (
        response.choices[0].message.content
        or "Ich konnte gerade keine Antwort erstellen."
    )


def analyze_health_image(uploaded_file):
    """
    Analysiert Screenshots von Gesundheits- und Fitness-Trackern.

    Unterstützte Formate:
    PNG, JPG und WEBP
    """

    client = get_client()

    image_bytes = uploaded_file.getvalue()

    mime_type = (
        uploaded_file.type
        or mimetypes.guess_type(uploaded_file.name)[0]
        or "image/png"
    )

    allowed_types = [
        "image/png",
        "image/jpeg",
        "image/webp"
    ]

    if mime_type not in allowed_types:
        raise ValueError(
            "Bitte lade ein PNG-, JPG- oder WEBP-Bild hoch."
        )

    # Schutz vor sehr großen Uploads.
    if len(image_bytes) > 12 * 1024 * 1024:
        raise ValueError(
            "Das Bild ist größer als 12 MB. "
            "Bitte verkleinere es."
        )

    encoded_image = base64.b64encode(
        image_bytes
    ).decode("ascii")

    image_url = (
        f"data:{mime_type};base64,{encoded_image}"
    )

    response = client.chat.completions.create(

        model=get_model(),

        messages=[

            {
                "role": "system",

                "content": """
                Du bist ein Assistent für eine
                Fitness- und Lifestyle-App.

                Analysiere Screenshots von:

                - Apple Health
                - Garmin
                - Fitbit
                - Samsung Health
                - Anderen Fitness-Trackern

                Erkenne, soweit sichtbar:

                - Schritte
                - Schlafdauer
                - Schlafphasen
                - Trainingsdauer
                - Herzfrequenz
                - Aktive Kalorien
                - Zurückgelegte Strecke
                - Weitere Aktivitätsdaten

                WICHTIGE REGELN:

                1. Erfinde keine Messwerte.
                2. Übernimm nur tatsächlich lesbare Werte.
                3. Nenne immer die Einheit.
                4. Nenne den Zeitraum, sofern sichtbar.
                5. Kennzeichne unsichere Werte.
                6. Unterscheide Messwerte und Schätzungen.
                7. Stelle keine medizinischen Diagnosen.
                8. Gib keine medizinischen Empfehlungen
                   auf Basis einzelner Messwerte.

                Antworte übersichtlich auf Deutsch.
                """

            },

            {
                "role": "user",

                "content": [

                    {
                        "type": "text",

                        "text": """
                        Werte diesen Tracker-Screenshot aus.

                        Erstelle eine übersichtliche Liste
                        mit allen erkennbaren Werten.

                        Gib anschließend eine kurze,
                        verständliche Zusammenfassung.

                        Wenn Zahlen nicht lesbar sind,
                        schreibe ausdrücklich:
                        Nicht sicher erkennbar.
                        """
                    },

                    {
                        "type": "image_url",

                        "image_url": {
                            "url": image_url
                        }
                    }

                ]
            }

        ],

        temperature=0.1,
        max_tokens=1000

    )

    return (
        response.choices[0].message.content
        or "Es konnte keine Auswertung erstellt werden."
    )
