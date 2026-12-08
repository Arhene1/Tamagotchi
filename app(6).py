
import hashlib
import json
import re
import tempfile
from datetime import date

import pandas as pd
import streamlit as st

from teachable_machine import TeachableMachine

from ai_assistant import (
    ask_qwen,
    analyze_health_image,
    QwenConfigurationError
)


# =========================================================
# MEIN TAMAGOTCHI
# Streamlit + Teachable Machine + Qwen3.5
# =========================================================

st.set_page_config(
    page_title="Mein Tamagotchi",
    page_icon="🐣",
    layout="wide"
)


# =========================================================
# DESIGN
# =========================================================

st.markdown("""
<style>

.main {
    background-color: #fffaf2;
}

.stApp {
    background-color: #fffaf2;
}

h1, h2, h3 {
    color: #49365b;
}

div[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #f0dfed;
    padding: 14px;
    border-radius: 14px;
}

.pet {
    background: linear-gradient(135deg, #fce7f3, #ede9fe);
    border-radius: 22px;
    padding: 24px;
    text-align: center;
    border: 1px solid #eadcf4;
}

.pet-emoji {
    font-size: 88px;
}

.small-note {
    color: #74677d;
    font-size: 0.9rem;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# MODELLE
# =========================================================

MODEL_PATH = "keras_model.h5"
LABELS_PATH = "labels.txt"


# =========================================================
# LEBENSMITTELPUNKTE
# =========================================================

FOOD_SCORES = {

    "Müsli": 3,
    "Pasta": 1,
    "Burger und Pommes": -2,
    "Salat": 3,
    "Sandwich": 1,
    "Snacks Salzig": -2,
    "Reis": 1,
    "Katoffeln": 1,
    "Kartoffeln": 1,

}


FOOD_GROUPS = {

    "Gesund": [
        "Müsli",
        "Salat"
    ],

    "Neutral": [
        "Pasta",
        "Sandwich",
        "Reis",
        "Katoffeln",
        "Kartoffeln"
    ],

    "Ungesund": [
        "Burger und Pommes",
        "Snacks Salzig"
    ],

}


# =========================================================
# GETRÄNKEPUNKTE
# =========================================================

DRINK_SCORES = {

    "Wasser": 3,
    "Ungesüßter Tee": 2,
    "Milch": 1,
    "Fruchtsaft": 1,
    "Limonade": -2,
    "Energy-Drink": -2,

}


# =========================================================
# SPORT
# =========================================================

SPORT_POINTS_PER_15_MIN = 1

MAX_SPORT_POINTS_PER_ENTRY = 4


# =========================================================
# SPIELSTAND INITIALISIEREN
# =========================================================

def initialize_state():

    defaults = {

        "points": 0,

        "food_history": [],

        "drink_history": [],

        "sport_history": [],

        "sleep_history": [],

        "processed_images": [],

        "daily_logs": {},

        "chat_history": [],

        "tracker_analyses": [],

        "last_tracker_result": None,

        # Neuer KI-Begleiter

        "current_task": "Trinke ein Glas Wasser",

        "task_history": [],

        "completed_tasks": [],

        "ai_feedback": (
            "Hallo! Ich begleite dich durch deinen Tag."
        ),

        "ai_task_reason": (
            "Ein kleiner, einfacher Start in den Tag."
        ),

        "last_ai_error": None,

    }

    for key, value in defaults.items():

        if key not in st.session_state:

            st.session_state[key] = value


initialize_state()


# =========================================================
# TEACHABLE MACHINE
# =========================================================

@st.cache_resource
def load_tm_model():

    return TeachableMachine(

        model_path=MODEL_PATH,

        labels_file_path=LABELS_PATH

    )


def classify_food(image_file):

    model = load_tm_model()

    with tempfile.NamedTemporaryFile(
        suffix=".jpg"
    ) as temp_file:

        temp_file.write(
            image_file.getvalue()
        )

        temp_file.flush()

        result = model.classify_image(
            temp_file.name
        )

    raw_label = str(
        result["class_name"]
    )

    parts = raw_label.split(
        maxsplit=1
    )

    if len(parts) == 2 and parts[0].isdigit():

        food = parts[1]

    else:

        food = raw_label

    confidence = float(
        result["class_confidence"]
    )

    return food.strip(), confidence


# =========================================================
# LEBENSMITTELKATEGORIE
# =========================================================

def category_for_food(food):

    for category, foods in FOOD_GROUPS.items():

        if food in foods:

            return category

    return "Unbekannt"


# =========================================================
# PUNKTE HINZUFÜGEN
# =========================================================

def add_points(amount, activity, detail):

    st.session_state.points += int(amount)

    entry = {

        "Datum": date.today().strftime("%d.%m.%Y"),

        "Aktivität": activity,

        "Details": detail,

        "Punkte": int(amount),

    }

    st.session_state.daily_logs.setdefault(

        str(date.today()), []

    ).append(entry)


# =========================================================
# KI-BEGLEITER: SPIELSTAND
# =========================================================

def get_game_state():

    return {

        "Punktestand": st.session_state.points,

        "Lebensmittel": (
            st.session_state.food_history[-10:]
        ),

        "Getränke": (
            st.session_state.drink_history[-10:]
        ),

        "Sport": (
            st.session_state.sport_history[-10:]
        ),

        "Schlaf": (
            st.session_state.sleep_history[-10:]
        ),

        "Tracker-Auswertungen": (
            st.session_state.tracker_analyses[-3:]
        ),

        "Erledigte Aufgaben": (
            st.session_state.completed_tasks[-15:]
        ),

        "Bisherige Aufgaben": (
            st.session_state.task_history[-15:]
        ),

        "Aktuelle Aufgabe": (
            st.session_state.current_task
        ),

    }


# =========================================================
# KI-BEGLEITER: JSON AUSLESEN
# =========================================================

def extract_json_object(answer):

    text = str(answer).strip()

    # Entfernt gegebenenfalls Markdown-Codeblöcke

    text = re.sub(
        r"^```(?:json)?\s*",
        "",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(
        r"\s*```$",
        "",
        text
    )

    try:

        parsed = json.loads(text)

        if isinstance(parsed, dict):

            return parsed

    except json.JSONDecodeError:

        pass

    match = re.search(
        r"\{.*\}",
        text,
        flags=re.DOTALL
    )

    if not match:

        raise ValueError(
            "Die KI-Antwort enthält kein JSON-Objekt."
        )

    parsed = json.loads(
        match.group(0)
    )

    if not isinstance(parsed, dict):

        raise ValueError(
            "Die KI-Antwort hat ein unerwartetes Format."
        )

    return parsed


# =========================================================
# KI-BEGLEITER: NEUE AUFGABE ERSTELLEN
# =========================================================

def generate_next_task(activity, details):

    game_state = get_game_state()

    prompt = f"""
Du bist der freundliche, motivierende KI-Begleiter
einer Tamagotchi-App.

Der Nutzer hat gerade folgende Aktivität eingetragen:

Aktivität: {activity}

Details: {details}

Aktueller Kontext:

{json.dumps(game_state, ensure_ascii=False, default=str)}

Deine Aufgaben:

1. Reagiere kurz, konkret und freundlich.
2. Berücksichtige den bisherigen Verlauf.
3. Schlage genau EINE neue Aufgabe vor.
4. Wiederhole möglichst keine bereits erledigten
   oder kürzlich vorgeschlagenen Aufgaben.
5. Variiere zwischen Ernährung, Trinken, Bewegung,
   Haushalt, Selbstfürsorge und Erholung.
6. Passe die Schwierigkeit an den Nutzer an.
7. Überfordere den Nutzer nicht.
8. Ruhe und Pausen sind ebenfalls sinnvolle Aufgaben.
9. Stelle keine medizinischen Diagnosen.
10. Verurteile keine Lebensmittel und bestrafe den Nutzer nicht.
11. Interpretiere Tracker-Daten vorsichtig.
12. Erfinde keine Messwerte.

Antworte ausschließlich mit einem JSON-Objekt:

{{
    "reaktion": "Kurze persönliche Reaktion",
    "neue_aufgabe": "Genau eine konkrete Aufgabe",
    "begruendung": "Warum diese Aufgabe gerade passt"
}}
"""

    answer = ask_qwen(

        prompt,

        game_state,

        st.session_state.chat_history

    )

    result = extract_json_object(answer)

    feedback = str(
        result.get(
            "reaktion",
            "Gut gemacht!"
        )
    ).strip()

    next_task = str(
        result.get(
            "neue_aufgabe",
            ""
        )
    ).strip()

    reason = str(
        result.get(
            "begruendung",
            ""
        )
    ).strip()

    if not next_task:

        raise ValueError(
            "Qwen hat keine neue Aufgabe zurückgegeben."
        )

    st.session_state.ai_feedback = feedback

    st.session_state.current_task = next_task

    st.session_state.ai_task_reason = reason

    st.session_state.task_history.append(
        next_task
    )

    st.session_state.last_ai_error = None

    return feedback, next_task, reason


# =========================================================
# KI-BEGLEITER: AUF AKTIVITÄT REAGIEREN
# =========================================================

def react_to_activity(activity, details):

    try:

        with st.spinner(
            "Dein Tamagotchi reagiert ..."
        ):

            generate_next_task(
                activity,
                details
            )

    except QwenConfigurationError as error:

        st.session_state.last_ai_error = str(error)

        st.session_state.ai_feedback = (
            "Dein Eintrag wurde gespeichert! "
            "Ich kann gerade keine Verbindung zur KI herstellen."
        )

    except Exception as error:

        st.session_state.last_ai_error = str(error)

        st.session_state.ai_feedback = (
            "Dein Eintrag wurde gespeichert. "
            "Eine neue Aufgabe konnte gerade nicht erstellt werden."
        )


# =========================================================
# KI-BEGLEITER: AUFGABE ERLEDIGEN
# =========================================================

def complete_current_task():

    completed_task = st.session_state.current_task

    if not completed_task:

        return

    st.session_state.completed_tasks.append(
        completed_task
    )

    add_points(
        1,
        "KI-Aufgabe",
        completed_task
    )

    react_to_activity(
        "KI-Aufgabe erledigt",
        completed_task
    )


# =========================================================
# STIMMUNG DES TAMAGOTCHIS
# =========================================================

def pet_mood(points):

    if points >= 20:

        return (
            "🤩",
            "Überglücklich",
            "Dein Tamagotchi fühlt sich richtig fit!"
        )

    if points >= 8:

        return (
            "😊",
            "Glücklich",
            "Dein Tamagotchi freut sich über deine Aktivitäten."
        )

    if points >= 0:

        return (
            "🙂",
            "Ausgeglichen",
            "Dein Tamagotchi ist zufrieden."
        )

    if points >= -8:

        return (
            "😟",
            "Nicht ganz zufrieden",
            "Ein paar gesunde Routinen könnten helfen."
        )

    return (
        "🥺",
        "Traurig",
        "Dein Tamagotchi braucht etwas Aufmerksamkeit."
    )


# =========================================================
# HEADER
# =========================================================

st.title("🐣 Mein Tamagotchi")

st.caption(
    "Füttere deinen Charakter, bewege dich, trinke "
    "und achte auf deinen Schlaf."
)


emoji, mood, mood_text = pet_mood(
    st.session_state.points
)


# =========================================================
# CHARAKTERÜBERSICHT
# =========================================================

left, right = st.columns([1, 2])

with left:

    st.markdown(

        f"""
        <div class="pet">

            <div class="pet-emoji">{emoji}</div>

            <h2>{mood}</h2>

            <p>{mood_text}</p>

        </div>
        """,

        unsafe_allow_html=True

    )


with right:

    st.subheader("Dein aktueller Status")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "⭐ Punkte",
        st.session_state.points
    )

    c2.metric(
        "🍎 Lebensmittel",
        len(st.session_state.food_history)
    )

    c3.metric(
        "💧 Getränke",
        len(st.session_state.drink_history)
    )

    st.progress(

        min(
            max(
                (st.session_state.points + 20) / 40,
                0.0
            ),
            1.0
        )

    )

    st.caption(
        "Fortschrittsanzeige: Die Skala reicht von -20 bis +20 Punkten."
    )


# =========================================================
# KI-BEGLEITER-KARTE
# =========================================================

st.divider()

st.subheader("✨ Dein persönlicher KI-Begleiter")

st.info(
    st.session_state.ai_feedback
)

task_col, button_col = st.columns([3, 1])

with task_col:

    st.markdown(
        "**🎯 Deine nächste Aufgabe**"
    )

    st.write(
        st.session_state.current_task
    )

    if st.session_state.ai_task_reason:

        st.caption(
            st.session_state.ai_task_reason
        )

with button_col:

    st.write("")

    if st.button(
        "Aufgabe erledigt ✓",
        type="primary",
        key="complete_ai_task"
    ):

        complete_current_task()

        st.rerun()


if st.session_state.last_ai_error:

    with st.expander(
        "Technische Details zur KI-Verbindung"
    ):

        st.caption(
            st.session_state.last_ai_error
        )


# =========================================================
# HAUPTBEREICHE
# =========================================================

food_tab, drink_tab, sport_tab, sleep_tab, tracker_tab, ai_tab, history_tab = st.tabs([

    "🍎 Lebensmittel",

    "🥤 Getränke",

    "🏃 Sport",

    "🌙 Schlaf",

    "📸 Tracker-Auswertung",

    "🤖 KI-Assistent",

    "📊 Verlauf"

])


# =========================================================
# LEBENSMITTEL
# =========================================================

with food_tab:

    st.header("🍎 Lebensmittel erkennen")

    st.write(
        "Lade ein Foto hoch oder mache ein Foto. "
        "Deine Teachable-Machine-KI ordnet es einer Lebensmittelklasse zu."
    )

    uploaded_image = st.file_uploader(

        "Lebensmittelfoto auswählen",

        type=["jpg", "jpeg", "png"],

        key="food_upload"

    )

    camera_image = st.camera_input(

        "Oder ein Foto aufnehmen",

        key="food_camera"

    )

    selected_image = (

        camera_image

        if camera_image is not None

        else uploaded_image

    )

    if selected_image is not None:

        st.image(

            selected_image,

            caption="Dein Lebensmittel",

            width=280

        )

        image_hash = hashlib.sha256(
            selected_image.getvalue()
        ).hexdigest()

        if st.button(
            "🔍 Lebensmittel erkennen",
            type="primary"
        ):

            if image_hash in st.session_state.processed_images:

                st.warning(
                    "Dieses Foto wurde bereits ausgewertet. "
                    "Mache ein neues Foto oder lade ein anderes hoch."
                )

            else:

                try:

                    with st.spinner(
                        "Die KI analysiert dein Lebensmittel ..."
                    ):

                        food, confidence = classify_food(
                            selected_image
                        )

                    category = category_for_food(food)

                    points = FOOD_SCORES.get(
                        food,
                        0
                    )

                    if category == "Unbekannt":

                        st.warning(
                            f"Die Klasse '{food}' ist keiner Kategorie "
                            "zugeordnet. Es wurden keine Punkte vergeben."
                        )

                    else:

                        add_points(
                            points,
                            "Lebensmittel",
                            f"{food} – {category}"
                        )

                        st.session_state.food_history.append({

                            "Lebensmittel": food,

                            "Kategorie": category,

                            "Punkte": points,

                            "Sicherheit": confidence,

                        })

                        st.session_state.processed_images.append(
                            image_hash
                        )

                        st.success(
                            f"Erkannt: **{food}**"
                        )

                        st.info(
                            f"Kategorie: **{category}** · "
                            f"Punkte: **{points:+d}**"
                        )

                        st.caption(
                            f"Erkennungs-Sicherheit: {confidence:.1%}"
                        )

                        react_to_activity(
                            "Lebensmittel eingetragen",
                            f"{food} – {category}"
                        )

                        st.rerun()

                except FileNotFoundError:

                    st.error(
                        "Modelldateien fehlen. Lege keras_model.h5 "
                        "und labels.txt neben app.py ab."
                    )

                except Exception as error:

                    st.error(
                        f"Die Bilderkennung ist fehlgeschlagen: {error}"
                    )


    with st.expander(
        "Welche Lebensmittel gehören zu welcher Kategorie?"
    ):

        st.markdown("**🟢 Gesund · +3 Punkte**")

        st.write("Müsli, Salat")

        st.markdown("**🟡 Neutral · +1 Punkt**")

        st.write("Pasta, Sandwich, Reis, Kartoffeln")

        st.markdown("**🔴 Ungesund · -2 Punkte**")

        st.write("Burger und Pommes, Snacks Salzig")


# =========================================================
# GETRÄNKE
# =========================================================

with drink_tab:

    st.header("🥤 Getränke")

    st.write(
        "Wähle das Getränk aus, das du getrunken hast."
    )

    with st.form("drink_form"):

        drink = st.selectbox(

            "Getränk",

            list(DRINK_SCORES.keys())

        )

        drink_amount = st.selectbox(

            "Menge",

            [
                "Ein Glas",
                "Eine Tasse",
                "Eine Flasche",
                "Ein Becher"
            ]

        )

        drink_submitted = st.form_submit_button(

            "Getränk eintragen",

            type="primary"

        )

    if drink_submitted:

        points = DRINK_SCORES[drink]

        add_points(
            points,
            "Getränk",
            f"{drink} ({drink_amount})"
        )

        st.session_state.drink_history.append({

            "Getränk": drink,

            "Menge": drink_amount,

            "Punkte": points,

        })

        react_to_activity(
            "Getränk eingetragen",
            f"{drink} – {drink_amount}"
        )

        st.rerun()

    st.caption(
        "Wasser +3 · ungesüßter Tee +2 · Milch/Saft +1 · "
        "Limonade/Energy-Drink -2."
    )


# =========================================================
# SPORT
# =========================================================

with sport_tab:

    st.header("🏃 Sport und Bewegung")

    st.write(
        "Trage deine Bewegung ein. Je 15 Minuten gibt es "
        "einen Punkt, maximal 4 Punkte pro Eintrag."
    )

    with st.form("sport_form"):

        activity = st.selectbox(

            "Aktivität",

            [
                "Spazieren",
                "Laufen",
                "Radfahren",
                "Schwimmen",
                "Tanzen",
                "Fitness",
                "Teamsport",
                "Andere Bewegung"
            ]

        )

        minutes = st.number_input(

            "Dauer in Minuten",

            min_value=1,

            max_value=600,

            value=30,

            step=5

        )

        sport_submitted = st.form_submit_button(

            "Sport eintragen",

            type="primary"

        )

    if sport_submitted:

        points = min(

            int(minutes // 15) * SPORT_POINTS_PER_15_MIN,

            MAX_SPORT_POINTS_PER_ENTRY

        )

        add_points(
            points,
            "Sport",
            f"{activity} – {int(minutes)} Minuten"
        )

        st.session_state.sport_history.append({

            "Aktivität": activity,

            "Minuten": int(minutes),

            "Punkte": points,

        })

        react_to_activity(
            "Bewegung eingetragen",
            f"{activity} – {int(minutes)} Minuten"
        )

        st.rerun()


# =========================================================
# SCHLAF
# =========================================================

with sleep_tab:

    st.header("🌙 Schlaf")

    st.write(
        "Trage ein, wie lange du geschlafen hast. "
        "Die Punkte sind eine vereinfachte Spielmechanik."
    )

    with st.form("sleep_form"):

        sleep_hours = st.number_input(

            "Schlafdauer in Stunden",

            min_value=0.0,

            max_value=24.0,

            value=8.0,

            step=0.5

        )

        sleep_submitted = st.form_submit_button(

            "Schlaf eintragen",

            type="primary"

        )

    if sleep_submitted:

        if 7 <= sleep_hours <= 9:

            points = 3

            message = "Gute Erholung!"

        elif 6 <= sleep_hours < 7 or 9 < sleep_hours <= 10:

            points = 1

            message = "Ein bisschen Erholung."

        else:

            points = -1

            message = "Dein Tamagotchi hätte gerne mehr Erholung."

        add_points(
            points,
            "Schlaf",
            f"{sleep_hours:g} Stunden"
        )

        st.session_state.sleep_history.append({

            "Stunden": sleep_hours,

            "Punkte": points,

        })

        st.success(
            f"{message} {points:+d} Punkte"
        )

        react_to_activity(
            "Schlaf eingetragen",
            f"{sleep_hours:g} Stunden"
        )

        st.rerun()


# =========================================================
# TRACKER-AUSWERTUNG MIT QWEN
# =========================================================

with tracker_tab:

    st.header("📸 Gesundheits- und Fitness-Tracker")

    st.write(
        "Lade einen Screenshot aus Apple Health, Garmin, "
        "Fitbit oder Samsung Health hoch."
    )

    st.warning(
        "Gesundheitsdaten sind sensibel. Das hochgeladene Bild "
        "wird zur Analyse an Alibaba Cloud Model Studio übertragen. "
        "Entferne vorher Namen und andere persönliche Angaben. "
        "Die Analyse ist keine medizinische Bewertung."
    )

    tracker_image = st.file_uploader(

        "Tracker-Screenshot auswählen",

        type=["png", "jpg", "jpeg", "webp"],

        key="tracker_upload"

    )

    if tracker_image is not None:

        st.image(

            tracker_image,

            caption="Dein Tracker-Screenshot",

            width=420

        )

        if st.button(
            "🔍 Tracker-Daten analysieren",
            type="primary"
        ):

            try:

                with st.spinner(
                    "Qwen analysiert deine Gesundheitsdaten ..."
                ):

                    result = analyze_health_image(
                        tracker_image
                    )

                st.session_state.last_tracker_result = result

                st.session_state.tracker_analyses.append({

                    "Datum": date.today().strftime("%d.%m.%Y"),

                    "Auswertung": result

                })

                react_to_activity(
                    "Tracker-Auswertung abgeschlossen",
                    result
                )

                st.rerun()

            except QwenConfigurationError as error:

                st.error(str(error))

            except Exception as error:

                st.error(
                    f"Die Analyse ist fehlgeschlagen: {error}"
                )

    if st.session_state.last_tracker_result:

        st.divider()

        st.subheader("Deine Auswertung")

        st.markdown(
            st.session_state.last_tracker_result
        )

        st.info(
            "Bitte prüfe alle erkannten Zahlen und Einheiten "
            "anhand des Original-Screenshots. "
            "Die Werte werden nicht automatisch als medizinisch "
            "verlässliche Messwerte übernommen."
        )


# =========================================================
# KI-ASSISTENT
# =========================================================

with ai_tab:

    st.header("🤖 Dein KI-Assistent")

    st.write(
        "Stelle Fragen zu Ernährung, Fitness, Schlaf und "
        "deinem aktuellen Spielstand."
    )

    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):

            st.markdown(
                message["content"]
            )

    prompt = st.chat_input(
        "Was möchtest du wissen?",
        key="qwen_chat_input"
    )

    if prompt:

        game_state = get_game_state()

        try:

            with st.spinner(
                "Qwen denkt nach ..."
            ):

                answer = ask_qwen(

                    prompt,

                    game_state,

                    st.session_state.chat_history

                )

            st.session_state.chat_history.append({

                "role": "user",

                "content": prompt

            })

            st.session_state.chat_history.append({

                "role": "assistant",

                "content": answer

            })

        except QwenConfigurationError as error:

            st.error(str(error))

        except Exception as error:

            st.error(
                f"Die Verbindung zu Qwen ist fehlgeschlagen: {error}"
            )

        st.rerun()

    if st.session_state.chat_history:

        if st.button("Chatverlauf löschen"):

            st.session_state.chat_history = []

            st.rerun()


# =========================================================
# VERLAUF
# =========================================================

with history_tab:

    st.header("📊 Dein Verlauf")

    all_entries = []

    for day_entries in st.session_state.daily_logs.values():

        all_entries.extend(day_entries)

    if all_entries:

        history_df = pd.DataFrame(all_entries)

        st.dataframe(

            history_df,

            use_container_width=True,

            hide_index=True

        )

        st.download_button(

            "Verlauf als CSV herunterladen",

            data=history_df.to_csv(
                index=False
            ).encode("utf-8-sig"),

            file_name="tamagotchi_verlauf.csv",

            mime="text/csv"

        )

    else:

        st.info(
            "Noch keine Aktivitäten eingetragen. "
            "Starte in den Bereichen Lebensmittel, Getränke, Sport oder Schlaf."
        )

    if st.session_state.completed_tasks:

        st.subheader("✅ Erledigte KI-Aufgaben")

        for task in reversed(
            st.session_state.completed_tasks[-10:]
        ):

            st.write(f"• {task}")

    if st.button(
        "Punktestand und Verlauf zurücksetzen"
    ):

        reset_values = {

            "points": 0,

            "food_history": [],

            "drink_history": [],

            "sport_history": [],

            "sleep_history": [],

            "processed_images": [],

            "daily_logs": {},

            "tracker_analyses": [],

            "last_tracker_result": None,

            "chat_history": [],

            "current_task": "Trinke ein Glas Wasser",

            "task_history": [],

            "completed_tasks": [],

            "ai_feedback": (
                "Hallo! Ich begleite dich durch deinen Tag."
            ),

            "ai_task_reason": (
                "Ein kleiner, einfacher Start in den Tag."
            ),

            "last_ai_error": None,

        }

        for key, value in reset_values.items():

            st.session_state[key] = value

        st.rerun()


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.markdown(

    """
    <p class='small-note'>

    Hinweis: Die Punkte sind eine spielerische Vereinfachung
    und keine medizinische oder ernährungswissenschaftliche Bewertung.

    Qwen-Auswertungen können Fehler enthalten und müssen geprüft werden.

    Der aktuelle Spielstand wird in der Streamlit-Session gespeichert
    und kann bei einem Neustart verloren gehen.

    </p>
    """,

    unsafe_allow_html=True

)

import streamlit as st
import traceback
from ai_assistant import ask_gemini

st.divider()
st.header("🔧 Gemini Diagnose")

st.write("Der Diagnosebereich wurde geladen.")

if st.button("Gemini-Verbindung jetzt prüfen", key="gemini_diagnose"):
    st.info("1. Der Button wurde angeklickt.")

    try:
        st.info("2. Gemini-Anfrage wird gestartet...")

        antwort = ask_gemini(
            "Antworte ausschließlich mit: Hallo! Gemini funktioniert."
        )

        st.success("3. Gemini hat geantwortet!")
        st.write(antwort)

    except Exception as e:
        st.error("3. Gemini-Anfrage fehlgeschlagen.")
        st.code(traceback.format_exc())

st.divider()
st.header("🔧 GEMINI TEST")

st.success("Der Diagnosebereich wurde geladen!")

if st.button("TESTBUTTON"):
    st.success("Der Button funktioniert!")
