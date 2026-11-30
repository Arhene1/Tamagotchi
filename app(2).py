import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
import tensorflow as tf

class CompatibleDepthwiseConv2D(tf.keras.layers.DepthwiseConv2D):
    @classmethod
    def from_config(cls, config):
        config.pop("groups", None)
        return cls(**config)


@st.cache_resource
def load_tm_model():
    return tf.keras.models.load_model(
        "keras_model.h5",
        custom_objects={
            "DepthwiseConv2D": CompatibleDepthwiseConv2D
        },
        compile=False
    )

# ---------------------------------------------------------
# TAMAGOTCHI APP – Streamlit + Teachable Machine (Keras)
# ---------------------------------------------------------

st.set_page_config(
    page_title="Mein Tamagotchi",
    page_icon="🐣",
    layout="wide"
)

# ---------- Design ----------
st.markdown("""
<style>
    .main { background-color: #fffaf2; }
    .stApp { background-color: #fffaf2; }
    h1, h2, h3 { color: #49365b; }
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
    .pet-emoji { font-size: 88px; }
    .small-note { color: #74677d; font-size: 0.9rem; }
</style>
""", unsafe_allow_html=True)

# ---------- Teachable Machine model ----------
MODEL_PATH = "keras_model.h5"
LABELS_PATH = "labels.txt"

FOOD_SCORES = {
    "Müsli": 3,
    "Pasta": 1,
    "Burger und Pommes": -2,
    "Salat": 3,
    "Sandwich": 1,
    "Snacks Salzig": -2,
    "Reis": 1,
    "Katoffeln": 1,
    "Kartoffeln": 1,  # optional, falls du den Klassennamen später korrigierst
}

FOOD_GROUPS = {
    "Gesund": ["Müsli", "Salat"],
    "Neutral": ["Pasta", "Sandwich", "Reis", "Katoffeln", "Kartoffeln"],
    "Ungesund": ["Burger und Pommes", "Snacks Salzig"],
}

DRINK_SCORES = {
    "Wasser": 3,
    "Ungesüßter Tee": 2,
    "Milch": 1,
    "Fruchtsaft": 1,
    "Limonade": -2,
    "Energy-Drink": -2,
}

SPORT_POINTS_PER_15_MIN = 1
MAX_SPORT_POINTS_PER_ENTRY = 4

def initialize_state():
    defaults = {
        "points": 0,
        "food_history": [],
        "drink_history": [],
        "sport_history": [],
        "sleep_history": [],
        "processed_images": [],
        "daily_logs": {},
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

initialize_state()

# ---------- Model loading ----------
@st.cache_resource
def load_tm_model():
    # Teachable-Machine-H5-Modelle sind mit Keras 2.x am zuverlässigsten
    # ladbar. Die passende TensorFlow-/Python-Version wird in den
    # requirements.txt- und runtime.txt-Dateien festgelegt.
    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    with open(LABELS_PATH, "r", encoding="utf-8") as file:
        labels = []
        for line in file:
            parts = line.strip().split(" ", 1)
            if len(parts) == 2:
                labels.append(parts[1])
            elif parts:
                labels.append(parts[0])

    return model, labels

def classify_food(image_file):
    model, labels = load_tm_model()

    image = Image.open(image_file).convert("RGB")
    image = image.resize((224, 224))
    image_array = np.asarray(image, dtype=np.float32)
    image_array = (image_array / 127.5) - 1
    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(image_array, verbose=0)[0]
    best_index = int(np.argmax(predictions))
    confidence = float(predictions[best_index])

    if best_index >= len(labels):
        raise ValueError("Die Anzahl der Modell-Ausgaben passt nicht zu labels.txt.")

    return labels[best_index], confidence

def category_for_food(food):
    for category, foods in FOOD_GROUPS.items():
        if food in foods:
            return category
    return "Unbekannt"

def add_points(amount, activity, detail):
    st.session_state.points += int(amount)
    entry = {
        "Datum": date.today().strftime("%d.%m.%Y"),
        "Aktivität": activity,
        "Details": detail,
        "Punkte": int(amount),
    }
    st.session_state.daily_logs.setdefault(str(date.today()), []).append(entry)

def pet_mood(points):
    if points >= 20:
        return "🤩", "Überglücklich", "Dein Tamagotchi fühlt sich richtig fit!"
    if points >= 8:
        return "😊", "Glücklich", "Dein Tamagotchi freut sich über deine Aktivitäten."
    if points >= 0:
        return "🙂", "Ausgeglichen", "Dein Tamagotchi ist zufrieden."
    if points >= -8:
        return "😟", "Nicht ganz zufrieden", "Ein paar gesunde Routinen könnten helfen."
    return "🥺", "Traurig", "Dein Tamagotchi braucht etwas Aufmerksamkeit."

# ---------- Header ----------
st.title("🐣 Mein Tamagotchi")
st.caption("Füttere deinen Charakter, bewege dich, trinke und achte auf deinen Schlaf.")

emoji, mood, mood_text = pet_mood(st.session_state.points)

# ---------- Character overview ----------
left, right = st.columns([1, 2])
with left:
    st.markdown(
        f"""<div class="pet">
        <div class="pet-emoji">{emoji}</div>
        <h2>{mood}</h2>
        <p>{mood_text}</p>
        </div>""",
        unsafe_allow_html=True
    )
with right:
    st.subheader("Dein aktueller Status")
    c1, c2, c3 = st.columns(3)
    c1.metric("⭐ Punkte", st.session_state.points)
    c2.metric("🍎 Lebensmittel", len(st.session_state.food_history))
    c3.metric("💧 Getränke", len(st.session_state.drink_history))
    st.progress(min(max((st.session_state.points + 20) / 40, 0.0), 1.0))
    st.caption("Fortschrittsanzeige: Die Skala reicht von -20 bis +20 Punkten.")

st.divider()

# ---------- Main sections ----------
food_tab, drink_tab, sport_tab, sleep_tab, history_tab = st.tabs([
    "🍎 Lebensmittel", "🥤 Getränke", "🏃 Sport", "🌙 Schlaf", "📊 Verlauf"
])

# FOOD
with food_tab:
    st.header("🍎 Lebensmittel erkennen")
    st.write("Lade ein Foto hoch oder mache ein Foto. Deine Teachable-Machine-KI ordnet es einer Lebensmittelklasse zu.")

    uploaded_image = st.file_uploader(
        "Lebensmittelfoto auswählen",
        type=["jpg", "jpeg", "png"],
        key="food_upload"
    )
    camera_image = st.camera_input("Oder ein Foto aufnehmen", key="food_camera")

    selected_image = camera_image if camera_image is not None else uploaded_image

    if selected_image is not None:
        st.image(selected_image, caption="Dein Lebensmittel", width=280)
        image_bytes = selected_image.getvalue()
        image_hash = hashlib.sha256(image_bytes).hexdigest()

        if st.button("🔍 Lebensmittel erkennen", type="primary"):
            if image_hash in st.session_state.processed_images:
                st.warning("Dieses Foto wurde bereits ausgewertet. Mache ein neues Foto oder lade ein anderes hoch.")
            else:
                try:
                    with st.spinner("Die KI analysiert dein Lebensmittel ..."):
                        food, confidence = classify_food(selected_image)

                    category = category_for_food(food)
                    points = FOOD_SCORES.get(food, 0)

                    if category == "Unbekannt":
                        st.warning(f"Die Klasse '{food}' ist keiner Kategorie zugeordnet. Es wurden keine Punkte vergeben.")
                    else:
                        add_points(points, "Lebensmittel", f"{food} – {category}")
                        st.session_state.food_history.append({
                            "Lebensmittel": food,
                            "Kategorie": category,
                            "Punkte": points,
                            "Sicherheit": confidence,
                        })
                        st.session_state.processed_images.append(image_hash)

                        st.success(f"Erkannt: **{food}**")
                        st.info(f"Kategorie: **{category}** · Punkte: **{points:+d}**")
                        st.caption(f"Erkennungs-Sicherheit: {confidence:.1%}")
                        st.rerun()

                except FileNotFoundError:
                    st.error("Modelldateien fehlen. Lege keras_model.h5 und labels.txt neben app.py ab.")
                except Exception as error:
                    st.error(f"Die Bilderkennung ist fehlgeschlagen: {error}")

    with st.expander("Welche Lebensmittel gehören zu welcher Kategorie?"):
        st.markdown("**🟢 Gesund · +3 Punkte**")
        st.write("Müsli, Salat")
        st.markdown("**🟡 Neutral · +1 Punkt**")
        st.write("Pasta, Sandwich, Reis, Katoffeln")
        st.markdown("**🔴 Ungesund · -2 Punkte**")
        st.write("Burger und Pommes, Snacks Salzig")

# DRINKS
with drink_tab:
    st.header("🥤 Getränke")
    st.write("Wähle das Getränk aus, das du getrunken hast.")
    with st.form("drink_form"):
        drink = st.selectbox("Getränk", list(DRINK_SCORES.keys()))
        drink_amount = st.selectbox("Menge", ["Ein Glas", "Eine Tasse", "Eine Flasche", "Ein Becher"])
        drink_submitted = st.form_submit_button("Getränk eintragen", type="primary")

    if drink_submitted:
        points = DRINK_SCORES[drink]
        add_points(points, "Getränk", f"{drink} ({drink_amount})")
        st.session_state.drink_history.append({
            "Getränk": drink,
            "Menge": drink_amount,
            "Punkte": points,
        })
        st.success(f"{drink} eingetragen: {points:+d} Punkte")
        st.rerun()

    st.caption("Spielregeln: Wasser +3 · ungesüßter Tee +2 · Milch/Saft +1 · Limonade/Energy-Drink -2.")

# SPORT
with sport_tab:
    st.header("🏃 Sport und Bewegung")
    st.write("Trage deine Bewegung ein. Je 15 Minuten gibt es einen Punkt, maximal 4 Punkte pro Eintrag.")
    with st.form("sport_form"):
        activity = st.selectbox(
            "Aktivität",
            ["Spazieren", "Laufen", "Radfahren", "Schwimmen", "Tanzen", "Fitness", "Teamsport", "Andere Bewegung"]
        )
        minutes = st.number_input("Dauer in Minuten", min_value=1, max_value=600, value=30, step=5)
        sport_submitted = st.form_submit_button("Sport eintragen", type="primary")

    if sport_submitted:
        points = min(int(minutes // 15) * SPORT_POINTS_PER_15_MIN, MAX_SPORT_POINTS_PER_ENTRY)
        add_points(points, "Sport", f"{activity} – {int(minutes)} Minuten")
        st.session_state.sport_history.append({
            "Aktivität": activity,
            "Minuten": int(minutes),
            "Punkte": points,
        })
        st.success(f"{activity} eingetragen: {points:+d} Punkte")
        st.rerun()

# SLEEP
with sleep_tab:
    st.header("🌙 Schlaf")
    st.write("Trage ein, wie lange du geschlafen hast. Die Punkte sind eine vereinfachte Spielmechanik.")
    with st.form("sleep_form"):
        sleep_hours = st.number_input(
            "Schlafdauer in Stunden",
            min_value=0.0,
            max_value=24.0,
            value=8.0,
            step=0.5
        )
        sleep_submitted = st.form_submit_button("Schlaf eintragen", type="primary")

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

        add_points(points, "Schlaf", f"{sleep_hours:g} Stunden")
        st.session_state.sleep_history.append({
            "Stunden": sleep_hours,
            "Punkte": points,
        })
        st.success(f"{message} {points:+d} Punkte")
        st.rerun()

# HISTORY
with history_tab:
    st.header("📊 Dein Verlauf")
    all_entries = []
    for day_entries in st.session_state.daily_logs.values():
        all_entries.extend(day_entries)

    if all_entries:
        st.dataframe(all_entries, use_container_width=True, hide_index=True)
        st.download_button(
            "Verlauf als CSV herunterladen",
            data=__import__("pandas").DataFrame(all_entries).to_csv(index=False).encode("utf-8-sig"),
            file_name="tamagotchi_verlauf.csv",
            mime="text/csv"
        )
    else:
        st.info("Noch keine Aktivitäten eingetragen. Starte in den Bereichen Lebensmittel, Getränke, Sport oder Schlaf.")

    if st.button("Punktestand und Verlauf zurücksetzen"):
        for key in ["points", "food_history", "drink_history", "sport_history",
                    "sleep_history", "processed_images", "daily_logs"]:
            if key == "points":
                st.session_state[key] = 0
            elif key == "daily_logs":
                st.session_state[key] = {}
            else:
                st.session_state[key] = []
        st.rerun()

# ---------- Footer ----------
st.divider()
st.markdown(
    "<p class='small-note'>Hinweis: Die Punkte sind eine spielerische Vereinfachung und keine medizinische oder ernährungswissenschaftliche Bewertung. "
    "Der aktuelle Stand wird in der Streamlit-Session gespeichert und kann bei einem Neustart verloren gehen.</p>",
    unsafe_allow_html=True
)
