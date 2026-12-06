import streamlit as st
import pandas as pd
import hashlib
import tempfile
from datetime import date
from PIL import Image
from teachable_machine import TeachableMachine

# ---------------------------------------------------------
# RATAMAGOTCHI – Streamlit + Teachable Machine
# Die KI-Anbindung bleibt über TeachableMachine erhalten.
# ---------------------------------------------------------

st.set_page_config(
    page_title="Ratamagotchi",
    page_icon="🐀",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = "keras_model.h5"
LABELS_PATH = "labels.txt"

FOOD_SCORES = {
    "Müsli": 3, "Pasta": 1, "Burger und Pommes": -2, "Salat": 3,
    "Sandwich": 1, "Snacks Salzig": -2, "Reis": 1,
    "Katoffeln": 1, "Kartoffeln": 1,
}
FOOD_GROUPS = {
    "Gesund": ["Müsli", "Salat"],
    "Neutral": ["Pasta", "Sandwich", "Reis", "Katoffeln", "Kartoffeln"],
    "Ungesund": ["Burger und Pommes", "Snacks Salzig"],
}
DRINK_SCORES = {
    "Wasser": 3, "Ungesüßter Tee": 2, "Milch": 1,
    "Fruchtsaft": 1, "Limonade": -2, "Energy-Drink": -2,
}

# ---------- Pixel-/Retro-Design ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Press+Start+2P&family=Nunito:wght@400;600;700;800&display=swap');
:root {
  --ink:#3b3445; --cream:#fff8e9; --paper:#fffdf7;
  --blue:#b9dce7; --blue2:#e5f3f5; --pink:#f5d6d3;
  --green:#cfe2bd; --yellow:#f6e5a9; --line:#b8a98f;
}
.stApp { background:var(--cream); color:var(--ink); }
[data-testid="stHeader"] { background:rgba(255,248,233,.92); }
.block-container { padding-top:1.6rem; max-width:1200px; }
h1,h2,h3 { color:var(--ink)!important; }
h1 { font-family:'Press Start 2P',monospace!important; font-size:clamp(1.1rem,2.4vw,1.8rem)!important; line-height:1.6!important; }
h2,h3 { font-family:'Nunito',sans-serif!important; font-weight:800!important; }
p, label, button, input { font-family:'Nunito',sans-serif; }
div[data-testid="stMetric"] {
  background:var(--paper); border:2px solid var(--line);
  border-radius:8px; padding:12px; box-shadow:3px 3px 0 #d9cdb7;
}
.stButton>button, .stFormSubmitButton>button {
  border:2px solid var(--ink); border-radius:7px; font-weight:800;
  box-shadow:3px 3px 0 var(--ink); transition:transform .08s;
}
.stButton>button:active, .stFormSubmitButton>button:active {
  transform:translate(2px,2px); box-shadow:1px 1px 0 var(--ink);
}
.pet-room {
  border:3px solid #6d6559; border-radius:8px; padding:22px;
  min-height:300px; text-align:center;
  background:
    linear-gradient(90deg, transparent 49%, rgba(120,100,75,.08) 50%, transparent 51%),
    linear-gradient(0deg,#d9c7a6 0 27%,#e9dfc9 27% 100%);
  box-shadow:6px 6px 0 #c6b89f;
}
.room-window { display:inline-block; padding:8px 18px; background:#b9dce7;
  border:4px solid #786b60; border-radius:3px; margin-bottom:8px; }
.rat { font-size:100px; line-height:1.25; filter:drop-shadow(3px 4px 0 #9c8b73); }
.pixel-label { font-family:'Press Start 2P',monospace; font-size:10px; line-height:1.8; }
.panel {
  background:var(--paper); border:2px solid var(--line); border-radius:8px;
  padding:16px; box-shadow:4px 4px 0 #e1d6c3; margin-bottom:12px;
}
.tag { display:inline-block; padding:5px 9px; border:1px solid var(--line);
  border-radius:5px; background:#fff; font-size:12px; font-weight:800; }
div[data-testid="stProgressBar"] > div > div { background:#86aa78; }
section[data-testid="stSidebar"] { background:#f2e8d6; border-right:2px solid var(--line); }
hr { border-color:#d8cbb5!important; }
.small { color:#746b60; font-size:.9rem; }
</style>
""", unsafe_allow_html=True)

# ---------- Session ----------
def init_state():
    defaults = {
        "points": 0, "coins": 0, "health": 70, "energy": 70,
        "food_history": [], "drink_history": [], "sport_history": [],
        "sleep_history": [], "daily_logs": [], "processed_images": [],
        "completed_tasks": [], "decorations": [], "rat_name": "Momo",
        "outfit": "Klassisch",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_state()

# ---------- KI: unverändertes Teachable-Machine-Prinzip ----------
@st.cache_resource
def load_tm_model():
    return TeachableMachine(
        model_path=MODEL_PATH,
        labels_file_path=LABELS_PATH
    )

def classify_food(image_file):
    model = load_tm_model()
    with tempfile.NamedTemporaryFile(suffix=".jpg") as tmp:
        tmp.write(image_file.getvalue())
        tmp.flush()
        result = model.classify_image(tmp.name)

    raw_label = str(result["class_name"])
    parts = raw_label.split(maxsplit=1)
    food = parts[1] if len(parts) == 2 and parts[0].isdigit() else raw_label
    confidence = float(result["class_confidence"])
    return food.strip(), confidence

def category_for_food(food):
    for category, foods in FOOD_GROUPS.items():
        if food in foods:
            return category
    return "Unbekannt"

def log_activity(activity, detail, points):
    points = int(points)
    st.session_state.points += points
    st.session_state.coins = max(0, st.session_state.coins + max(points, 0))
    st.session_state.health = max(0, min(100, st.session_state.health + points * 2))
    st.session_state.energy = max(0, min(100, st.session_state.energy + (2 if points > 0 else -2)))
    st.session_state.daily_logs.append({
        "Datum": date.today().strftime("%d.%m.%Y"),
        "Bereich": activity, "Eintrag": detail, "Punkte": points
    })

def rat_mood():
    h = st.session_state.health
    if h >= 80: return "🐀", "Putzmunter", "Momo fühlt sich richtig wohl!"
    if h >= 55: return "🐀", "Zufrieden", "Momo ist entspannt und freut sich über dich."
    if h >= 30: return "🐁", "Müde", "Momo könnte etwas Fürsorge gebrauchen."
    return "🐀", "Nicht so fit", "Momo braucht dringend Aufmerksamkeit."

def title_block(title, subtitle=""):
    st.title(title)
    if subtitle:
        st.caption(subtitle)

# ---------- Navigation ----------
with st.sidebar:
    st.markdown("<div class='pixel-label'>RATAMAGOTCHI</div>", unsafe_allow_html=True)
    st.markdown("### 🐀 Dein kleines Leben")
    page = st.radio(
        "Bereiche",
        ["Zimmer", "Ernährung", "Wasser", "Fitness", "Selfcare", "Haushalt", "Aufgaben", "Shop", "Verlauf"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown(f"**{st.session_state.rat_name}**")
    st.caption(f"🪙 {st.session_state.coins} Münzen")

rat, mood, mood_text = rat_mood()

# ---------- Zimmer / Home ----------
if page == "Zimmer":
    title_block("Willkommen zurück!", "Kümmere dich um Momo – kleine Schritte machen einen großen Unterschied.")
    left, right = st.columns([1.25, 1])
    with left:
        st.markdown(f"""
        <div class="pet-room">
          <div class="room-window">☀️ 🪴</div>
          <div class="rat">{rat}</div>
          <div class="pixel-label">{st.session_state.rat_name.upper()} · {mood.upper()}</div>
          <p>{mood_text}</p>
          <span class="tag">Outfit: {st.session_state.outfit}</span>
        </div>
        """, unsafe_allow_html=True)
    with right:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.subheader("Dein Status")
        st.metric("❤️ Gesundheit", f"{st.session_state.health}/100")
        st.progress(st.session_state.health / 100)
        st.metric("⚡ Energie", f"{st.session_state.energy}/100")
        st.progress(st.session_state.energy / 100)
        a,b = st.columns(2)
        a.metric("⭐ Punkte", st.session_state.points)
        b.metric("🪙 Münzen", st.session_state.coins)
        st.markdown("</div>", unsafe_allow_html=True)
    st.subheader("Wohin möchtest du?")
    cols = st.columns(5)
    shortcuts = [("🍎","Ernährung"),("💧","Wasser"),("🏃","Fitness"),("🫧","Selfcare"),("🧹","Haushalt")]
    for col,(emoji,label) in zip(cols,shortcuts):
        with col:
            st.markdown(f"<div class='panel' style='text-align:center'><div style='font-size:30px'>{emoji}</div><b>{label}</b></div>", unsafe_allow_html=True)
    st.info("Tipp: Erledige Aufgaben, damit Momo gesund und glücklich bleibt.")

# ---------- Ernährung / KI ----------
elif page == "Ernährung":
    title_block("Ernährung", "Lass Momo erkennen, was auf deinem Teller liegt.")
    st.markdown("<div class='panel'>Die Bilderkennung läuft weiterhin über dein Teachable-Machine-Modell.</div>", unsafe_allow_html=True)
    uploaded = st.file_uploader("Foto auswählen", type=["jpg","jpeg","png"], key="food_upload")
    camera = st.camera_input("Oder direkt ein Foto aufnehmen", key="food_camera")
    selected = camera if camera is not None else uploaded
    if selected:
        st.image(selected, caption="Dein Lebensmittelfoto", width=300)
        image_hash = hashlib.sha256(selected.getvalue()).hexdigest()
        if st.button("🔍 Lebensmittel erkennen", type="primary"):
            if image_hash in st.session_state.processed_images:
                st.warning("Dieses Foto wurde bereits ausgewertet.")
            else:
                try:
                    with st.spinner("Momo schaut sich dein Essen an ..."):
                        food, confidence = classify_food(selected)
                    category = category_for_food(food)
                    if category == "Unbekannt":
                        st.warning(f"Die KI hat „{food}“ erkannt. Diese Klasse ist noch keiner Kategorie zugeordnet.")
                    else:
                        points = FOOD_SCORES.get(food, 0)
                        log_activity("Ernährung", f"{food} · {category}", points)
                        st.session_state.food_history.append({"Lebensmittel":food,"Kategorie":category,"Punkte":points,"Sicherheit":confidence})
                        st.session_state.processed_images.append(image_hash)
                        st.success(f"Erkannt: {food} · {category} · {points:+d} Punkte")
                        st.caption(f"Erkennungssicherheit: {confidence:.1%}")
                        st.rerun()
                except FileNotFoundError:
                    st.error("keras_model.h5 oder labels.txt wurde nicht gefunden. Beide Dateien müssen neben app(3).py liegen.")
                except Exception as e:
                    st.error(f"Die Bilderkennung ist fehlgeschlagen: {e}")
    with st.expander("Welche Lebensmittel kennt die KI?"):
        st.write("🟢 Gesund (+3): Müsli, Salat")
        st.write("🟡 Neutral (+1): Pasta, Sandwich, Reis, Kartoffeln")
        st.write("🔴 Ungesund (-2): Burger und Pommes, Snacks Salzig")

# ---------- Wasser ----------
elif page == "Wasser":
    title_block("Wasser & Getränke", "Auch deine Ratte braucht regelmäßig etwas zu trinken.")
    with st.form("drink_form"):
        drink = st.selectbox("Was hast du getrunken?", list(DRINK_SCORES.keys()))
        amount = st.selectbox("Menge", ["Ein Glas", "Eine Tasse", "Eine Flasche", "Ein Becher"])
        submitted = st.form_submit_button("Getränk eintragen", type="primary")
    if submitted:
        pts = DRINK_SCORES[drink]
        log_activity("Wasser", f"{drink} ({amount})", pts)
        st.session_state.drink_history.append({"Getränk":drink,"Menge":amount,"Punkte":pts})
        st.success(f"{drink}: {pts:+d} Punkte")
        st.rerun()
    st.caption("Wasser +3 · Ungesüßter Tee +2 · Milch/Saft +1 · Limonade/Energy-Drink -2")

# ---------- Fitness ----------
elif page == "Fitness":
    title_block("Fitness", "Bewegung bringt Momo auf Trab!")
    with st.form("sport_form"):
        activity = st.selectbox("Aktivität", ["Spazieren","Laufen","Radfahren","Schwimmen","Tanzen","Fitness","Teamsport","Andere Bewegung"])
        minutes = st.number_input("Dauer in Minuten", min_value=1, max_value=600, value=30, step=5)
        submitted = st.form_submit_button("Bewegung eintragen", type="primary")
    if submitted:
        pts = min(int(minutes // 15), 4)
        log_activity("Fitness", f"{activity} – {int(minutes)} Minuten", pts)
        st.session_state.sport_history.append({"Aktivität":activity,"Minuten":int(minutes),"Punkte":pts})
        st.success(f"{activity}: {pts:+d} Punkte")
        st.rerun()
    st.info("Je 15 Minuten gibt es einen Punkt, maximal 4 Punkte pro Eintrag.")

# ---------- Selfcare ----------
elif page == "Selfcare":
    title_block("Selfcare", "Pausen, Schlaf und kleine Momente nur für dich.")
    st.subheader("Schlaf eintragen")
    with st.form("sleep_form"):
        hours = st.number_input("Wie viele Stunden hast du geschlafen?", min_value=0.0, max_value=24.0, value=8.0, step=0.5)
        submitted = st.form_submit_button("Schlaf eintragen", type="primary")
    if submitted:
        if 7 <= hours <= 9: pts, msg = 3, "Gute Erholung!"
        elif 6 <= hours < 7 or 9 < hours <= 10: pts, msg = 1, "Ein bisschen Erholung."
        else: pts, msg = -1, "Momo wünscht sich mehr Erholung für dich."
        log_activity("Selfcare", f"{hours:g} Stunden Schlaf", pts)
        st.session_state.sleep_history.append({"Stunden":hours,"Punkte":pts})
        st.success(f"{msg} {pts:+d} Punkte")
        st.rerun()
    st.divider()
    st.subheader("Kleine Selfcare-Aufgaben")
    for task, pts in [("10 Minuten Pause machen",1),("Ein paar Minuten bewusst entspannen",1),("Abends rechtzeitig zur Ruhe kommen",1)]:
        key = "selfcare_" + task
        if task not in st.session_state.completed_tasks:
            if st.button(f"☑️ {task} (+{pts})", key=key):
                st.session_state.completed_tasks.append(task)
                log_activity("Selfcare", task, pts)
                st.rerun()
        else:
            st.write(f"✅ {task}")

# ---------- Haushalt ----------
elif page == "Haushalt":
    title_block("Haushalt", "Ein gemütliches Zuhause tut auch Momo gut.")
    tasks = [("Bett machen",1),("Schreibtisch aufräumen",1),("Zimmer lüften",1),("Geschirr wegräumen",1),("Pflanzen gießen",1)]
    for task, pts in tasks:
        if task not in st.session_state.completed_tasks:
            if st.button(f"🧹 {task}  ·  +{pts} Punkt", key="home_"+task):
                st.session_state.completed_tasks.append(task)
                log_activity("Haushalt", task, pts)
                st.rerun()
        else:
            st.success(f"Erledigt: {task}")

# ---------- Aufgaben ----------
elif page == "Aufgaben":
    title_block("Deine Aufgaben", "Jede erledigte Aufgabe bringt dich und Momo ein Stück weiter.")
    task_groups = {
        "Ernährung": ["Eine ausgewogene Mahlzeit essen"],
        "Wasser": ["Wasser trinken"],
        "Fitness": ["15 Minuten bewegen"],
        "Selfcare": ["Eine Pause machen", "Ausreichend schlafen"],
        "Haushalt": ["Zimmer kurz aufräumen", "Pflanzen gießen"],
    }
    for group, tasks in task_groups.items():
        st.subheader(group)
        for task in tasks:
            if task not in st.session_state.completed_tasks:
                if st.button(f"○  {task}  ·  als erledigt markieren", key="task_"+task):
                    st.session_state.completed_tasks.append(task)
                    log_activity(group, task, 1)
                    st.rerun()
            else:
                st.write(f"✅ ~~{task}~~")

# ---------- Shop ----------
elif page == "Shop":
    title_block("Momos kleiner Shop", "Tausche deine verdienten Münzen gegen neue Dinge.")
    items = [
        ("🎀","Rosa Schleife","Accessoire",5),
        ("🧢","Kleine Mütze","Outfit",8),
        ("🪴","Zimmerpflanze","Dekoration",6),
        ("🛏️","Kuscheliges Bett","Möbel",12),
        ("🖼️","Wandbild","Dekoration",7),
    ]
    for i in range(0,len(items),2):
        cols = st.columns(2)
        for col,item in zip(cols,items[i:i+2]):
            emoji,name,kind,cost = item
            with col:
                st.markdown(f"<div class='panel' style='text-align:center'><div style='font-size:42px'>{emoji}</div><b>{name}</b><br><span class='small'>{kind} · {cost} Münzen</span></div>",unsafe_allow_html=True)
                if name in st.session_state.decorations:
                    st.success("Bereits gekauft")
                elif st.button(f"Für {cost} Münzen kaufen",key="buy_"+name):
                    if st.session_state.coins >= cost:
                        st.session_state.coins -= cost
                        st.session_state.decorations.append(name)
                        if kind == "Outfit":
                            st.session_state.outfit = name
                        st.success(f"{name} gekauft!")
                        st.rerun()
                    else:
                        st.warning("Dafür fehlen dir noch Münzen.")

# ---------- Verlauf ----------
elif page == "Verlauf":
    title_block("Dein Verlauf", "Hier siehst du, was du bereits für dich und Momo getan hast.")
    if st.session_state.daily_logs:
        df = pd.DataFrame(st.session_state.daily_logs)
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button("Verlauf als CSV herunterladen",df.to_csv(index=False).encode("utf-8-sig"),"ratamagotchi_verlauf.csv","text/csv")
    else:
        st.info("Noch keine Aktivitäten eingetragen.")
    st.divider()
    st.subheader("Deine Sammlung")
    if st.session_state.decorations:
        st.write(" · ".join(st.session_state.decorations))
    else:
        st.caption("Im Shop gekaufte Gegenstände erscheinen hier.")

st.divider()
st.markdown("<p class='small'>Ratamagotchi · Pixel-inspiriertes Wohlfühlspiel. Punkte sind eine spielerische Vereinfachung und keine medizinische Bewertung. Der aktuelle Stand wird in der Streamlit-Session gespeichert.</p>", unsafe_allow_html=True)
