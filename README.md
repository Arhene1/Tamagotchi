
MEIN TAMAGOTCHI – QWEN3.5 UPDATE
================================

1. PROJEKTSTRUKTUR

Tamagotchi/
|
|-- app.py
|-- ai_assistant.py
|-- requirements.txt
|-- README_SETUP.txt
|
|-- keras_model.h5
|-- labels.txt
|
|-- .streamlit/
    |
    |-- secrets.toml


2. INSTALLATION

Öffne das Terminal im Projektordner.

Installiere die benötigten Bibliotheken:

pip install -r requirements.txt


3. API EINRICHTEN

Erstelle einen Account bei Alibaba Cloud Model Studio.

Aktiviere dein gewünschtes Qwen-Modell.

Erstelle einen API-Key.

Kopiere deine Workspace-ID.

Trage beides in folgende Datei ein:

.streamlit/secrets.toml

Achte darauf, dass API-Key und Workspace
zur selben Region gehören.


4. TEACHABLE MACHINE

Lege diese beiden Dateien direkt neben app.py:

keras_model.h5
labels.txt

WICHTIG:

Die originale labels.txt nicht verändern.

Die Klassenbezeichnungen müssen exakt
zu deinem Teachable-Machine-Modell passen.


5. APP STARTEN

Starte die Anwendung mit:

streamlit run app.py


6. NEUE FUNKTIONEN

Tracker-Auswertung:

Du kannst Screenshots aus Apple Health,
Garmin, Fitbit und anderen Trackern hochladen.

Qwen versucht, sichtbare Werte zu erkennen.

Die Auswertung wird angezeigt.

Es werden keine Punkte automatisch vergeben.


KI-ASSISTENT:

Du kannst Fragen zu deinem Spielstand stellen.

Qwen erhält die protokollierten Aktivitäten
und kann darauf basierend antworten.


7. DATENSCHUTZ

Tracker-Bilder werden an Alibaba Cloud
Model Studio übertragen.

Entferne möglichst persönliche Angaben
vor dem Upload.

Die App speichert die hochgeladenen Bilder
nicht dauerhaft.

Der Chat und die Spielstände werden derzeit
nur in der Streamlit-Session gehalten.

8. WICHTIG

Die KI-Ausgaben können fehlerhaft sein.

Erkannte Messwerte immer kontrollieren.

Die Spielpunkte sind keine medizinische
Bewertung.
