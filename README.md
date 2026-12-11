# Mein Tamagotchi

Python 3.11 empfohlen. Im Projektordner:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Gemini: In Streamlit Secrets `GEMINI_API_KEY` und bei Bedarf `GEMINI_MODEL` hinterlegen. Der bisherige Modellstandard bleibt erhalten; bei API-Fehlern einen für den Schlüssel verfügbaren Modellnamen einstellen. Keine Schlüssel in Git veröffentlichen.

Alle vier Grafiken liegen in assets/. Die Navigation wechselt die Grafik automatisch. Haushalt: +1 Punkt pro Eintrag. Spielstand bleibt wie bisher in der Session. Tracker-Bilder werden an Google Gemini übertragen; persönliche Angaben vorher entfernen.

Für Streamlit Community Cloud app.py als Startdatei wählen und den gesamten Ordnerinhalt einschließlich .streamlit/config.toml hochladen.
