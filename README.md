# AI Content Repurpose Engine

Turns a video, podcast or article into Reel scripts, LinkedIn posts and subtitles, and writes comments in a saved persona's voice.

## Run locally
Needs Python 3.13, ffmpeg, and `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` set as environment variables.

    pip install -r requirements.txt
    streamlit run app.py

## Host on Streamlit Community Cloud
Main file `app.py`, Python 3.13. In **Advanced settings > Secrets**:

    ANTHROPIC_API_KEY = "..."
    OPENAI_API_KEY = "..."

Keep the app private: anyone who can open it spends these keys. Persona edits and past runs on the hosted app are lost when it
restarts, so edit `personas.json` in the repo for permanent changes.

## Tests (offline, no keys)
    python test_app.py
    python test_commenter.py
    python test_repurpose.py
