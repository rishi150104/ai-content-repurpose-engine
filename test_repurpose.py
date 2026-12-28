"""Offline check of LinkedIn personas on the Repurpose page (no API key): py -3.13 test_repurpose.py"""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

from streamlit.testing.v1 import AppTest

import app

calls = []


def fake_ask(client, model, prompt, schema, **kw):
    calls.append((schema.__name__, prompt))
    data = {"linkedin_posts": [f"post {len(calls)}"]}
    return schema(**data, **({"reels": []} if schema is app.Assets else {}))


def page():
    import app
    app.repurpose_page()


def run(*people, reels=1):
    calls.clear()
    at = AppTest.from_function(page, default_timeout=30).run()
    at.text_area[0].set_value("source text")
    at.slider[0].set_value(reels)
    for i in people:
        at.checkbox(key=f"li_persona_{i}").check()
    at.run()
    next(b for b in at.button if "Repurpose" in b.label).click()
    at.run()
    assert not at.exception and not at.error, (at.exception, at.error)
    saved = app.Kit.model_validate_json((Path(at.session_state.run) / "assets.json").read_text("utf-8"))
    return [c[0] for c in calls], saved


app.ask, app.make_client = fake_ask, lambda model: None
stamp = iter(range(100))
app.time = SimpleNamespace(strftime=lambda fmt: f"run{next(stamp)}")  # runs are named by the second; tests are faster than that

with tempfile.TemporaryDirectory() as tmp:
    app.OUT, app.PERSONA_FILE = Path(tmp), Path(tmp) / "personas.json"
    app.PERSONA_FILE.write_text(json.dumps([
        {"name": "Asha", "Tone & style": "dry humour", app.COMMENTS_FIELD: "old comment", app.POSTS_FIELD: "old post"},
        {"name": "Ben", "Tone & style": "sunny voice"}]), encoding="utf-8")

    kinds, kit = run()  # nobody ticked: one call, as before
    assert kinds == ["Assets"] and kit.linkedin_posts == ["post 1"] and kit.linkedin_authors == []

    kinds, kit = run(0, 1)
    assert kinds == ["Assets", "Posts", "Posts"] and "0 LinkedIn posts" in calls[0][1]
    assert kit.linkedin_posts == ["post 2", "post 3"] and kit.linkedin_authors == ["Asha", "Ben"]
    assert "old post" in calls[1][1] and "old comment" not in calls[1][1] and "sunny voice" not in calls[1][1]
    assert "sunny voice" in calls[2][1] and "post 2" in calls[2][1]  # second person avoids the first one's posts

    kinds, _ = run(1, reels=0)  # no reels wanted: no wasted call
    assert kinds == ["Posts"]
app.Kit.model_validate_json('{"reels": [], "linkedin_posts": ["x"]}')  # kits saved before personas still open
print("ok")
