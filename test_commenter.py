"""Offline check of the Commenter page's personas (no API key): py -3.13 test_commenter.py"""
import shutil
import tempfile
from pathlib import Path

from streamlit.testing.v1 import AppTest

import app

prompts = []


def fake_ask(client, model, prompt, schema, images=()):
    prompts.append(prompt)
    return schema(comments=[{"type": "Witty", "text": f"comment {len(prompts)}"}])


app.ask, app.make_client = fake_ask, lambda model: None


def click(at, text):
    next(b for b in at.button if text in b.label).click()
    at.run()
    assert not at.exception and not at.error, (at.exception, at.error)


with tempfile.TemporaryDirectory() as tmp:  # a copy, so the real personas.json is never touched
    app.PERSONA_FILE = Path(tmp) / "personas.json"
    page = shutil.copy(Path(__file__).parent / "commenter.py", tmp)
    at = AppTest.from_file(page, default_timeout=30).run()
    assert not at.exception, at.exception
    assert [c.disabled for c in at.checkbox] == [True, True]  # nothing to use until a persona is filled in

    at.text_input(key="name_0").set_value("Asha")
    at.text_area(key="Tone & style_0").set_value("dry humour")
    at.text_area(key=f"{app.POSTS_FIELD}_0").set_value("my old post")
    at.text_input(key="name_1").set_value("Ben")
    at.text_area(key="Tone & style_1").set_value("sunny voice")
    click(at, "Save personas")
    at = AppTest.from_file(page, default_timeout=30).run()  # fresh session: must come back from disk
    assert [(c.label, c.disabled) for c in at.checkbox] == [("Asha", False), ("Ben", False)]

    next(t for t in at.text_area if t.label.startswith("Anything")).set_value("Post: ship early")
    at.checkbox[1].check().run()
    click(at, "Write my comments")
    assert len(prompts) == 1 and "sunny voice" in prompts[0] and "dry humour" not in prompts[0]

    at.checkbox[0].check().run()
    click(at, "Write my comments")
    assert len(prompts) == 3 and "dry humour" in prompts[1] and "my old post" not in prompts[1] and "sunny voice" not in prompts[1]
    assert "sunny voice" in prompts[2] and "comment 2" in prompts[2]  # second person avoids repeating the first
    assert [c.value for c in at.code] == ["comment 2", "comment 3"]

    at.checkbox[0].uncheck()
    at.checkbox[1].uncheck().run()
    click(at, "Write my comments")
    assert "a thoughtful professional" in prompts[3]
print("ok")
