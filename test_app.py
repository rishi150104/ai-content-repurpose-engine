"""Offline check (no API key): py -3.13 test_app.py"""
import os
from types import SimpleNamespace

import app

assert app.ts(3725.5) == "01:02:05,500"
assert app.to_srt([(0, 1.25, " hi ")]) == "1\n00:00:00,000 --> 00:00:01,250\nhi\n"
assert "Opus 5.5" in app.MODELS


class Fake:  # records the request and returns a parsed result, for both SDK shapes
    def parse(self, **kw):
        self.kw = kw
        return SimpleNamespace(output_parsed="OK", status="done", stop_reason="end_turn", parsed_output="OK")


fake = Fake()
claude, gpt = SimpleNamespace(beta=SimpleNamespace(messages=fake)), SimpleNamespace(responses=fake)
img = [(b"\x89PNG", "image/png")]

assert app.ask(claude, "claude-opus-5-5", "hi", None, images=img) == "OK"
content = fake.kw["messages"][0]["content"]
assert [c["type"] for c in content] == ["image", "text"] and content[0]["source"]["data"] == "iVBORw=="

assert app.ask(gpt, "gpt-5.5", "hi", None, images=img) == "OK"
content = fake.kw["input"][0]["content"]
assert [c["type"] for c in content] == ["input_image", "input_text"]
assert content[0]["image_url"] == "data:image/png;base64,iVBORw=="

app.ask(claude, "claude-opus-5-5", "hi", None)
assert fake.kw["messages"][0]["content"] == "hi"  # no images: unchanged plain prompt


def user_error(fn):
    try:
        fn()
    except app.UserError as e:
        return str(e)
    raise AssertionError("expected UserError")


# cut-off replies: truncated JSON fails validation inside the SDK, no text at all parses to None
def truncated(**kw):
    app.Assets.model_validate_json('{"reels": [')


for bad in (truncated, lambda **kw: SimpleNamespace(stop_reason="max_tokens", parsed_output=None)):
    c = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(parse=bad)))
    user_error(lambda: app.ask(c, "claude-opus-5-5", "hi", app.Assets))

# missing keys
os.environ.pop("OPENAI_API_KEY", None)
assert "OPENAI_API_KEY" in user_error(lambda: app.make_client("gpt-5.5"))
real, app.anthropic.Anthropic = app.anthropic.Anthropic, lambda: SimpleNamespace(
    api_key=None, auth_token=None, credentials=None)
assert "ANTHROPIC_API_KEY" in user_error(lambda: app.make_client("claude-opus-5-5"))
app.anthropic.Anthropic = real

# a broken video is an error; an article is not
from yt_dlp.utils import DownloadError

yt, news = "https://www.youtube.com/watch?v=aaaaaaaaaaa", "https://www.bbc.com/news/articles/c0000000000o"
assert app.is_failed_video(yt, DownloadError("This video is unavailable"))
assert not app.is_failed_video(news, DownloadError("No video found"))
assert not app.is_failed_video("https://example.com/post", DownloadError("HTTP Error 403"))
print("ok")
