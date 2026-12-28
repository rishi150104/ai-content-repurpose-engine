"""AI Content Repurpose Engine — run with:  py -3.13 -m streamlit run app.py"""
import base64
import functools
import html
import json
import re
import shutil
import time
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

import anthropic
import openai
import streamlit as st
from pydantic import BaseModel, ValidationError

OUT = Path(__file__).parent / "output"
MEDIA_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"}
MODELS = {  # label: (model id, blurb)
    "Opus 5.5": ("claude-opus-5-5", "Best writing"),
    "GPT-5.5": ("gpt-5.5", "OpenAI · best"),
}
LI_STYLES = {  # LinkedIn post style: what it is (shown in the app and sent to the model)
    "Story": "A personal moment or anecdote from the source, ending with the lesson it taught.",
    "Listicle": "A numbered list of takeaways, e.g. \"7 things I learned from…\".",
    "Contrarian take": "Challenges common wisdom: \"Everyone says X. Here's why Y.\"",
    "How-to / framework": "Step-by-step advice or a named framework drawn from the content.",
    "Key insight": "One big idea, unpacked in short punchy lines.",
    "Before → after": "A problem, what changed, and the result.",
    "Myth vs fact": "Common beliefs corrected using what the source says.",
    "Quote": "One strong line from the source, followed by your commentary on it.",
    "Question / debate": "Raises a point from the source and invites people to take a side.",
    "Case study": "A real example from the source told as a mini-story with a takeaway.",
    "Summary / TL;DR": "\"I watched/read X so you don't have to\": the key points, condensed.",
}
GOALS = {  # engagement goal: how to write for it (sent to the model)
    "Save": "Saves — dense, practical, reference-worthy value (steps, checklists, frameworks) with a \"save this\" CTA.",
    "Share": "Shares — relatable, surprising or emotional, something people send to a friend, with a "
             "\"send this to someone who…\" CTA.",
    "Comment": "Comments — takes a clear stance or asks an open question, with a CTA inviting people to reply.",
}
REEL_TYPES = {  # reel format: what it is (shown in the app and sent to the model)
    "Quick tips": "Talking head sharing 2-3 fast, practical tips.",
    "Storytime": "Tells a short story from the source with a twist or lesson at the end.",
    "Listicle": "\"3 things…\": a numbered run-through, one beat per point.",
    "Tutorial / how-to": "Walks through a process step by step.",
    "Myth busting": "States a common myth, then breaks it with what the source says.",
    "Mistakes to avoid": "Calls out common mistakes and what to do instead.",
    "Hot take": "A strong opinion from the source, argued fast.",
    "POV / relatable": "\"POV: you…\": a relatable situation your audience lives.",
    "Before → after": "Shows the problem, the change, and the result.",
    "Q&A": "Answers one burning question from the audience, using the source.",
}
HOOKS = {  # hook type: what it is (shown in the app and sent to the model)
    "Bold claim": "A confident, punchy statement that demands attention.",
    "Question": "Opens with a question the audience badly wants answered.",
    "Surprising fact": "Leads with a striking number or fact taken from the source.",
    "Story opener": "Drops straight into a moment: \"Last week I…\".",
    "Contrarian": "Goes against popular belief: \"Stop doing X.\"",
    "Pain point": "Names a frustration the audience feels right now.",
    "Curiosity gap": "Teases a payoff without giving it away: \"Nobody talks about this…\".",
    "Mistake / confession": "Admits an error: \"I was wrong about…\".",
    "Result first": "Opens with the outcome, then explains how it happened.",
    "Direct callout": "Speaks to one audience: \"If you're a founder, read this.\"",
    "How-to promise": "Promises a clear benefit: \"How to X without Y.\"",
    "Number / list": "Sets up a list: \"3 lessons from…\".",
}
COMMENTS_FIELD, POSTS_FIELD = "Real comments they've written", "Real LinkedIn posts they've written"
PERSONA_FIELDS = {  # field: placeholder that shows what to write
    "Role & background": "e.g. Founder of a 12-person SEO agency in Mumbai, 9 years in search, ex-in-house at a D2C brand",
    "Topics they know well": "e.g. technical SEO, AI search, hiring writers",
    "Audience & goal": "e.g. Wants to be noticed by SaaS founders and start real conversations, not pitch",
    "Opinions they hold": "e.g. Most link building is wasted money. Small teams beat big ones.",
    "Real experiences to draw on": "True facts only, e.g. Grew a store from 2k to 40k visits; once lost a site to a bad migration",
    "Tone & style": "e.g. Direct, dry humour, short sentences, no exclamation marks, British spelling",
    "Words they use / never use": "e.g. Uses: honestly, worth a test. Never: game-changer, leverage, love this!",
    COMMENTS_FIELD: "Paste 5-10 of their own comments. This helps the most with matching their voice.",
    POSTS_FIELD: "Paste 3-6 of their own full LinkedIn posts. Used for LinkedIn posts, not for comments.",
}
PERSONA_FILE = Path(__file__).parent / "personas.json"
WHISPER = {"Fast": "base", "Balanced": "small", "Accurate": "medium", "Best": "large-v3"}


# ---------- schemas Claude fills ----------
class Reel(BaseModel):
    title: str
    start: float  # seconds into the source; 0 for articles
    end: float
    hook: str
    script: str
    on_screen_text: list[str]
    caption: str
    hashtags: list[str]


class Assets(BaseModel):
    reels: list[Reel]
    linkedin_posts: list[str]


class Posts(BaseModel):
    linkedin_posts: list[str]


class Kit(Assets):  # what gets saved; one author per post, empty when no persona was used
    linkedin_authors: list[str] = []


class UserError(Exception):
    """A problem to show as a plain message, not a traceback."""


# ---------- pipeline ----------
def ts(sec: float) -> str:
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def mmss(sec: float) -> str:
    return f"{int(sec) // 60}:{int(sec) % 60:02}"


def to_srt(segs) -> str:
    return "\n".join(f"{i}\n{ts(a)} --> {ts(b)}\n{t.strip()}\n" for i, (a, b, t) in enumerate(segs, 1))


class _Text(HTMLParser):
    skip = {"script", "style", "nav", "header", "footer", "noscript"}

    def __init__(self):
        super().__init__()
        self.parts, self.depth = [], 0

    def handle_starttag(self, tag, _):
        self.depth += tag in self.skip

    def handle_endtag(self, tag):
        self.depth -= tag in self.skip and self.depth > 0

    def handle_data(self, d):
        if not self.depth and d.strip():
            self.parts.append(d.strip())


def fetch_article(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    page = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "ignore")
    p = _Text()
    p.feed(page)
    return "\n".join(p.parts)  # ponytail: naive text extraction, swap for trafilatura if pages come out noisy


def download_media(url: str, dest: Path) -> Path:
    import yt_dlp

    opts = {"outtmpl": str(dest / "source.%(ext)s"), "format": "bv*[height<=1080]+ba/b",
            "merge_output_format": "mp4", "quiet": True, "noplaylist": True}
    with yt_dlp.YoutubeDL(opts) as y:
        y.download([url])
    return next(dest.glob("source.*"))


def is_failed_video(url: str, err: Exception) -> bool:
    """True if a video site's download broke; False if the link may just be an article."""
    from yt_dlp.extractor import gen_extractor_classes
    from yt_dlp.utils import DownloadError

    # news sites have their own extractors too, so "no video on this page" still counts as an article
    if not isinstance(err, DownloadError) or re.search(r"unsupported url|\bno (video|media|audio)", str(err), re.I):
        return False
    return any(c.IE_NAME != "generic" and c.suitable(url) for c in gen_extractor_classes())


def fetch_captions(url: str):
    """The platform's own captions (manual first, then auto) as ([(start, end, text)], lang), or None."""
    import yt_dlp

    with yt_dlp.YoutubeDL({"quiet": True, "noplaylist": True}) as y:
        info = y.extract_info(url, download=False)
        manual, auto = info.get("subtitles") or {}, info.get("automatic_captions") or {}
        lang = info.get("language") or next(iter(manual), None) or next(
            (k[:-5] for k in auto if k.endswith("-orig")), None)
        tracks = manual.get(lang) or auto.get(f"{lang}-orig") or auto.get(lang)
        track = next((t for t in tracks or [] if t.get("ext") == "json3"), None)
        if not track:
            return None
        events = json.loads(y.urlopen(track["url"]).read())["events"]
    segs = []
    for e in events:
        text = "".join(s.get("utf8", "") for s in e.get("segs", [])).replace("\n", " ").strip()
        if text:
            start = e["tStartMs"] / 1000
            segs.append([start, start + e.get("dDurationMs", 0) / 1000, text])
    for cur, nxt in zip(segs, segs[1:]):  # auto captions overlap; stop each line when the next starts
        cur[1] = min(cur[1], nxt[0])
    return [tuple(s) for s in segs], lang.split("-")[0]


def fetch_youtube(url: str) -> str:
    """Title, channel, description and captions of a YouTube video, as one text block."""
    import yt_dlp

    with yt_dlp.YoutubeDL({"quiet": True, "noplaylist": True}) as y:
        info = y.extract_info(url, download=False)
    caps = fetch_captions(url)
    transcript = " ".join(t for _, _, t in caps[0]) if caps else "(no captions available)"
    return (f"Title: {info.get('title', '')}\nChannel: {info.get('uploader', '')}\n\n"
            f"Description:\n{info.get('description') or ''}\n\nTranscript:\n{transcript[:20000]}")


@functools.cache
def whisper(size: str, device: str = "auto"):
    from faster_whisper import WhisperModel

    try:
        return WhisperModel(size, device=device, compute_type="int8")
    except Exception:  # CUDA libs missing -> CPU
        return WhisperModel(size, device="cpu", compute_type="int8")


def transcribe(path: Path, size: str):
    # CUDA DLLs (cublas/cudnn) can be missing yet only fail at inference time, so fall back here too.
    for device in ("auto", "cpu"):
        try:
            segs, info = whisper(size, device).transcribe(str(path), vad_filter=True)
            return [(s.start, s.end, s.text) for s in segs], info.language
        except RuntimeError as e:
            if device == "cpu" or not any(k in str(e).lower() for k in ("cuda", "cublas", "cudnn")):
                raise


def make_client(model: str):
    gpt = model.startswith("gpt")
    try:
        client = openai.OpenAI() if gpt else anthropic.Anthropic()
    except openai.OpenAIError:  # raised by the constructor when the key is missing
        client = None
    # Anthropic's constructor accepts a missing key and only fails on the first request
    if client is None or not (gpt or client.api_key or client.auth_token or client.credentials):
        name = "OPENAI_API_KEY" if gpt else "ANTHROPIC_API_KEY"
        raise UserError(f"No API key found. Set {name} and restart the app.")
    return client


def show_error(e: Exception):
    if isinstance(e, UserError):
        st.error(str(e))
    elif isinstance(e, anthropic.AuthenticationError):
        st.error("No valid Anthropic API key. Set ANTHROPIC_API_KEY and restart the app.")
    elif isinstance(e, openai.AuthenticationError):
        st.error("No valid OpenAI API key. Set OPENAI_API_KEY and restart the app.")
    elif isinstance(e, anthropic.APIStatusError):
        st.error(f"Claude API error: {e.message}")
    elif isinstance(e, openai.APIStatusError):
        st.error(f"OpenAI API error: {e.message}")
    else:
        st.exception(e)


def ask(client, model: str, prompt: str, schema, max_tokens=16000, images=()):
    """_ask, with cut-off replies reported plainly. The SDKs parse the JSON before we can see the stop reason,
    so a reply that hit the length limit surfaces as a ValidationError."""
    try:
        out = _ask(client, model, prompt, schema, max_tokens, images)
    except ValidationError as e:
        raise UserError("The AI's reply was cut off or incomplete. Try again, or ask for fewer items.") from e
    if out is None:  # the whole limit went on thinking, so there was no text to parse
        raise UserError("The AI returned no usable reply. Try again, or ask for fewer items.")
    return out


def _ask(client, model: str, prompt: str, schema, max_tokens, images):
    """images: [(bytes, mime type)] shown to the model before the prompt."""
    b64 = [(base64.b64encode(data).decode(), mime) for data, mime in images]
    if model.startswith("gpt"):
        msg = prompt if not b64 else [{"role": "user", "content": [
            *({"type": "input_image", "image_url": f"data:{m};base64,{d}"} for d, m in b64),
            {"type": "input_text", "text": prompt}]}]
        r = client.responses.parse(model=model, input=msg, text_format=schema, max_output_tokens=max_tokens)
        if r.output_parsed is None:
            raise RuntimeError(f"OpenAI returned no usable output (status: {r.status})")
        return r.output_parsed
    extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
    r = client.beta.messages.parse(
        model=model, max_tokens=max_tokens, output_format=schema,
        output_config={"effort": "high"},
        messages=[{"role": "user", "content": prompt if not b64 else [
            *({"type": "image", "source": {"type": "base64", "media_type": m, "data": d}} for d, m in b64),
            {"type": "text", "text": prompt}]}], **extra,
    )
    if r.stop_reason == "refusal":
        raise RuntimeError(f"Claude declined this request: {r.stop_details}")
    return r.parsed_output


def load_personas() -> list[dict]:
    if PERSONA_FILE.is_file():
        return json.loads(PERSONA_FILE.read_text("utf-8"))
    return [{"name": "Person 1"}, {"name": "Person 2"}]


def persona_text(p: dict, skip: str = "") -> str:
    """The filled-in fields (minus `skip`) as prompt text; empty string if nothing is filled in."""
    return "\n".join(f"- {f}: {p[f]}" for f in PERSONA_FIELDS if p.get(f) and f != skip)


def persona_boxes(personas: list[dict], key: str, cols, disabled=False) -> list[dict]:
    """One checkbox per persona; returns the ticked ones. Empty personas can't be ticked."""
    return [p for i, (p, col) in enumerate(zip(personas, cols))
            if col.checkbox(p["name"], key=f"{key}_{i}", disabled=disabled or not persona_text(p),
                            help=None if persona_text(p) else "Fill in this persona on the Commenter page first")
            and persona_text(p) and not disabled]


def goal_rule(goals) -> str:
    return (" Optimise for " + " and ".join(g.lower() + "s" for g in goals) + ": " +
            " ".join(GOALS[g] for g in goals)) if goals else ""


def mix(what: str, chosen, table) -> str:
    return ("" if not chosen else f"\n  {what} — use these, spread evenly across them in this order:\n" +
            "\n".join(f"    - {k}: {table[k]}" for k in chosen))


def li_rule(styles, hooks, goals) -> str:
    return (goal_rule(goals) + ("" if styles else " Each takes a different angle.") +
            mix("Post styles", styles, LI_STYLES) + mix("First-line hook types", hooks, HOOKS))


def persona_posts(client, model, source: str, p: dict, n: int, others=(), notes="", styles=(), hooks=(), goals=()):
    """n LinkedIn posts in one person's voice. others: posts already written for someone else from this source."""
    taken = "\n\n---\n\n".join(others)
    return ask(client, model, f"""Write {n} LinkedIn posts for {p["name"]} to publish on their own profile, using ideas from the source.
<author>
{persona_text(p, skip=COMMENTS_FIELD)}
</author>
Write in the author's own voice. If real posts are given, they are the main guide and outrank every other style note:
match how they open, line length, spacing, formatting, humour, emoji habits and how they close, so a new post could
sit among them unnoticed. Don't reuse their lines, stories or numbers just to fill space.

The source is usually someone else's content. Never present its experiences, clients or results as the author's: share
the idea with the author's own take on it, or credit it. State only personal facts listed above. Don't invent stats or quotes.
Scroll-stopping first line, short paragraphs, at most 3 hashtags.{li_rule(styles, hooks, goals)}
{f"Extra notes: {notes}" if notes else ""}
{f"<already_written>{taken}</already_written>{chr(10)}Someone else is publishing the posts above from the same source. Pick different ideas, openings and structures." if taken else ""}
<source>
{source}
</source>""", Posts).linkedin_posts


def generate(client, model, source: str, n_reels: int, n_posts: int, voice: str, reel_types=(), reel_hooks=(),
             li_styles=(), li_hooks=(), ig_goals=(), li_goals=()) -> Assets:
    reel_rule = mix("Reel types", reel_types, REEL_TYPES) + mix("Hook types", reel_hooks, HOOKS)
    clip_rule = ("Write ORIGINAL scripts for the creator to film themselves: take the source's best ideas as "
                 "inspiration but give each a fresh hook, structure and angle — never copy the source's wording. "
                 "Script runs 30-60s spoken. Set start=0 and end=0.")
    return ask(client, model, f"""You repurpose long-form content into platform-native assets.
Brand voice / audience: {voice or "clear, direct, expert but friendly"}

Create:
- {n_reels} Instagram Reels / Shorts: hook (first 2 seconds), spoken script, on-screen text beats, caption, 3-5 hashtags. {clip_rule}{goal_rule(ig_goals)}{reel_rule}
- {n_posts} LinkedIn posts: scroll-stopping first line, short paragraphs{"" if li_goals else ", end with a question"}. No hashtag spam.{li_rule(li_styles, li_hooks, li_goals)}

Only use ideas actually in the source. Don't invent stats or quotes.

<source>
{source}
</source>""", Assets)


# ---------- look & feel ----------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:opsz,wght@9..40,400;9..40,500;9..40,600;9..40,700&family=Instrument+Serif:ital@0;1&display=swap');
:root{--ink:#1A1714;--muted:#6E665C;--paper:#F4EFE6;--sheet:#FBF8F2;--line:#D9D0C2;--red:#C8361E;--red-dk:#A22A15}
.stApp{font-family:'DM Sans',sans-serif;background:var(--paper);color:var(--ink)}
.stApp::before{content:"";position:fixed;inset:0;z-index:0;pointer-events:none;
  background:repeating-linear-gradient(0deg,transparent 0 31px,rgba(0,0,0,.03) 31px 32px)}
.stApp::after{content:"";position:fixed;inset:0;z-index:0;pointer-events:none;opacity:.09;mix-blend-mode:multiply;
  background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='160' height='160'%3E%3Cfilter id='n'%3E%3CfeTurbulence baseFrequency='.8' numOctaves='3'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E")}
[data-testid="stMain"],[data-testid="stBottom"]{position:relative;z-index:1}
[data-testid="stHeader"]{background:transparent}
[data-testid="stMainBlockContainer"]{max-width:1120px;padding-top:2rem}
#MainMenu,footer,[data-testid="stDecoration"]{display:none}

/* masthead hero */
.hero{text-align:left;padding:1.4rem 0 1.6rem;margin-bottom:1.6rem;border-top:4px double var(--ink);border-bottom:1px solid var(--ink);animation:rise .7s ease both}
.eyebrow{display:flex;justify-content:space-between;align-items:center;font-size:.74rem;font-weight:600;letter-spacing:.18em;
  text-transform:uppercase;color:var(--ink);padding-bottom:.9rem;border-bottom:1px solid var(--line)}
.eyebrow .dot{width:8px;height:8px;border-radius:50%;background:var(--red);display:inline-block;margin-right:.5rem}
.eyebrow small{font-size:.74rem;color:var(--muted);letter-spacing:.18em}
.hero h1{font-family:'Instrument Serif',serif;font-weight:400;font-size:clamp(3rem,7.2vw,6rem);line-height:.98;
  letter-spacing:-.025em;margin:1.4rem 0 1rem;color:var(--ink);padding:0}
.hero h1 em{color:var(--red);font-style:italic}
.hero p{color:var(--muted);font-size:1.12rem;max-width:620px;margin:0 0 1.3rem;line-height:1.6}
.chips{display:flex;flex-wrap:wrap;gap:.5rem}
.chips span{padding:.35rem .75rem;border:1px solid var(--ink);border-radius:2px;font-size:.8rem;font-weight:500;color:var(--ink);background:var(--sheet)}
@keyframes rise{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}

/* section labels */
.label{display:flex;align-items:center;gap:.6rem;margin:.2rem 0 .8rem;font-size:.74rem;font-weight:700;letter-spacing:.18em;text-transform:uppercase;color:var(--ink)}
.label b{font-family:'Instrument Serif',serif;font-style:italic;font-weight:400;font-size:1.35rem;letter-spacing:0;text-transform:none;color:var(--red)}
.label::after{content:"";flex:1;height:1px;background:var(--ink);opacity:.25}

/* sheets */
div[data-testid="stVerticalBlockBorderWrapper"]{background:var(--sheet);border:1px solid var(--line)!important;border-radius:4px!important;
  box-shadow:0 1px 0 #fff inset,0 18px 40px -28px rgba(60,40,20,.35)}

/* inputs */
.stTextInput input,.stTextArea textarea{background:#fff!important;color:var(--ink)!important;border-radius:2px!important;font-size:1rem}
.stTextInput [data-baseweb="input"],.stTextArea [data-baseweb="textarea"]{border-radius:2px;border-color:var(--line)}
.stTextInput [data-baseweb="input"]:focus-within,.stTextArea [data-baseweb="textarea"]:focus-within{border-color:var(--ink)}
.stTextInput input{padding:.95rem 1rem!important}
[data-testid="stFileUploaderDropzone"]{background:#fff;border:1.5px dashed var(--muted);border-radius:2px;padding:1.6rem}
[data-testid="stFileUploaderDropzone"]:hover{border-color:var(--red)}

/* tabs */
.stTabs [data-baseweb="tab-list"]{gap:0;border-bottom:1px solid var(--ink);width:100%}
.stTabs [data-baseweb="tab"]{height:2.5rem;padding:0 1.1rem;font-weight:600;font-size:.85rem;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);border-radius:0}
.stTabs [aria-selected="true"]{color:var(--ink);box-shadow:inset 0 -3px 0 var(--red)}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"]{display:none}

/* buttons */
[data-testid="stBaseButton-primary"]{height:3.4rem;border:0;border-radius:2px;font-size:.9rem;font-weight:700;letter-spacing:.14em;text-transform:uppercase;
  background:var(--red);color:#fff;transition:all .25s}
[data-testid="stBaseButton-primary"]:hover{background:var(--red-dk);color:#fff;transform:translateY(-1px)}
[data-testid="stBaseButton-primary"]:disabled{background:var(--line);color:var(--muted);opacity:1;transform:none}
[data-testid="stBaseButton-secondary"],[data-testid="stDownloadButton"] button{border-radius:2px;border:1px solid var(--ink);background:transparent;color:var(--ink);font-weight:600}
[data-testid="stDownloadButton"] button:hover{background:var(--ink);color:var(--paper);border-color:var(--ink)}

/* copy boxes */
[data-testid="stCode"] pre{background:#fff!important;border:1px solid var(--line);border-radius:2px;font-family:'DM Sans',sans-serif!important}
[data-testid="stCode"] code{font-family:'DM Sans',sans-serif!important;font-size:.95rem;line-height:1.65;color:var(--ink)}

[data-testid="stExpander"] details{border-radius:2px;border-color:var(--line);background:#fff}
[data-testid="stVideo"] video,video{border-radius:2px;border:1px solid var(--ink);box-shadow:8px 8px 0 var(--line)}
[data-testid="stButtonGroup"] button{border-radius:2px!important}

/* results */
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:0;margin:1rem 0 1.6rem;border-top:1px solid var(--ink);border-bottom:1px solid var(--ink)}
.stat{padding:1.1rem 1.2rem;border-left:1px solid var(--line)}.stat:first-child{border-left:0;padding-left:0}
.stat b{display:block;font-family:'Instrument Serif',serif;font-weight:400;font-size:2.8rem;line-height:1;color:var(--ink)}
.stat span{font-size:.72rem;font-weight:600;color:var(--muted);letter-spacing:.14em}
.badges{display:flex;gap:.4rem;flex-wrap:wrap;margin-bottom:.7rem}
.badge{font-size:.7rem;font-weight:700;letter-spacing:.12em;text-transform:uppercase;padding:.28rem .55rem;border-radius:2px;border:1px solid var(--line);color:var(--muted)}
.badge.hot{background:var(--red);border-color:var(--red);color:#fff}
.reel-title{font-size:1.4rem;font-weight:700;margin:.1rem 0 .8rem;color:var(--ink);line-height:1.25;letter-spacing:-.01em}
.hook{font-family:'Instrument Serif',serif;font-style:italic;font-size:1.7rem;line-height:1.25;padding:.1rem 0 .1rem 1rem;
  border-left:3px solid var(--red);margin:0 0 1rem;color:var(--ink)}
.beats{display:flex;flex-wrap:wrap;gap:.4rem;margin:.4rem 0 1rem}
.beats span{font-size:.8rem;padding:.3rem .65rem;border-radius:2px;border:1px solid var(--ink);color:var(--ink);background:var(--paper)}
.phone{aspect-ratio:9/16;border-radius:2px;display:flex;align-items:flex-end;padding:1.4rem;background:var(--ink);
  font-family:'Instrument Serif',serif;font-style:italic;font-size:1.6rem;line-height:1.15;color:var(--paper);box-shadow:8px 8px 0 var(--line)}
.li{display:flex;gap:.8rem;align-items:center;margin-bottom:.6rem}
.li .av{width:44px;height:44px;border-radius:50%;background:var(--red);color:#fff;display:grid;place-items:center;font-weight:700}
.li b{display:block;color:var(--ink)}.li small{color:var(--muted)}
.li .n{margin-left:auto;font-size:.72rem;font-weight:600;letter-spacing:.1em;text-transform:uppercase;color:var(--muted)}
.muted{color:var(--muted)}
[data-testid="stMultiSelect"] input{caret-color:transparent}
.foot{text-align:center;color:var(--muted);font-size:.74rem;letter-spacing:.18em;text-transform:uppercase;padding:3rem 0 1rem;border-bottom:4px double var(--ink);margin-bottom:1rem}
@media(max-width:800px){.stats{grid-template-columns:repeat(2,1fr)}}
</style>
"""


def label(num: str, text: str):
    st.markdown(f'<div class="label"><b>{num}</b>{text}</div>', unsafe_allow_html=True)


# ---------- Repurpose page ----------
def repurpose_page():
    st.markdown("""<div class="hero">
      <div class="eyebrow"><span><span class="dot"></span>AI Content Repurpose Engine</span><small>The Content Desk · Est. 2026</small></div>
      <h1>One long piece in.<br><em>A week of content</em> out.</h1>
      <p>Drop in a video, podcast or article. Get original Reel scripts, LinkedIn posts
         and subtitles.</p>
      <div class="chips"><span>🎞️ Reel scripts</span><span>✍️ Captions</span><span>💼 LinkedIn</span>
         <span>💬 Subtitles</span></div>
    </div>""", unsafe_allow_html=True)

    with st.container(border=True):
        label("01", "Your source")
        tab_url, tab_file, tab_text = st.tabs(["🔗  Link", "📁  Upload", "📝  Paste text"])
        url = tab_url.text_input("URL", placeholder="Paste a YouTube, podcast or article link…", label_visibility="collapsed")
        up = tab_file.file_uploader("File", type=[e[1:] for e in MEDIA_EXT] + ["txt", "md"], label_visibility="collapsed")
        pasted = tab_text.text_area("Text", height=180, placeholder="Paste an article or transcript…",
                                    label_visibility="collapsed")

        st.write("")
        label("02", "AI model")
        model_label = st.segmented_control("Model", list(MODELS), default="Opus 5.5", label_visibility="collapsed",
                                           format_func=lambda k: f"{k}  ·  {MODELS[k][1]}") or "Opus 5.5"

        st.write("")
        label("03", "What to create")
        c1, c2 = st.columns(2, gap="large")
        n_reels = c1.slider("🎞️ Reel scripts", 0, 10, 5)
        n_posts = c2.slider("💼 LinkedIn posts", 0, 10, 3)
        c1.caption("Optimise Reels for")
        ig_goals = [g for g, col in zip(GOALS, c1.columns(3)) if col.checkbox(g, key=f"ig_{g}", disabled=not n_reels)]
        c2.caption("Optimise LinkedIn posts for")
        li_goals = [g for g, col in zip(["Save", "Comment"], c2.columns(3))
                    if col.checkbox(g, key=f"li_{g}", disabled=not n_posts)]
        c2.caption("Write LinkedIn posts as (each person gets their own set)")
        authors = persona_boxes(load_personas(), "li_persona", c2.columns(2), disabled=not n_posts)

        def pick(col, lbl, table, key, off):
            return col.multiselect(lbl, list(table), key=key, disabled=off, format_func=lambda k: f"{k} — {table[k]}",
                                   placeholder="Any — let the AI choose")
        reel_types = pick(c1, "🎞️ Reel type", REEL_TYPES, "reel_types", not n_reels)
        reel_hooks = pick(c1, "🪝 Reel hook type", HOOKS, "reel_hooks", not n_reels)
        li_styles = pick(c2, "💼 LinkedIn post type", LI_STYLES, "li_styles", not n_posts)
        li_hooks = pick(c2, "🪝 LinkedIn hook type", HOOKS, "li_hooks", not n_posts)

        with st.expander("⚙️  Advanced"):
            wlabel = st.segmented_control("Transcription accuracy", list(WHISPER), default="Balanced") or "Balanced"
            voice = st.text_area("Brand voice / audience", placeholder="e.g. Witty, for early-stage founders in India")

        st.write("")
        go = st.button("✨  Repurpose my content", type="primary", disabled=not (url or up or pasted) or not (n_reels or n_posts), width="stretch")

    if go:
        model = MODELS[model_label][0]
        media, segs, text = None, [], ""
        try:
            client = make_client(model)
            run = OUT / time.strftime("%Y%m%d-%H%M%S")
            run.mkdir(parents=True)
            with st.status("Repurposing…", expanded=True) as status:
                if up:
                    p = run / f"source{Path(up.name).suffix.lower()}"
                    p.write_bytes(up.getvalue())
                    media = p if p.suffix in MEDIA_EXT else None
                    text = "" if media else p.read_text("utf-8", "ignore")
                elif url:
                    try:
                        caps = fetch_captions(url)
                    except Exception:
                        caps = None
                    if caps:
                        st.write("📝 Using the video's own captions — skipping transcription.")
                        segs, lang = caps
                    if not caps:  # video only needed to transcribe
                        st.write("⬇️ Downloading…")
                        try:
                            media = download_media(url, run)
                        except Exception as e:
                            if is_failed_video(url, e):
                                raise UserError(f"Couldn't download that video. {e}") from e
                            st.write("📄 Not a media link — reading it as an article.")
                            text = fetch_article(url)
                else:
                    text = pasted

                if media and not segs:
                    st.write(f"🎙️ Transcribing ({wlabel.lower()} accuracy)…")
                    segs, lang = transcribe(media, WHISPER[wlabel])
                if segs:
                    (run / f"subtitles.{lang}.srt").write_text(to_srt(segs), encoding="utf-8")
                    text = "\n".join(f"[{a:.1f}-{b:.1f}] {t.strip()}" for a, b, t in segs)
                if not text.strip():
                    raise UserError("No text or speech found in that source. Try pasting the text instead.")
                (run / "transcript.txt").write_text(text, encoding="utf-8")

                st.write(f"✍️ Writing reels and posts with {model_label}…")
                kit = Kit(reels=[], linkedin_posts=[])
                if n_reels or not authors:
                    kit = Kit(**generate(client, model, text, n_reels, 0 if authors else n_posts, voice, reel_types,
                                         reel_hooks, li_styles, li_hooks, ig_goals, li_goals).model_dump())
                if authors:
                    kit.linkedin_posts = []  # in case the model wrote some anyway
                for p in authors:
                    st.write(f"💼 Writing LinkedIn posts as {p['name']}…")
                    posts = persona_posts(client, model, text, p, n_posts, kit.linkedin_posts, voice,
                                          li_styles, li_hooks, li_goals)
                    kit.linkedin_posts += posts
                    kit.linkedin_authors += [p["name"]] * len(posts)
                (run / "assets.json").write_text(kit.model_dump_json(indent=2), encoding="utf-8")

                (run / "meta.json").write_text(json.dumps({"model": model_label, "minutes": segs[-1][1] / 60 if segs else 0}))
                shutil.make_archive(str(run), "zip", run)
                status.update(label="Done — your content kit is ready ✨", state="complete", expanded=False)
            st.session_state.run = str(run)
        except Exception as e:
            show_error(e)

    # ---------- results (kept across reruns; ?run=<folder> reopens a past run) ----------
    qp = st.query_params.get("run", "")
    if qp and (OUT / qp / "assets.json").is_file() and Path(qp).name == qp:  # name check blocks ../ traversal
        st.session_state.run = str(OUT / qp)
    if "run" in st.session_state:
        run = Path(st.session_state.run)
        a = Kit.model_validate_json((run / "assets.json").read_text("utf-8"))
        meta = json.loads((run / "meta.json").read_text())
        srts = sorted(run.glob("subtitles.*.srt"))
        esc = html.escape

        st.write("")
        h1, h2 = st.columns([3, 1], vertical_alignment="bottom")
        h1.markdown(f'<div class="hero" style="padding:1rem 0 1rem;margin:0"><h1 style="font-size:3rem;margin:0">'
                    f'Your <em>content kit</em></h1><p style="margin:.4rem 0 0">Written by {esc(meta["model"])} '
                    f'· saved to {esc(str(run))}</p></div>', unsafe_allow_html=True)
        h2.download_button("⬇️  Download everything", Path(f"{run}.zip").read_bytes(), f"{run.name}.zip",
                           use_container_width=True)
        st.markdown(f"""<div class="stats">
          <div class="stat"><b>{len(a.reels)}</b><span>REELS &amp; CLIPS</span></div>
          <div class="stat"><b>{len(a.linkedin_posts)}</b><span>LINKEDIN POSTS</span></div>
          <div class="stat"><b>{len(srts)}</b><span>SUBTITLE FILES</span></div>
          <div class="stat"><b>{meta["minutes"]:.0f}<small style="font-size:1rem"> min</small></b><span>SOURCE LENGTH</span></div>
        </div>""", unsafe_allow_html=True)

        t1, t2, t3 = st.tabs([f"🎞️  Reels · {len(a.reels)}", f"💼  LinkedIn · {len(a.linkedin_posts)}",
                              f"💬  Subtitles · {len(srts)}"])

        for i, r in enumerate(a.reels, 1):
            with t1.container(border=True):
                left, right = st.columns([1, 2.1], gap="large")
                clip = run / f"clip{i}" / f"reel{i}.mp4"
                if clip.exists():
                    left.video(str(clip))
                else:
                    left.markdown(f'<div class="phone">{esc(r.hook)}</div>', unsafe_allow_html=True)
                timing = (f'<span class="badge">{mmss(r.start)} → {mmss(r.end)}</span>'
                          f'<span class="badge">{r.end - r.start:.0f}s</span>') if r.end > r.start else ""
                right.markdown(f"""<div class="badges"><span class="badge hot">Reel {i:02}</span>{timing or '<span class="badge">Script to film</span>'}</div>
                    <div class="reel-title">{esc(r.title)}</div><div class="hook">“{esc(r.hook)}”</div>
                    <div class="beats">{"".join(f"<span>{esc(b)}</span>" for b in r.on_screen_text)}</div>""",
                               unsafe_allow_html=True)
                with right.expander("🎤  Spoken script"):
                    st.code(r.script, language=None, wrap_lines=True)
                right.caption("CAPTION — click the copy icon")
                right.code(f"{r.caption}\n\n{' '.join(r.hashtags)}", language=None, wrap_lines=True)
                if clip.exists():
                    right.download_button("⬇️  Download clip", clip.read_bytes(), clip.name, key=f"clip{i}")

        for i, p in enumerate(a.linkedin_posts, 1):
            who = a.linkedin_authors[i - 1] if i <= len(a.linkedin_authors) else "You"
            with t2.container(border=True):
                st.markdown(f"""<div class="li"><div class="av">{esc(who[:1])}</div><div><b>{esc(who)}</b><small>Creator · now · 🌐</small></div>
                    <div class="n">Post {i} · {len(p):,} chars</div></div>""", unsafe_allow_html=True)
                st.code(p, language=None, wrap_lines=True)

        with t3:
            if not srts:
                st.info("Subtitles are generated for video and audio sources.")
            cols = st.columns(3)
            for k, f in enumerate(srts):
                with cols[k % 3].container(border=True):
                    lang = f.name.split(".")[1]
                    st.markdown(f'<div class="reel-title" style="margin:0">{esc(lang.title())}</div>'
                                f'<small class="muted">{f.read_text("utf-8").count("-->")} lines · .srt</small>',
                                unsafe_allow_html=True)
                    st.download_button("⬇️  Download", f.read_bytes(), f.name, key=f.name, use_container_width=True)

    st.markdown('<div class="foot">Made with Claude · Whisper · ffmpeg</div>', unsafe_allow_html=True)


if __name__ == "__main__":  # streamlit runs this file as __main__; `import app` (pages, tests) gets helpers only
    st.set_page_config(page_title="AI Content Engine", page_icon="🎬", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.navigation([st.Page(repurpose_page, title="Repurpose", icon="🎬", default=True),
                   st.Page("commenter.py", title="Commenter", icon="💬")]).run()
