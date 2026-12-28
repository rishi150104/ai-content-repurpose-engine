"""Commenter page: read a YouTube / LinkedIn / Instagram post, write comments to copy and post yourself."""
import base64
import html
import json

import streamlit as st
from pydantic import BaseModel

from app import (MODELS, PERSONA_FIELDS, PERSONA_FILE, POSTS_FIELD, ask, fetch_youtube, label, load_personas,
                 make_client, persona_boxes, persona_text, show_error)

COMMENT_TYPES = {  # comment type: what it is (shown in the app and sent to the model)
    "Witty": "A light, clever line that plays off something specific in the post.",
    "Question": "A genuine, thoughtful question that invites the author to reply.",
    "Helpful insight": "Adds a useful idea or angle the post didn't cover.",
    "Agree + add value": "Agrees with a specific point, then builds on it.",
    "Respectful counterpoint": "Politely offers a different view, with a reason.",
    "Personal experience": "A short, relevant moment from your own experience.",
    "Specific compliment": "Praises one concrete thing, never a generic \"great post\".",
    "Practical tip": "One actionable tip that complements the post.",
    "Encouragement": "Warm support for the author or what they're building.",
}
PLATFORM_RULES = {
    "YouTube": "Conversational and casual; you may reference a specific moment or idea from the video.",
    "LinkedIn": "Professional but human, 1-3 sentences, no hashtags, no emojis unless the post uses them.",
    "Instagram": "Short, warm and natural; an emoji or two is fine.",
}
LENGTHS = {"Short": "one or two short sentences", "Medium": "two to four sentences"}


# Ctrl+V anywhere on the page: hand pasted images to the page's file uploader, as if they had been picked there.
PASTE_JS = """
export default function () {
  const onPaste = (e) => {
    const images = [...(e.clipboardData?.files ?? [])].filter((f) => /^image\\/(png|jpeg|webp)$/.test(f.type));
    const typing = e.target.closest?.("input, textarea");
    if (!images.length || (typing && e.clipboardData.getData("text/plain"))) return;  // normal text paste
    const input = document.querySelector('[data-testid="stFileUploader"] input[type="file"]');
    if (!input) return;
    e.preventDefault();
    const dt = new DataTransfer();
    images.forEach((f, i) => dt.items.add(
      new File([f], `pasted-${Date.now()}-${i + 1}.${f.type.split("/")[1]}`, { type: f.type })));
    input.files = dt.files;
    input.dispatchEvent(new Event("change", { bubbles: true }));
  };
  document.addEventListener("paste", onPaste);
  return () => document.removeEventListener("paste", onPaste);
}
"""


class Comment(BaseModel):
    type: str
    text: str


class Comments(BaseModel):
    comments: list[Comment]


personas = load_personas()

st.markdown("""<div class="hero">
  <div class="eyebrow"><span><span class="dot"></span>AI Commenter</span><small>The Content Desk · Est. 2026</small></div>
  <h1>One post in.<br><em>The right comment</em> out.</h1>
  <p>Paste a YouTube link or drop a screenshot of a LinkedIn or Instagram post. Pick the kind of comment
     you want, then copy and post it yourself.</p>
</div>""", unsafe_allow_html=True)

with st.container(border=True):
    label("01", "The post")
    platform = st.segmented_control("Platform", list(PLATFORM_RULES), default="LinkedIn",
                                    label_visibility="collapsed") or "LinkedIn"
    url, shots = "", []
    if platform == "YouTube":
        url = st.text_input("Video link", placeholder="Paste a YouTube link…", label_visibility="collapsed")
    else:
        shots = st.file_uploader(f"Screenshot(s) of the {platform} post — press Ctrl+V to paste, or upload", type=["png", "jpg", "jpeg", "webp"],
                                 accept_multiple_files=True)
        st.components.v2.component("paste_images", js=PASTE_JS)()
        if shots:
            # inlined, not st.image: its media links failed on Streamlit Cloud, and its full-screen view had no visible close
            st.html('<div style="display:flex;flex-wrap:wrap;gap:.6rem">' + "".join(
                f'<img alt="Screenshot {i}" style="max-width:220px;max-height:220px;border:1px solid #D9D0C2" '
                f'src="data:{html.escape(f.type)};base64,{base64.b64encode(f.getvalue()).decode()}">'
                for i, f in enumerate(shots, 1)) + "</div>")
    context = st.text_area("Anything to add (optional)", height=80,
                           placeholder="e.g. the post's text, who the author is, what you want to get across")

    st.write("")
    label("02", "Who's commenting")
    chosen = persona_boxes(personas, "persona", st.columns(2))
    me = "" if chosen else st.text_area("Or describe someone else", height=68,
                                        placeholder="e.g. SaaS founder, friendly and direct")
    with st.expander("👤  Edit personas", expanded=not any(map(persona_text, personas))):
        with st.form("personas", border=False):
            edited = []
            for i, (p, tab) in enumerate(zip(personas, st.tabs([p["name"] for p in personas]))):
                name = tab.text_input("Name", p["name"], key=f"name_{i}").strip() or f"Person {i + 1}"
                edited.append({"name": name} | {
                    f: tab.text_area(f, p.get(f, ""), height=80, placeholder=hint, key=f"{f}_{i}").strip()
                    for f, hint in PERSONA_FIELDS.items()})
            if st.form_submit_button("Save personas"):
                PERSONA_FILE.write_text(json.dumps(edited, indent=2, ensure_ascii=False), encoding="utf-8")
                st.rerun()

    st.write("")
    label("03", "AI model")
    model_label = st.segmented_control("Model", list(MODELS), default="Opus 5.5", label_visibility="collapsed",
                                       format_func=lambda k: f"{k}  ·  {MODELS[k][1]}", key="c_model") or "Opus 5.5"

    st.write("")
    label("04", "What to write")
    types = st.multiselect("💬 Comment type", list(COMMENT_TYPES), format_func=lambda k: f"{k} — {COMMENT_TYPES[k]}",
                           placeholder="Any — let the AI pick a good mix")
    c1, c2 = st.columns(2, gap="large")
    n = c1.slider("Number of comments (each person)", 1, 10, 3)
    length = c2.segmented_control("Length", list(LENGTHS), default="Short") or "Short"

    st.write("")
    go = st.button("💬  Write my comments", type="primary", width="stretch",
                   disabled=not (url if platform == "YouTube" else shots or context))

if go:
    model = MODELS[model_label][0]
    type_rule = ("Pick a good mix of comment types." if not types else
                 "Use these comment types, spread evenly in this order:\n" +
                 "\n".join(f"  - {k}: {COMMENT_TYPES[k]}" for k in types))
    try:
        client = make_client(model)
        with st.spinner("Reading the post and writing comments…"):
            post = fetch_youtube(url) if platform == "YouTube" else (
                "(see the screenshot(s) above)" if shots else "(no screenshot; the post is described in extra_context)")
            images = [(f.getvalue(), f.type) for f in shots]
            sets = st.session_state.comment_sets = []  # [(person's name or "", Comments)]
            for p in chosen or [None]:
                who = (f"{p['name']}\n{persona_text(p, skip=POSTS_FIELD)}" if p else me or "a thoughtful professional in this space")
                others = "\n".join(f"- {c.text}" for _, done in sets for c in done.comments)
                prompt = f"""Write {n} comments for this {platform} post, for the commenter to post themselves.
<commenter>
{who}
</commenter>
Write in the commenter's own voice. If they gave real comments, those are the main guide to tone and outrank every
other style note: match their openings, sentence length, punctuation, humour, emoji habits and how they end, so a new
comment could sit in that list unnoticed. The [bracketed] notes only say what each one replied to. Don't reuse their
lines or lean on the same opening twice, and pick the register (business, casual, warm) that suits this post. Never invent experiences, results or facts about the commenter: use only what is stated above.
If a comment type needs an experience they haven't given, write from their opinion or expertise instead.
Platform style: {PLATFORM_RULES[platform]} The commenter's own style wins where the two conflict.
Length: {LENGTHS[length]} each.
{type_rule}

Each comment must reference something specific from the post. No generic praise ("Great post!"), no links,
no self-promotion, nothing that sounds like AI. Set each comment's type to the type it uses.

<post>
{post}
</post>
{f"<extra_context>{context}</extra_context>" if context else ""}
{f"Someone else is already posting these, so make different points in different words:{chr(10)}{others}" if others else ""}"""
                sets.append((p["name"] if p else "", ask(client, model, prompt, Comments, images=images)))
    except Exception as e:
        show_error(e)

for name, result in st.session_state.get("comment_sets", []):
    st.write("")
    if name:
        st.markdown(f'<div class="reel-title">{html.escape(name)}</div>', unsafe_allow_html=True)
    for i, c in enumerate(result.comments, 1):
        with st.container(border=True):
            st.markdown(f'<div class="badges"><span class="badge hot">Comment {i:02}</span>'
                        f'<span class="badge">{html.escape(c.type)}</span></div>', unsafe_allow_html=True)
            st.code(c.text, language=None, wrap_lines=True)

st.markdown('<div class="foot">Made with Claude · yt-dlp</div>', unsafe_allow_html=True)
