import html
from urllib.parse import urlsplit

import streamlit as st

# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Routy",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --------------------------------------------------
# RAG pipeline import (same contract as before)
# --------------------------------------------------

try:
    from src.rag_pipeline import answer_question

    pipeline_available = True
except (ModuleNotFoundError, ImportError):
    pipeline_available = False


# --------------------------------------------------
# Styles
# --------------------------------------------------

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Readex+Pro:wght@300;400;500;600&display=swap');

/* ---------- Background ---------- */
.stApp {
    direction: rtl;
    color: #FFFFFF;
    background:
        radial-gradient(620px 900px at 112% 42%, rgba(125, 210, 215, .95), rgba(70, 175, 205, .55) 45%, transparent 72%),
        radial-gradient(900px 520px at 78% 108%, rgba(8, 105, 185, .65), transparent 68%),
        linear-gradient(100deg, #011F7A 0%, #02307F 38%, #0653A0 72%, #0A68AE 100%);
    background-attachment: fixed;
}

html, body, [class*="css"], .stApp, button, textarea, input {
    font-family: 'Readex Pro', 'IBM Plex Sans Arabic', 'Segoe UI', Tahoma, Arial, sans-serif;
}

[data-testid="stAppViewContainer"],
[data-testid="stMain"] { background: transparent !important; }

header[data-testid="stHeader"],
section[data-testid="stSidebar"],
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapsedControl"],
#MainMenu, footer { display: none !important; }

.block-container {
    max-width: 860px;
    padding-top: 16vh;
    padding-bottom: 4rem;
}

.stApp p, .stApp li, .stApp label,
[data-testid="stMarkdownContainer"] p { color: #FFFFFF; }

/* ---------- Hero ---------- */
.hero { text-align: center; margin-bottom: 38px; }
.logo {
    display: inline-block;
    width: 64px; height: 56px;
    margin-bottom: 18px;
    background: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 56' fill='none'%3E%3Cpath d='M16 4H48A12 12 0 0 1 60 16V30A12 12 0 0 1 48 42H46L51 52L36 42H16A12 12 0 0 1 4 30V16A12 12 0 0 1 16 4Z' stroke='white' stroke-width='5' stroke-linejoin='round'/%3E%3Cellipse cx='23' cy='23' rx='5' ry='6.5' fill='white'/%3E%3Cellipse cx='41' cy='23' rx='5' ry='6.5' fill='white'/%3E%3C/svg%3E") center / contain no-repeat;
}
.hero-title {
    font-size: 30px;
    font-weight: 600;
    line-height: 1.5;
    color: #FFFFFF;
    margin: 0 0 6px;
    text-align: center;
}
.hero-sub {
    font-size: 17px;
    font-weight: 300;
    line-height: 1.8;
    color: rgba(255, 255, 255, .92);
    margin: 0;
    text-align: center;
}

/* ---------- The glass input box (the form itself) ---------- */
div[data-testid="stForm"] {
    position: relative !important;
    overflow: visible !important;
    border: 1.5px solid rgba(170, 215, 255, .5) !important;
    border-radius: 30px !important;
    padding: 22px 26px 94px !important;
    background: linear-gradient(to right,
        rgba(18, 36, 135, .55) 0%,
        rgba(28, 80, 178, .42) 58%,
        rgba(70, 170, 215, .50) 100%) !important;
    backdrop-filter: blur(22px) saturate(140%);
    -webkit-backdrop-filter: blur(22px) saturate(140%);
    box-shadow: 0 24px 60px rgba(0, 18, 90, .35), inset 0 1px 0 rgba(255, 255, 255, .28);
    transition: border-color .15s, box-shadow .15s;
}
div[data-testid="stForm"]:focus-within {
    border-color: rgba(210, 235, 255, .95) !important;
    box-shadow: 0 24px 60px rgba(0, 18, 90, .35), 0 0 0 3px rgba(190, 225, 255, .28);
}

/* KEY FIX 1: Streamlit's wrappers inside the form are "position: relative",
   which made the absolute buttons attach to them instead of the glass box.
   Make every wrapper static so the buttons anchor to the form itself. */
div[data-testid="stForm"] > div,
div[data-testid="stForm"] [data-testid="stVerticalBlock"],
div[data-testid="stForm"] [data-testid="stElementContainer"],
div[data-testid="stForm"] .element-container,
div[data-testid="stForm"] [data-testid="stMarkdown"],
div[data-testid="stForm"] [data-testid="stMarkdownContainer"],
div[data-testid="stForm"] [data-testid="stTextArea"] {
    position: static !important;
}
div[data-testid="stForm"] [data-testid="stVerticalBlock"] { gap: 0 !important; }

/* The elements that only hold absolutely-positioned decorations take no space */
div[data-testid="stForm"] [data-testid="stElementContainer"]:has(.tools),
div[data-testid="stForm"] [data-testid="stElementContainer"]:has([data-testid="stFormSubmitButton"]),
div[data-testid="stForm"] .element-container:has(.tools),
div[data-testid="stForm"] .element-container:has([data-testid="stFormSubmitButton"]) {
    height: 0 !important;
    min-height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
}

/* KEY FIX 2: kill the grey box around the text area (every nested layer) */
.stTextArea,
.stTextArea > div,
.stTextArea div,
[data-testid="stTextAreaRootElement"],
div[data-baseweb="textarea"],
div[data-baseweb="base-input"] {
    background: transparent !important;
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
    outline: none !important;
}
.stTextArea textarea {
    background: transparent !important;
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
    outline: none !important;
    resize: none !important;
    direction: rtl !important;
    text-align: right !important;
    font-size: 19px !important;
    font-weight: 300 !important;
    line-height: 1.9 !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    caret-color: #FFFFFF;
    padding: 4px 2px !important;
}
.stTextArea textarea:focus,
.stTextArea textarea:focus-visible {
    border: none !important;
    box-shadow: none !important;
    outline: none !important;
}
.stTextArea textarea::placeholder {
    color: rgba(150, 185, 245, .85) !important;
    -webkit-text-fill-color: rgba(150, 185, 245, .85) !important;
    opacity: 1 !important;
}
div[data-testid="InputInstructions"] { display: none !important; }

/* ---------- Tools row (right side, mirrored for Arabic) ---------- */
.tools {
    position: absolute;
    right: 26px; bottom: 22px;
    display: flex; gap: 12px;
    z-index: 2;
}
.tool {
    height: 48px;
    display: inline-flex; align-items: center; gap: 8px;
    border-radius: 999px;
    background: rgba(110, 140, 230, .30);
    border: 1px solid rgba(190, 215, 255, .35);
    color: #FFFFFF;
    font-size: 16px;
    font-weight: 400;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, .22);
    user-select: none;
}
.tool.pill  { padding: 0 20px 0 18px; }
.tool.round { width: 48px; justify-content: center; }

.ic { display: inline-block; width: 22px; height: 22px; background-repeat: no-repeat; background-position: center; background-size: contain; }
.ic-clip   { background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='white' stroke-width='1.8' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M21 11.5l-8.6 8.6a5.5 5.5 0 0 1-7.8-7.8l8.6-8.6a3.7 3.7 0 0 1 5.2 5.2l-8.6 8.6a1.8 1.8 0 0 1-2.6-2.6l8-8'/%3E%3C/svg%3E"); }
.ic-search { background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='white' stroke-width='1.8' stroke-linecap='round'%3E%3Ccircle cx='11' cy='11' r='7'/%3E%3Cpath d='M20 20l-4-4'/%3E%3C/svg%3E"); }
.ic-globe  { background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='white' stroke-width='1.6' stroke-linecap='round'%3E%3Ccircle cx='12' cy='12' r='9'/%3E%3Cpath d='M3 12h18'/%3E%3Cpath d='M12 3c2.6 2.6 3.8 5.6 3.8 9s-1.2 6.4-3.8 9c-2.6-2.6-3.8-5.6-3.8-9S9.4 5.6 12 3z'/%3E%3C/svg%3E"); }
.ic-wave   { background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='white' stroke-width='1.8' stroke-linecap='round'%3E%3Cpath d='M4 10v4M8 7v10M12 4v16M16 8v8M20 10v4'/%3E%3C/svg%3E"); }

/* ---------- Voice (decorative) + Send (left side) ---------- */
.voice {
    position: absolute;
    left: 86px; bottom: 22px;
    width: 48px; height: 48px;
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    background: linear-gradient(145deg, #7FD0F2, #4AA8E2);
    border: 1px solid rgba(220, 240, 255, .5);
    box-shadow: 0 4px 14px rgba(20, 110, 190, .35), inset 0 1px 0 rgba(255, 255, 255, .45);
    z-index: 2;
}

.stFormSubmitButton, div[data-testid="stFormSubmitButton"] {
    position: absolute !important;
    left: 26px !important;
    right: auto !important;
    bottom: 22px !important;
    width: auto !important;
    z-index: 3;
}
.stFormSubmitButton button, div[data-testid="stFormSubmitButton"] button {
    width: 48px !important; height: 48px !important; min-height: 0 !important;
    padding: 0 !important;
    border-radius: 50% !important;
    border: none !important;
    font-size: 0 !important;
    background:
        url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='white' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 19V5'/%3E%3Cpath d='M5 12l7-7 7 7'/%3E%3C/svg%3E") center / 24px no-repeat,
        linear-gradient(145deg, #86F47F, #4FDB5B) !important;
    box-shadow: 0 4px 16px rgba(60, 210, 90, .45), inset 0 1px 0 rgba(255, 255, 255, .5) !important;
}
.stFormSubmitButton button p, div[data-testid="stFormSubmitButton"] button p { font-size: 0 !important; }
.stFormSubmitButton button:hover,
.stFormSubmitButton button:active,
.stFormSubmitButton button:focus,
div[data-testid="stFormSubmitButton"] button:hover,
div[data-testid="stFormSubmitButton"] button:active,
div[data-testid="stFormSubmitButton"] button:focus {
    border: none !important;
    color: transparent !important;
    background:
        url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='white' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 19V5'/%3E%3Cpath d='M5 12l7-7 7 7'/%3E%3C/svg%3E") center / 24px no-repeat,
        linear-gradient(145deg, #86F47F, #4FDB5B) !important;
    filter: brightness(1.06);
}
.stFormSubmitButton button:focus-visible, div[data-testid="stFormSubmitButton"] button:focus-visible {
    outline: 3px solid rgba(255, 255, 255, .85) !important;
    outline-offset: 3px;
}

/* ---------- Results (same glass look) ---------- */
.panel {
    border: 1.5px solid rgba(170, 215, 255, .45);
    border-radius: 26px;
    background: linear-gradient(to right, rgba(18, 36, 135, .55), rgba(28, 80, 178, .45));
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    box-shadow: 0 20px 50px rgba(0, 18, 90, .30), inset 0 1px 0 rgba(255, 255, 255, .25);
}
.answer {
    margin-top: 30px;
    padding: 26px 30px;
    font-size: 18px;
    font-weight: 300;
    line-height: 2.1;
    color: #FFFFFF;
    text-align: right;
}
.src-title {
    font-size: 17px;
    font-weight: 500;
    margin: 30px 0 12px;
    text-align: right;
}
details.src {
    margin-bottom: 12px;
    overflow: hidden;
    border-radius: 20px;
}
details.src summary {
    list-style: none;
    cursor: pointer;
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    padding: 15px 18px;
    font-size: 15px;
    min-width: 0;
}
details.src summary::-webkit-details-marker { display: none; }
details.src summary:hover { background: rgba(255, 255, 255, .07); }
details.src summary:focus-visible {
    outline: 3px solid rgba(255, 255, 255, .8);
    outline-offset: -3px;
}
details.src summary::after {
    content: "‹";
    margin-right: auto;
    font-size: 20px;
    color: rgba(255, 255, 255, .8);
    transform: rotate(-90deg);
    transition: transform .15s;
}
details.src[open] summary::after { transform: rotate(90deg); }
.ref {
    flex: 0 0 28px;
    width: 28px;
    height: 28px;
    border-radius: 50%;
    background: rgba(110, 140, 230, .40);
    border: 1px solid rgba(190, 215, 255, .4);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 13px;
    font-weight: 500;
}
.src-name {
    flex: 1;
    min-width: 0;
    font-weight: 400;
    overflow-wrap: anywhere;
    text-align: right;
}
.score {
    flex: 0 0 auto;
    font-size: 12.5px;
    color: rgba(255, 255, 255, .85);
    direction: ltr;
}
.src-body {
    padding: 4px 22px 20px;
    min-width: 0;
}
.pid {
    font-size: 13px;
    color: rgba(255, 255, 255, .8);
    margin-bottom: 12px;
    text-align: right;
}
.source-link {
    display: block;
    direction: ltr;
    unicode-bidi: plaintext;
    text-align: left;
    color: #D8E8FF !important;
    font-size: 13px;
    margin-bottom: 15px;
    overflow-wrap: anywhere;
    word-break: break-word;
    text-decoration: underline;
}
.source-link:hover { color: #FFFFFF !important; }
.passage {
    font-size: 16px;
    font-weight: 300;
    line-height: 2;
    border-right: 2px solid rgba(190, 215, 255, .6);
    padding: 4px 14px 4px 0;
    text-align: right;
    overflow-wrap: anywhere;
    background: transparent !important;
    color: #FFFFFF;
}

/* ---------- Notices & spinner ---------- */
div[data-testid="stAlert"] {
    margin-top: 24px;
    background: linear-gradient(to right, rgba(18, 36, 135, .55), rgba(28, 80, 178, .45));
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border: 1.5px solid rgba(170, 215, 255, .45);
    border-radius: 20px;
    direction: rtl;
}
div[data-testid="stAlert"] * { color: #FFFFFF !important; }
div[data-testid="stSpinner"] * { color: #FFFFFF !important; }

@media (max-width: 640px) {
    .block-container { padding-top: 9vh; }
    .hero-title { font-size: 24px; }
    .tool.pill { padding: 0 14px; font-size: 14px; }
    .tools { gap: 8px; right: 18px; }
    .voice { left: 78px; }
    .stFormSubmitButton, div[data-testid="stFormSubmitButton"] { left: 18px !important; }
}
@media (prefers-reduced-motion: reduce) {
    * { transition: none !important; }
}
</style>
""",
    unsafe_allow_html=True,
)


# --------------------------------------------------
# Helpers
# --------------------------------------------------


def esc(value) -> str:
    """Escape text for safe HTML and keep line breaks."""
    return html.escape(str(value)).replace("\n", "<br>")


def render_source(index: int, source: dict) -> str:
    source_url = str(source.get("source", "")).strip()

    passage_id = esc(source.get("passage_id", "غير متاح"))
    text = esc(source.get("text", "لا يوجد نص متاح"))

    # Extract a readable website name from the URL.
    domain = "مصدر غير محدد"
    source_link = ""

    try:
        parsed_url = urlsplit(source_url)

        if parsed_url.scheme in ("http", "https") and parsed_url.hostname:
            domain = parsed_url.hostname
            safe_url = html.escape(source_url, quote=True)

            source_link = (
                f'<a class="source-link" href="{safe_url}" '
                f'target="_blank" rel="noopener noreferrer">'
                f'فتح المصدر الأصلي ↗</a>'
            )
    except ValueError:
        pass

    score_html = ""
    score = source.get("score")
    if score is not None:
        try:
            score_html = f'<span class="score">{float(score):.4f}</span>'
        except (TypeError, ValueError):
            score_html = ""

    citation = html.escape(str(source.get("citation", index)))

    return f"""
<details class="src panel">
    <summary>
        <span class="ref">{citation}</span>
        <span class="src-name" dir="ltr">{html.escape(domain)}</span>
        {score_html}
    </summary>
    <div class="src-body">
        <div class="pid">رقم الفقرة: {passage_id}</div>
        {source_link}
        <div class="passage">{text}</div>
    </div>
</details>
"""


# --------------------------------------------------
# Hero
# --------------------------------------------------

st.markdown(
    """
<div class="hero">
    <span class="logo" aria-hidden="true"></span>
    <div class="hero-title" role="heading" aria-level="1">أهلاً أنا Routy مساعدك الذكي</div>
    <p class="hero-sub">أخبرني بما يدور في ذهنك وسأبحث لك عن الإجابة.</p>
</div>
""",
    unsafe_allow_html=True,
)


# --------------------------------------------------
# Input box
# --------------------------------------------------

with st.form("question_form", border=False):
    question = st.text_area(
        "سؤالك",
        placeholder="اسأل أي شيء...",
        height=100,
        label_visibility="collapsed",
    )

    st.markdown(
        """
<div class="tools" aria-hidden="true">
    <span class="tool round"><i class="ic ic-clip"></i></span>
    <span class="tool pill"><i class="ic ic-search"></i>بحث عميق</span>
    <span class="tool pill"><i class="ic ic-globe"></i>بحث</span>
</div>
<div class="voice" aria-hidden="true"><i class="ic ic-wave"></i></div>
""",
        unsafe_allow_html=True,
    )

    submitted = st.form_submit_button("إرسال")


# --------------------------------------------------
# Process question
# --------------------------------------------------

if submitted:
    if not question.strip():
        st.session_state.pop("result", None)
        st.warning("اكتب سؤالك أولًا.")
    elif not pipeline_available:
        st.session_state.pop("result", None)
        st.info("المساعد قيد التجهيز، وسيعمل بعد ربط مكوّني البحث وتوليد الإجابة.")
    else:
        with st.spinner("جارٍ البحث عن الإجابة..."):
            try:
                st.session_state["result"] = answer_question(question)
            except Exception as error:
                st.session_state.pop("result", None)
                st.error(f"تعذّرت معالجة السؤال: {error}")


# --------------------------------------------------
# Results
# --------------------------------------------------

result = st.session_state.get("result")

if result:
    sources = result.get("sources", []) or []

    st.markdown(
        f'<div class="answer panel">{esc(result.get("answer", ""))}</div>',
        unsafe_allow_html=True,
    )

    if sources:
        cards = "".join(
            render_source(i, source)
            for i, source in enumerate(sources, start=1)
        )

        st.html(
            f'<div class="src-title">المصادر</div>{cards}'
        )
    else:
        st.info("لم تُحدَّد فقرات مستشهد بها في الإجابة.")
