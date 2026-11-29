import html
import importlib
import streamlit as st
import utils
import app

if not hasattr(app, "ACTIVE_MODEL"):
    importlib.reload(utils)
    importlib.reload(app)

from memory import record_feedback, get_feedback_summary

st.set_page_config(
    page_title="Crawl4AI Assistant",
    page_icon="🕸️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    color-scheme: light;
    --bg-canvas: #f7f2ed;
    --bg-surface: #fffdfb;
    --bg-subtle: #f3eae2;
    --border-soft: #e6d9ce;
    --border-hover: #c9b2a1;
    --text-primary: #2b1e1a;
    --text-secondary: #5e4941;
    --text-muted: #8a7066;
    --header-bg: #573C34;
    --chat-light: #926247;
    --chat-dark: #543731;
    --accent-soft: #f5ebe2;
    --accent-border: #dec7b6;
    --emerald: #10b981;
}

*, *::before, *::after { box-sizing: border-box; }

html, body, [class*="css"], .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
    background-color: var(--bg-canvas) !important;
    color: var(--text-primary) !important;
}

/* Hide default streamlit chrome */
[data-testid="collapsedControl"] { display: none !important; }
[data-testid="stSidebar"] { display: none !important; }
header[data-testid="stHeader"] { display: none !important; }
#MainMenu { display: none !important; }
footer { display: none !important; }

.main .block-container,
[data-testid="stMainBlockContainer"],
section.main > div.block-container {
    padding: 0.65rem 1.4rem 0.6rem !important;
    max-width: 1440px !important;
}

/* ── TOPNAV (#573C34 Sleek Espresso Header) ── */
.topnav {
    background: #573C34;
    border: 1px solid #483029;
    border-radius: 11px;
    box-shadow: 0 2px 10px rgba(84, 55, 49, 0.12);
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 18px;
    height: 48px;
    margin-bottom: 12px;
}

.nav-brand {
    display: flex;
    align-items: center;
    gap: 10px;
}

.nav-icon {
    width: 30px;
    height: 30px;
    background: #926247;
    border: 1px solid rgba(255, 255, 255, 0.2);
    border-radius: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 15px;
    flex-shrink: 0;
}

.nav-title {
    font-size: 15.5px;
    font-weight: 700;
    color: #fffdfb;
    letter-spacing: -0.02em;
}

.nav-pill {
    font-size: 11.5px;
    font-weight: 600;
    color: #f6e7da;
    background: rgba(255, 255, 255, 0.13);
    border: 1px solid rgba(255, 255, 255, 0.22);
    border-radius: 999px;
    padding: 4px 12px;
    letter-spacing: 0.01em;
}

.nav-status {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-size: 12px;
    font-weight: 600;
    color: #d1fae5;
    background: rgba(16, 185, 129, 0.16);
    border: 1px solid rgba(52, 211, 153, 0.35);
    border-radius: 999px;
    padding: 5px 13px;
}

.nav-dot {
    width: 7px;
    height: 7px;
    background: #34d399;
    border-radius: 50%;
    box-shadow: 0 0 0 3px rgba(52, 211, 153, 0.25);
    animation: pulse-dot 2.2s ease-in-out infinite;
}

@keyframes pulse-dot {
    0%, 100% { transform: scale(1); opacity: 0.9; }
    50% { transform: scale(1.18); opacity: 1; }
}

/* ── RIGHT SIDEBAR CARDS ── */
.panel-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-soft);
    border-radius: 13px;
    padding: 11px 14px;
    margin-bottom: 9px;
    box-shadow: 0 2px 8px rgba(84, 55, 49, 0.05);
}

.panel-label {
    font-size: 10px;
    font-weight: 700;
    color: var(--chat-light);
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 7px;
    display: block;
}

.pipeline-row {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 4px 0;
    font-size: 12px;
    font-weight: 500;
    color: var(--text-secondary);
    border-bottom: 1px solid #f3eae2;
}

.pipeline-row:last-child { border-bottom: none; padding-bottom: 0; }

.p-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--chat-light);
    box-shadow: 0 0 0 2px rgba(146, 98, 71, 0.16);
    flex-shrink: 0;
}

.model-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 4.5px 0;
    border-bottom: 1px solid #f3eae2;
    font-size: 12px;
}

.model-row:last-child { border-bottom: none; padding-bottom: 0; }
.model-key { color: var(--text-muted); font-weight: 500; }
.model-val {
    color: var(--chat-dark);
    background: var(--accent-soft);
    border: 1px solid var(--accent-border);
    border-radius: 6px;
    padding: 1.5px 8px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 600;
}

.feedback-box {
    background: var(--bg-subtle);
    border: 1px solid var(--border-soft);
    border-radius: 9px;
    padding: 8px 10px;
    font-size: 11.5px;
    color: var(--text-secondary);
    font-family: 'JetBrains Mono', monospace;
    line-height: 1.4;
}

/* ── EMPTY HERO ── */
.empty-wrap {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 16px 20px 10px;
}

.empty-icon-box {
    width: 52px;
    height: 52px;
    background: linear-gradient(135deg, #926247 0%, #573C34 100%);
    border: 1px solid #543731;
    border-radius: 15px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 24px;
    margin-bottom: 12px;
    box-shadow: 0 8px 20px rgba(84, 55, 49, 0.22);
}

.empty-h {
    font-size: 22px;
    font-weight: 700;
    color: var(--chat-dark);
    letter-spacing: -0.03em;
    margin-bottom: 6px;
}

.empty-p {
    font-size: 13.5px;
    color: var(--text-secondary);
    line-height: 1.55;
    max-width: 480px;
    margin-bottom: 6px;
}

/* ── CHAT CONTAINER & MESSAGES ── */
[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 16px !important;
}

/* Fit scrollable chat area to viewport so chat input aligns cleanly with sidebar bottom */
[data-testid="stMainBlockContainer"] [data-testid="stColumn"]:first-of-type [style*="490px"] {
    height: calc(100vh - 148px) !important;
    min-height: 360px !important;
}

[data-testid="stChatMessage"] {
    background: var(--bg-surface) !important;
    border: 1px solid var(--border-soft) !important;
    border-radius: 6px 16px 16px 16px !important;
    padding: 15px 18px !important;
    margin: 0 0 12px 0 !important;
    width: 100% !important;
    max-width: 100% !important;
    box-shadow: 0 2px 10px rgba(84, 55, 49, 0.05);
}

/* Compact right-aligned user chat bubble (#926247) so it looks like a chat bubble, not a header bar */
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]),
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: #926247 !important;
    border: 1px solid #7f533b !important;
    border-radius: 18px 18px 4px 18px !important;
    width: fit-content !important;
    min-width: 140px;
    max-width: 74% !important;
    margin: 2px 0 14px auto !important;
    padding: 10px 16px !important;
    box-shadow: 0 4px 12px rgba(146, 98, 71, 0.18) !important;
}

[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) p,
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) li,
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) strong,
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) p,
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) li,
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) strong {
    color: #fffdfb !important;
}

[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) code,
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) code {
    background: rgba(255, 255, 255, 0.16) !important;
    color: #fffdfb !important;
    border-color: rgba(255, 255, 255, 0.25) !important;
}

[data-testid="chatAvatarIcon-user"],
[data-testid="stChatMessageAvatarUser"] {
    background: rgba(255, 255, 255, 0.18) !important;
    color: #fffdfb !important;
    border: 1px solid rgba(255, 255, 255, 0.28) !important;
    border-radius: 10px !important;
    width: 32px !important;
    height: 32px !important;
}

[data-testid="chatAvatarIcon-assistant"],
[data-testid="stChatMessageAvatarAssistant"] {
    background: linear-gradient(135deg, #573C34 0%, #926247 100%) !important;
    color: #fffdfb !important;
    border-radius: 10px !important;
    width: 32px !important;
    height: 32px !important;
}

[data-testid="stChatMessage"] p {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 14.5px !important;
    line-height: 1.72 !important;
    color: var(--text-primary) !important;
}

[data-testid="stChatMessage"] h1,
[data-testid="stChatMessage"] h2,
[data-testid="stChatMessage"] h3 {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-weight: 700 !important;
    color: var(--chat-dark) !important;
    margin: 14px 0 6px !important;
}

[data-testid="stChatMessage"] code {
    font-family: 'JetBrains Mono', monospace !important;
    background: var(--accent-soft) !important;
    color: var(--chat-dark) !important;
    border: 1px solid var(--accent-border) !important;
    border-radius: 5px !important;
    padding: 1px 6px !important;
    font-size: 12.5px !important;
}

[data-testid="stChatMessage"] pre {
    background: #2b1d19 !important;
    border: 1px solid #543731 !important;
    border-radius: 11px !important;
    padding: 16px !important;
    margin: 10px 0 !important;
}

[data-testid="stChatMessage"] pre code {
    background: transparent !important;
    border: none !important;
    color: #f6ebe2 !important;
    font-size: 12.5px !important;
    padding: 0 !important;
}

[data-testid="stChatMessage"] ul,
[data-testid="stChatMessage"] ol {
    padding-left: 20px !important;
    color: var(--text-primary) !important;
    font-size: 14.5px !important;
    line-height: 1.75 !important;
}

/* ── BUTTONS (Suggestion chips, feedback pills, new conversation) ── */
[data-testid="stButton"] button {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    background: var(--bg-surface) !important;
    border: 1px solid var(--border-soft) !important;
    color: var(--chat-dark) !important;
    border-radius: 11px !important;
    padding: 9px 14px !important;
    transition: all 0.18s ease !important;
    box-shadow: 0 1px 3px rgba(84, 55, 49, 0.05) !important;
}

[data-testid="stButton"] button:hover {
    background: var(--accent-soft) !important;
    border-color: var(--chat-light) !important;
    color: var(--chat-dark) !important;
    transform: translateY(-1px);
    box-shadow: 0 4px 10px rgba(146, 98, 71, 0.14) !important;
}

[data-testid="stButton"] button[kind="primary"],
[data-testid="stButton"] button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(135deg, #573C34 0%, #543731 100%) !important;
    border-color: #543731 !important;
    color: #fffdfb !important;
    font-weight: 600 !important;
}

[data-testid="stButton"] button[kind="primary"]:hover,
[data-testid="stButton"] button[data-testid="stBaseButton-primary"]:hover {
    background: linear-gradient(135deg, #926247 0%, #573C34 100%) !important;
    border-color: #926247 !important;
    color: #fffdfb !important;
}

[data-testid="stChatMessage"] [data-testid="stButton"] button {
    padding: 3px 10px !important;
    border-radius: 8px !important;
    font-size: 13px !important;
    background: var(--bg-subtle) !important;
    transform: none !important;
}

.stCaption p {
    font-size: 11.5px !important;
    color: var(--text-muted) !important;
}

/* ── CHAT INPUT (crisp warm ivory surface + espresso text + #926247/#543731 send button) ── */
[data-testid="stChatInput"],
[data-testid="stChatInput"] > div,
[data-testid="stChatInput"] [data-testid="stChatInputTextArea"],
[data-testid="stChatInput"] [data-baseweb="textarea"],
[data-testid="stChatInput"] [data-baseweb="base-input"] {
    background: #fffdfb !important;
    background-color: #fffdfb !important;
    color: #2b1e1a !important;
    color-scheme: light !important;
}

[data-testid="stChatInput"] {
    border: 1.5px solid #d7c3b3 !important;
    border-radius: 15px !important;
    box-shadow: 0 5px 18px rgba(84, 55, 49, 0.08) !important;
    width: 100% !important;
    max-width: 100% !important;
    margin: 8px 0 0 0 !important;
    overflow: hidden !important;
}

[data-testid="stChatInput"]:focus-within {
    border-color: #926247 !important;
    box-shadow: 0 0 0 3px rgba(146, 98, 71, 0.2), 0 8px 22px rgba(84, 55, 49, 0.12) !important;
}

[data-testid="stChatInput"] textarea {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 14.5px !important;
    color: #2b1e1a !important;
    -webkit-text-fill-color: #2b1e1a !important;
    caret-color: #926247 !important;
    background: transparent !important;
    line-height: 1.5 !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #9b8276 !important;
    -webkit-text-fill-color: #9b8276 !important;
}

[data-testid="stChatInput"] [data-testid="stChatInputSubmitButton"] {
    background: linear-gradient(135deg, #926247 0%, #543731 100%) !important;
    color: #fffdfb !important;
    border-radius: 10px !important;
}

[data-testid="stChatInput"] [data-testid="stChatInputSubmitButton"]:hover {
    background: linear-gradient(135deg, #a67255 0%, #573C34 100%) !important;
}

[data-testid="stChatInput"] [data-testid="stChatInputSubmitButton"] svg {
    fill: #fffdfb !important;
    color: #fffdfb !important;
}
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "feedback" not in st.session_state:
    st.session_state.feedback = {}
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

SUGGESTED_QUERIES = [
    "How do I install Crawl4AI?",
    "What is AsyncWebCrawler?",
    "How to extract structured data?",
    "CSS selectors in extraction",
    "What is CrawlResult?",
    "Handle JavaScript pages",
]

# ── Top Navigation ────────────────────────────────────────────────────────────
st.markdown("""
<div class="topnav">
    <div class="nav-brand">
        <div class="nav-icon">🕸️</div>
        <div class="nav-title">Crawl4AI</div>
        <span class="nav-pill">Documentation Assistant</span>
    </div>
    <div class="nav-status">
        <div class="nav-dot"></div>
        <span>All systems online</span>
    </div>
</div>
""", unsafe_allow_html=True)

col_chat, col_panel = st.columns([3.2, 1], gap="medium")

# ── RIGHT SIDEBAR ─────────────────────────────────────────────────────────────
with col_panel:
    active_model_short = html.escape(getattr(app, "ACTIVE_MODEL", "openai/gpt-oss-20b").split("/")[-1])
    feedback_summary = html.escape(get_feedback_summary())

    st.markdown(f"""
    <div class="panel-card">
        <span class="panel-label">Pipeline</span>
        <div class="pipeline-row"><span class="p-dot"></span>Semantic · Pinecone</div>
        <div class="pipeline-row"><span class="p-dot"></span>BM25 keyword</div>
        <div class="pipeline-row"><span class="p-dot"></span>Rank Fusion · RRF</div>
        <div class="pipeline-row"><span class="p-dot"></span>Cross-encoder rerank</div>
        <div class="pipeline-row"><span class="p-dot"></span>Short + long memory</div>
        <div class="pipeline-row"><span class="p-dot"></span>Query rewriting</div>
        <div class="pipeline-row"><span class="p-dot"></span>Hallucination guard</div>
    </div>

    <div class="panel-card">
        <span class="panel-label">Model</span>
        <div class="model-row"><span class="model-key">LLM</span><span class="model-val">{active_model_short}</span></div>
        <div class="model-row"><span class="model-key">Embed</span><span class="model-val">MiniLM-L6</span></div>
        <div class="model-row"><span class="model-key">Rank</span><span class="model-val">ms-marco</span></div>
        <div class="model-row"><span class="model-key">Infra</span><span class="model-val">Groq + Pinecone</span></div>
    </div>

    <div class="panel-card">
        <span class="panel-label">Feedback</span>
        <div class="feedback-box">{feedback_summary}</div>
    </div>
    """, unsafe_allow_html=True)

    if st.button("↺  New conversation", type="primary", use_container_width=True):
        st.session_state.messages = []
        st.session_state.feedback = {}
        st.session_state.pending_prompt = None
        st.rerun()

# ── CHAT AREA ─────────────────────────────────────────────────────────────────
with col_chat:
    chat_box = st.container(height=490, border=False)

    with chat_box:
        if not st.session_state.messages:
            st.markdown("""
            <div class="empty-wrap">
                <div class="empty-icon-box">🕸️</div>
                <div class="empty-h">How can I help?</div>
                <div class="empty-p">
                    Ask anything about Crawl4AI — installation, async crawling,
                    data extraction, JavaScript handling, or the full API reference.
                </div>
            </div>
            """, unsafe_allow_html=True)

            _, chips_col, _ = st.columns([0.5, 4, 0.5])
            with chips_col:
                c_left, c_right = st.columns(2, gap="small")
                for idx, suggestion in enumerate(SUGGESTED_QUERIES):
                    target_col = c_left if idx % 2 == 0 else c_right
                    with target_col:
                        if st.button(suggestion, key=f"chip_{idx}", use_container_width=True):
                            st.session_state.messages.append({"role": "user", "content": suggestion})
                            st.session_state.pending_prompt = suggestion
                            st.rerun()

        for i, msg in enumerate(st.session_state.messages):
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

                if msg["role"] == "assistant":
                    feedback_key = f"feedback_{i}"
                    if feedback_key not in st.session_state.feedback:
                        c1, c2, _ = st.columns([1, 1, 10])
                        with c1:
                            if st.button("👍", key=f"up_{i}"):
                                st.session_state.feedback[feedback_key] = True
                                user_query = ""
                                if i > 0 and st.session_state.messages[i - 1]["role"] == "user":
                                    user_query = st.session_state.messages[i - 1]["content"]
                                record_feedback(user_query, msg["content"], was_helpful=True)
                                st.rerun()
                        with c2:
                            if st.button("👎", key=f"down_{i}"):
                                st.session_state.feedback[feedback_key] = False
                                user_query = ""
                                if i > 0 and st.session_state.messages[i - 1]["role"] == "user":
                                    user_query = st.session_state.messages[i - 1]["content"]
                                record_feedback(user_query, msg["content"], was_helpful=False)
                                st.rerun()
                    else:
                        val = st.session_state.feedback[feedback_key]
                        st.caption("✅ Helpful" if val else "❌ Not helpful")

        if st.session_state.pending_prompt:
            prompt_to_answer = st.session_state.pending_prompt
            st.session_state.pending_prompt = None
            with st.chat_message("assistant"):
                placeholder = st.empty()
                response = ""
                placeholder.markdown("_Searching documentation..._")
                try:
                    for token in app.rag_pipeline(prompt_to_answer):
                        response += token
                        placeholder.markdown(response)
                except Exception as exc:
                    placeholder.empty()
                    st.error(f"Failed to generate a response: {exc}")
                    response = ""
            if response:
                st.session_state.messages.append({"role": "assistant", "content": response})
                st.rerun()

    user_input = st.chat_input("Ask anything about Crawl4AI...")
    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        st.session_state.pending_prompt = user_input
        st.rerun()
