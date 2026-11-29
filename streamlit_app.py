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
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    color-scheme: light;
    --bg-canvas: #f4f6fb;
    --bg-surface: #ffffff;
    --bg-subtle: #f8fafc;
    --border-soft: #e2e8f0;
    --border-hover: #cbd5e1;
    --text-primary: #0f172a;
    --text-secondary: #475569;
    --text-muted: #64748b;
    --accent: #4f46e5;
    --accent-hover: #4338ca;
    --accent-soft: #eef2ff;
    --accent-border: #c7d2fe;
    --emerald: #10b981;
}

*, *::before, *::after { box-sizing: border-box; }

html, body, [class*="css"], .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    background-color: var(--bg-canvas) !important;
    color: var(--text-primary) !important;
}

/* Hide default streamlit chrome */
[data-testid="collapsedControl"] { display: none !important; }
[data-testid="stSidebar"] { display: none !important; }
header[data-testid="stHeader"] { display: none !important; }
#MainMenu { display: none !important; }
footer { display: none !important; }

.main .block-container {
    padding: 0.75rem 1.5rem 1rem !important;
    max-width: 1440px !important;
}

/* ── TOPNAV ── */
.topnav {
    background: var(--bg-surface);
    border: 1px solid var(--border-soft);
    border-radius: 14px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 20px;
    height: 58px;
    margin-bottom: 14px;
}

.nav-brand {
    display: flex;
    align-items: center;
    gap: 11px;
}

.nav-icon {
    width: 34px;
    height: 34px;
    background: linear-gradient(135deg, #1e1b4b 0%, #4f46e5 100%);
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 16px;
    box-shadow: 0 2px 6px rgba(79, 70, 229, 0.25);
    flex-shrink: 0;
}

.nav-title {
    font-size: 16px;
    font-weight: 700;
    color: var(--text-primary);
    letter-spacing: -0.02em;
}

.nav-pill {
    font-size: 11.5px;
    font-weight: 600;
    color: var(--accent);
    background: var(--accent-soft);
    border: 1px solid var(--accent-border);
    border-radius: 999px;
    padding: 3px 11px;
}

.nav-status {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-size: 12px;
    font-weight: 500;
    color: #047857;
    background: #ecfdf5;
    border: 1px solid #a7f3d0;
    border-radius: 999px;
    padding: 4px 12px;
}

.nav-dot {
    width: 7px;
    height: 7px;
    background: var(--emerald);
    border-radius: 50%;
    box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.2);
    animation: pulse-dot 2.2s ease-in-out infinite;
}

@keyframes pulse-dot {
    0%, 100% { transform: scale(1); opacity: 0.9; }
    50% { transform: scale(1.15); opacity: 1; }
}

/* ── RIGHT SIDEBAR CARDS ── */
.panel-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-soft);
    border-radius: 14px;
    padding: 14px 16px;
    margin-bottom: 12px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}

.panel-label {
    font-size: 10.5px;
    font-weight: 700;
    color: var(--text-muted);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 10px;
    display: block;
}

.pipeline-row {
    display: flex;
    align-items: center;
    gap: 9px;
    padding: 6px 0;
    font-size: 12.5px;
    font-weight: 500;
    color: var(--text-secondary);
    border-bottom: 1px solid #f1f5f9;
}

.pipeline-row:last-child { border-bottom: none; padding-bottom: 0; }

.p-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--emerald);
    flex-shrink: 0;
}

.model-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 7px 0;
    border-bottom: 1px solid #f1f5f9;
    font-size: 12.5px;
}

.model-row:last-child { border-bottom: none; padding-bottom: 0; }
.model-key { color: var(--text-muted); font-weight: 500; }
.model-val {
    color: var(--accent);
    background: var(--accent-soft);
    border: 1px solid var(--accent-border);
    border-radius: 6px;
    padding: 2px 8px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 500;
}

.feedback-box {
    background: var(--bg-subtle);
    border: 1px solid var(--border-soft);
    border-radius: 10px;
    padding: 10px 12px;
    font-size: 12px;
    color: var(--text-secondary);
    font-family: 'JetBrains Mono', monospace;
    line-height: 1.5;
}

/* ── EMPTY HERO ── */
.empty-wrap {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 36px 20px 22px;
}

.empty-icon-box {
    width: 60px;
    height: 60px;
    background: linear-gradient(135deg, #eef2ff 0%, #e0e7ff 100%);
    border: 1px solid var(--accent-border);
    border-radius: 18px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 28px;
    margin-bottom: 16px;
    box-shadow: 0 4px 14px rgba(79, 70, 229, 0.12);
}

.empty-h {
    font-size: 24px;
    font-weight: 700;
    color: var(--text-primary);
    letter-spacing: -0.03em;
    margin-bottom: 8px;
}

.empty-p {
    font-size: 14px;
    color: var(--text-secondary);
    line-height: 1.6;
    max-width: 480px;
    margin-bottom: 10px;
}

/* ── CHAT CONTAINER & MESSAGES ── */
[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 16px !important;
}

[data-testid="stChatMessage"] {
    background: var(--bg-surface) !important;
    border: 1px solid var(--border-soft) !important;
    border-radius: 14px !important;
    padding: 16px 20px !important;
    margin: 0 auto 12px !important;
    max-width: 820px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
}

[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    background: var(--accent-soft) !important;
    border-color: var(--accent-border) !important;
}

[data-testid="chatAvatarIcon-user"] {
    background: var(--accent) !important;
    color: #ffffff !important;
    border-radius: 9px !important;
    width: 32px !important;
    height: 32px !important;
}

[data-testid="chatAvatarIcon-assistant"] {
    background: linear-gradient(135deg, #1e1b4b 0%, #4f46e5 100%) !important;
    color: #ffffff !important;
    border-radius: 9px !important;
    width: 32px !important;
    height: 32px !important;
}

[data-testid="stChatMessage"] p {
    font-family: 'Inter', sans-serif !important;
    font-size: 14.5px !important;
    line-height: 1.7 !important;
    color: var(--text-primary) !important;
}

[data-testid="stChatMessage"] h1,
[data-testid="stChatMessage"] h2,
[data-testid="stChatMessage"] h3 {
    font-family: 'Inter', sans-serif !important;
    font-weight: 700 !important;
    color: var(--text-primary) !important;
    margin: 14px 0 6px !important;
}

[data-testid="stChatMessage"] code {
    font-family: 'JetBrains Mono', monospace !important;
    background: #f1f5f9 !important;
    color: #4338ca !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 5px !important;
    padding: 1px 6px !important;
    font-size: 12.5px !important;
}

[data-testid="stChatMessage"] pre {
    background: #0f172a !important;
    border-radius: 10px !important;
    padding: 16px !important;
    margin: 10px 0 !important;
}

[data-testid="stChatMessage"] pre code {
    background: transparent !important;
    border: none !important;
    color: #e2e8f0 !important;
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
    font-family: 'Inter', sans-serif !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    background: var(--bg-surface) !important;
    border: 1px solid var(--border-soft) !important;
    color: var(--text-primary) !important;
    border-radius: 10px !important;
    padding: 8px 14px !important;
    transition: all 0.15s ease !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03) !important;
}

[data-testid="stButton"] button:hover {
    background: var(--accent-soft) !important;
    border-color: var(--accent) !important;
    color: var(--accent) !important;
}

[data-testid="stChatMessage"] [data-testid="stButton"] button {
    padding: 3px 10px !important;
    border-radius: 8px !important;
    font-size: 13px !important;
    background: var(--bg-subtle) !important;
}

.stCaption p {
    font-size: 11.5px !important;
    color: var(--text-muted) !important;
}

/* ── CHAT INPUT (force light surface + crisp dark text across all Streamlit inner layers) ── */
[data-testid="stChatInput"],
[data-testid="stChatInput"] > div,
[data-testid="stChatInput"] [data-testid="stChatInputTextArea"],
[data-testid="stChatInput"] [data-baseweb="textarea"],
[data-testid="stChatInput"] [data-baseweb="base-input"] {
    background: #ffffff !important;
    background-color: #ffffff !important;
    color: #0f172a !important;
    color-scheme: light !important;
}

[data-testid="stChatInput"] {
    border: 1.5px solid #cbd5e1 !important;
    border-radius: 14px !important;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.06) !important;
    max-width: 820px !important;
    margin: 6px auto 0 !important;
    overflow: hidden !important;
}

[data-testid="stChatInput"]:focus-within {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(79, 70, 229, 0.14), 0 6px 18px rgba(15, 23, 42, 0.08) !important;
}

[data-testid="stChatInput"] textarea {
    font-family: 'Inter', sans-serif !important;
    font-size: 14.5px !important;
    color: #0f172a !important;
    -webkit-text-fill-color: #0f172a !important;
    caret-color: #4f46e5 !important;
    background: transparent !important;
    line-height: 1.5 !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #94a3b8 !important;
    -webkit-text-fill-color: #94a3b8 !important;
}

[data-testid="stChatInput"] [data-testid="stChatInputSubmitButton"] {
    background-color: var(--accent) !important;
    color: #ffffff !important;
    border-radius: 10px !important;
}

[data-testid="stChatInput"] [data-testid="stChatInputSubmitButton"]:hover {
    background-color: var(--accent-hover) !important;
}

[data-testid="stChatInput"] [data-testid="stChatInputSubmitButton"] svg {
    fill: #ffffff !important;
    color: #ffffff !important;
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

    if st.button("↺  New conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.feedback = {}
        st.session_state.pending_prompt = None
        st.rerun()

# ── CHAT AREA ─────────────────────────────────────────────────────────────────
with col_chat:
    chat_box = st.container(height=540, border=False)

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
