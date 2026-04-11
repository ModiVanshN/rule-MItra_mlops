"""
Rule-Mitra — Gujarat Government Policy Chatbot
A beautiful conversational AI interface for querying Gujarat government schemes.
"""

import os
import time
import requests
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ─── Config ───────────────────────────────────────────────────────────────────

API_BASE = os.getenv("API_BASE_URL", "http://localhost:8001")

# ─── Page Config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Rule-Mitra | Gujarat Policy Assistant",
    page_icon="🏛️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ─── Premium CSS ──────────────────────────────────────────────────────────────

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* ─── Global Reset ─────────────────────────────────────────────── */
    *, *::before, *::after { box-sizing: border-box; }

    .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        background: linear-gradient(145deg, #0a0e1a 0%, #0f1729 40%, #131b2e 100%);
    }

    /* Hide Streamlit UI chrome */
    #MainMenu, footer, header { visibility: hidden; }
    .stDeployButton { display: none; }
    [data-testid="stToolbar"] { display: none; }
    [data-testid="stDecoration"] { display: none; }
    [data-testid="stStatusWidget"] { display: none; }

    /* ─── Hero Header ──────────────────────────────────────────────── */
    .hero-header {
        text-align: center;
        padding: 30px 20px 10px;
        position: relative;
    }
    .hero-header::before {
        content: '';
        position: absolute;
        top: 0; left: 50%;
        transform: translateX(-50%);
        width: 300px; height: 300px;
        background: radial-gradient(circle, rgba(99,102,241,0.12) 0%, transparent 70%);
        pointer-events: none;
        z-index: 0;
    }
    .hero-logo {
        font-size: 3rem;
        margin-bottom: 4px;
        position: relative;
        z-index: 1;
        animation: float 3s ease-in-out infinite;
    }
    @keyframes float {
        0%, 100% { transform: translateY(0); }
        50% { transform: translateY(-6px); }
    }
    .hero-title {
        font-size: 1.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #818cf8, #6366f1, #a78bfa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        letter-spacing: -0.5px;
        position: relative;
        z-index: 1;
    }
    .hero-subtitle {
        font-size: 0.9rem;
        color: #64748b;
        margin-top: 6px;
        font-weight: 400;
        position: relative;
        z-index: 1;
    }
    .hero-divider {
        width: 60px; height: 3px;
        background: linear-gradient(90deg, #6366f1, #a78bfa);
        border-radius: 4px;
        margin: 16px auto 0;
        position: relative;
        z-index: 1;
    }

    /* ─── Status Pill ──────────────────────────────────────────────── */
    .status-bar {
        display: flex;
        justify-content: center;
        gap: 12px;
        margin: 14px 0 8px;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 5px 14px;
        border-radius: 20px;
        font-size: 0.72rem;
        font-weight: 500;
        letter-spacing: 0.3px;
    }
    .pill-online {
        background: rgba(16,185,129,0.12);
        color: #34d399;
        border: 1px solid rgba(16,185,129,0.2);
    }
    .pill-offline {
        background: rgba(239,68,68,0.12);
        color: #f87171;
        border: 1px solid rgba(239,68,68,0.2);
    }
    .pill-dot {
        width: 7px; height: 7px;
        border-radius: 50%;
        display: inline-block;
    }
    .pill-dot.green {
        background: #34d399;
        box-shadow: 0 0 6px rgba(52,211,153,0.6);
        animation: pulse-dot 2s ease-in-out infinite;
    }
    .pill-dot.red {
        background: #f87171;
        box-shadow: 0 0 6px rgba(248,113,113,0.6);
    }
    @keyframes pulse-dot {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.4; }
    }

    /* ─── Chat Container ───────────────────────────────────────────── */
    .chat-container {
        max-width: 740px;
        margin: 0 auto;
        padding: 0 8px 120px;
    }

    /* ─── Chat Bubbles ─────────────────────────────────────────────── */
    .msg-row {
        display: flex;
        margin: 10px 0;
        animation: msg-in 0.35s cubic-bezier(0.16, 1, 0.3, 1);
    }
    @keyframes msg-in {
        from { opacity: 0; transform: translateY(12px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .msg-row.user { justify-content: flex-end; }
    .msg-row.bot { justify-content: flex-start; }

    .msg-avatar {
        width: 34px; height: 34px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.95rem;
        flex-shrink: 0;
        margin-top: 2px;
    }
    .msg-avatar.bot-avatar {
        background: linear-gradient(135deg, #312e81, #4338ca);
        margin-right: 10px;
        box-shadow: 0 2px 10px rgba(99,102,241,0.25);
    }
    .msg-avatar.user-avatar {
        background: linear-gradient(135deg, #0f766e, #14b8a6);
        margin-left: 10px;
        box-shadow: 0 2px 10px rgba(20,184,166,0.25);
    }

    .msg-bubble {
        max-width: 78%;
        padding: 13px 17px;
        line-height: 1.55;
        font-size: 0.89rem;
        position: relative;
    }
    .msg-bubble.user-bubble {
        background: linear-gradient(135deg, #4338ca, #6366f1);
        color: #f0f0ff;
        border-radius: 20px 20px 6px 20px;
        box-shadow: 0 3px 14px rgba(99,102,241,0.25);
    }
    .msg-bubble.bot-bubble {
        background: linear-gradient(135deg, #1e293b, #253347);
        color: #e2e8f0;
        border-radius: 20px 20px 20px 6px;
        border: 1px solid rgba(99,102,241,0.12);
        box-shadow: 0 3px 14px rgba(0,0,0,0.2);
    }

    .msg-meta {
        font-size: 0.65rem;
        color: #475569;
        margin-top: 5px;
        display: flex;
        gap: 8px;
        flex-wrap: wrap;
    }
    .msg-meta span {
        display: inline-flex;
        align-items: center;
        gap: 3px;
    }
    .meta-tag {
        background: rgba(99,102,241,0.1);
        color: #818cf8;
        padding: 1px 7px;
        border-radius: 6px;
        font-size: 0.62rem;
        font-weight: 600;
    }

    /* ─── Welcome Card ─────────────────────────────────────────────── */
    .welcome-card {
        background: linear-gradient(145deg, rgba(30,41,59,0.6), rgba(15,23,42,0.8));
        border: 1px solid rgba(99,102,241,0.12);
        border-radius: 20px;
        padding: 28px 24px;
        margin: 20px auto;
        max-width: 600px;
        text-align: center;
        backdrop-filter: blur(10px);
    }
    .welcome-emoji { font-size: 2.2rem; margin-bottom: 8px; }
    .welcome-title {
        font-size: 1.1rem;
        font-weight: 700;
        color: #e0e7ff;
        margin-bottom: 6px;
    }
    .welcome-text {
        font-size: 0.82rem;
        color: #94a3b8;
        line-height: 1.6;
        margin-bottom: 16px;
    }

    /* ─── Suggestion Chips ─────────────────────────────────────────── */
    .suggestions {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        justify-content: center;
        margin-top: 12px;
    }

    /* Override Streamlit button inside suggestions */
    .suggestion-btn button {
        background: rgba(99,102,241,0.08) !important;
        border: 1px solid rgba(99,102,241,0.2) !important;
        color: #a5b4fc !important;
        border-radius: 12px !important;
        padding: 8px 16px !important;
        font-size: 0.78rem !important;
        font-weight: 500 !important;
        transition: all 0.25s ease !important;
        white-space: nowrap !important;
    }
    .suggestion-btn button:hover {
        background: rgba(99,102,241,0.18) !important;
        border-color: rgba(99,102,241,0.4) !important;
        color: #c7d2fe !important;
        transform: translateY(-1px) !important;
        box-shadow: 0 4px 12px rgba(99,102,241,0.15) !important;
    }

    /* ─── Input Area ───────────────────────────────────────────────── */
    .input-area {
        position: fixed;
        bottom: 0;
        left: 0; right: 0;
        background: linear-gradient(180deg, transparent 0%, #0a0e1a 20%);
        padding: 20px 0 24px;
        z-index: 100;
    }
    .input-wrapper {
        max-width: 740px;
        margin: 0 auto;
        padding: 0 20px;
        display: flex;
        gap: 10px;
        align-items: flex-end;
    }

    /* Style the Streamlit text input */
    [data-testid="stTextInput"] {
        flex: 1;
    }
    [data-testid="stTextInput"] > div > div > input {
        background: rgba(30,41,59,0.8) !important;
        border: 1px solid rgba(99,102,241,0.2) !important;
        border-radius: 16px !important;
        color: #e2e8f0 !important;
        padding: 14px 20px !important;
        font-size: 0.88rem !important;
        font-family: 'Inter', sans-serif !important;
        backdrop-filter: blur(10px);
        transition: border-color 0.3s ease, box-shadow 0.3s ease !important;
    }
    [data-testid="stTextInput"] > div > div > input:focus {
        border-color: rgba(99,102,241,0.5) !important;
        box-shadow: 0 0 0 3px rgba(99,102,241,0.1), 0 4px 20px rgba(99,102,241,0.1) !important;
    }
    [data-testid="stTextInput"] > div > div > input::placeholder {
        color: #475569 !important;
    }
    [data-testid="stTextInput"] label { display: none !important; }

    /* Send button */
    .send-btn button {
        background: linear-gradient(135deg, #4338ca, #6366f1) !important;
        color: white !important;
        border: none !important;
        border-radius: 14px !important;
        padding: 12px 22px !important;
        font-size: 0.88rem !important;
        font-weight: 600 !important;
        cursor: pointer !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 14px rgba(99,102,241,0.3) !important;
        min-height: 48px !important;
    }
    .send-btn button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 20px rgba(99,102,241,0.4) !important;
    }

    /* ─── Typing indicator ─────────────────────────────────────────── */  
    .typing-indicator {
        display: flex;
        align-items: center;
        gap: 4px;
        padding: 8px 0;
    }
    .typing-dot {
        width: 7px; height: 7px;
        background: #6366f1;
        border-radius: 50%;
        animation: typing-bounce 1.4s infinite;
    }
    .typing-dot:nth-child(2) { animation-delay: 0.2s; }
    .typing-dot:nth-child(3) { animation-delay: 0.4s; }
    @keyframes typing-bounce {
        0%, 60%, 100% { transform: translateY(0); opacity: 0.4; }
        30% { transform: translateY(-8px); opacity: 1; }
    }

    /* ─── Scrollbar ────────────────────────────────────────────────── */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb {
        background: rgba(99,102,241,0.2);
        border-radius: 3px;
    }
    ::-webkit-scrollbar-thumb:hover { background: rgba(99,102,241,0.4); }

    /* ─── Footer branding ──────────────────────────────────────────── */
    .footer-brand {
        text-align: center;
        font-size: 0.68rem;
        color: #334155;
        padding: 8px 0 4px;
        letter-spacing: 0.5px;
    }

    /* Fix Streamlit column gaps */
    [data-testid="stHorizontalBlock"] { gap: 8px !important; }

    /* Hide default sidebar toggle */
    [data-testid="stSidebarCollapsedControl"] { display: none; }
</style>
""", unsafe_allow_html=True)


# ─── API Helper ───────────────────────────────────────────────────────────────

def call_chat_api(message: str) -> dict:
    """Send message to Rule-Mitra API and return response."""
    try:
        resp = requests.post(
            f"{API_BASE}/chat",
            json={"message": message},
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()
    except requests.ConnectionError:
        return {"error": True, "response": "Cannot connect to Rule-Mitra API. Please make sure the server is running."}
    except requests.Timeout:
        return {"error": True, "response": "Request timed out. The server might be busy."}
    except Exception as e:
        return {"error": True, "response": f"Something went wrong: {str(e)}"}


def check_health() -> dict:
    """Quick health check on the API."""
    try:
        resp = requests.get(f"{API_BASE}/health", timeout=5)
        return resp.json()
    except Exception:
        return {"status": "offline"}


# ─── Session State ────────────────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []
if "input_key" not in st.session_state:
    st.session_state.input_key = 0


# ─── Header ──────────────────────────────────────────────────────────────────

health = check_health()
is_online = health.get("status") == "healthy"
rag_ready = health.get("rag_ready", False)
vec_count = health.get("rag_vectors", 0)

st.markdown("""
<div class="hero-header">
    <div class="hero-logo">🏛️</div>
    <h1 class="hero-title">Rule-Mitra</h1>
    <p class="hero-subtitle">Your AI Assistant for Gujarat Government Policies & Schemes</p>
    <div class="hero-divider"></div>
</div>
""", unsafe_allow_html=True)

# Status pills
if is_online:
    rag_pill = f'<span class="status-pill pill-online"><span class="pill-dot green"></span>RAG Active · {vec_count} docs</span>' if rag_ready else ''
    st.markdown(f"""
    <div class="status-bar">
        <span class="status-pill pill-online"><span class="pill-dot green"></span>Online</span>
        {rag_pill}
    </div>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
    <div class="status-bar">
        <span class="status-pill pill-offline"><span class="pill-dot red"></span>Offline — Start the API server</span>
    </div>
    """, unsafe_allow_html=True)

# ─── Chat Area ───────────────────────────────────────────────────────────────

st.markdown('<div class="chat-container">', unsafe_allow_html=True)

# Welcome card (shown when no messages)
if not st.session_state.messages:
    st.markdown("""
    <div class="welcome-card">
        <div class="welcome-emoji">🙏</div>
        <div class="welcome-title">Namaste! How can I help you today?</div>
        <div class="welcome-text">
            I know about Gujarat government schemes, policies, and benefits.<br/>
            Ask me about education scholarships, farmer schemes, women welfare, and more.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Suggestion chips
    suggestions = [
        "What is Vahli Dikri Yojana?",
        "Farmer insurance schemes",
        "Kanya Kelavani Nidhi?",
        "Namo Lakshmi Yojana benefits",
        "How to apply for Manav Kalyan?",
        "Girl education scholarships",
    ]

    cols = st.columns(3)
    for i, suggestion in enumerate(suggestions):
        with cols[i % 3]:
            st.markdown('<div class="suggestion-btn">', unsafe_allow_html=True)
            if st.button(suggestion, key=f"sug_{i}", use_container_width=True):
                st.session_state.messages.append({
                    "role": "user",
                    "content": suggestion,
                    "time": datetime.now().strftime("%I:%M %p"),
                })
                # Get response
                result = call_chat_api(suggestion)
                bot_msg = {
                    "role": "bot",
                    "content": result.get("response", "Sorry, I couldn't process that."),
                    "time": datetime.now().strftime("%I:%M %p"),
                    "source": result.get("source", ""),
                    "tag": result.get("tag", ""),
                    "confidence": result.get("confidence", 0),
                    "latency": result.get("latency_ms", 0),
                    "provider": result.get("rag_provider", ""),
                    "error": result.get("error", False),
                }
                st.session_state.messages.append(bot_msg)
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

# Render chat messages
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f"""
        <div class="msg-row user">
            <div class="msg-bubble user-bubble">{msg["content"]}</div>
            <div class="msg-avatar user-avatar">👤</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Format the response content with line breaks
        content = msg["content"].replace("\n", "<br/>")

        # Build metadata line
        meta_parts = []
        if msg.get("time"):
            meta_parts.append(f'<span>🕐 {msg["time"]}</span>')
        if msg.get("source") and not msg.get("error"):
            source_label = "🎯 Intent" if msg["source"] == "intent" else "🧠 RAG"
            meta_parts.append(f'<span>{source_label}</span>')
        if msg.get("tag") and msg["tag"] != "unknown" and not msg.get("error"):
            meta_parts.append(f'<span class="meta-tag">{msg["tag"]}</span>')
        if msg.get("confidence") and not msg.get("error"):
            conf = msg["confidence"]
            meta_parts.append(f'<span>{"🟢" if conf > 0.7 else "🟡" if conf > 0.4 else "🔴"} {conf:.0%}</span>')
        if msg.get("latency") and not msg.get("error"):
            meta_parts.append(f'<span>⚡ {msg["latency"]}ms</span>')
        if msg.get("provider"):
            meta_parts.append(f'<span>🤖 {msg["provider"]}</span>')

        meta_html = " ".join(meta_parts)

        st.markdown(f"""
        <div class="msg-row bot">
            <div class="msg-avatar bot-avatar">🏛️</div>
            <div>
                <div class="msg-bubble bot-bubble">{content}</div>
                <div class="msg-meta">{meta_html}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

# ─── Input Bar (Fixed at bottom) ─────────────────────────────────────────────

col_input, col_send = st.columns([6, 1])

with col_input:
    user_input = st.text_input(
        "Message",
        placeholder="Ask me about Gujarat government schemes...",
        key=f"msg_input_{st.session_state.input_key}",
        label_visibility="collapsed",
    )

with col_send:
    st.markdown('<div class="send-btn">', unsafe_allow_html=True)
    send_clicked = st.button("Send ↑", use_container_width=True, type="primary")
    st.markdown('</div>', unsafe_allow_html=True)

# Handle send
if send_clicked and user_input and user_input.strip():
    # Add user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_input.strip(),
        "time": datetime.now().strftime("%I:%M %p"),
    })

    # Call API
    result = call_chat_api(user_input.strip())

    # Add bot response
    bot_msg = {
        "role": "bot",
        "content": result.get("response", "Sorry, I couldn't process that."),
        "time": datetime.now().strftime("%I:%M %p"),
        "source": result.get("source", ""),
        "tag": result.get("tag", ""),
        "confidence": result.get("confidence", 0),
        "latency": result.get("latency_ms", 0),
        "provider": result.get("rag_provider", ""),
        "error": result.get("error", False),
    }
    st.session_state.messages.append(bot_msg)

    # Increment key to clear input
    st.session_state.input_key += 1
    st.rerun()

# ─── Bottom bar: Clear chat ──────────────────────────────────────────────────

if st.session_state.messages:
    st.markdown("<br/>", unsafe_allow_html=True)
    col_spacer, col_clear, col_spacer2 = st.columns([2, 1, 2])
    with col_clear:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.input_key += 1
            st.rerun()

# Footer
st.markdown("""
<div class="footer-brand">
    RULE-MITRA · GUJARAT GOVERNMENT POLICY ASSISTANT · POWERED BY AI
</div>
""", unsafe_allow_html=True)
