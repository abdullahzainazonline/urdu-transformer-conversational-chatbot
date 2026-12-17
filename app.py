"""Interactive Streamlit web application for the Urdu Transformer Chatbot."""

import streamlit as st

from src.config import DEFAULT_REPORT_PATH, ModelConfig
from src.inference.engine import ChatbotEngine

st.set_page_config(
    page_title="اردو چیٹ بوٹ | Urdu Transformer Chatbot",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu:wght@400;700&display=swap');
    .urdu-text {
        font-family: 'Noto Nastaliq Urdu', serif;
        direction: rtl;
        text-align: right;
        line-height: 2.1;
    }
    .chat-bubble-user {
        background-color: #e8f5e9;
        color: #1b5e20;
        padding: 12px 16px;
        border-radius: 14px;
        margin: 8px 0;
        direction: rtl;
        text-align: right;
        font-family: 'Noto Nastaliq Urdu', serif;
        line-height: 2.0;
    }
    .chat-bubble-bot {
        background-color: #f1f3f4;
        color: #202124;
        padding: 12px 16px;
        border-radius: 14px;
        margin: 8px 0;
        direction: rtl;
        text-align: right;
        font-family: 'Noto Nastaliq Urdu', serif;
        line-height: 2.0;
        border-right: 4px solid #4CAF50;
    }
    .stTextInput input, .stTextArea textarea {
        direction: rtl;
        text-align: right;
        font-family: 'Noto Nastaliq Urdu', serif;
    }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_engine() -> ChatbotEngine:
    """Load and cache the Transformer ChatbotEngine."""
    return ChatbotEngine.from_pretrained()


# Sidebar Controls & Model Info
with st.sidebar:
    st.header("⚙️ Decoding Controls")
    strategy_label = st.selectbox(
        "Decoding Strategy (ڈیکوڈنگ حکمت عملی)",
        ["Beam Search (بیم سرچ)", "Nucleus Sampling (نیوکلیس)", "Greedy (گریڈی)"],
    )

    beam_width = 5
    temperature = 0.8
    top_p = 0.9

    if "Beam" in strategy_label:
        strategy = "beam"
        beam_width = st.slider("Beam Width", min_value=2, max_value=10, value=5)
    elif "Nucleus" in strategy_label:
        strategy = "nucleus"
        temperature = st.slider("Temperature", min_value=0.2, max_value=1.5, value=0.8, step=0.1)
        top_p = st.slider("Top-p (Nucleus)", min_value=0.5, max_value=1.0, value=0.9, step=0.05)
    else:
        strategy = "greedy"

    st.divider()
    st.subheader("🧠 Model Architecture")
    cfg = ModelConfig()
    st.markdown(
        f"- **Architecture**: Transformer Encoder-Decoder\n"
        f"- **d_model**: `{cfg.d_model}` | **Heads**: `{cfg.num_heads}`\n"
        f"- **Layers**: `{cfg.num_layers}` Enc / `{cfg.num_layers}` Dec\n"
        f"- **FFN Dim**: `{cfg.d_ff}` | **Max Len**: `{cfg.max_len}`"
    )

    if DEFAULT_REPORT_PATH.exists():
        with st.expander("📊 Evaluation Report"):
            st.code(DEFAULT_REPORT_PATH.read_text(encoding="utf-8"), language="text")

    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()


# Main Header
st.title("💬 اردو ٹرانسفارمر چیٹ بوٹ")
st.markdown(
    '<p class="urdu-text" style="font-size: 18px;">'
    "ملٹی ہیڈ اٹینشن اور اسپین کرپشن کے ساتھ پیور پائی ٹارچ میں تیار کردہ اردو چیٹ بوٹ"
    "</p>",
    unsafe_allow_html=True,
)

# Load model
with st.spinner("چیٹ بوٹ ماڈل لوڈ ہو رہا ہے..."):
    try:
        engine = load_engine()
        st.sidebar.success(
            f"Model ready on `{engine.device}` | Vocab: {len(engine.src_vocab):,} / {len(engine.tgt_vocab):,}"
        )
    except Exception as exc:
        st.error(f"Failed to load model: {exc}")
        st.stop()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Quick-start sample prompts
st.markdown("#### ✨ Quick Sample Prompts (نمونہ سوالات)")
sample_prompts = [
    "آپ کا نام کیا ہے؟",
    "آج موسم کیسا ہے؟",
    "پاکستان کا دارالحکومت کون سا ہے؟",
    "اس سے ہم کیا نتیجہ اخذ کر ٭ ٭",
]
cols = st.columns(len(sample_prompts))
selected_sample = None
for col, prompt in zip(cols, sample_prompts):
    if col.button(prompt, use_container_width=True):
        selected_sample = prompt

# Render chat history
for role, message in st.session_state.chat_history:
    if role == "user":
        st.markdown(f'<div class="chat-bubble-user"><strong>آپ:</strong> {message}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="chat-bubble-bot"><strong>بوٹ:</strong> {message}</div>', unsafe_allow_html=True)

# Chat input form
with st.form(key="chat_form", clear_on_submit=True):
    user_input = st.text_input(
        "اپنا پیغام اردو میں لکھیں:",
        placeholder="یہاں اردو میں بات کریں...",
    )
    submitted = st.form_submit_button("ارسال کریں (Send) 🚀")

active_prompt = selected_sample or (user_input.strip() if submitted and user_input.strip() else None)

if active_prompt:
    st.session_state.chat_history.append(("user", active_prompt))
    with st.spinner("جواب تیار ہو رہا ہے..."):
        reply = engine.generate(
            active_prompt,
            strategy=strategy,
            beam_width=beam_width,
            temperature=temperature,
            top_p=top_p,
        )
    st.session_state.chat_history.append(("bot", reply))
    st.rerun()
