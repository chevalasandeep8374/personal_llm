import streamlit as st
import json
import numpy as np
import faiss
import os
import time
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
from gtts import gTTS
import tempfile
from functools import lru_cache

# ---------- CONFIG ----------
st.set_page_config(page_title="Personal ChatGPT", layout="wide")
genai.configure(api_key="AIzaSyBXLNN7-vxeEd0uLigVKEZ3FpxcGQNR-hU")  # your Gemini API key
HISTORY_FILE = "chat_history.json"

# ---------- LOAD PERSONAL DATA ----------
with open("personal_data.json", "r") as f:
    personal_data = json.load(f)

knowledge_base = []
for key, value in personal_data.items():
    if isinstance(value, dict):
        for sub_key, sub_val in value.items():
            knowledge_base.append(f"{sub_key}: {sub_val}")
    elif isinstance(value, list):
        for item in value:
            knowledge_base.append(f"{key}: {item}")
    else:
        knowledge_base.append(f"{key}: {value}")

# ---------- EMBEDDINGS + FAISS ----------
@st.cache_resource
def load_model_and_index():
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(knowledge_base)
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(np.array(embeddings))
    return model, index

model, index = load_model_and_index()

@st.cache_resource
def load_gemini():
    return genai.GenerativeModel('gemini-2.0-flash')

llm = load_gemini()

# ---------- HELPER FUNCTIONS ----------
@lru_cache(maxsize=200)
def get_answer(query):
    query_emb = model.encode([query])
    D, I = index.search(query_emb, k=3)
    context = "\n".join([knowledge_base[i] for i in I[0]])

    prompt = f"""
    You are a personal assistant for Sandeep.
    Use the context below to answer the question truthfully.
    If not found in context, say "I don’t know that."

    Context:
    {context}

    Question: {query}
    """
    response = llm.generate_content(prompt)
    return response.text.strip()

def save_history(history):
    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f)

def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r") as f:
            return json.load(f)
    return []

def text_to_speech(text):
    tts = gTTS(text)
    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    tts.save(tmp_file.name)
    return tmp_file.name

# ---------- STYLING (ChatGPT look) ----------
st.markdown("""
<style>
body {
    background-color: black;
    color: #e8e8e8;
    font-family: "Inter", sans-serif;
}
.chat-container {
    max-width: 800px;
    margin: auto;
    padding: 20px;
    border-radius: 12px;
}
.chat-bubble {
    display: flex;
    align-items: flex-start;
    margin-bottom: 20px;
}
.chat-bubble.user {
    flex-direction: row-reverse;
}
.avatar {
    width: 42px;
    height: 42px;
    border-radius: 50%;
    background-color: #10a37f;
    color: white;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: bold;
    margin: 0 10px;
}
.chat-message {
    padding: 12px 16px;
    border-radius: 10px;
    max-width: 70%;
    line-height: 1.5;
}
.user .chat-message {
    background-color: #0d9276;
    color: white;
}
.bot .chat-message {
    background-color: #2b2d31;
    color: #e8e8e8;
}
.input-container {
    position: fixed;
    bottom: 0;
    left: 0;
    right: 0;
    background-color: #343541;
    padding: 15px 0;
    border-top: 1px solid #3f4145;
}
input[type="text"] {
    width: 70%;
    padding: 12px;
    border-radius: 6px;
    border: none;
    outline: none;
    margin-right: 10px;
}
button {
    background-color: #10a37f;
    color: white;
    border: none;
    border-radius: 6px;
    padding: 10px 16px;
    cursor: pointer;
}
button:hover {
    background-color: #0d9276;
}
</style>
""", unsafe_allow_html=True)

# ---------- HEADER ----------
st.markdown("<h2 style='text-align:center; color:#10a37f;'>🤖 Your Personal Assistant</h2>", unsafe_allow_html=True)
st.caption("<p style='text-align:center;'>Ask anything about Sandeep — powered by Gemini & SentenceTransformer</p>", unsafe_allow_html=True)

# ---------- LOAD CHAT ----------
if "history" not in st.session_state:
    st.session_state.history = load_history()

# ---------- MAIN CHAT ----------
for chat in reversed(st.session_state.history):
    st.markdown(f"<div class='chat-bubble-user'>🧑 You: {chat['question']}</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='chat-bubble-bot'>🤖 Assistant: {chat['answer']}<br><small>⏱ {chat['time']}s</small></div>", unsafe_allow_html=True)
    st.markdown("<br><br>", unsafe_allow_html=True)

# ---------- INPUT ----------
st.markdown("<div class='input-container'>", unsafe_allow_html=True)
col1, col2 = st.columns([5, 1])
with col1:
    user_input = st.text_input("💬 Type your question here:", key="input", label_visibility="collapsed")
with col2:
    if st.button("Send 🚀"):
        if user_input.strip():
            with st.spinner("Thinking..."):
                start = time.time()
                reply = get_answer(user_input)
                end = time.time()
            st.session_state.history.append({
                "question": user_input,
                "answer": reply,
                "time": round(end - start, 2)
            })
            save_history(st.session_state.history)
            audio_path = text_to_speech(reply)
            st.audio(audio_path, format="audio/mp3")
            st.rerun()
st.markdown("</div>", unsafe_allow_html=True)
