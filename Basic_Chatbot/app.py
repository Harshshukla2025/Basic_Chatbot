
import os
import hashlib
from uuid import uuid4
from io import BytesIO

import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from streamlit_mic_recorder import mic_recorder
from gtts import gTTS

# Load environment variables
load_dotenv()

# Streamlit configuration
st.set_page_config(
    page_title="SHADOW AI",
    page_icon="🤖",
    layout="wide"
)

# API configuration
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    st.error("API key missing. Please check your .env file.")
    st.stop()

client = Groq(api_key=api_key)


# Initialize chat history
if "chats" not in st.session_state:
    first_chat_id = uuid4().hex

    st.session_state.chats = {
        first_chat_id: {
            "title": "New chat",
            "messages": []
        }
    }

    st.session_state.active_chat_id = first_chat_id

if "processed_audio" not in st.session_state:
    st.session_state.processed_audio = None


# Create new chat
def create_chat():
    chat_id = uuid4().hex

    st.session_state.chats[chat_id] = {
        "title": "New chat",
        "messages": []
    }

    st.session_state.active_chat_id = chat_id


# Sidebar
with st.sidebar:
    st.title("💬 Chat History")

    if st.button("＋ New Chat", use_container_width=True):
        create_chat()
        st.rerun()

    st.divider()

    for chat_id, chat in reversed(
        list(st.session_state.chats.items())
    ):
        if st.button(
            chat["title"],
            key=f"chat-{chat_id}",
            use_container_width=True
        ):
            st.session_state.active_chat_id = chat_id
            st.rerun()

    st.divider()

    if st.button("🗑️ Clear Current Chat", use_container_width=True):
        active_chat = st.session_state.chats[
            st.session_state.active_chat_id
        ]

        active_chat["title"] = "New chat"
        active_chat["messages"] = []

        st.rerun()


# Active chat
active_chat = st.session_state.chats[
    st.session_state.active_chat_id
]

messages = active_chat["messages"]


# Main interface
st.title("🤖 SHADOW 1.0")
st.caption("Your Personal AI Assistant | Powered by Groq")

st.divider()


# Display previous messages
for message in messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# Voice input
st.subheader("🎙️ Talk to SHADOW")

audio = mic_recorder(
    start_prompt="🎤 Start Speaking",
    stop_prompt="⏹️ Stop Recording",
    just_once=True,
    key="voice_input"
)

voice_prompt = None

if audio and audio.get("bytes"):

    audio_hash = hashlib.md5(
        audio["bytes"]
    ).hexdigest()

    if st.session_state.processed_audio != audio_hash:

        st.session_state.processed_audio = audio_hash

        try:
            with st.spinner("Converting voice to text..."):

                transcription = client.audio.transcriptions.create(
                    file=("voice.webm", audio["bytes"]),
                    model="whisper-large-v3",
                    response_format="text"
                )

                voice_prompt = str(transcription).strip()

                if voice_prompt:
                    st.success(f"You said: {voice_prompt}")

        except Exception as e:
            st.error(f"Voice recognition error: {e}")


# Text input
text_prompt = st.chat_input("Ask SHADOW anything...")

prompt = text_prompt or voice_prompt


# Process user message
if prompt:

    if not messages:
        active_chat["title"] = (
            prompt.strip().replace("\n", " ")[:32]
        )

        if len(prompt.strip()) > 32:
            active_chat["title"] += "..."

    messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        try:
            with st.spinner("SHADOW is thinking..."):

                response = client.chat.completions.create(
                    model="openai/gpt-oss-120b",
                    messages=[
                        {
                            "role": "system",
                            "content": "You are SHADOW, a helpful AI assistant."
                        },
                        *messages
                    ],
                    max_completion_tokens=1024
                )

                answer = (
                    response.choices[0].message.content
                    or "No response generated."
                )

            st.markdown(answer)

            # Text-to-speech
            try:
                audio_buffer = BytesIO()

                tts = gTTS(
                    text=answer,
                    lang="en"
                )

                tts.write_to_fp(audio_buffer)

                st.audio(
                    audio_buffer.getvalue(),
                    format="audio/mp3"
                )

            except Exception as e:
                st.warning(f"Voice generation error: {e}")

            messages.append({
                "role": "assistant",
                "content": answer
            })

        except Exception as e:

            messages.pop()

            st.error(f"Error: {e}")

    st.rerun()
