# app.py
import streamlit as st
st.set_page_config(page_title="Lecture Voice → Notes", layout="centered")
import os
import tempfile
import shutil
import math
import string
import traceback

# try optional deps
HAS_WHISPER = False
try:
    import whisper
    HAS_WHISPER = True
except Exception:
    HAS_WHISPER = False

# tokenizers (optional)
USE_NLTK = False
try:
    import nltk
    from nltk.tokenize import sent_tokenize, word_tokenize
    from nltk.corpus import stopwords
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords", quiet=True)
    STOPWORDS = set(stopwords.words("english"))
    USE_NLTK = True
except Exception:
    def sent_tokenize(text):
        return [s.strip() for s in text.replace("\r", " ").split(".") if s.strip()]
    def word_tokenize(s):
        return s.split()
    STOPWORDS = set()

def extractive_summary(text, max_sentences=8):
    if not text or not text.strip():
        return ""
    sentences = sent_tokenize(text)
    if len(sentences) <= max_sentences:
        return "\n• " + "\n• ".join(s.strip() for s in sentences if s.strip())

    freq = {}
    translator = str.maketrans("", "", string.punctuation)
    for sent in sentences:
        for w in word_tokenize(sent.lower()):
            w = w.translate(translator)
            if not w or w in STOPWORDS:
                continue
            freq[w] = freq.get(w, 0) + 1

    if not freq:
        picked = sentences[:max_sentences]
        return "\n• " + "\n• ".join(s.strip() for s in picked if s.strip())

    max_freq = max(freq.values())
    for w in freq:
        freq[w] = freq[w] / max_freq

    sent_scores = []
    for i, sent in enumerate(sentences):
        score = 0.0
        for w in word_tokenize(sent.lower()):
            w = w.translate(translator)
            if w in freq:
                score += freq[w]
        length = len(word_tokenize(sent)) or 1
        score = score / math.log(length + 1)
        sent_scores.append((i, score, sent))

    sent_scores.sort(key=lambda x: x[1], reverse=True)
    top = sorted(sent_scores[:max_sentences], key=lambda x: x[0])
    summary_sentences = [s for (_, _, s) in top]
    return "\n• " + "\n• ".join(s.strip() for s in summary_sentences if s.strip())

# Whisper loader (cached)
if HAS_WHISPER:
    @st.cache_resource
    def load_whisper_model(name: str):
        try:
            return whisper.load_model(name)
        except Exception:
            return None

# UI
st.title("Lecture Voice → Notes")
st.write("Upload audio or paste a transcript. Transcribe (if available) or summarize directly. Minimal and practical. ✅")

col_main, col_side = st.columns([3, 1])
with col_side:
    max_sents = st.number_input("Max bullets", min_value=3, max_value=20, value=8, step=1)
    show_transcript = st.checkbox("Show transcript", value=True)

with col_main:
    transcribe_status = "Available" if HAS_WHISPER else "Unavailable"
    st.caption(f"Transcription: {transcribe_status}")

    # model selection if whisper present
    model_choice = None
    if HAS_WHISPER:
        model_choice = st.selectbox("Model (choose smaller for low resources)", ("tiny", "base", "small"), index=0)
        whisper_model = load_whisper_model(model_choice)
        if whisper_model is None:
            st.warning("Model failed to load. Transcription disabled for now.")
            HAS_WHISPER = False
    else:
        st.info("Automatic audio transcription not enabled on this machine.")

    mode = st.radio("Input", ("Upload audio (transcribe)", "Paste/upload transcript"), index=0 if HAS_WHISPER else 1)

    transcript = ""
    uploaded_audio = None
    txt_file = None

    if mode == "Upload audio (transcribe)":
        uploaded_audio = st.file_uploader("Audio file (wav/mp3/m4a/mp4)", type=["wav", "mp3", "m4a", "mp4"])
        if uploaded_audio:
            st.audio(uploaded_audio)  # preview
            if st.button("Transcribe audio"):
                if not HAS_WHISPER:
                    st.error("Transcription unavailable. Paste transcript or enable Whisper + ffmpeg.")
                else:
                    if not shutil.which("ffmpeg"):
                        st.error("ffmpeg not found on PATH. Install ffmpeg to transcribe audio.")
                        with st.expander("Install instructions"):
                            st.code("pip install openai-whisper\npip install torch --index-url https://download.pytorch.org/whl/cpu\n# install ffmpeg via OS package manager or from ffmpeg.org")
                    else:
                        tmp_path = None
                        try:
                            with st.spinner("Transcribing — this may take time"):
                                suffix = os.path.splitext(uploaded_audio.name)[1]
                                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                                    tmp.write(uploaded_audio.getbuffer())
                                    tmp_path = tmp.name
                                res = whisper_model.transcribe(tmp_path)
                                transcript = res.get("text", "").strip()
                                st.success("Transcription complete ✅")
                        except Exception as e:
                            st.error("Transcription failed.")
                            st.text(traceback.format_exc())
                        finally:
                            try:
                                if tmp_path and os.path.exists(tmp_path):
                                    os.remove(tmp_path)
                            except Exception:
                                pass

    if mode == "Paste/upload transcript":
        transcript_input = st.text_area("Paste transcript here", height=200)
        txt_file = st.file_uploader("Or upload .txt", type=["txt"])
        if txt_file and not transcript_input.strip():
            try:
                transcript_input = txt_file.getvalue().decode("utf-8")
            except Exception:
                transcript_input = txt_file.getvalue().decode("latin-1")
        transcript = transcript_input.strip()

    if st.button("Generate Notes"):
        if not transcript:
            st.warning("No transcript available. Provide transcript or transcribe audio first.")
        else:
            with st.spinner("Creating summary..."):
                summary = extractive_summary(transcript, max_sentences=max_sents)
            st.success("Done ✅")
            if show_transcript:
                st.subheader("Transcript")
                st.text_area("Transcript", transcript, height=200)
            st.subheader("Study Notes")
            st.text_area("Notes (bullets)", summary, height=200)
            st.download_button("Download notes (.txt)", summary, file_name="notes.txt")

# subtle footer
st.markdown("---")
with st.expander("If you want transcription enabled"):
    st.write("Install Whisper + torch and ffmpeg on your machine. Use the 'tiny' model for best speed on limited hardware.")
