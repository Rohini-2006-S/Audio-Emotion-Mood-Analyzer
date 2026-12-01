
import streamlit as st
import librosa
import io
import matplotlib.pyplot as plt

from audio_analysis import analyze_audio
from emotion_model import load_emotion_model, predict_emotion

# -------------------------------
# Page Configuration
# -------------------------------

st.set_page_config(
    page_title="Audio Emotion Analyzer",
    page_icon="🎙️",
    layout="wide"
)

st.title("🎙️ Audio Emotion & Mood Analyzer")

st.write(
    "Upload a voice recording to analyze its vocal emotion "
    "and audio characteristics."
)

st.info(
    "This application estimates vocal emotion, "
    "not a person's actual feelings."
)

# -------------------------------
# Load Emotion Model
# -------------------------------

@st.cache_resource
def get_model():
    return load_emotion_model()

# Emotion label mapping
emotion_names = {
    "hap": "Happy",
    "sad": "Sad",
    "ang": "Angry",
    "neu": "Neutral"
}

# -------------------------------
# Upload Audio
# -------------------------------

uploaded_file = st.file_uploader(
    "Upload your audio file",
    type=["wav", "mp3", "flac"]
)

# -------------------------------
# Analyze Audio
# -------------------------------

if uploaded_file is not None:

    st.audio(uploaded_file)

    if st.button("Analyze Audio"):

        try:
            with st.spinner("Analyzing your audio..."):

                # Load audio
                audio, sr = librosa.load(
                    io.BytesIO(uploaded_file.getvalue()),
                    sr=16000,
                    mono=True
                )

                if len(audio) < 2048:
                    st.error(
                        "Please upload a longer audio recording."
                    )
                    st.stop()

                # Extract audio features
                features, waveform, spectrogram = analyze_audio(
                    audio, sr
                )

                # Load model and predict emotion
                classifier = get_model()

                results = predict_emotion(
                    classifier, audio, sr
                )

                best_result = results[0]

                emotion = emotion_names.get(
                    best_result["label"].lower(),
                    best_result["label"]
                )

                confidence = best_result["score"] * 100

            # -------------------------------
            # Emotion Prediction
            # -------------------------------

            st.success("Audio analysis completed!")

            st.subheader("🎯 Emotion Prediction")

            col1, col2 = st.columns(2)

            col1.metric(
                "Predicted Emotion",
                emotion
            )

            col2.metric(
                "Confidence Score",
                f"{confidence:.2f}%"
            )

            # -------------------------------
            # Emotion Confidence Scores
            # -------------------------------

            st.subheader("📊 Emotion Confidence Scores")

            for result in results:

                label = result["label"].lower()

                name = emotion_names.get(
                    label, label
                )

                score = result["score"]

                st.write(
                    f"**{name}: {score * 100:.2f}%**"
                )

            # -------------------------------
            # Audio Features
            # -------------------------------

            st.subheader("🎵 Audio Features")

            for name, value in features.items():

                st.metric(name, value)

            # -------------------------------
            # Waveform
            # -------------------------------

            st.subheader("Audio Waveform")

            st.pyplot(waveform)

            plt.close(waveform)

            # -------------------------------
            # Spectrogram
            # -------------------------------

            st.subheader("Audio Spectrogram")

            st.pyplot(spectrogram)

            plt.close(spectrogram)

        except Exception as e:

            st.error("Unable to analyze the audio.")

            st.exception(e)

# -------------------------------
# Footer
# -------------------------------

st.divider()

st.caption(
    "Developed using Python, PyTorch, Hugging Face, "
    "Librosa and Streamlit."
)