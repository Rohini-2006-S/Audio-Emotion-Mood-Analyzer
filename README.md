
# 🎙️ Audio Emotion & Mood Analyzer

An AI-powered web application that analyzes voice recordings and predicts vocal emotions using a pretrained deep learning model.

## Features

- Upload WAV, MP3 and FLAC audio files
- Predict vocal emotions: Happy, Sad, Angry and Neutral
- Display emotion confidence scores
- Extract audio features using Librosa
- Visualize audio waveforms and spectrograms
- Interactive web interface using Streamlit

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- Librosa
- NumPy
- Matplotlib
- Streamlit

## AI Model

Pretrained model: `superb/wav2vec2-base-superb-er`

The model performs speech emotion recognition.

## Installation

Clone the repository:

```bash
git clone https://github.com/Rohini-2006-S/Audio-Emotion-Mood-Analyzer.git
```

Move into the project folder:

```bash
cd Audio-Emotion-Mood-Analyzer
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Project Structure

```text
Audio-Emotion-Mood-Analyzer/
│
├── app.py
├── audio_analysis.py
├── emotion_model.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Limitations

- Predictions are estimates of vocal emotion, not a person's actual feelings.
- Performance may vary depending on recording quality, language and speaking style.
- The model is pretrained and has not been independently validated for every type of recording.

## Author

Rohini S Nair