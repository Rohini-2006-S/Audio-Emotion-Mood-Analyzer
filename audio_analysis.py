
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt

def analyze_audio(audio, sr=16000):

    # 1. Audio duration
    duration = librosa.get_duration(y=audio, sr=sr)

    # 2. MFCC
    mfcc = librosa.feature.mfcc(
        y=audio, sr=sr, n_mfcc=13
    )

    # 3. RMS Energy
    rms = librosa.feature.rms(y=audio)[0]

    # 4. Zero Crossing Rate
    zcr = librosa.feature.zero_crossing_rate(audio)[0]

    # 5. Spectral Centroid
    centroid = librosa.feature.spectral_centroid(
        y=audio, sr=sr
    )[0]

    # 6. Pitch estimation
    pitch = librosa.yin(
        audio, fmin=65, fmax=400, sr=sr
    )

    # Store extracted features
    features = {
        "Duration (seconds)": round(duration, 2),
        "MFCC Mean": round(float(np.mean(mfcc)), 2),
        "RMS Energy": round(float(np.mean(rms)), 4),
        "Zero Crossing Rate": round(float(np.mean(zcr)), 4),
        "Spectral Centroid (Hz)": round(float(np.mean(centroid)), 2),
        "Estimated Pitch (Hz)": round(float(np.median(pitch)), 2)
    }

    # Waveform visualization
    fig1, ax = plt.subplots(figsize=(10, 3))

    librosa.display.waveshow(audio, sr=sr, ax=ax)

    ax.set_title("Audio Waveform")
    ax.set_xlabel("Time")
    ax.set_ylabel("Amplitude")

    fig1.tight_layout()

    # Spectrogram visualization
    D = librosa.amplitude_to_db(
        np.abs(librosa.stft(audio)),
        ref=np.max
    )

    fig2, ax = plt.subplots(figsize=(10, 4))

    img = librosa.display.specshow(
        D, sr=sr,
        x_axis="time",
        y_axis="hz",
        ax=ax
    )

    ax.set_title("Audio Spectrogram")
    fig2.colorbar(img, ax=ax)
    fig2.tight_layout()

    return features, fig1, fig2