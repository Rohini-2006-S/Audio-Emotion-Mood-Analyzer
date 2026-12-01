
from transformers import pipeline

# Pretrained model
MODEL_NAME = "superb/wav2vec2-base-superb-er"


# Load the model
def load_emotion_model():

    classifier = pipeline(
        "audio-classification",
        model=MODEL_NAME,
        device=-1
    )

    return classifier


# Predict emotion
def predict_emotion(classifier, audio, sr=16000):

    predictions = classifier(
        {
            "raw": audio,
            "sampling_rate": sr
        },
        top_k=4
    )

    return predictions
