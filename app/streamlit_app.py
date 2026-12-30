from pathlib import Path
import numpy as np
import librosa
import streamlit as st
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SR, N_MELS, HOP, T = 16000, 80, 320, 251
BASE = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE / "model" / "best_transformer_tuned.keras"
SAMPLES = BASE / "samples"

                                                                                

@keras.utils.register_keras_serializable(package="TORGO")

class Position(layers.Layer):
    def build(self, shape):
        self.pos = self.add_weight(name="pos", shape=(1, T, shape[-1]),
                                   initializer="random_normal", trainable=True)
    def call(self, x):
        return x + self.pos[:, :tf.shape(x)[1]]

@keras.utils.register_keras_serializable(package="TORGO")

class KeyMask(layers.Layer):
    def call(self, m):
        return tf.cast(m[:, None, None, :], tf.float32)

@keras.utils.register_keras_serializable(package="TORGO")

class Pool(layers.Layer):
    def call(self, inputs):
        x, m = inputs
        w = tf.cast(m, tf.float32)[:, :, None]
        return tf.reduce_sum(x * w, 1) / tf.maximum(tf.reduce_sum(w, 1), 1)

@keras.utils.register_keras_serializable(package="TORGO")

class SmoothSparseCE(keras.losses.Loss):
    def __init__(self, label_smoothing=0.1, name="smooth_sparse_ce", **kwargs):
        super().__init__(name=name, **kwargs)
        self.label_smoothing = label_smoothing
    def call(self, y_true, y_pred):
        y_one_hot = tf.one_hot(tf.cast(tf.reshape(y_true, [-1]), tf.int32), 2)
        return keras.losses.categorical_crossentropy(y_one_hot, y_pred, label_smoothing=self.label_smoothing)
    def get_config(self):
        cfg = super().get_config(); cfg.update({"label_smoothing": self.label_smoothing}); return cfg

@st.cache_resource

def load_model():
    return keras.models.load_model(MODEL_PATH)

def preprocess(path_or_file):
    audio, _ = librosa.load(path_or_file, sr=SR, mono=True)
    audio, _ = librosa.effects.trim(audio, top_db=30)
    audio = audio[: SR * 5]
    if len(audio) < 400 or np.max(np.abs(audio)) < 1e-7:
        raise ValueError("Audio is empty or silent.")
    audio = audio / np.max(np.abs(audio))
    mel = librosa.power_to_db(
        librosa.feature.melspectrogram(y=audio, sr=SR, n_fft=400, hop_length=HOP, n_mels=N_MELS),
        ref=np.max).T / 80.0
    k = min(T, len(mel))
    x = np.zeros((T, N_MELS), np.float32); x[:k] = mel[:k]
    mask = np.arange(T) < k
    return x, mask, mel

def predict(model, path_or_file):
    x, mask, mel = preprocess(path_or_file)
    probs = model.predict({"mel": x[None], "valid": mask[None]}, verbose=0)[0]
    labels = ["Control (Normal)", "Dysarthric (Abnormal)"]
    return labels[int(np.argmax(probs))], float(probs[0]), float(probs[1]), mel

st.set_page_config(page_title="TORGO Speech Transformer", page_icon="🎙️", layout="centered")
st.title("🎙️ TORGO Speech Transformer")
st.caption("Real-time binary speech classification · Control vs Dysarthric · Semester project by Syed Umair Ali")
st.info("Research demo only — corpus classification, not clinical diagnosis.")

if not MODEL_PATH.exists():
    st.error(f"Model file missing: {MODEL_PATH}. Put best_transformer_tuned.keras in the model/ folder.")
    st.stop()

model = load_model()

st.subheader("1) Try a sample recording")
sample_files = sorted(SAMPLES.glob("*.wav")) if SAMPLES.exists() else []
if sample_files:
    names = [f.name for f in sample_files]
    choice = st.selectbox("Sample (actual class in filename)", names)
    chosen = SAMPLES / choice
    st.audio(str(chosen))
    if st.button("Classify sample", type="primary"):
        label, p_control, p_dys, mel = predict(model, str(chosen))
        actual = "Dysarthric (Abnormal)" if "abnormal" in choice.lower() or "dysarthric" in choice.lower() else "Control (Normal)"
        c1, c2 = st.columns(2)
        c1.metric("Actual class", actual)
        c2.metric("Predicted by model", label)
        st.write(f"Control score: **{p_control:.3f}** · Dysarthric score: **{p_dys:.3f}**")
        st.progress(p_dys, text="Dysarthric score")
        st.image((mel.T - mel.min()) / (mel.max() - mel.min() + 1e-9),
                 caption="Log-Mel spectrogram (model input)", use_container_width=True)
else:
    st.warning("No sample WAVs in samples/ folder.")

st.subheader("2) Upload your own WAV")
uploaded = st.file_uploader("Upload a .wav file", type=["wav"])
if uploaded is not None:
    st.audio(uploaded)
    if st.button("Classify upload", type="primary"):
        label, p_control, p_dys, mel = predict(model, uploaded)
        st.metric("Predicted by model", label)
        st.write(f"Control score: **{p_control:.3f}** · Dysarthric score: **{p_dys:.3f}**")
        st.progress(p_dys, text="Dysarthric score")
        st.image((mel.T - mel.min()) / (mel.max() - mel.min() + 1e-9),
                 caption="Log-Mel spectrogram (model input)", use_container_width=True)

st.divider()
st.caption("Model: tuned Transformer encoder (2 blocks, d=128, 4 heads) on 80-band log-Mel features. "
           "Speaker-independent test: accuracy 73.7%, macro F1 0.675, AUC 0.643. "
           "Dataset: TORGO (University of Toronto), academic use, Rudzicz et al. 2012.")
