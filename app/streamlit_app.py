"""Interactive demo: speech emotion recognition for Azerbaijani and English audio.

Run from the project root:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from datasets import SAMPLE_RATE  # noqa: E402
from inference import MODEL_DESCRIPTIONS, available_models, load_model, read_audio  # noqa: E402
from timeline import EMOTION_COLOURS, emotion_timeline, overall_prediction, plot_timeline  # noqa: E402

EXAMPLES = ROOT / "app" / "examples"

st.set_page_config(page_title="Speech Emotion Demo", page_icon="🎙️", layout="wide")


@st.cache_data(show_spinner=False)
def decode(data: bytes) -> np.ndarray:
    return read_audio(io.BytesIO(data))


@st.cache_data(show_spinner=False)
def run_timeline(data: bytes, model: str, segmentation: str, min_s: float, max_s: float) -> pd.DataFrame:
    audio = decode(data)
    return emotion_timeline(audio, model, segmentation, min_s, max_s)


def wav_bytes(audio: np.ndarray) -> bytes:
    import soundfile as sf

    buffer = io.BytesIO()
    sf.write(buffer, audio, SAMPLE_RATE, format="WAV")
    return buffer.getvalue()


def confidence_chart(probs: dict[str, float]) -> None:
    for label, p in sorted(probs.items(), key=lambda kv: -kv[1]):
        colour = EMOTION_COLOURS.get(label, "#888")
        st.markdown(
            f"<div style='display:flex;align-items:center;gap:8px;margin:2px 0'>"
            f"<div style='width:70px'>{label}</div>"
            f"<div style='flex:1;background:#EEE;border-radius:4px;height:14px'>"
            f"<div style='width:{p*100:.1f}%;background:{colour};height:14px;border-radius:4px'></div></div>"
            f"<div style='width:48px;text-align:right'>{p:.0%}</div></div>",
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
st.title("Speech emotion recognition — Azerbaijani and English")
st.caption(
    "ECE6210 Machine Intelligence · Group 3. Models trained on acted speech (RAVDESS) and annotated "
    "Azerbaijani film clips. Not validated on real call-centre recordings."
)

models = available_models()
if not models:
    st.error("No trained models found. Run `python src/run_experiments.py --only final_models` first.")
    st.stop()

with st.sidebar:
    st.header("Model")
    default = "bilingual4_svm" if "bilingual4_svm" in models else models[0]
    main_model = st.selectbox("Main model", models, index=models.index(default),
                              format_func=lambda n: n.replace("_", " "))
    st.caption(MODEL_DESCRIPTIONS.get(main_model, ""))
    compare = st.multiselect("Compare with", [m for m in models if m != main_model],
                             format_func=lambda n: n.replace("_", " "))
    st.header("Segmentation")
    segmentation = st.radio("Split long audio by", ["vad", "fixed"],
                            format_func=lambda v: "speech detection (VAD)" if v == "vad" else "fixed windows")
    max_s = st.slider("Maximum segment length (s)", 2.0, 8.0, 4.0, 0.5)
    min_s = st.slider("Minimum segment length (s)", 0.3, 2.0, 0.8, 0.1)
    smooth = st.slider("Smooth timeline (segments, display only)", 1, 7, 1, 2)
    st.header("About the models")
    st.markdown(
        "- **english4** models: neutral, happy, sad, angry; trained on 24 RAVDESS actors.\n"
        "- **bilingual4** models: neutral, happy, sad, angry; trained on RAVDESS + 441 Azerbaijani film "
        "clips from 14 films. Use these for Azerbaijani audio.\n"
        "- Escalation detection is **not** included: there are no conversation-level labels to validate it."
    )

source = st.radio("Audio source", ["Upload a file", "Use an example"], horizontal=True)
data, name = None, None
if source == "Upload a file":
    upload = st.file_uploader("Azerbaijani or English recording", type=["wav", "flac", "ogg", "mp3"])
    if upload is not None:
        data, name = upload.getvalue(), upload.name
else:
    examples = sorted(EXAMPLES.glob("*.wav"))
    if examples:
        chosen = st.selectbox("Example", examples, format_func=lambda p: p.stem.replace("_", " "))
        data, name = chosen.read_bytes(), chosen.name
    else:
        st.info("No example files found in app/examples/.")

if data is None:
    st.stop()

try:
    audio = decode(data)
except ValueError as error:
    st.error(str(error))
    st.stop()

duration = len(audio) / SAMPLE_RATE
st.audio(wav_bytes(audio), format="audio/wav")
st.caption(f"{name} · {duration:.1f} s · resampled to 16 kHz mono")
if duration > 600:
    st.warning("Recordings longer than 10 minutes may take a while to process.")

with st.spinner("Analysing..."):
    timeline = run_timeline(data, main_model, segmentation, min_s, max_s)
overall = overall_prediction(timeline)
top = max(overall, key=overall.get)

col1, col2 = st.columns([1, 2])
with col1:
    st.subheader("Overall prediction")
    st.markdown(
        f"<div style='font-size:2rem;font-weight:700;color:{EMOTION_COLOURS.get(top, '#333')}'>{top}</div>",
        unsafe_allow_html=True,
    )
    st.caption("Duration-weighted average over all segments.")
    confidence_chart(overall)
with col2:
    st.subheader("Emotion timeline")
    st.caption(f"{len(timeline)} segments ({timeline.attrs['segmentation']} segmentation)")
    fig = plot_timeline(audio, timeline, smooth=smooth)
    st.pyplot(fig, clear_figure=True)

st.subheader("Segments")
table = timeline.copy()
table[["start", "end"]] = table[["start", "end"]].round(2)
labels = timeline.attrs["labels"]
table[labels + ["confidence"]] = table[labels + ["confidence"]].round(2)
st.dataframe(table, width="stretch", hide_index=True)
with st.expander("Play a segment"):
    i = st.number_input("Segment number (row, starting at 0)", 0, len(timeline) - 1, 0)
    s, e = timeline.loc[i, "start"], timeline.loc[i, "end"]
    st.audio(wav_bytes(audio[int(s * SAMPLE_RATE): int(e * SAMPLE_RATE)]), format="audio/wav")
    st.write(f"{s:.2f}–{e:.2f} s → **{timeline.loc[i, 'prediction']}** ({timeline.loc[i, 'confidence']:.0%})")

if compare:
    st.subheader("Model comparison")
    rows, preds = [], {main_model: timeline["prediction"].to_numpy()}
    for m in [main_model, *compare]:
        tl = timeline if m == main_model else run_timeline(data, m, segmentation, min_s, max_s)
        preds[m] = tl["prediction"].to_numpy()
        ov = overall_prediction(tl)
        rows.append({"model": m, "overall": max(ov, key=ov.get), **{k: round(v, 2) for k, v in ov.items()}})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    for m in compare:
        same = np.mean(preds[m] == preds[main_model])
        st.write(f"Segment-level agreement, {main_model} vs {m}: **{same:.0%}**")
    st.caption("Models with different label sets can only agree on shared emotions.")

st.divider()
st.caption(
    "Predictions are probabilities from models trained on acted English speech and a small set of annotated "
    "Azerbaijani film dialogue. They describe vocal expression, not a person's true feelings."
)
