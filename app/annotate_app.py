"""Annotation app for Azerbaijani film segments.

Run from the project root:
    streamlit run app/annotate_app.py

Pick a batch file, enter your annotator ID, listen, click a label. Every click
is saved to data/processed/azerbaijani/annotations/<batch>__<annotator>.csv, so
you can stop and continue at any time. Two people should label the same batch
independently; `python src/annotation_agreement.py` then compares them.
"""
from __future__ import annotations

import io
import re
import sys
from pathlib import Path

import pandas as pd
import soundfile as sf
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from datasets import load_audio  # noqa: E402
from train import resolve_manifest_filepath  # noqa: E402

BATCHES = ROOT / "data/processed/azerbaijani/annotation_batches"
OUT = ROOT / "data/processed/azerbaijani/annotations"
EMOTIONS = ["neutral", "happy", "sad", "angry"]
EXCLUDE_REASONS = ["unclear emotion", "music / noise", "overlapping speakers", "not speech", "other"]
COLUMNS = ["segment_id", "annotator", "decision", "label", "speaker_id", "notes"]

st.set_page_config(page_title="Azerbaijani annotation", page_icon="🎧", layout="centered")
st.title("Azerbaijani emotion annotation")

batches = sorted(BATCHES.glob("*.csv"))
if not batches:
    st.error(f"No batch files in {BATCHES}. Run `python src/make_annotation_batches.py`.")
    st.stop()

with st.sidebar:
    batch_path = st.selectbox("Batch", batches, format_func=lambda p: p.stem)
    annotator = st.text_input("Your annotator ID (e.g. dilara, habib, vusat)").strip().lower()
    st.markdown(
        "**Guide**\n\n"
        "- Label the *voice*, not the plot or the words.\n"
        "- One clear speaker only; otherwise exclude.\n"
        "- Exclude if music or noise masks the voice, or the emotion is unclear.\n"
        "- Reuse the same speaker name for the same character.\n"
        "- Do not look at the other annotator's file."
    )
if not re.fullmatch(r"[a-z0-9_]+", annotator or ""):
    st.info("Enter an annotator ID (letters, digits, underscore) to start.")
    st.stop()

batch = pd.read_csv(batch_path)
out_path = OUT / f"{batch_path.stem}__{annotator}.csv"
OUT.mkdir(parents=True, exist_ok=True)
done = pd.read_csv(out_path, dtype=str).fillna("") if out_path.exists() else pd.DataFrame(columns=COLUMNS)


def save(row: dict) -> None:
    global done
    done = pd.concat([done[done["segment_id"] != row["segment_id"]], pd.DataFrame([row])], ignore_index=True)
    done.to_csv(out_path, index=False)


labelled = set(done["segment_id"])
remaining = [i for i, sid in enumerate(batch["segment_id"]) if sid not in labelled]
st.progress(len(labelled) / len(batch), text=f"{len(labelled)} / {len(batch)} segments done")

if "pos" not in st.session_state or st.session_state.get("batch") != batch_path.name:
    st.session_state.pos = remaining[0] if remaining else 0
    st.session_state.batch = batch_path.name

pos = st.session_state.pos
row = batch.iloc[pos]
st.subheader(f"Segment {pos + 1} of {len(batch)} · {row['segment_id']}")
st.caption(f"{row['source_title']} · {row['start_seconds']:.2f}–{row['end_seconds']:.2f} s")

audio_path = resolve_manifest_filepath(str(row["filepath"]), batch_path, "azerbaijani", ROOT)
pad = st.checkbox("Play 1 s of context before and after", value=False)
start = max(0.0, float(row["start_seconds"]) - (1.0 if pad else 0.0))
end = float(row["end_seconds"]) + (1.0 if pad else 0.0)
clip = load_audio(audio_path, start, end)
buffer = io.BytesIO()
sf.write(buffer, clip, 16000, format="WAV")
st.audio(buffer.getvalue(), format="audio/wav")

previous = done[done["segment_id"] == row["segment_id"]]
prev = previous.iloc[0].to_dict() if len(previous) else {}
known_speakers = sorted(s for s in done["speaker_id"].unique() if s)
speaker = st.selectbox("Speaker (pick or type a new name below)", [""] + known_speakers,
                       index=([""] + known_speakers).index(prev.get("speaker_id", "")) if prev.get("speaker_id", "") in known_speakers else 0)
new_speaker = st.text_input("New speaker name (e.g. cennet, afet, narrator_2)").strip().lower().replace(" ", "_")
speaker_id = new_speaker or speaker
notes = st.text_input("Notes (optional)", value=prev.get("notes", ""))

if prev:
    st.info(f"Saved: {prev.get('decision')} {prev.get('label') or ''} {prev.get('speaker_id') or ''}")


def advance() -> None:
    labelled_now = set(done["segment_id"])
    nxt = [i for i, sid in enumerate(batch["segment_id"]) if sid not in labelled_now and i != pos]
    st.session_state.pos = nxt[0] if nxt else min(pos + 1, len(batch) - 1)


st.write("**Emotion in the voice**")
cols = st.columns(len(EMOTIONS))
for col, emotion in zip(cols, EMOTIONS):
    if col.button(emotion, width="stretch", key=f"e_{emotion}"):
        if not speaker_id:
            st.warning("Add a speaker name first (or exclude the segment).")
        else:
            save({"segment_id": row["segment_id"], "annotator": annotator, "decision": "keep",
                  "label": emotion, "speaker_id": speaker_id, "notes": notes})
            advance()
            st.rerun()

st.write("**Or exclude it**")
cols = st.columns(len(EXCLUDE_REASONS))
for col, reason in zip(cols, EXCLUDE_REASONS):
    if col.button(reason, width="stretch", key=f"x_{reason}"):
        save({"segment_id": row["segment_id"], "annotator": annotator, "decision": "exclude",
              "label": "", "speaker_id": "", "notes": (reason + "; " + notes).strip("; ")})
        advance()
        st.rerun()

nav = st.columns(2)
if nav[0].button("◀ Previous", width="stretch"):
    st.session_state.pos = max(0, pos - 1)
    st.rerun()
if nav[1].button("Skip ▶", width="stretch"):
    st.session_state.pos = min(len(batch) - 1, pos + 1)
    st.rerun()

st.caption(f"Saving to {out_path.relative_to(ROOT)}")
