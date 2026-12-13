"""Emotion timeline for long recordings.

The recording is split into speech segments with WebRTC VAD (falling back to
fixed windows when no speech is found), each segment is classified, and the
class probabilities are plotted against time.

This shows how *predicted* emotion changes through a recording. It is not an
escalation detector: no conversation-level escalation labels exist in this
project, so an escalation rule could not be validated.

    python src/timeline.py recording.wav --model english4_svm --output timeline.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import webrtcvad

from datasets import SAMPLE_RATE, load_audio
from inference import load_model, predict_proba, read_audio
from segment_audio import speech_regions

EMOTION_COLOURS = {
    "neutral": "#8A8FA3",
    "happy": "#E9A23B",
    "sad": "#4C78A8",
    "angry": "#D1495B",
}


def vad_segments(audio: np.ndarray, aggressiveness: int = 2, min_seconds: float = 0.8,
                 max_seconds: float = 4.0) -> list[tuple[float, float]]:
    """Speech regions (start, end) in seconds."""
    vad = webrtcvad.Vad(aggressiveness)
    frame = int(0.03 * SAMPLE_RATE)
    pcm = np.clip(audio * 32768, -32768, 32767).astype("<i2")
    flags = [vad.is_speech(pcm[i : i + frame].tobytes(), SAMPLE_RATE)
             for i in range(0, len(pcm) - frame + 1, frame)]
    return speech_regions(flags, len(audio) / SAMPLE_RATE, merge_gap_seconds=0.3, padding_seconds=0.1,
                          minimum_duration_seconds=min_seconds, maximum_duration_seconds=max_seconds)


def fixed_segments(duration: float, window: float = 3.0, hop: float = 3.0) -> list[tuple[float, float]]:
    starts = np.arange(0, max(duration - 0.5, 0) + 1e-9, hop)
    return [(round(s, 3), round(min(s + window, duration), 3)) for s in starts if min(s + window, duration) - s >= 0.5]


def emotion_timeline(audio: np.ndarray, model_name: str, segmentation: str = "vad",
                     min_seconds: float = 0.8, max_seconds: float = 4.0) -> pd.DataFrame:
    """One row per segment: start, end, predicted label, confidence and per-class probabilities."""
    duration = len(audio) / SAMPLE_RATE
    segments = vad_segments(audio, min_seconds=min_seconds, max_seconds=max_seconds) if segmentation == "vad" else []
    method = "vad"
    if not segments:
        segments, method = fixed_segments(duration, window=max_seconds, hop=max_seconds), "fixed"
    if not segments:
        segments, method = [(0.0, duration)], "whole"
    bundle = load_model(model_name)
    waves = [audio[int(s * SAMPLE_RATE) : int(e * SAMPLE_RATE)] for s, e in segments]
    proba = predict_proba(bundle, waves)
    labels = bundle["labels"]
    frame = pd.DataFrame(proba, columns=labels)
    frame.insert(0, "end", [e for _, e in segments])
    frame.insert(0, "start", [s for s, _ in segments])
    frame.insert(2, "prediction", [labels[i] for i in proba.argmax(1)])
    frame.insert(3, "confidence", proba.max(1))
    frame.attrs["segmentation"] = method
    frame.attrs["labels"] = labels
    frame.attrs["model"] = model_name
    return frame


def overall_prediction(timeline: pd.DataFrame) -> dict[str, float]:
    """Duration-weighted mean of the segment probabilities."""
    labels = timeline.attrs["labels"]
    weights = (timeline["end"] - timeline["start"]).to_numpy()
    mean = (timeline[labels].to_numpy() * weights[:, None]).sum(0) / weights.sum()
    return {label: float(p) for label, p in zip(labels, mean)}


def plot_timeline(audio: np.ndarray, timeline: pd.DataFrame, title: str = "", smooth: int = 1):
    labels = timeline.attrs["labels"]
    duration = len(audio) / SAMPLE_RATE
    fig, (ax_wave, ax_prob, ax_band) = plt.subplots(
        3, 1, figsize=(11, 5.2), sharex=True, gridspec_kw={"height_ratios": [1, 2.2, 0.45]}
    )
    step = max(1, len(audio) // 4000)
    t = np.arange(0, len(audio), step) / SAMPLE_RATE
    ax_wave.fill_between(t, -np.abs(audio[::step]), np.abs(audio[::step]), color="#B9B6C9", lw=0)
    for s, e in zip(timeline["start"], timeline["end"]):
        ax_wave.axvspan(s, e, color="#2B2550", alpha=0.08, lw=0)
    ax_wave.set_yticks([])
    ax_wave.set_ylabel("audio", rotation=0, ha="right", va="center", fontsize=9)

    mids = ((timeline["start"] + timeline["end"]) / 2).to_numpy()
    for label in labels:
        values = timeline[label].rolling(smooth, center=True, min_periods=1).mean() if smooth > 1 else timeline[label]
        ax_prob.plot(mids, values, marker="o", ms=3, lw=1.8, color=EMOTION_COLOURS.get(label, None), label=label)
    ax_prob.set_ylim(0, 1)
    ax_prob.set_ylabel("predicted probability")
    ax_prob.grid(axis="y", color="#E6E4EE", lw=0.8)
    ax_prob.legend(ncol=len(labels), loc="upper right", frameon=False, fontsize=9)

    for s, e, lab in zip(timeline["start"], timeline["end"], timeline["prediction"]):
        ax_band.axvspan(s, e, color=EMOTION_COLOURS.get(lab, "#999"), lw=0)
    ax_band.set_yticks([])
    ax_band.set_ylabel("top label", rotation=0, ha="right", va="center", fontsize=9)
    ax_band.set_xlabel("time (s)")
    ax_band.set_xlim(0, duration)
    for ax in (ax_wave, ax_prob, ax_band):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    if title:
        ax_wave.set_title(title, loc="left", fontsize=11)
    fig.tight_layout()
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot predicted emotion over time for a long recording.")
    parser.add_argument("audio", type=Path)
    parser.add_argument("--model", default="english4_svm")
    parser.add_argument("--start", type=float, default=None, help="optional start time (s)")
    parser.add_argument("--end", type=float, default=None, help="optional end time (s)")
    parser.add_argument("--output", type=Path, default=Path("timeline.png"))
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--smooth", type=int, default=1, help="moving average over N segments (display only)")
    args = parser.parse_args()

    if args.start is not None and args.end is not None:
        # read only the requested part (films are over 1 GB)
        audio = load_audio(str(args.audio), args.start, args.end)
    else:
        audio = read_audio(str(args.audio))
    timeline = emotion_timeline(audio, args.model)
    fig = plot_timeline(audio, timeline, title=f"{args.audio.name} — {args.model}", smooth=args.smooth)
    fig.savefig(args.output, dpi=150)
    if args.csv:
        timeline.to_csv(args.csv, index=False)
    print(timeline.round(3).to_string(index=False))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
