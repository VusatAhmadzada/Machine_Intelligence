#!/usr/bin/env python3
"""
Extract the selected ADA Azerbaijani emotion clips from a local ALL_VOICES folder.

ECE6210 Group 3. Copies the 400 selected clips (100 each of neutral, angry,
happy and sad, from 13 films; revised to use only files
present in the local ALL_VOICES folder) out of ALL_VOICES/newSong<row>_<segment>.wav.
It writes a manifest with checksums, an attribution file and one ZIP. The audio
bytes are copied unchanged; nothing in ALL_VOICES is modified.

Needs only Python 3 (built in on macOS, or from python.org). No extra packages.

    python3 extract_ada_clips.py                       # 400 primary clips
    python3 extract_ada_clips.py --include-reserves    # + 100 reserve clips
    python3 extract_ada_clips.py --source /path/to/ALL_VOICES --out ~/Desktop
    python3 extract_ada_clips.py --selection /path/to/ada_selection.csv

Source data and labels: U. Mammadli, A. Huseynova, L. Majid, S. Rustamov
(ADA University, 2023). Use only with the creators' permission.
"""
import argparse, csv, datetime, hashlib, os, shutil, sys, wave, zipfile
from pathlib import Path


ATTRIBUTION = """Azerbaijani speech-emotion clips selected for the ECE6210 Group 3 project.

Source audio, segmentation and emotion labels: Ulkar Mammadli, Aliya Huseynova,
Laman Majid and Samir Rustamov, ADA University (Label Studio annotations, 2023).
Related publication: "Cross-Linguistic Speech Emotion Detection Using
Convolutional Neural Networks", Proc. CSCI 2024, Springer CCIS, 2025,
pp. 299-310. https://doi.org/10.1007/978-3-031-95130-5_24

The audio comes from Azerbaijani films. Use only within the permission given
by the dataset creators. Do not redistribute or publish the audio.
"""


def wav_info(path):
    """Return (sample_rate, channels, seconds) using only the standard library."""
    try:
        with wave.open(str(path), "rb") as w:
            return w.getframerate(), w.getnchannels(), w.getnframes() / float(w.getframerate())
    except Exception:
        pass
    # Fallback for float / extensible WAV headers that the wave module rejects.
    try:
        with open(path, "rb") as f:
            data = f.read()
        if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
            return None, None, None
        pos, rate, ch, bits, n_bytes = 12, None, None, None, None
        while pos + 8 <= len(data):
            cid, size = data[pos:pos + 4], int.from_bytes(data[pos + 4:pos + 8], "little")
            body = data[pos + 8:pos + 8 + size]
            if cid == b"fmt ":
                ch = int.from_bytes(body[2:4], "little")
                rate = int.from_bytes(body[4:8], "little")
                bits = int.from_bytes(body[14:16], "little")
            elif cid == b"data":
                n_bytes = size
            pos += 8 + size + (size % 2)
        if rate and ch and bits and n_bytes is not None:
            return rate, ch, n_bytes / (rate * ch * bits / 8)
    except Exception:
        pass
    return None, None, None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="~/Downloads/ALL_VOICES", help="folder with newSong*_*.wav files")
    p.add_argument("--out", default="~/Downloads", help="where to write the export folder and ZIP")
    p.add_argument("--include-reserves", action="store_true", help="also export the 100 reserve clips")
    p.add_argument("--selection", default=str(Path(__file__).resolve().parents[1]
                                              / "data/processed/azerbaijani/ada_selection/ada_selection.csv"),
                   help="ada_selection.csv (private team file; default: its place in the project)")
    args = p.parse_args()

    source = Path(args.source).expanduser()
    out_root = Path(args.out).expanduser()
    if not source.is_dir():
        sys.exit(f"ALL_VOICES folder not found: {source}\nUse --source to point to it.")

    selection = Path(args.selection).expanduser()
    if not selection.is_file():
        sys.exit(f"Selection list not found: {selection}\nUse --selection to point to ada_selection.csv "
                 "(shared privately within the team; not in the public repository).")
    with open(selection, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not args.include_reserves:
        rows = [r for r in rows if r["role"] == "primary"]

    # Index the folder once (also finds files inside one level of subfolders).
    index = {}
    for f in list(source.glob("newSong*_*.wav")) + list(source.glob("*/newSong*_*.wav")):
        index.setdefault(f.name.lower(), f)
    print(f"Found {len(index)} newSong*.wav files in {source}")

    export = out_root / "ADA_selected_clips"
    if export.exists():
        shutil.rmtree(export)
    (export / "clips").mkdir(parents=True)

    report = []
    for i, r in enumerate(rows, 1):
        name = f"newSong{int(r['all_data_row'])}_{int(r['segment_index'])}.wav"
        src = index.get(name.lower())
        rec = dict(r, source_file=name, status="missing", sample_rate="", channels="",
                   seconds="", duration_check="", bytes="", sha256="")
        if src is not None:
            dst = export / "clips" / f"{r['clip_id']}.wav"
            shutil.copy2(src, dst)
            rate, ch, secs = wav_info(dst)
            expected = float(r["dur"])
            if secs is None:
                check = "unreadable_header"
            elif abs(secs - expected) <= 0.25:
                check = "ok"
            else:
                check = f"length_differs_by_{secs - expected:+.2f}s"
            rec.update(status="ok", sample_rate=rate or "", channels=ch or "",
                       seconds=round(secs, 3) if secs else "", duration_check=check,
                       bytes=dst.stat().st_size, sha256=sha256(dst))
        report.append(rec)
        if i % 100 == 0:
            print(f"  {i}/{len(rows)} processed")

    with open(export / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(report[0].keys()))
        w.writeheader()
        w.writerows(report)
    (export / "ATTRIBUTION.txt").write_text(
        ATTRIBUTION + f"\nExported: {datetime.datetime.now().isoformat(timespec='seconds')}\n")

    # Summary
    labels = ["neutral", "angry", "happy", "sad"]
    print("\n            " + "  ".join(f"{l:>7}" for l in labels))
    for role in sorted({r["role"] for r in report}):
        ok = [sum(1 for r in report if r["role"] == role and r["label"] == l and r["status"] == "ok") for l in labels]
        print(f"{role:>10}  " + "  ".join(f"{n:>7}" for n in ok))
    missing = [r for r in report if r["status"] != "ok"]
    odd = [r for r in report if r["status"] == "ok" and r["duration_check"] != "ok"]
    rates = sorted({str(r["sample_rate"]) for r in report if r["status"] == "ok"})
    print(f"\nexported {len(report) - len(missing)} of {len(report)} clips; sample rates: {', '.join(rates)}")
    if missing:
        print(f"MISSING ({len(missing)}): " + ", ".join(r["source_file"] for r in missing[:20])
              + (" ..." if len(missing) > 20 else ""))
    if odd:
        print(f"Length differs from the annotation for {len(odd)} clips (listed in manifest.csv, duration_check)")

    zip_path = out_root / "ADA_selected_clips.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(export.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(export.parent))
    print(f"\nZIP written: {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)")
    print(f"Folder for listening checks: {export}")


if __name__ == "__main__":
    main()
