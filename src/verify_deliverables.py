"""Check every number in the report, slides, speaking script and README.

Every decimal number and percentage in these documents must equal, after
rounding, a value in presentation/numbers.json, which report_numbers.py
generates from results/experiments. Run:  python verify_deliverables.py
Exit code 1 lists any number that cannot be traced to the experiment outputs.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [ROOT / "presentation/numbers.json"]
# decimals that are not results: model names (wav2vec 2.0) and the confidence level
NOT_RESULTS = {"2.0", "95%"}  # 95% = confidence level
NUMBER = re.compile(r"(?<![\w.])(\d+\.\d+|\d+(?:\.\d+)?(?:%| percent))(?![\w.]*\d)")


def allowed_values() -> set[str]:
    allowed: set[str] = set()

    def add(v: float) -> None:
        for d in (1, 2, 3):
            allowed.add(f"{v:.{d}f}")
        for d in (0, 1):
            allowed.add(f"{v:.{d}f}%")          # value already stored as a percentage
            allowed.add(f"{v:.{d}f} percent")

    def walk(obj) -> None:
        if isinstance(obj, bool):
            return
        if isinstance(obj, (int, float)):
            add(float(obj))
        elif isinstance(obj, str):
            for token in re.findall(r"\d+(?:\.\d+)?", obj.replace(",", "")):
                add(float(token))
        elif isinstance(obj, dict):
            for v in obj.values():
                walk(v)
        elif isinstance(obj, list):
            for v in obj:
                walk(v)

    for path in SOURCES:
        if path.exists():
            walk(json.loads(path.read_text()))
    return allowed


def document_texts() -> dict[str, str]:
    texts = {}
    pdf = ROOT / "report/final_report.pdf"
    if pdf.exists():
        out = subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True, text=True)
        body = out.stdout.split("References")[0]  # bibliography holds volume/page numbers, not results
        body = re.sub(r"(https?://|doi:)\S+(\n\S+/\S*)?", " ", body)  # links and DOIs, possibly wrapped
        body = re.sub(r"(?m)^(\s*)\d{1,2}\.\d(?=\s+[A-Z][a-z])", r"\1", body)  # section numbers
        texts["report/final_report.pdf"] = body
    pptx = ROOT / "presentation/slides.pptx"
    if pptx.exists():
        from pptx import Presentation
        parts = []
        for i, slide in enumerate(Presentation(pptx).slides, 1):
            for shape in slide.shapes:
                if shape.has_text_frame:
                    parts.append(f"[slide {i}] {shape.text_frame.text}")
                if getattr(shape, "has_chart", False) and shape.has_chart:
                    for plot in shape.chart.plots:
                        for series in plot.series:
                            parts.append(f"[slide {i} chart] " + " ".join(f"{v:g}" for v in series.values))
            if slide.has_notes_slide:
                parts.append(f"[slide {i} notes] {slide.notes_slide.notes_text_frame.text}")
        texts["presentation/slides.pptx"] = "\n".join(parts)
    texts["presentation/speaking_script.md"] = (ROOT / "presentation/speaking_script.md").read_text()
    readme = (ROOT / "README.md").read_text()
    texts["README.md (Main results)"] = readme.split("## Main results")[1].split("\n## ")[0]
    return texts


def main() -> None:
    allowed = allowed_values() | NOT_RESULTS
    problems, checked = [], 0
    for name, text in document_texts().items():
        for line in text.splitlines():
            for token in NUMBER.findall(line):
                checked += 1
                token = token.replace("%", "%")
                if token not in allowed:
                    problems.append(f"{name}: '{token}' in: {line.strip()[:110]}")
    print(f"checked {checked} numbers in the report, slides, script and README")
    if problems:
        print(f"{len(problems)} not found in the experiment outputs:")
        print("\n".join(problems))
        sys.exit(1)
    print("all numbers match the experiment outputs")


if __name__ == "__main__":
    main()
