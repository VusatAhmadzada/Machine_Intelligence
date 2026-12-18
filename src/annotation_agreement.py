"""Compare two annotators on a batch and write the agreed labels.

    python src/annotation_agreement.py batch_01 annotator_a annotator_b

Reports the share of segments both kept, Cohen's kappa on the emotion label
(for segments both kept) and on the keep/exclude decision, and a confusion
table. Writes ``annotations/<batch>__adjudicated.csv`` in the manifest format:
a segment gets a label only when both annotators kept it with the same
emotion. Disagreements are listed so the team can discuss them; edit the
``label`` column of the adjudicated file afterwards if you resolve some.

With one annotator (``--single``) the labels are copied as single-annotator
labels and the report says so.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

AZ = Path("data/processed/azerbaijani")
EMOTIONS = ["neutral", "happy", "sad", "angry"]


def load(batch: str, annotator: str) -> pd.DataFrame:
    path = AZ / "annotations" / f"{batch}__{annotator}.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, dtype=str).fillna("").set_index("segment_id")


def agreement(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    both_keep = (a["decision"] == "keep") & (b["decision"] == "keep")
    report = {
        "segments_labelled_by_both": int(len(common)),
        "decision_agreement": float((a["decision"] == b["decision"]).mean()) if len(common) else 0.0,
        "decision_kappa": float(cohen_kappa_score(a["decision"], b["decision"])) if len(common) > 1 else float("nan"),
        "both_kept": int(both_keep.sum()),
    }
    if both_keep.sum() > 1:
        la, lb = a.loc[both_keep, "label"], b.loc[both_keep, "label"]
        report["label_agreement"] = float((la == lb).mean())
        report["label_kappa"] = float(cohen_kappa_score(la, lb, labels=EMOTIONS))
        report["confusion"] = pd.crosstab(la.rename("annotator_1"), lb.rename("annotator_2"))
    return report


def adjudicate(batch_frame: pd.DataFrame, a: pd.DataFrame, b: pd.DataFrame | None, names: list[str]) -> pd.DataFrame:
    out = batch_frame.set_index("segment_id").copy()
    out["label_annotator_1"] = a["label"].reindex(out.index).fillna("")
    out["label_annotator_2"] = b["label"].reindex(out.index).fillna("") if b is not None else ""
    keep_a = a["decision"].reindex(out.index).eq("keep")
    if b is None:
        agreed = keep_a
        label = out["label_annotator_1"]
    else:
        keep_b = b["decision"].reindex(out.index).eq("keep")
        agreed = keep_a & keep_b & out["label_annotator_1"].eq(out["label_annotator_2"])
        label = out["label_annotator_1"]
    reviewed = a["decision"].reindex(out.index).ne("") if b is None else (
        a["decision"].reindex(out.index).notna() & b["decision"].reindex(out.index).notna())
    out["label"] = label.where(agreed, "")
    out["speaker_id"] = a["speaker_id"].reindex(out.index).where(agreed, "")
    out["review_status"] = pd.Series("exclude", index=out.index).where(~agreed, "keep").where(reviewed, "")
    out["notes"] = ("annotators: " + "+".join(names)) + ("" if b is not None else " (single annotator)")
    return out.reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("batch")
    parser.add_argument("annotators", nargs="+")
    parser.add_argument("--single", action="store_true", help="accept one annotator's labels")
    args = parser.parse_args()
    batch_frame = pd.read_csv(AZ / "annotation_batches" / f"{args.batch}.csv")
    a = load(args.batch, args.annotators[0])
    b = None
    if len(args.annotators) >= 2:
        b = load(args.batch, args.annotators[1])
        report = agreement(a, b)
        for key, value in report.items():
            print(f"{key}:\n{value}" if key == "confusion" else f"{key}: {value}")
    elif not args.single:
        raise SystemExit("Give two annotators, or --single to accept one annotator's labels.")
    out = adjudicate(batch_frame, a, b, args.annotators)
    path = AZ / "annotations" / f"{args.batch}__adjudicated.csv"
    out.to_csv(path, index=False)
    print(f"{(out['review_status'] == 'keep').sum()} agreed labels written to {path}")
    print("Next: python src/prepare_azerbaijani.py  (picks up every *__adjudicated.csv)")


if __name__ == "__main__":
    main()
