"""Turn results/experiments/*.json into tables (CSV + Markdown) and figures (PNG).

    python src/make_figures.py
Writes results/tables/*.csv, results/figures/*.png and results/RESULTS.md.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from datasets import PROJECT_ROOT

RES = PROJECT_ROOT / "results"
EXP = RES / "experiments"
FIG = RES / "figures"
TAB = RES / "tables"

# categorical slots in fixed order (validated reference palette)
MODEL_COLOURS = {"logreg": "#257de0", "svm": "#f47230", "random_forest": "#00b894", "cnn": "#6a4ce2"}
MODEL_NAMES = {"majority": "Majority", "logreg": "Logistic regression", "svm": "SVM (RBF)",
               "random_forest": "Random forest", "cnn": "CNN (log-Mel)"}
FEATURE_NAMES = {"mfcc": "MFCC", "prosody": "Prosody", "mfcc_prosody": "MFCC + prosody", "log_mel": "log-Mel"}
TEXT, MUTED, GRID = "#191919", "#666666", "#E6E6E6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#BBBBBB", "axes.labelcolor": TEXT, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
})


def load(name: str) -> dict | None:
    path = EXP / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def fmt_ci(run: dict) -> str:
    lo, hi = run["macro_f1_ci95"]
    return f"{run['macro_f1']:.3f} [{lo:.2f}, {hi:.2f}]"


def runs_table(runs: dict, prefix_keys=("model", "features")) -> pd.DataFrame:
    rows = []
    for key, r in runs.items():
        parts = key.split("|")
        row = dict(zip(prefix_keys, parts))
        row.update({
            "accuracy": r["accuracy"], "macro_precision": r["macro_precision"], "macro_recall": r["macro_recall"],
            "macro_f1": r["macro_f1"],
            "macro_f1_ci95": f"[{r['macro_f1_ci95'][0]:.2f}, {r['macro_f1_ci95'][1]:.2f}]" if "macro_f1_ci95" in r else "",
            "n": r["n"],
        })
        for label, pc in r["per_class"].items():
            row[f"f1_{label}"] = pc["f1"]
        rows.append(row)
    return pd.DataFrame(rows)


def save_table(frame: pd.DataFrame, name: str) -> str:
    TAB.mkdir(parents=True, exist_ok=True)
    frame.to_csv(TAB / f"{name}.csv", index=False)
    return frame.astype(object).where(frame.notna(), None).to_markdown(index=False, floatfmt=".3f", missingval="—")


def bar_feature_model(block: dict, title: str, path: Path,
                      ylabel: str = "macro-F1 (95% CI, speaker bootstrap)", chance: float | None = None) -> None:
    runs = block["runs"]
    models = ["logreg", "svm", "random_forest"]
    feats = ["mfcc", "prosody", "mfcc_prosody"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    width = 0.2
    x = np.arange(len(feats) + 1)
    for i, m in enumerate(models):
        vals = [runs.get(f"{m}|{f}") for f in feats]
        ys = [v["macro_f1"] if v else np.nan for v in vals]
        err = np.array([[v["macro_f1"] - v["macro_f1_ci95"][0], v["macro_f1_ci95"][1] - v["macro_f1"]] if v else [0, 0]
                        for v in vals]).T
        ax.bar(x[:-1] + (i - 1) * width, ys, width * 0.92, color=MODEL_COLOURS[m], label=MODEL_NAMES[m],
               yerr=err, ecolor="#555555", capsize=2, error_kw={"lw": 0.8})
    cnn = runs.get("cnn|log_mel")
    if cnn:
        ax.bar(x[-1], cnn["macro_f1"], width * 0.92, color=MODEL_COLOURS["cnn"], label=MODEL_NAMES["cnn"],
               yerr=[[cnn["macro_f1"] - cnn["macro_f1_ci95"][0]], [cnn["macro_f1_ci95"][1] - cnn["macro_f1"]]],
               ecolor="#555555", capsize=2, error_kw={"lw": 0.8})
    maj = runs.get("majority|mfcc_prosody")
    if maj:
        ax.axhline(maj["macro_f1"], color=MUTED, ls="--", lw=1, label="Majority-class baseline")
    if chance is not None:
        ax.axhline(chance, color=MUTED, ls=":", lw=1, label="Uniform guessing")
    ax.set_xticks(x, [FEATURE_NAMES[f] for f in feats] + ["log-Mel spectrogram"])
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, fontsize=8, loc="upper left")
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def confusion(ax, run: dict, title: str) -> None:
    cm = np.array(run["confusion_matrix"], dtype=float)
    labels = run["labels"]
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{int(cm[i, j])}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.55 else TEXT)
    ax.set_xticks(range(len(labels)), labels, rotation=30)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=9, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    md = ["# Results", "", "Generated by `python src/make_figures.py` from `results/experiments/*.json`. "
          "Macro-F1 intervals are 95% bootstrap intervals that resample speakers (English) or films (Azerbaijani).", ""]

    we = load("within_english")
    if we:
        md += ["## 1. English, within language (RAVDESS, 6-fold speaker-independent CV)", ""]
        for task in ["4class", "3class", "8class"]:
            if task in we:
                block = we[task]
                tab = runs_table(block["runs"])
                md += [f"### {task.replace('class', ' classes')}: {', '.join(block['labels'])} "
                       f"({block['data']['clips']} clips, {block['data']['speakers']} speakers)", "",
                       save_table(tab, f"within_english_{task}"), ""]
        bar_feature_model(we["4class"], "English (RAVDESS), 4 emotions: feature set x model", FIG / "english_feature_model.png")
        md += ["![](figures/english_feature_model.png)", ""]

    wa = load("within_azerbaijani")
    if wa:
        md += ["## 2. Azerbaijani, within language (leave-one-film-out CV)", "",
               wa["protocol"], ""]
        for task in ["4class", "3class"]:
            block = wa[task]
            md += [f"### {task.replace('class', ' classes')}: {', '.join(block['labels'])} "
                   f"({block['data']['clips']} clips, {block['data']['films']} films)", "",
                   save_table(runs_table(block["runs"]), f"within_azerbaijani_{task}"), "",
                   f"Clips per film: {block['clips_per_film']}", ""]
        bar_feature_model(wa["4class"], "Azerbaijani films, 4 emotions: feature set x model",
                          FIG / "azerbaijani_feature_model.png", ylabel="macro-F1 (95% CI, film bootstrap)",
                          chance=0.25)
        md += ["![](figures/azerbaijani_feature_model.png)", ""]

    cl, cb = load("cross_language"), load("combined")
    if cl and we and wa:
        f = lambda r: round(r["macro_f1"], 3) if r else None  # noqa: E731
        for task in ["4class", "3class"]:
            rows = []
            for model in ["logreg", "svm", "random_forest", "cnn"]:
                feat = "log_mel" if model == "cnn" else "mfcc_prosody"
                c = cl[task]["runs"]
                row = {"model": MODEL_NAMES[model],
                       "EN->EN": f(we[task]["runs"].get(f"{model}|{feat}")),
                       "AZ->AZ": f(wa[task]["runs"].get(f"{model}|{feat}")),
                       "EN->AZ": f(c.get(f"en_to_az|{model}|{feat}|none")),
                       "EN->AZ (corpus norm)": f(c.get(f"en_to_az|{model}|{feat}|corpus_norm")),
                       "AZ->EN": f(c.get(f"az_to_en|{model}|{feat}|none")),
                       "AZ->EN (corpus norm)": f(c.get(f"az_to_en|{model}|{feat}|corpus_norm"))}
                if task == "4class" and cb:
                    row.update({"EN+AZ->AZ": f(cb["runs"].get(f"test_az|{model}|{feat}|none")),
                                "EN+AZ->AZ (corpus norm)": f(cb["runs"].get(f"test_az|{model}|{feat}|corpus_norm")),
                                "EN+AZ->EN": f(cb["runs"].get(f"test_en|{model}|{feat}|none"))})
                rows.append(row)
            title = ("4 emotions (main result)" if task == "4class" else
                     "3 shared emotions (reference, comparable with the earlier 3-class runs)")
            md += [f"## 3{'a' if task == '4class' else 'b'}. Cross-language and combined training, {title}, macro-F1", "",
                   "Rows: model. Columns: training language -> test language. Within-language columns come from "
                   "experiments 1 and 2.", "", save_table(pd.DataFrame(rows), f"cross_language_summary_{task}"), ""]
            md += ["Full results with intervals:", "",
                   save_table(runs_table(cl[task]["runs"], ("direction", "model", "features", "norm")),
                              f"cross_language_full_{task}"), ""]
        if cb:
            md += ["Combined training (4 emotions), full results:", "",
                   save_table(runs_table(cb["runs"], ("test", "model", "features", "setting")), "combined_full"), ""]

        def get(r):
            return (r["macro_f1"], r["macro_f1_ci95"]) if r else (np.nan, (np.nan, np.nan))
        c4, w4, e4 = cl["4class"], wa["4class"], we["4class"]
        panels = {
            f"Test on Azerbaijani ({c4['azerbaijani']['clips']} clips, {c4['azerbaijani']['films']} films)": [
                ("AZ only\n(leave-film-out)", lambda m, f_: w4["runs"].get(f"{m}|{f_}")),
                ("EN only", lambda m, f_: c4["runs"].get(f"en_to_az|{m}|{f_}|none")),
                ("EN only +\ncorpus norm", lambda m, f_: c4["runs"].get(f"en_to_az|{m}|{f_}|corpus_norm")),
                ("EN + AZ\n(leave-film-out)", lambda m, f_: cb["runs"].get(f"test_az|{m}|{f_}|none") if cb else None),
            ],
            f"Test on English ({c4['english']['clips']} clips, {c4['english']['speakers']} speakers)": [
                ("EN only\n(6-fold)", lambda m, f_: e4["runs"].get(f"{m}|{f_}")),
                ("AZ only", lambda m, f_: c4["runs"].get(f"az_to_en|{m}|{f_}|none")),
                ("AZ only +\ncorpus norm", lambda m, f_: c4["runs"].get(f"az_to_en|{m}|{f_}|corpus_norm")),
                ("EN + AZ\n(6-fold)", lambda m, f_: cb["runs"].get(f"test_en|{m}|{f_}|none") if cb else None),
            ],
        }
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
        models = ["logreg", "svm", "random_forest", "cnn"]
        width = 0.19
        for ax, (title, groups) in zip(axes, panels.items()):
            for i, m in enumerate(models):
                feat = "log_mel" if m == "cnn" else "mfcc_prosody"
                vals = [get(fn(m, feat)) for _, fn in groups]
                ys = np.array([v[0] for v in vals])
                err = np.array([[v[0] - v[1][0], v[1][1] - v[0]] for v in vals]).T
                xs = np.arange(len(groups)) + (i - 1.5) * width
                ok = ~np.isnan(ys)
                ax.bar(xs[ok], ys[ok], width * 0.9, color=MODEL_COLOURS[m], label=MODEL_NAMES[m],
                       yerr=err[:, ok], ecolor="#555555", capsize=2, error_kw={"lw": 0.7})
            ax.axhline(0.25, color=MUTED, ls=":", lw=1)
            ax.set_xticks(range(len(groups)), [g for g, _ in groups], fontsize=8)
            ax.set_title(title, loc="left", fontsize=10)
            ax.yaxis.grid(True, color=GRID)
            ax.set_axisbelow(True)
            ax.set_ylim(0, 1)
        axes[0].set_ylabel("macro-F1, 4 emotions (95% CI)")
        handles, names = axes[0].get_legend_handles_labels()
        fig.legend(handles, names, frameon=False, fontsize=8, ncol=4, loc="lower center")
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        fig.savefig(FIG / "cross_language_matrix.png")
        plt.close(fig)
        md += ["![](figures/cross_language_matrix.png)", "",
               "Dotted line: uniform guessing over 4 classes (macro-F1 0.25).", ""]

    nz = load("noise")
    if nz:
        models = ["logreg", "svm", "random_forest", "cnn"]
        rows = []
        for cond in ["clean"] + [f"{n}_{s}dB" for n in ["white", "film_background"] for s in [20, 10, 5, 0]]:
            rows.append({"condition": cond, **{MODEL_NAMES[m]: round(nz["runs"][f"{cond}|{m}"]["macro_f1"], 3) for m in models}})
        md += ["## 4. Noise robustness (English, 4 emotions, trained on clean audio)", "",
               save_table(pd.DataFrame(rows), "noise"), ""]
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
        snrs = ["clean", 20, 10, 5, 0]
        for ax, noise, name in zip(axes, ["white", "film_background"], ["White noise", "Film background (music, ambience)"]):
            for m in models:
                ys = [nz["runs"][f"clean|{m}"]["macro_f1"]] + [nz["runs"][f"{noise}_{s}dB|{m}"]["macro_f1"] for s in snrs[1:]]
                ax.plot(range(len(snrs)), ys, marker="o", ms=5, lw=2, color=MODEL_COLOURS[m], label=MODEL_NAMES[m])
            ax.axhline(0.25, color=MUTED, ls=":", lw=1)
            ax.set_xticks(range(len(snrs)), ["clean", "20 dB", "10 dB", "5 dB", "0 dB"])
            ax.set_xlabel("signal-to-noise ratio")
            ax.set_title(name, loc="left", fontsize=10)
            ax.yaxis.grid(True, color=GRID)
        axes[0].set_ylabel("macro-F1")
        axes[0].set_ylim(0, 0.8)
        axes[1].text(4, 0.235, "uniform guessing", ha="right", va="top", fontsize=8, color=MUTED)
        axes[1].legend(frameon=False, fontsize=8, loc="lower left")
        fig.tight_layout()
        fig.savefig(FIG / "noise_robustness.png")
        plt.close(fig)
        md += ["![](figures/noise_robustness.png)", ""]

    ef = load("efficiency")
    if ef:
        rows = []
        for name, m in ef["models"].items():
            rows.append({"model": name, "file_kb": m["model_file_kb"], "parameters": m["parameters"],
                         "train_s_full_data": round(m["train_seconds_full_data"], 1),
                         "feature_ms": m["feature_ms_median"], "model_ms": m["model_ms_median"],
                         "total_ms_median": m["total_ms_median"], "total_ms_p95": m["total_ms_p95"],
                         "real_time_factor": m["real_time_factor"], "mem_after_load_mb": m["memory_after_load_mb"],
                         "mem_peak_inference_mb": m["memory_peak_during_inference_mb"]})
        md += ["## 5. Computational efficiency (CPU)", "", f"{ef['protocol']} CPU: {ef['cpu']} ({ef['cpu_count']} cores).", "",
               save_table(pd.DataFrame(rows), "efficiency"), "",
               "For random forests `parameters` counts tree nodes; for SVMs it counts support-vector values.", ""]

    lc = load("learning_curve")
    if lc:
        fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.2), sharey=True)
        for ax, key, xlabel in [(axes[0], "clips_per_class", "training clips per class"),
                                (axes[1], "training_speakers", "training speakers (all their clips)")]:
            xs = [int(k) for k in lc[key]]
            ys = [lc[key][k]["mean"] for k in lc[key]]
            sd = [lc[key][k]["std"] for k in lc[key]]
            ax.errorbar(xs, ys, yerr=sd, marker="o", ms=5, lw=2, color=MODEL_COLOURS["logreg"], capsize=2)
            ax.set_xscale("log", base=2)
            ax.set_xticks(xs, [str(x) for x in xs])
            ax.set_xlabel(xlabel)
            ax.yaxis.grid(True, color=GRID)
        axes[0].set_ylabel("macro-F1 (mean ± SD)")
        axes[0].set_title("English, 3 emotions, logistic regression", loc="left", fontsize=10)
        fig.tight_layout()
        fig.savefig(FIG / "learning_curve.png")
        plt.close(fig)
        rows = [{"clips_per_class": k, "macro_f1_mean": round(v["mean"], 3), "sd": round(v["std"], 3)}
                for k, v in lc["clips_per_class"].items()]
        rows2 = [{"training_speakers": k, "macro_f1_mean": round(v["mean"], 3), "sd": round(v["std"], 3)}
                 for k, v in lc["training_speakers"].items()]
        md += ["## 6. Learning curves (how much data is needed)", "", lc["protocol"], "",
               save_table(pd.DataFrame(rows), "learning_curve_clips"), "", save_table(pd.DataFrame(rows2), "learning_curve_speakers"),
               "", "![](figures/learning_curve.png)", ""]

    # confusion matrices of the main runs
    panels = []
    if we:
        panels += [(we["4class"]["runs"]["svm|mfcc_prosody"], "English 4-class, SVM"),
                   (we["4class"]["runs"]["cnn|log_mel"], "English 4-class, CNN")]
    if wa:
        runs = wa["4class"]["runs"]
        best = max((k for k in runs if not k.startswith("majority")), key=lambda k: runs[k]["macro_f1"])
        model, feat = best.split("|")
        panels.append((runs[best], f"Azerbaijani 4-class,\nleave-film-out, {MODEL_NAMES[model]} ({FEATURE_NAMES[feat]})"))
    if cl:
        runs = cl["4class"]["runs"]
        best = max((k for k in runs if k.startswith("en_to_az") and "majority" not in k), key=lambda k: runs[k]["macro_f1"])
        _, model, feat, norm = best.split("|")
        panels.append((runs[best], f"Train EN -> test AZ, 4-class,\n{MODEL_NAMES[model]}" + (" + corpus norm" if norm == "corpus_norm" else "")))
    if panels:
        fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 3.6))
        for ax, (run, title) in zip(np.atleast_1d(axes), panels):
            confusion(ax, run, title)
        fig.tight_layout()
        fig.savefig(FIG / "confusion_matrices.png")
        plt.close(fig)
        md += ["## 7. Confusion matrices", "", "Counts and row-normalised recall.", "", "![](figures/confusion_matrices.png)", ""]

    (RES / "RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
