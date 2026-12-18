"""Collect every number used in the report and slides from the result files.

Writes report/numbers.tex (used as \\R{key} in final_report.tex) and
presentation/numbers.json (used by build_slides.js). Run after the
experiments, make_figures.py and supporting_stats.py:  python report_numbers.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "results/experiments"
ENVIRONMENT = ROOT / "report/environment.json"   # hardware description, filled in by the team


def load(name: str) -> dict:
    return json.loads((EXP / f"{name}.json").read_text())


def f3(v: float) -> str:
    return f"{v:.3f}"


def f2(v: float) -> str:
    return f"{v:.2f}"


def pct(v: float) -> str:
    return f"{100 * v:.0f}"


def ci(run: dict) -> str:
    lo, hi = run["macro_f1_ci95"]
    return f"[{lo:.2f}, {hi:.2f}]"


def span(values, fmt=f2) -> str:
    return f"{fmt(min(values))}--{fmt(max(values))}"


def collect() -> dict[str, str]:
    we, wa = load("within_english"), load("within_azerbaijani")
    cl, cb = load("cross_language"), load("combined")
    nz, ef, lc = load("noise"), load("efficiency"), load("learning_curve")
    st = load("supporting_stats")
    env = json.loads(ENVIRONMENT.read_text()) if ENVIRONMENT.exists() else {}
    n: dict[str, str] = {}
    models = {"lr": "logreg", "svm": "svm", "rf": "random_forest"}

    # data counts
    for lang, block in [("en", we["4class"]["data"]), ("az", wa["4class"]["data"])]:
        n[f"data.{lang}.clips"] = str(block["clips"])
        for label, count in block["by_label"].items():
            n[f"data.{lang}.{label}"] = str(count)
    n["data.az.films"] = str(wa["4class"]["data"]["films"])
    n["data.en.speakers"] = str(we["4class"]["data"]["speakers"])

    # English within language
    e4 = we["4class"]["runs"]
    for k, m in models.items():
        for feat, short in [("mfcc_prosody", ""), ("mfcc", ".mfcc"), ("prosody", ".pros")]:
            n[f"en.{k}{short}"] = f3(e4[f"{m}|{feat}"]["macro_f1"])
        n[f"en.{k}.ci"] = ci(e4[f"{m}|mfcc_prosody"])
    n["en.cnn"], n["en.cnn.ci"] = f3(e4["cnn|log_mel"]["macro_f1"]), ci(e4["cnn|log_mel"])
    n["en.maj"] = f3(e4["majority|mfcc_prosody"]["macro_f1"])
    classical = [e4[f"{m}|mfcc_prosody"] for m in models.values()]
    n["en.classical.range"] = span([r["macro_f1"] for r in classical])
    n["en.f1.angry.range"] = span([r["per_class"]["angry"]["f1"] for r in classical])
    n["en.f1.neutral.range"] = span([r["per_class"]["neutral"]["f1"] for r in classical])
    n["en.best.single"] = f3(max(e4[f"{m}|{f}"]["macro_f1"] for m in models.values() for f in ["mfcc", "prosody"]))
    n["en.cnn.recall.neutral"] = pct(e4["cnn|log_mel"]["per_class"]["neutral"]["recall"])
    n["en.svm.recall.neutral"] = pct(e4["svm|mfcc_prosody"]["per_class"]["neutral"]["recall"])
    cm = e4["cnn|log_mel"]["confusion_matrix"]
    n["en.cnn.happy2angry"] = pct(cm[1][3] / sum(cm[1]))
    n["en3.best"] = f2(max(r["macro_f1"] for k, r in we["3class"]["runs"].items() if not k.startswith(("majority", "cnn"))))
    n["en3.cnn"] = f3(we["3class"]["runs"]["cnn|log_mel"]["macro_f1"])
    n["en8.lr"] = f3(we["8class"]["runs"]["logreg|mfcc_prosody"]["macro_f1"])

    # learning curves (English, 3 classes)
    for k, row in lc["clips_per_class"].items():
        n[f"lc.c{k}"] = f3(row["mean"])
    for k, row in lc["training_speakers"].items():
        n[f"lc.s{k}"] = f3(row["mean"])

    # Azerbaijani within language
    a4 = wa["4class"]["runs"]
    for k, m in models.items():
        for feat, short in [("mfcc_prosody", ""), ("mfcc", ".mfcc"), ("prosody", ".pros")]:
            n[f"az.{k}{short}"] = f3(a4[f"{m}|{feat}"]["macro_f1"])
            n[f"az.{k}{short}.ci"] = ci(a4[f"{m}|{feat}"])
    n["az.cnn"], n["az.cnn.ci"] = f3(a4["cnn|log_mel"]["macro_f1"]), ci(a4["cnn|log_mel"])
    n["az.maj"] = f3(a4["majority|mfcc_prosody"]["macro_f1"])
    learned = {k: r for k, r in a4.items() if not k.startswith("majority")}
    top = sorted(learned.values(), key=lambda r: -r["macro_f1"])[:5]
    n["az.top5.foldsd.range"] = span([r["fold_macro_f1_std"] for r in top])
    n["az.top5.f1.range"] = span([r["macro_f1"] for r in top])
    n["az.ci.excl.chance"] = str(sum(r["macro_f1_ci95"][0] > 0.25 for r in learned.values()))
    n["az.top5.sad.range"] = span([r["per_class"]["sad"]["f1"] for r in top])
    rf = a4["random_forest|mfcc"]
    n["az.rf.mfcc.recall.range"] = f"{pct(min(rf['per_class'][c]['recall'] for c in rf['labels']))}--" \
                                   f"{pct(max(rf['per_class'][c]['recall'] for c in rf['labels']))}"
    a3 = wa["3class"]["runs"]
    n["az3.lr"], n["az3.lr.ci"] = f3(a3["logreg|mfcc_prosody"]["macro_f1"]), ci(a3["logreg|mfcc_prosody"])
    n["az3.cnn"], n["az3.maj"] = f3(a3["cnn|log_mel"]["macro_f1"]), f3(a3["majority|mfcc_prosody"]["macro_f1"])

    # cross-language (4 classes) and combined training
    c4 = cl["4class"]["runs"]
    for d, short in [("en_to_az", "e2a"), ("az_to_en", "a2e")]:
        for k, m in list(models.items()) + [("cnn", "cnn")]:
            feat = "log_mel" if m == "cnn" else "mfcc_prosody"
            n[f"x.{short}.{k}"] = f3(c4[f"{d}|{m}|{feat}|none"]["macro_f1"])
            if m != "cnn":
                run = c4[f"{d}|{m}|{feat}|corpus_norm"]
                n[f"x.{short}.n.{k}"], n[f"x.{short}.n.{k}.ci"] = f3(run["macro_f1"]), ci(run)
        n[f"x.{short}.none.range"] = span([c4[f"{d}|{m}|{'log_mel' if m == 'cnn' else 'mfcc_prosody'}|none"]["macro_f1"]
                                           for m in list(models.values()) + ["cnn"]])
    c3 = cl["3class"]["runs"]
    for d, short in [("en_to_az", "e2a"), ("az_to_en", "a2e")]:
        for norm in ["none", "corpus_norm"]:
            vals = [r["macro_f1"] for k, r in c3.items() if k.startswith(d) and k.endswith(norm) and "majority" not in k]
            n[f"x3.{short}.{'n' if norm == 'corpus_norm' else 'raw'}.range"] = span(vals)
    cr = cb["runs"]
    for k, m in models.items():
        for test in ["az", "en"]:
            for setting, short in [("none", ""), ("corpus_norm", ".n"), ("single_language_fixed_params", ".single")]:
                run = cr[f"test_{test}|{m}|mfcc_prosody|{setting}"]
                n[f"c.{test}{short}.{k}"] = f3(run["macro_f1"])
                n[f"c.{test}{short}.{k}.ci"] = ci(run)
    n["c.az.cnn"] = f3(cr["test_az|cnn|log_mel|none"]["macro_f1"])
    n["x.e2a.sad.share"] = pct(st["en_to_az_predicted_sad_share"]["logreg"])

    # noise (English, 4 classes)
    def noise(cond, m):
        return nz["runs"][f"{cond}|{m}"]["macro_f1"]
    for k, m in list(models.items()) + [("cnn", "cnn")]:
        for cond, short in [("white_20dB", "w20"), ("film_background_20dB", "f20"), ("film_background_0dB", "f0"),
                            ("white_0dB", "w0")]:
            n[f"noise.{short}.{k}"] = f3(noise(cond, m))
    n["noise.f20.range"] = span([noise("film_background_20dB", m) for m in list(models.values()) + ["cnn"]])
    n["noise.w20.classical.range"] = span([noise("white_20dB", m) for m in models.values()])

    # efficiency
    em = ef["models"]
    for key, name in [("lr", "english4_logreg"), ("svm", "english4_svm"), ("rf", "english4_random_forest"),
                      ("cnn", "english4_cnn"), ("bsvm", "bilingual4_svm"), ("bcnn", "bilingual4_cnn")]:
        r = em[name]
        n[f"eff.{key}.ms"] = f"{r['total_ms_median']:.1f}"
        n[f"eff.{key}.kb"] = f"{r['model_file_kb']:.0f}"
        n[f"eff.{key}.params"] = f"{r['parameters']:,}"
        n[f"eff.{key}.train"] = f"{r['train_seconds_full_data']:.1f}"
        n[f"eff.{key}.rtf"] = f"{r['real_time_factor']:.3f}"
        n[f"eff.{key}.mem"] = f"{r['memory_peak_during_inference_mb']:.0f}"
        n[f"eff.{key}.feat"] = f"{r['feature_ms_median']:.1f}"
        n[f"eff.{key}.model"] = f"{r['model_ms_median']:.1f}"
    n["eff.rf.mb"] = f"{em['english4_random_forest']['model_file_kb'] / 1000:.1f}"
    n["eff.max.mem"] = f"{max(r['memory_peak_during_inference_mb'] for r in em.values()):.0f}"
    n["eff.max.rtf"] = f"{max(r['real_time_factor'] for r in em.values()):.3f}"
    n["eff.min.speedup"] = f"{1 / max(r['real_time_factor'] for r in em.values()):.0f}"
    n["eff.clip.s"] = f"{next(iter(em.values()))['mean_clip_seconds']:.1f}"
    n["eff.classical.feat.range"] = span([em[m]["feature_ms_median"] for m in
                                          ["english4_logreg", "english4_svm", "english4_random_forest"]], lambda v: f"{v:.0f}")
    n["eff.classical.model.range"] = span([em[m]["model_ms_median"] for m in
                                           ["english4_logreg", "english4_svm", "english4_random_forest"]], lambda v: f"{v:.1f}")

    # supporting statistics
    cr_ = st["class_mean_ranges"]
    for corpus, short in [("ravdess", "rav"), ("ada_films", "ada")]:
        for feat, fs, fmt in [("pitch_semitones", "pitch", lambda v: f"{v:.1f}"), ("centroid_khz", "cent", f2)]:
            r = cr_[corpus][feat]
            n[f"s.{fs}.{short}.range"] = f"{fmt(r['min'])}--{fmt(r['max'])}"
            n[f"s.{fs}.{short}.span"] = f"{r['span']:.1f}"
    n["s.chance.en"], n["s.chance.az"] = f2(st["chance_macro_f1"]["english_4class"]), f2(st["chance_macro_f1"]["azerbaijani_4class"])
    conf = st["az_rf_mfcc_confusions"]
    n["s.az.happy2angry"], n["s.az.angry2happy"], n["s.az.sad2neutral"] = (
        pct(conf["happy_as_angry"]), pct(conf["angry_as_happy"]), pct(conf["sad_as_neutral"]))
    n["s.films.min"], n["s.films.max"] = str(st["clips_per_film"]["min"]), str(st["clips_per_film"]["max"])
    if st.get("pilot_result"):
        n["s.pilot"], n["s.pilot.ci"] = f2(st["pilot_result"]["macro_f1"]), \
            "[{:.2f}, {:.2f}]".format(*st["pilot_result"]["macro_f1_ci95"])
    if st.get("ada_length_match"):
        n["s.random.pairing"] = f"{100 * st['ada_length_match']['share_within_10ms_if_randomly_paired']:.1f}"
    n["env.hardware"] = env.get("hardware", "to be confirmed")
    return n


def main() -> None:
    n = collect()
    tex = ["% generated by src/report_numbers.py -- do not edit by hand"]
    for key, value in n.items():
        tex.append(f"\\expandafter\\def\\csname R@{key}\\endcsname{{{value}}}")
    (ROOT / "report/numbers.tex").write_text("\n".join(tex) + "\n")
    (ROOT / "presentation/numbers.json").write_text(json.dumps(n, indent=1, ensure_ascii=False))
    print(f"{len(n)} numbers -> report/numbers.tex, presentation/numbers.json")


if __name__ == "__main__":
    main()
