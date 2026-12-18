// Builds presentation/slides.pptx from the result figures and presentation/numbers.json.
// Usage (from the project root):  npm install pptxgenjs && node presentation/build_slides.js
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");

const HERE = __dirname;
const FIG = path.join(HERE, "..", "results", "figures") + path.sep;
const OUT = path.join(HERE, "slides.pptx");
const N = JSON.parse(fs.readFileSync(path.join(HERE, "numbers.json"), "utf8"));
const v = (key) => { if (!(key in N)) throw new Error(`missing number ${key}`); return N[key].replace(/--/g, "–"); };
const num = (key) => parseFloat(N[key]);
const NOTES = speakerNotes(fs.readFileSync(path.join(HERE, "speaking_script.md"), "utf8"));
const AI_DISCLOSURE = aiDisclosure(fs.readFileSync(path.join(HERE, "..", "README.md"), "utf8"));

// the slide shows the README's "AI use disclosure" section word for word
function aiDisclosure(md) {
  const m = md.match(/\n## AI use disclosure\s*\n([\s\S]*?)\n## /);
  if (!m) throw new Error("README has no '## AI use disclosure' section");
  return m[1].trim().replace(/\s+/g, " ").replace(/\*/g, "");
}

// speaker notes = the spoken text of each "## Slide N" section of the script
function speakerNotes(md) {
  const sections = md.split(/\n## Slide \d+ /).slice(1);
  return sections.map((sec) => {
    const body = sec.split("\n---")[0].split("\n### ")[0];
    const [head, ...rest] = body.split("\n");
    const paras = rest.join("\n").split(/\n\s*\n/).map((p) => p.trim())
      .filter((p) => p && !(p.startsWith("*") && p.endsWith("*")) && !p.startsWith("```"));
    return head.replace(/^[-–]\s*/, "") + "\n\n" + paras.join("\n\n").replace(/\*/g, "");
  });
}

const THEME = {
  name: "SER Group 3",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B2A41", lt1: "FFFFFF", dk2: "4A5568", lt2: "EEF1F5",
    accent1: "C8323C", // angry
    accent2: "E39B2D", // happy
    accent3: "3E6FA8", // sad
    accent4: "8A93A3", // neutral
    accent5: "2E8B7A", // teal for English
    accent6: "6B4C9A", // CNN
    hlink: "3E6FA8", folHlink: "6B4C9A",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "AI-Based Emotion Recognition in Azerbaijani and English Speech";
pres.author = "Group 3";

pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9.0, h: 0.7, fontFace: "Cambria", fontSize: 28, bold: true, color: HEX.dk1, valign: "top", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 9.2, y: 5.2, w: 0.5, h: 0.3, fontFace: "Calibri", fontSize: 10, color: "8A93A3", align: "right" },
});
pres.defineSlideMaster({
  title: "DARK",
  background: { color: HEX.dk1 },
  objects: [],
});

const T = (slide, text, opts) => slide.addText(text, Object.assign({ isTextBox: true, fontFace: "Calibri", color: HEX.dk1, margin: 0 }, opts));
const note = (slide, i) => slide.addNotes(NOTES[i]);

function chartBase(extra) {
  return Object.assign({
    catAxisLabelColor: HEX.dk2, valAxisLabelColor: HEX.dk2,
    catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
    catAxisLabelFontSize: 11, valAxisLabelFontSize: 10,
    valGridLine: { color: "E2E6EC", size: 0.5 }, catGridLine: { style: "none" },
    dataLabelFontFace: "+mn-lt", dataLabelFontSize: 10, dataLabelColor: HEX.dk1,
    legendFontFace: "+mn-lt", legendFontSize: 11, legendColor: HEX.dk2,
  }, extra);
}

// 1. Title
{
  const s = pres.addSlide({ masterName: "DARK" });
  const dots = [HEX.accent4, HEX.accent2, HEX.accent3, HEX.accent1];
  dots.forEach((c, i) => s.addShape(pres.shapes.OVAL, { x: 0.6 + i * 0.42, y: 1.05, w: 0.26, h: 0.26, fill: { color: c }, line: { color: c }, objectName: `emotion dot ${i + 1}` }));
  T(s, "AI-Based Emotion Recognition in Azerbaijani and English Speech", { x: 0.6, y: 1.55, w: 8.6, h: 1.5, fontFace: "Cambria", fontSize: 34, bold: true, color: "FFFFFF", valign: "top" });
  T(s, "How well do classical and deep-learning models recognise four emotions in English and Azerbaijani speech, and how well do they transfer between the two languages?", { x: 0.6, y: 3.05, w: 8.6, h: 0.9, fontSize: 16, color: "CBD5E1", italic: true, valign: "top" });
  T(s, "Dilara Imamverdiyeva  ·  Habib Hasanov  ·  Vusat Ahmadzada", { x: 0.6, y: 4.35, w: 8.6, h: 0.35, fontSize: 14, color: "FFFFFF" });
  T(s, "ECE6210 Machine Intelligence  ·  Fall 2026  ·  Group 3", { x: 0.6, y: 4.7, w: 8.6, h: 0.3, fontSize: 12, color: "94A3B8" });
  note(s, 0);
}

// 2. Problem and questions
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("Research questions", { placeholder: "title" });
  T(s, "Emotion research is mostly English and acted; Azerbaijani has no public emotion dataset. Motivation: bilingual customer-service calls in Azerbaijan.", { x: 0.5, y: 1.15, w: 9.0, h: 0.7, fontSize: 15, color: HEX.dk2, valign: "top" });
  const cards = [
    ["1", "Within each language", "How well do classical models and a CNN recognise neutral, happy, sad and angry in English and in Azerbaijani, on unseen speakers or films?", HEX.accent5],
    ["2", "Across languages", "How well do the models transfer English → Azerbaijani and Azerbaijani → English, and does training on both help?", HEX.accent1],
  ];
  cards.forEach(([n, head, body, col], i) => {
    const x = 0.5 + i * 4.6;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 2.15, w: 4.3, h: 2.55, rectRadius: 0.08, fill: { color: HEX.lt2 }, line: { color: HEX.lt2 }, objectName: `question card ${n}` });
    s.addShape(pres.shapes.OVAL, { x: x + 0.3, y: 2.45, w: 0.65, h: 0.65, fill: { color: col }, line: { color: col }, objectName: `question badge ${n}` });
    T(s, n, { x: x + 0.3, y: 2.45, w: 0.65, h: 0.65, fontSize: 22, bold: true, color: "FFFFFF", align: "center", valign: "middle", fontFace: "Cambria" });
    T(s, head, { x: x + 1.15, y: 2.5, w: 2.95, h: 0.55, fontSize: 20, bold: true, fontFace: "Cambria", valign: "middle" });
    T(s, body, { x: x + 0.3, y: 3.3, w: 3.7, h: 1.2, fontSize: 15, color: HEX.dk2, valign: "top" });
  });
  T(s, "Plus: noise robustness and CPU cost, because a real system faces both.", { x: 0.5, y: 4.85, w: 8.5, h: 0.35, fontSize: 13, italic: true, color: HEX.dk2 });
  note(s, 1);
}

// 3. Data
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("Data: acted English, Azerbaijani film dialogue", { placeholder: "title" });
  s.addChart(pres.charts.BAR, [
    { name: "English (RAVDESS)", labels: ["neutral", "happy", "sad", "angry"], values: ["neutral", "happy", "sad", "angry"].map((l) => num(`data.en.${l}`)) },
    { name: "Azerbaijani (films)", labels: ["neutral", "happy", "sad", "angry"], values: ["neutral", "happy", "sad", "angry"].map((l) => num(`data.az.${l}`)) },
  ], chartBase({ x: 0.4, y: 1.1, w: 5.3, h: 3.9, barDir: "col", barGapWidthPct: 60, chartColors: [HEX.accent5, HEX.accent1],
    showValue: true, dataLabelPosition: "outEnd", showLegend: true, legendPos: "b", valAxisMaxVal: 220, valAxisMinVal: 0,
    showTitle: true, title: "Clips per emotion", titleFontFace: "+mj-lt", titleFontSize: 14, titleColor: HEX.dk1 }));
  T(s, "English", { x: 6.0, y: 1.25, w: 3.5, h: 0.35, fontSize: 16, bold: true, color: HEX.accent5, fontFace: "Cambria" });
  T(s, "671 clips · 24 actors\nRAVDESS, two fixed sentences", { x: 6.0, y: 1.6, w: 3.5, h: 0.6, fontSize: 13, color: HEX.dk2, valign: "top" });
  T(s, "Azerbaijani", { x: 6.0, y: 2.45, w: 3.5, h: 0.35, fontSize: 16, bold: true, color: HEX.accent1, fontFace: "Cambria" });
  T(s, "441 clips · 14 films · one annotator per clip\n45 Qaynana clips (our annotation)\n396 ADA University clips (Mammadli et al.), used with permission, not published", { x: 6.0, y: 2.8, w: 3.5, h: 1.3, fontSize: 13, color: HEX.dk2, valign: "top" });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 6.0, y: 4.25, w: 3.5, h: 0.65, rectRadius: 0.06, fill: { color: "FBEAEB" }, line: { color: "FBEAEB" }, objectName: "no speaker id callout" });
  T(s, "ADA clips have no speaker IDs", { x: 6.15, y: 4.25, w: 3.25, h: 0.65, fontSize: 14, bold: true, color: HEX.accent1, valign: "middle" });
  note(s, 2);
}

// 4. Honest evaluation
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("Checking the data changed how we evaluate", { placeholder: "title" });
  const checks = [
    ["Duplicate", "1 RAVDESS file was a byte-identical copy: removed"],
    ["Speaker leak", "Earlier pipeline put one speaker in train and test: fixed"],
    ["Label mapping", "All 400 ADA clips match both exports; lengths match annotations within 1 ms"],
    ["Quality", "4 near-silent clips excluded; no duplicated audio"],
  ];
  checks.forEach(([h, b], i) => {
    const y = 1.2 + i * 0.9;
    s.addShape(pres.shapes.OVAL, { x: 0.5, y: y + 0.08, w: 0.42, h: 0.42, fill: { color: HEX.accent5 }, line: { color: HEX.accent5 }, objectName: `check ${i + 1}` });
    T(s, "✓", { x: 0.5, y: y + 0.08, w: 0.42, h: 0.42, fontSize: 16, bold: true, color: "FFFFFF", align: "center", valign: "middle" });
    T(s, h, { x: 1.1, y, w: 3.4, h: 0.3, fontSize: 15, bold: true });
    T(s, b, { x: 1.1, y: y + 0.3, w: 3.5, h: 0.5, fontSize: 12, color: HEX.dk2, valign: "top" });
  });
  // leave-one-film-out diagram
  T(s, "Leave one film out (14 folds)", { x: 5.2, y: 1.2, w: 4.3, h: 0.35, fontSize: 15, bold: true, fontFace: "Cambria" });
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 7; c++) {
      const test = c === r;
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 5.2 + c * 0.6, y: 1.75 + r * 0.55, w: 0.5, h: 0.42, rectRadius: 0.05,
        fill: { color: test ? HEX.accent1 : "D5DDE7" }, line: { color: test ? HEX.accent1 : "D5DDE7" }, objectName: `fold ${r + 1} film ${c + 1}` });
    }
  }
  T(s, "…", { x: 5.2, y: 3.95, w: 4.1, h: 0.3, fontSize: 16, color: HEX.dk2, align: "center" });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 5.2, y: 4.45, w: 0.3, h: 0.22, rectRadius: 0.04, fill: { color: "D5DDE7" }, line: { color: "D5DDE7" }, objectName: "legend train" });
  T(s, "training films", { x: 5.6, y: 4.4, w: 1.4, h: 0.3, fontSize: 12, color: HEX.dk2 });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 7.1, y: 4.45, w: 0.3, h: 0.22, rectRadius: 0.04, fill: { color: HEX.accent1 }, line: { color: HEX.accent1 }, objectName: "legend test" });
  T(s, "test film", { x: 7.5, y: 4.4, w: 1.4, h: 0.3, fontSize: 12, color: HEX.dk2 });
  T(s, "No speaker IDs, so a whole film is held out. English: 6 folds of unseen actors.", { x: 5.2, y: 4.8, w: 4.3, h: 0.45, fontSize: 12, italic: true, color: HEX.dk2, valign: "top" });
  note(s, 3);
}

// 5. Methods pipeline
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("Two routes from audio to emotion", { placeholder: "title" });
  const box = (x, y, w, h, head, body, col, name) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: col }, line: { color: col }, objectName: name });
    T(s, [{ text: head, options: { bold: true, fontSize: 15, breakLine: true } }, { text: body, options: { fontSize: 12 } }], { x: x + 0.12, y, w: w - 0.24, h, color: col === HEX.lt2 ? HEX.dk1 : "FFFFFF", valign: "middle", align: "center" });
  };
  const arrow = (x1, y1, x2, y2, name) => s.addShape(pres.shapes.LINE, { x: x1, y: y1, w: x2 - x1, h: y2 - y1, line: { color: "A0AEC0", width: 1.5, endArrowType: "triangle" }, flipV: y2 < y1, objectName: name });
  box(0.4, 2.25, 1.6, 1.1, "Audio", "16 kHz mono, silence trimmed", HEX.dk1, "audio box");
  box(2.6, 1.25, 2.3, 1.15, "Hand-crafted features", "MFCC (160) + prosody (20): pitch, energy, rate", HEX.lt2, "features box");
  box(5.5, 1.25, 2.1, 1.15, "Classical models", "Logistic regression · SVM · Random forest", HEX.accent5, "classical box");
  box(2.6, 3.2, 2.3, 1.15, "Log-Mel spectrogram", "64 bands, 3 s windows", HEX.lt2, "mel box");
  box(5.5, 3.2, 2.1, 1.15, "Small CNN", "61k parameters, SpecAugment", HEX.accent6, "cnn box");
  box(8.1, 2.25, 1.5, 1.1, "Emotion", "probabilities + timeline", HEX.accent1, "output box");
  arrow(2.0, 2.55, 2.6, 1.85, "arrow a"); arrow(2.0, 3.05, 2.6, 3.75, "arrow b");
  arrow(4.9, 1.82, 5.5, 1.82, "arrow c"); arrow(4.9, 3.77, 5.5, 3.77, "arrow d");
  arrow(7.6, 1.85, 8.1, 2.55, "arrow e"); arrow(7.6, 3.75, 8.1, 3.05, "arrow f");
  T(s, "Metric: macro-F1 (every emotion counts equally), 95% bootstrap intervals over actors or films. Hyperparameters tuned only inside training folds.", { x: 0.5, y: 4.65, w: 9.0, h: 0.5, fontSize: 13, color: HEX.dk2, valign: "top" });
  note(s, 4);
}

// 6. English results
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText(`English: ${v("en.classical.range")} on unseen actors`, { placeholder: "title" });
  s.addChart(pres.charts.BAR, [
    { name: "macro-F1", labels: ["Majority", "CNN", "Logistic reg.", "SVM", "Random forest"], values: [num("en.maj"), num("en.cnn"), num("en.lr"), num("en.svm"), num("en.rf")] },
  ], chartBase({ x: 0.4, y: 1.1, w: 5.4, h: 4.0, barDir: "bar", barGapWidthPct: 45,
    chartColors: ["8A93A3", HEX.accent6, HEX.accent5, HEX.accent5, HEX.accent5],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", valAxisMaxVal: 0.8, valAxisMinVal: 0,
    valAxisLabelFormatCode: "0.0", showLegend: false,
    showTitle: true, title: "Macro-F1, 4 emotions, unseen actors (MFCC + prosody; CNN: log-Mel)", titleFontFace: "+mj-lt", titleFontSize: 13, titleColor: HEX.dk1 }));
  const facts = [
    [v("en.f1.angry.range"), "F1 for angry, the easiest emotion", HEX.accent1],
    ["neutral ↔ sad", "the main confusion: both calm and low-energy", HEX.accent3],
    ["80 clips", `per class: learning curve levels off (${v("lc.c80")} vs ${v("lc.c160")} at 160)`, HEX.accent5],
  ];
  facts.forEach(([big, small, col], i) => {
    const y = 1.25 + i * 1.25;
    T(s, big, { x: 6.1, y, w: 3.4, h: 0.55, fontSize: 26, bold: true, color: col, fontFace: "Cambria" });
    T(s, small, { x: 6.1, y: y + 0.55, w: 3.4, h: 0.5, fontSize: 13, color: HEX.dk2, valign: "top" });
  });
  note(s, 5);
}

// 7. Azerbaijani results
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("Azerbaijani: barely above guessing on a new film", { placeholder: "title" });
  s.addChart(pres.charts.BAR, [
    { name: "macro-F1", labels: ["Majority", "SVM", "CNN", "Logistic reg.", "Random forest"], values: [num("az.maj"), num("az.svm.mfcc"), num("az.cnn"), num("az.lr.pros"), num("az.rf.mfcc")] },
  ], chartBase({ x: 0.4, y: 1.1, w: 5.0, h: 3.6, barDir: "bar", barGapWidthPct: 45,
    chartColors: ["8A93A3", HEX.accent1, HEX.accent6, HEX.accent1, HEX.accent1],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", valAxisMaxVal: 0.8, valAxisMinVal: 0,
    valAxisLabelFormatCode: "0.0", showLegend: false,
    showTitle: true, title: "Macro-F1, 4 emotions, leave one film out", titleFontFace: "+mj-lt", titleFontSize: 13, titleColor: HEX.dk1 }));
  T(s, `Uniform guessing: ${v("s.chance.az")}. Best feature set per model (CNN: log-Mel).`, { x: 0.5, y: 4.75, w: 4.9, h: 0.35, fontSize: 12, italic: true, color: HEX.dk2 });
  T(s, "Why? The emotions barely differ acoustically", { x: 5.7, y: 1.2, w: 3.9, h: 0.4, fontSize: 15, bold: true, fontFace: "Cambria" });
  T(s, "Spread of mean pitch across the 4 emotions", { x: 5.7, y: 1.7, w: 3.9, h: 0.3, fontSize: 12, color: HEX.dk2 });
  const bar = (y, w, label, col, val) => {
    s.addShape(pres.shapes.RECTANGLE, { x: 5.7, y, w, h: 0.38, fill: { color: col }, line: { color: col }, objectName: `pitch spread ${label}` });
    T(s, `${label}: ${val}`, { x: 5.7 + w + 0.1, y, w: 3.9 - w - 0.1, h: 0.38, fontSize: 12, valign: "middle", color: HEX.dk1 });
  };
  const maxSpan = Math.max(num("s.pitch.rav.span"), num("s.pitch.ada.span"));
  bar(2.1, 2.3 * num("s.pitch.rav.span") / maxSpan, "RAVDESS", HEX.accent5, `${v("s.pitch.rav.span")} semitones`);
  bar(2.6, 2.3 * num("s.pitch.ada.span") / maxSpan, "ADA films", HEX.accent1, `${v("s.pitch.ada.span")} semitones`);
  T(s, `Possible reasons: film audio is mixed with music and levelled; one annotator per clip.\nEarlier pilot within one film: ${v("s.pilot")}, too optimistic.`, { x: 5.7, y: 3.25, w: 3.9, h: 1.5, fontSize: 13, color: HEX.dk2, valign: "top", paraSpaceAfter: 6 });
  note(s, 6);
}

// 8. Cross-language
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("Across languages: the corpus matters most", { placeholder: "title" });
  s.addImage({ path: FIG + "cross_language_matrix.png", x: 0.4, y: 1.05, w: 6.3, h: 2.41, altText: "Bar chart of macro-F1 by training data for Azerbaijani and English test sets" });
  const pts = [
    [v("x.e2a.none.range"), `EN → AZ directly: guessing level; ${v("x.e2a.sad.share")}% of clips called "sad"`],
    [v("x.e2a.n.lr"), "EN → AZ with per-corpus normalisation (no labels): like training on AZ"],
    [v("x.a2e.n.rf"), `AZ → EN with normalisation (from ${v("x.a2e.none.range")})`],
  ];
  pts.forEach(([big, small], i) => {
    const y = 1.15 + i * 1.1;
    T(s, big, { x: 6.95, y, w: 2.7, h: 0.45, fontSize: 22, bold: true, color: HEX.accent1, fontFace: "Cambria" });
    T(s, small, { x: 6.95, y: y + 0.45, w: 2.7, h: 0.6, fontSize: 11.5, color: HEX.dk2, valign: "top" });
  });
  T(s, `Training on both, normalised: ${v("c.az.n.lr")} on Azerbaijani (best). Adding Azerbaijani data lowers English for logistic regression (${v("c.en.single.lr")} → ${v("c.en.lr")}).`, { x: 0.5, y: 3.7, w: 6.2, h: 0.8, fontSize: 13, color: HEX.dk2, valign: "top" });
  note(s, 7);
}

// 9. Noise + efficiency
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("Robustness and cost", { placeholder: "title" });
  s.addImage({ path: FIG + "noise_robustness.png", x: 0.4, y: 1.1, w: 5.6, h: 2.15, altText: "Macro-F1 under white noise and film background noise" });
  T(s, `White noise at 20 dB: SVM falls to ${v("noise.w20.svm")}, the CNN keeps ${v("noise.w20.cnn")}`, { x: 0.5, y: 3.4, w: 5.5, h: 0.5, fontSize: 14, color: HEX.dk1, bold: true });
  T(s, `Film background noise hurts less (${v("noise.f20.range")} at 20 dB)`, { x: 0.5, y: 3.85, w: 5.5, h: 0.4, fontSize: 13, color: HEX.dk2 });
  const stats = [[`${v("eff.cnn.ms")} ms`, "CNN per clip, CPU only"], [`${v("eff.lr.kb")} KB`, "logistic regression model"], [`${v("eff.min.speedup")}×`, "faster than real time, slowest model"]];
  stats.forEach(([big, small], i) => {
    const y = 1.15 + i * 1.25;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 6.4, y, w: 3.1, h: 1.05, rectRadius: 0.08, fill: { color: HEX.lt2 }, line: { color: HEX.lt2 }, objectName: `cost stat ${i + 1}` });
    T(s, big, { x: 6.55, y: y + 0.08, w: 2.8, h: 0.55, fontSize: 28, bold: true, color: HEX.accent6, fontFace: "Cambria" });
    T(s, small, { x: 6.55, y: y + 0.62, w: 2.8, h: 0.35, fontSize: 12, color: HEX.dk2 });
  });
  T(s, `One clip at a time (mean clip ${v("eff.clip.s")} s). Hardware: ${v("env.hardware")}.`, { x: 0.5, y: 4.85, w: 5.5, h: 0.3, fontSize: 11, italic: true, color: HEX.dk2 });
  note(s, 8);
}

// 10. Demo
{
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText("Demo: emotion timeline in Streamlit", { placeholder: "title" });
  s.addImage({ path: path.join(HERE, "assets", "app_screenshot.png"), x: 0.5, y: 1.05, w: 5.83, h: 3.9, altText: "Screenshot of the Streamlit app showing an Azerbaijani film excerpt, overall prediction and emotion timeline", sizing: { type: "cover", w: 5.83, h: 3.9 } });
  T(s, "streamlit run app/streamlit_app.py", { x: 6.6, y: 1.15, w: 3.0, h: 0.45, fontSize: 12, fontFace: "Courier New", color: HEX.dk1, fill: { color: HEX.lt2 }, margin: 0.08 });
  const steps = ["Pick a model and an audio clip", "Speech is split into segments", "Each segment gets emotion probabilities", "Timeline and overall prediction"];
  steps.forEach((t, i) => {
    const y = 1.9 + i * 0.68;
    s.addShape(pres.shapes.OVAL, { x: 6.6, y, w: 0.4, h: 0.4, fill: { color: HEX.accent1 }, line: { color: HEX.accent1 }, objectName: `demo step ${i + 1}` });
    T(s, String(i + 1), { x: 6.6, y, w: 0.4, h: 0.4, fontSize: 13, bold: true, color: "FFFFFF", align: "center", valign: "middle" });
    T(s, t, { x: 7.1, y: y - 0.05, w: 2.5, h: 0.5, fontSize: 13, color: HEX.dk1, valign: "middle" });
  });
  T(s, "Example: Məhəllə (2003), never used for training; no labels", { x: 6.6, y: 4.6, w: 3.0, h: 0.5, fontSize: 11, italic: true, color: HEX.dk2, valign: "top" });
  note(s, 9);
}

// 11. Conclusion
{
  const s = pres.addSlide({ masterName: "DARK" });
  T(s, "What we learned", { x: 0.6, y: 0.4, w: 8.8, h: 0.7, fontSize: 32, bold: true, color: "FFFFFF", fontFace: "Cambria" });
  const take = [
    [v("en.rf"), "English, unseen actors: simple features work, at a few ms per clip", HEX.accent5],
    [v("az.rf.mfcc"), `Azerbaijani, unseen films: close to chance (${v("s.chance.az")})`, HEX.accent1],
    ["corpus > language", "Most of the transfer gap is recording and style; normalising each corpus recovers part of it", HEX.accent2],
  ];
  take.forEach(([big, small, col], i) => {
    const x = 0.6 + i * 3.0;
    T(s, big, { x, y: 1.35, w: 2.8, h: 0.7, fontSize: i === 2 ? 22 : 34, bold: true, color: col, fontFace: "Cambria", valign: "bottom" });
    T(s, small, { x, y: 2.15, w: 2.75, h: 1.0, fontSize: 13, color: "E2E8F0", valign: "top" });
  });
  T(s, "Limitations: acted speech only · one annotator per Azerbaijani clip · no speaker IDs · not tested on call-centre audio", { x: 0.6, y: 3.45, w: 8.8, h: 0.55, fontSize: 13, color: "CBD5E1", valign: "top" });
  T(s, "Next: a second annotation of ADA clips to measure label quality; non-film Azerbaijani recordings.", { x: 0.6, y: 4.0, w: 8.8, h: 0.4, fontSize: 13, color: "CBD5E1" });
  s.addShape(pres.shapes.RECTANGLE, { x: 0.6, y: 4.5, w: 8.8, h: 0.92, fill: { color: "243650" }, line: { color: "334A6B", width: 0.75 }, objectName: "AI use disclosure panel" });
  T(s, [
    { text: "AI use disclosure.  ", options: { bold: true, color: "FFFFFF" } },
    { text: AI_DISCLOSURE, options: { color: "CBD5E1" } },
  ], { x: 0.75, y: 4.56, w: 8.5, h: 0.8, fontSize: 9.5, valign: "middle", paraSpaceAfter: 0 });
  note(s, 10);
}

// 12. Thank you
{
  const s = pres.addSlide({ masterName: "DARK" });
  const dots = [HEX.accent4, HEX.accent2, HEX.accent3, HEX.accent1];
  dots.forEach((c, i) => s.addShape(pres.shapes.OVAL, { x: 4.29 + i * 0.42, y: 1.75, w: 0.26, h: 0.26, fill: { color: c }, line: { color: c }, objectName: `emotion dot ${i + 1}` }));
  T(s, "Thank you very much for your attention!!!", { x: 0.6, y: 2.25, w: 8.8, h: 1.2, fontFace: "Cambria", fontSize: 36, bold: true, color: "FFFFFF", align: "center", valign: "middle" });
  note(s, 11);
}

pres.writeFile({ fileName: OUT }).then(() => console.log("wrote", OUT));
