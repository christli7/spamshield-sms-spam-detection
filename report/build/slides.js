// Final presentation (PowerPoint). Run: node report/build/slides.js
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
const { applyTheme } = require("/mnt/skills/public/pptx/scripts/apply_theme.js");

const ROOT = path.resolve(__dirname, "../..");
const rd = (p) => JSON.parse(fs.readFileSync(path.join(ROOT, p), "utf8"));
function csv(p) {
  const lines = fs.readFileSync(path.join(ROOT, p), "utf8").trim().split(/\r?\n/);
  const split = (l) => { const o = []; let c = "", q = false; for (let i = 0; i < l.length; i++) { const ch = l[i]; if (q) { if (ch === '"' && l[i + 1] === '"') { c += '"'; i++; } else if (ch === '"') q = false; else c += ch; } else if (ch === '"') q = true; else if (ch === ",") { o.push(c); c = ""; } else c += ch; } o.push(c); return o; };
  const h = split(lines[0]);
  return lines.slice(1).map((l) => { const v = split(l); const o = {}; h.forEach((k, i) => { const n = Number(v[i]); o[k] = v[i] !== "" && !isNaN(n) ? n : v[i]; }); return o; });
}
const f3 = (x) => Number(x).toFixed(3);
const pct = (x, d = 1) => (100 * x).toFixed(d) + "%";

const S = csv("outputs/results/summary.csv");
const s = (e) => S.find((r) => r.exp === e);
const card = rd("outputs/results/final_model_card.json");
const lat = rd("outputs/results/latency.json");
const eda = rd("outputs/results/eda_stats.json");
const rob = csv("outputs/results/robustness_summary.csv");
const rb = (e, c) => rob.find((r) => r.exp === e && r.condition === c);
const sweep = csv("outputs/results/threshold_sweep_val.csv");
const probe = csv("outputs/results/probe_predictions.csv").filter((r) => r.exp === "E2" && r.seed === 42);
const probeOK = probe.filter((r) => (r.prob >= 0.5 ? 1 : 0) === r.y).length;
const hist = (e) => rd(`outputs/logs/${e}/seed42/run.json`).history;

const THEME = {
  name: "SpamShield", headFontFace: "Arial", bodyFontFace: "Calibri",
  colors: { dk1: "1B1F27", lt1: "FFFFFF", dk2: "0B2545", lt2: "EEF2F7", accent1: "D64545", accent2: "1F9E89",
    accent3: "2E6FBF", accent4: "F2A541", accent5: "8DA9C4", accent6: "5C6B7A", hlink: "1F6FB2", folHlink: "6A4C93" },
};
const HEX = { navy: "0B2545", red: "D64545", teal: "1F9E89", blue: "2E6FBF", amber: "F2A541", slate: "5C6B7A", tint: "EEF2F7", ink: "1B1F27", grid: "E3E7ED", muted: "6B7480" };

async function icon(Comp, color, size = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + color, size: String(size) }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

(async () => {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
  pres.author = "Christopher Li";
  pres.title = "SpamShield: Final Presentation";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  const C = pres.SchemeColor;

  const footer = { text: { text: "SpamShield · Christopher Li (2802418992) · COMP6826001 Deep Learning",
    options: { x: 0.6, y: 7.02, w: 9, h: 0.3, fontSize: 10, color: C.accent6 } } };
  pres.defineSlideMaster({
    title: "TITLE_DARK", background: { color: C.text2 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.1, w: 8.2, h: 1.3, fontSize: 54, bold: true, color: C.background1, fontFace: "Arial", valign: "bottom", align: "left", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.5, w: 8.2, h: 1.1, fontSize: 22, color: C.accent5, valign: "top", align: "left", margin: 0 }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "CONTENT", background: { color: C.background1 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontSize: 32, bold: true, color: C.text2, fontFace: "Arial", valign: "middle", align: "left", margin: 0 }, text: "" } },
      footer,
    ],
    slideNumber: { x: 12.3, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: C.accent6, align: "right" },
  });
  pres.defineSlideMaster({
    title: "CLOSING_DARK", background: { color: C.text2 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 0.5, w: 11.7, h: 0.9, fontSize: 36, bold: true, color: C.background1, fontFace: "Arial", align: "left", margin: 0 }, text: "" } },
    ],
  });

  const ic = {
    shield: await icon(fa.FaShieldAlt, HEX.teal), users: await icon(fa.FaUsers, "FFFFFF"), warn: await icon(fa.FaExclamationTriangle, "FFFFFF"),
    check: await icon(fa.FaCheckCircle, "FFFFFF"), db: await icon(fa.FaDatabase, "FFFFFF"), copy: await icon(fa.FaClone, "FFFFFF"),
    balance: await icon(fa.FaBalanceScale, "FFFFFF"), flag: await icon(fa.FaFlag, "FFFFFF"), tag: await icon(fa.FaTag, "FFFFFF"),
    bolt: await icon(fa.FaBolt, "FFFFFF"), brain: await icon(fa.FaBrain, "FFFFFF"), cogs: await icon(fa.FaCogs, "FFFFFF"),
    search: await icon(fa.FaSearch, "FFFFFF"), clock: await icon(fa.FaHistory, "FFFFFF"), robot: await icon(fa.FaRobot, "FFFFFF"),
    clip: await icon(fa.FaClipboardCheck, "FFFFFF"), sms: await icon(fa.FaSms, HEX.red),
  };

  // card with icon in a coloured circle (deck motif)
  function iconCard(slide, x, y, w, h, img, circle, title, body, name) {
    slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: C.background2 }, line: { type: "none" }, objectName: name + " card" });
    slide.addShape(pres.shapes.OVAL, { x: x + 0.25, y: y + 0.25, w: 0.62, h: 0.62, fill: { color: circle }, line: { type: "none" }, objectName: name + " icon circle" });
    slide.addImage({ data: img, x: x + 0.39, y: y + 0.39, w: 0.34, h: 0.34, objectName: name + " icon" });
    slide.addText(title, { x: x + 1.05, y: y + 0.2, w: w - 1.25, h: 0.45, fontSize: 17, bold: true, color: C.text2, margin: 0, valign: "middle", isTextBox: true, objectName: name + " title" });
    slide.addText(body, { x: x + 1.05, y: y + 0.66, w: w - 1.25, h: h - 0.8, fontSize: 14, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: name + " text" });
  }
  function stat(slide, x, y, w, big, label, color, name, bigSize = 40) {
    slide.addText(big, { x, y, w, h: 0.75, fontSize: bigSize, bold: true, color, margin: 0, isTextBox: true, objectName: name + " value", fontFace: "Arial" });
    slide.addText(label, { x, y: y + 0.75, w, h: 0.5, fontSize: 13, color: C.accent6, margin: 0, valign: "top", isTextBox: true, objectName: name + " label" });
  }
  const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", titleFontFace: "+mn-lt",
    catAxisLabelColor: "5C6B7A", valAxisLabelColor: "5C6B7A", catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, legendFontSize: 12,
    valGridLine: { color: HEX.grid, size: 0.5 }, catGridLine: { style: "none" } };

  // ---------- 1. Title ----------
  pres.addSection({ title: "Introduction" });
  let sl = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Introduction" });
  sl.addText("SpamShield", { placeholder: "title" });
  sl.addText("Deep learning–based SMS spam & scam detection for everyday phone users", { placeholder: "body" });
  sl.addText([
    { text: "Christopher Li · 2802418992", options: { bold: true, breakLine: true } },
    { text: "COMP6826001 Deep Learning, Final Project", options: { breakLine: true } },
    { text: "BINUS University · Odd semester 2026/2027" },
  ], { x: 0.8, y: 5.3, w: 8, h: 1.1, fontSize: 16, color: C.background1, margin: 0, isTextBox: true, objectName: "presenter" });
  sl.addShape(pres.shapes.OVAL, { x: 9.55, y: 1.75, w: 3.1, h: 3.1, fill: { color: "13315C" }, line: { type: "none" }, objectName: "emblem circle" });
  sl.addImage({ data: ic.shield, x: 10.35, y: 2.55, w: 1.5, h: 1.5, objectName: "shield emblem" });
  sl.addNotes("Hello, I'm Christopher Li. My project is SpamShield, a deep learning system that tells everyday phone users whether an SMS looks like spam or a scam, and why. I'll go through the problem, the data, the models and experiments, the results, where the model fails, and the working app.");

  // ---------- 2. Problem ----------
  sl = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
  sl.addText("Text scams are growing, and users judge them alone", { placeholder: "title" });
  sl.addText("$470M", { x: 0.6, y: 1.7, w: 4.6, h: 1.3, fontSize: 72, bold: true, color: C.accent1, margin: 0, isTextBox: true, fontFace: "Arial", objectName: "big stat" });
  sl.addText("reported losses to scams that started with a text message (U.S., 2024), more than 5× the 2020 figure", { x: 0.6, y: 3.05, w: 4.4, h: 1.0, fontSize: 16, color: C.text1, margin: 0, isTextBox: true, objectName: "stat label" });
  sl.addText("Most reported: fake parcel-delivery problems, fake bank alerts, unpaid-toll links", { x: 0.6, y: 4.25, w: 4.4, h: 0.8, fontSize: 14, italic: true, color: C.accent6, margin: 0, isTextBox: true, objectName: "stat detail" });
  sl.addText("Source: U.S. Federal Trade Commission, Data Spotlight “Top text scams of 2024” (April 2025)", { x: 0.6, y: 6.35, w: 5, h: 0.4, fontSize: 10, color: C.accent6, margin: 0, isTextBox: true, objectName: "source" });
  iconCard(sl, 5.6, 1.55, 7.1, 1.55, ic.users, C.accent3, "Who has the problem?", "Everyday smartphone users, especially less tech-savvy people such as older family members.", "who");
  iconCard(sl, 5.6, 3.3, 7.1, 1.55, ic.warn, C.accent1, "What is the problem?", "Every suspicious SMS must be judged manually; keyword blocklists miss reworded or misspelled spam.", "problem");
  iconCard(sl, 5.6, 5.05, 7.1, 1.55, ic.check, C.accent2, "Goal", "A model that flags spam, shows which words drove the decision, and answers in milliseconds.", "goal");
  sl.addNotes("Text scams are a real and growing problem: the FTC reports 470 million dollars in losses in 2024, five times more than in 2020. The people most at risk have to judge each message alone, and simple keyword filters are easy to evade. So the goal is a model that flags spam, explains itself and runs instantly.");

  // ---------- 3. Solution ----------
  sl = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
  sl.addText("How SpamShield works: a verdict plus the reason", { placeholder: "title" });
  sl.addImage({ path: path.join(ROOT, "outputs/plots/system_architecture.png"), x: 0.75, y: 1.4, w: 11.8, h: 5.43, objectName: "system architecture" });
  sl.addNotes("The system has two parts. Offline, a reproducible pipeline prepares the data, trains ten experiment scenarios with three seeds each, evaluates them and selects a model on the validation set. Online, the Streamlit app reuses exactly the same preprocessing code and the saved vocabulary, runs the model on the CPU, applies a threshold, explains the decision and logs user feedback.");

  // ---------- 4. Data ----------
  pres.addSection({ title: "Data and model" });
  sl = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data and model" });
  sl.addText("Data: 5,574 real SMS, with a few traps", { placeholder: "title" });
  sl.addChart(pres.charts.BAR, [
    { name: "raw", labels: ["ham", "spam"], values: [4827, 747] },
    { name: "after de-dup", labels: ["ham", "spam"], values: [4518, 653] },
  ], { x: 0.5, y: 1.4, w: 5.4, h: 4.6, barDir: "col", barGapWidthPct: 60, chartColors: ["9DC8F7", HEX.blue],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 12, dataLabelColor: HEX.ink, dataLabelFormatCode: "#,##0",
    showLegend: true, legendPos: "t", showTitle: true, title: "UCI SMS Spam Collection (CC BY 4.0)", titleFontSize: 14, titleColor: HEX.ink,
    valAxisHidden: true, ...chartText, objectName: "class distribution chart" });
  sl.addText(`Split (stratified, seed 42): train 3,619 · validation 776 · test 776; 12.6% spam in each`, { x: 0.6, y: 6.15, w: 5.4, h: 0.6, fontSize: 13, color: C.accent6, margin: 0, isTextBox: true, objectName: "split" });
  iconCard(sl, 6.4, 1.45, 6.3, 1.6, ic.copy, C.accent3, `${eda.dup_removed} exact duplicates (7.2%)`, "Removed before splitting; otherwise identical messages would leak into the test set.", "dups");
  iconCard(sl, 6.4, 3.25, 6.3, 1.6, ic.balance, C.accent4, "Only 12.6% spam", "Always answering “ham” gives 87% accuracy → F1 for the spam class is the main metric.", "imbalance");
  iconCard(sl, 6.4, 5.05, 6.3, 1.6, ic.flag, C.accent1, "Source artefacts → bias", "Placeholder “<#>”: 197 ham / 0 spam; Singlish “lah, lor”: 163 / 0. Placeholders mapped to a number token.", "artefacts");
  sl.addNotes("The dataset is the UCI SMS Spam Collection: 5,574 English messages, about 13 percent spam. Three traps: 403 exact duplicates, which I removed before splitting to prevent leakage; class imbalance, which makes accuracy misleading; and source artefacts: ham and spam come from different corpora, so an anonymisation placeholder and Singapore-English particles appear only in ham. I neutralised the placeholder; the dialect cue remains a documented limitation.");

  // ---------- 5. Preprocessing ----------
  sl = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data and model" });
  sl.addText("From raw SMS to tokens", { placeholder: "title" });
  const steps = [["De-duplicate", "5,574 → 5,171"], ["Decode + map placeholders", "&lt; → < ; <#> → xxnum"], ["Type tokens", "links, phone numbers, numbers"], ["Lower-case + tokenise", "keep £ $ ! ?"], ["Vocabulary + length", "train only: 3,042 words; ≤ 64 tokens"]];
  steps.forEach(([t, d], i) => {
    const x = 0.6 + i * 2.5;
    sl.addShape(pres.shapes.OVAL, { x: x + 0.75, y: 1.5, w: 0.7, h: 0.7, fill: { color: i === 2 ? C.accent1 : C.text2 }, line: { type: "none" }, objectName: `step ${i + 1} circle` });
    sl.addText(String(i + 1), { x: x + 0.75, y: 1.5, w: 0.7, h: 0.7, fontSize: 20, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: `step ${i + 1} number` });
    if (i < steps.length - 1) sl.addShape(pres.shapes.LINE, { x: x + 1.55, y: 1.85, w: 1.6, h: 0, line: { color: C.accent5, width: 1.5, endArrowType: "triangle" }, objectName: `step ${i + 1} arrow` });
    sl.addText(t, { x, y: 2.35, w: 2.2, h: 0.65, fontSize: 15, bold: true, color: C.text2, align: "center", valign: "top", margin: 0, isTextBox: true, objectName: `step ${i + 1} title` });
    sl.addText(d, { x, y: 3.0, w: 2.2, h: 0.6, fontSize: 13, color: C.accent6, align: "center", valign: "top", margin: 0, isTextBox: true, objectName: `step ${i + 1} detail` });
  });
  sl.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 4.0, w: 12.1, h: 2.7, rectRadius: 0.12, fill: { color: C.background2 }, line: { type: "none" }, objectName: "example card" });
  sl.addText("Raw message", { x: 0.9, y: 4.15, w: 5, h: 0.4, fontSize: 14, bold: true, color: C.accent6, margin: 0, isTextBox: true, objectName: "example raw label" });
  sl.addText("WINNER!! You have been selected to receive a £900 prize reward! To claim call 09061701461. Claim code KL341. Valid 12 hours only.", { x: 0.9, y: 4.55, w: 11.5, h: 0.75, fontSize: 15, color: C.text1, fontFace: "Courier New", margin: 0, isTextBox: true, objectName: "example raw" });
  sl.addText("Model input (tokens)", { x: 0.9, y: 5.35, w: 5, h: 0.4, fontSize: 14, bold: true, color: C.accent6, margin: 0, isTextBox: true, objectName: "example tok label" });
  sl.addText([
    { text: "winner ! ! you have been selected to receive a £ " }, { text: "xxnum", options: { bold: true, color: C.accent1 } },
    { text: " prize reward ! to claim call " }, { text: "xxphone", options: { bold: true, color: C.accent1 } },
    { text: " claim code kl341 valid " }, { text: "xxnum", options: { bold: true, color: C.accent1 } }, { text: " hours only" },
  ], { x: 0.9, y: 5.75, w: 11.5, h: 0.8, fontSize: 15, color: C.text1, fontFace: "Courier New", margin: 0, isTextBox: true, objectName: "example tokens" });
  sl.addNotes("Preprocessing is deliberately simple and identical in training and in the app. Type tokens keep the useful information (that there is a phone number or a link) without memorising specific numbers. The vocabulary is built only from the training split. Everything is lower-cased, and messages are cut at 64 tokens, which covers 99.5 percent of them.");

  // ---------- 6. Model ----------
  sl = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data and model" });
  sl.addText("Baseline model: a bidirectional LSTM", { placeholder: "title" });
  sl.addImage({ path: path.join(ROOT, "outputs/plots/model_architecture.png"), x: 0.6, y: 1.35, w: 12.1, h: 3.0, objectName: "model architecture" });
  iconCard(sl, 0.6, 4.6, 3.85, 2.15, ic.brain, C.accent3, "Why BiLSTM?", "Reads word order in both directions; max-pooling keeps the strongest spam cue anywhere.", "why");
  iconCard(sl, 4.72, 4.6, 3.85, 2.15, ic.cogs, C.text2, "Training setup", "BCE loss · Adam 1e-3 · batch 32 · 20 epochs · keep best validation-loss epoch · grad-clip 1.0", "setup");
  iconCard(sl, 8.84, 4.6, 3.86, 2.15, ic.search, C.accent2, "Also compared", "TextCNN · Transformer encoder · GloVe embeddings · TF-IDF + logistic regression", "alts");
  sl.addNotes("The baseline is a bidirectional LSTM with 389 thousand parameters: embeddings, a BiLSTM with 64 units per direction, max-pooling over time and a sigmoid output. It is trained with binary cross-entropy and Adam; after every epoch I evaluate on validation data and keep the best epoch, which acts as early stopping. I also compared a TextCNN, a small Transformer, pretrained GloVe embeddings and a classical TF-IDF model.");

  // ---------- 7. Experiments ----------
  pres.addSection({ title: "Experiments and results" });
  sl = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Experiments and results" });
  sl.addText("10 controlled scenarios × 3 seeds, one change each", { placeholder: "title" });
  const hdr = (t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: HEX.navy } } });
  const expRows = [
    ["B", "Baseline", "BiLSTM, random embeddings, Adam 1e-3, batch 32"],
    ["E1", "Learning rate", "1e-4"], ["E2", "Learning rate", "1e-2"], ["E3", "Batch size", "128"],
    ["E4", "Optimizer", "SGD + momentum 0.9"], ["E5", "Loss", "class-weighted (spam × 6.9)"],
    ["E6", "Embeddings", "pretrained GloVe-100d, fine-tuned"], ["E7", "Architecture", "TextCNN"],
    ["E8", "Architecture", "Transformer encoder (2 layers)"], ["E9", "Data", "leetspeak / typo noise augmentation"],
    ["R0", "Non-DL reference", "TF-IDF + logistic regression"],
  ];
  sl.addTable([[hdr("ID"), hdr("Variable changed"), hdr("New value")], ...expRows.map((r, i) => r.map((c) => ({ text: c, options: { fill: { color: i % 2 ? "FFFFFF" : HEX.tint } } })))],
    { x: 0.6, y: 1.4, w: 7.6, colW: [0.8, 2.3, 4.5], fontSize: 14, color: HEX.ink, border: { type: "solid", pt: 0.5, color: "D0D6DE" }, rowH: 0.42, margin: 0.06, objectName: "scenario table" });
  stat(sl, 8.8, 1.5, 3.9, "30", "training runs (10 scenarios × seeds 42, 43, 44)", C.text2, "runs");
  stat(sl, 8.8, 3.0, 3.9, "1 split", "identical train/val/test files for every run", C.text2, "split");
  stat(sl, 8.8, 4.5, 3.9, "val only", "model selection uses validation F1; test is for reporting", C.accent1, "selection");
  sl.addNotes("Each scenario changes exactly one variable relative to the baseline, and every scenario runs with three seeds on the same split: thirty runs in total, plus the classical reference. The deployed model is chosen on validation F1 only; the test set is only used for reporting.");

  // ---------- 8. Training behaviour ----------
  sl = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Experiments and results" });
  sl.addText("Training: over-fits fast, under-fits with tiny steps", { placeholder: "title" });
  const ep = hist("B").map((h) => String(h.epoch));
  sl.addChart(pres.charts.LINE, ["B", "E1", "E2", "E4"].map((e) => ({ name: { B: "Baseline (lr 1e-3)", E1: "E1 lr 1e-4", E2: "E2 lr 1e-2", E4: "E4 SGD" }[e], labels: ep, values: hist(e).map((h) => +h.val_loss.toFixed(4)) })),
    { x: 0.5, y: 1.35, w: 7.4, h: 5.3, chartColors: [HEX.slate, HEX.amber, HEX.blue, HEX.red], lineSize: 2.5, lineDataSymbol: "none",
      showLegend: true, legendPos: "b", showTitle: true, title: "Validation loss per epoch (seed 42)", titleFontSize: 14, titleColor: HEX.ink,
      valAxisMinVal: 0, valAxisMaxVal: 0.55, valAxisLabelFormatCode: "0.00", showCatAxisTitle: true, catAxisTitle: "epoch", catAxisTitleFontSize: 12, catAxisTitleColor: "5C6B7A", ...chartText, objectName: "validation loss chart" });
  const tk = [
    [C.accent6, "Baseline", `best epoch ≈ ${s("B").best_epoch.toFixed(0)}; afterwards training loss → 0.002 while validation loss rises → over-fitting; checkpointing is essential`],
    [C.accent4, "lr 1e-4", "predicts only “ham” for 5 epochs; still improving at epoch 20 → under-fitting"],
    [C.accent3, "lr 1e-2", "best after 2–3 epochs, then over-fits; stable thanks to gradient clipping"],
    [C.accent1, "SGD", "never leaves the all-ham solution: test F1 0.000 in every seed"],
  ];
  tk.forEach(([col, t, d], i) => {
    const y = 1.5 + i * 1.3;
    sl.addShape(pres.shapes.OVAL, { x: 8.3, y: y + 0.08, w: 0.28, h: 0.28, fill: { color: col }, line: { type: "none" }, objectName: `takeaway ${i + 1} dot` });
    sl.addText(t, { x: 8.75, y, w: 4, h: 0.42, fontSize: 16, bold: true, color: C.text2, margin: 0, isTextBox: true, objectName: `takeaway ${i + 1} title` });
    sl.addText(d, { x: 8.75, y: y + 0.42, w: 4, h: 0.8, fontSize: 13, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: `takeaway ${i + 1} text` });
  });
  sl.addNotes("Over-fitting dominates: with 3,600 messages the network memorises the training set within a few epochs, so keeping the best-validation epoch matters. A small learning rate under-fits: for five epochs the model only predicts ham, the majority class. A large learning rate converges in two or three epochs without instability because of gradient clipping. And plain SGD with the same learning rate never learns at all: optimizer and learning rate must be tuned together.");

  // ---------- 9. Results ----------
  sl = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Experiments and results" });
  sl.addText("Results: GloVe best, TF-IDF close behind", { placeholder: "title" });
  const order = ["E6", "R0", "E2", "E7", "E1", "E9", "B", "E3", "E5", "E8"];
  const lbl = { B: "Baseline", E1: "lr 1e-4", E2: "lr 1e-2 (deployed)", E3: "batch 128", E5: "class weights", E6: "GloVe", E7: "TextCNN", E8: "Transformer", E9: "augmentation", R0: "TF-IDF + LR" };
  const colorOf = (e) => (e === "E2" ? HEX.blue : e === "E6" ? HEX.teal : e === "R0" ? HEX.amber : "9DB4CC");
  sl.addChart(pres.charts.BAR, [{ name: "Test F1", labels: order.map((e) => lbl[e]), values: order.map((e) => +s(e).test_f1.toFixed(3)) }],
    { x: 0.5, y: 1.3, w: 7.6, h: 5.45, barDir: "bar", barGapWidthPct: 45, chartColors: order.map(colorOf),
      catAxisOrientation: "maxMin", valAxisMinVal: 0.9, valAxisMaxVal: 0.97, valAxisMajorUnit: 0.01, valAxisLabelFormatCode: "0.00",
      showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 12, dataLabelColor: HEX.ink, dataLabelFormatCode: "0.000",
      showLegend: false, showTitle: true, title: "Test F1 for spam (mean of 3 seeds; axis from 0.90)", titleFontSize: 14, titleColor: HEX.ink, ...chartText, objectName: "test F1 chart" });
  sl.addText("SGD (E4) = 0.000, not shown", { x: 0.6, y: 6.6, w: 5, h: 0.3, fontSize: 11, color: C.accent6, margin: 0, isTextBox: true, objectName: "chart note" });
  stat(sl, 8.6, 1.4, 4.1, f3(s("E6").test_f1), `GloVe transfer learning: best and most consistent (±${f3(s("E6").test_f1_std)})`, C.accent2, "glove");
  stat(sl, 8.6, 2.85, 4.1, f3(s("R0").test_f1), "TF-IDF + logistic regression: trains in 0.2 s, fewest false alarms", C.accent4, "tfidf", 40);
  stat(sl, 8.6, 4.3, 4.1, f3(s("E2").test_f1), "lr 1e-2: best on validation → deployed (val F1 " + f3(s("E2").val_f1) + ")", C.accent3, "deployed");
  stat(sl, 8.6, 5.75, 4.1, f3(s("E8").test_f1), "Transformer from scratch: too data-hungry for 3.6k messages", C.accent1, "transformer", 32);
  sl.addNotes("All successful deep models land between 0.92 and 0.96 F1. GloVe transfer learning is the best and most consistent on test data. But the classical TF-IDF model reaches 0.953 in a fifth of a second, so on this benchmark deep learning only matches or slightly beats a linear model. The validation set preferred the learning-rate 1e-2 model, so that is what I deployed; I did not switch to GloVe based on test scores because that would bias the test estimate. The Transformer and class weighting made things worse.");

  // ---------- 10. Final model ----------
  sl = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Experiments and results" });
  sl.addText("Deployed model on 776 unseen messages", { placeholder: "title" });
  [["F1 (spam)", f3(card.test_f1), C.text2], ["Precision", f3(card.test_precision), C.text2], ["Recall", f3(card.test_recall), C.text2], ["False alarms", pct(card.test_fpr, 2), C.accent1]]
    .forEach(([l, v, col], i) => stat(sl, 0.6 + i * 3.05, 1.35, 2.9, v, l, col, l, 44));
  const cell = (t, fill, color = HEX.ink, bold = false) => ({ text: t, options: { fill: { color: fill }, color, bold, align: "center", valign: "middle" } });
  sl.addTable([
    [cell("", "FFFFFF"), cell("predicted ham", HEX.tint, HEX.ink, true), cell("predicted spam", HEX.tint, HEX.ink, true)],
    [cell("true ham", HEX.tint, HEX.ink, true), cell(String(card.test_tn), HEX.navy, "FFFFFF", true), cell(String(card.test_fp), "F7D4D4", HEX.ink, true)],
    [cell("true spam", HEX.tint, HEX.ink, true), cell(String(card.test_fn), "F7D4D4", HEX.ink, true), cell(String(card.test_tp), HEX.navy, "FFFFFF", true)],
  ], { x: 0.6, y: 3.15, w: 5.3, colW: [1.5, 1.9, 1.9], rowH: [0.5, 1.1, 1.1], fontSize: 16, border: { type: "solid", pt: 1, color: "FFFFFF" }, objectName: "confusion matrix" });
  sl.addText(`BiLSTM, lr 1e-2, seed ${card.seed} · ~${lat.E2.latency_ms_mean.toFixed(1)} ms per message on CPU · ${lat.E2.size_mb.toFixed(1)} MB`, { x: 0.6, y: 6.0, w: 5.5, h: 0.6, fontSize: 13, color: C.accent6, margin: 0, isTextBox: true, objectName: "model facts" });
  const th = sweep.map((r) => (Math.round(r.threshold * 100) % 10 === 0 ? r.threshold.toFixed(1) : " "));
  sl.addChart(pres.charts.LINE, [{ name: "precision", labels: th, values: sweep.map((r) => +r.precision.toFixed(3)) }, { name: "recall", labels: th, values: sweep.map((r) => +r.recall.toFixed(3)) }],
    { x: 6.4, y: 3.0, w: 6.4, h: 3.75, chartColors: [HEX.blue, HEX.red], lineSize: 2.5, lineDataSymbol: "none", valAxisMinVal: 0.84, valAxisMaxVal: 1.0, valAxisLabelFormatCode: "0.00",
      showLegend: true, legendPos: "b", showTitle: true, title: "Threshold trade-off (validation), adjustable in the app", titleFontSize: 13, titleColor: HEX.ink, ...chartText, showCatAxisTitle: true, catAxisTitle: "decision threshold", catAxisTitleFontSize: 12, catAxisTitleColor: "5C6B7A", objectName: "threshold chart" });
  sl.addNotes(`On the 776 test messages the deployed model catches ${card.test_tp} of 98 spam messages, misses ${card.test_fn}, and wrongly flags ${card.test_fp} of 678 legitimate ones. It answers in about a millisecond on a CPU and the file is 1.6 megabytes. The threshold curve shows a wide flat optimum, so the app exposes the threshold as a slider: cautious users can raise it to get fewer false alarms.`);

  // ---------- 11. Errors & robustness ----------
  pres.addSection({ title: "Analysis and real-world fit" });
  sl = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Analysis and real-world fit" });
  sl.addText("Where it fails: surface cues and label noise", { placeholder: "title" });
  iconCard(sl, 0.6, 1.4, 6.0, 1.65, ic.tag, C.accent4, "Label noise", "2 of 4 “missed spam” are users complaining about spam; they read like normal chat.", "noise");
  iconCard(sl, 0.6, 3.2, 6.0, 1.65, ic.search, C.accent1, "Spam without the usual cues", "A quiz scam with no number, price or link → P(spam) = 0.003.", "nocues");
  iconCard(sl, 0.6, 5.0, 6.0, 1.65, ic.warn, C.accent3, "Ham with marketing words", "“Glad to see your reply.” → 0.95: one cue word (“reply”) dominates a short message.", "marketing");
  const conds = ["clean", "mixed", "mixed_50", "mixed_100"];
  sl.addChart(pres.charts.LINE, [["E2", "Deployed (lr 1e-2)"], ["E6", "GloVe"], ["R0", "TF-IDF + LR"]].map(([e, n]) => ({ name: n, labels: ["clean", "25%", "50%", "100%"], values: conds.map((c) => +rb(e, c).recall_mean.toFixed(3)) })),
    { x: 6.9, y: 1.35, w: 5.9, h: 4.6, chartColors: [HEX.blue, HEX.teal, HEX.amber], lineSize: 2.5, lineDataSymbol: "circle", lineDataSymbolSize: 7,
      valAxisMinVal: 0.86, valAxisMaxVal: 0.98, valAxisLabelFormatCode: "0.00", showLegend: true, legendPos: "b", showTitle: true,
      title: "Recall when words are obfuscated (fr33, typos)", titleFontSize: 13, titleColor: HEX.ink, showCatAxisTitle: true, catAxisTitle: "share of eligible words obfuscated", catAxisTitleFontSize: 12, catAxisTitleColor: "5C6B7A", ...chartText, objectName: "robustness chart" });
  sl.addText(`Graceful degradation (recall ${f3(rb("E2", "clean").recall_mean)} → ${f3(rb("E2", "mixed_100").recall_mean)}); augmentation (E9) did not help.`, { x: 6.9, y: 6.1, w: 5.9, h: 0.6, fontSize: 13, color: C.accent6, margin: 0, isTextBox: true, objectName: "robustness note" });
  sl.addNotes("Looking at all eight test errors: half of the missed spam are actually complaints about spam copied from a forum, which is label noise. Spam without numbers, prices or links slips through, and short legitimate messages with a single marketing word get flagged. The model relies on surface cues. Against obfuscation like 'fr33' or typos, recall drops gradually from 0.956 to 0.905 because spam carries redundant cues; noise augmentation did not help because obfuscated words simply become unknown tokens.");

  // ---------- 12. Real world ----------
  sl = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Analysis and real-world fit" });
  sl.addText("Real world: it catches 2011 spam, not 2024 scams", { placeholder: "title" });
  sl.addText(`${probeOK}/24`, { x: 0.6, y: 1.4, w: 3.2, h: 1.1, fontSize: 60, bold: true, color: C.accent1, margin: 0, isTextBox: true, fontFace: "Arial", objectName: "probe stat" });
  sl.addText("correct on author-written modern messages (vs 98.9% on the test set), a qualitative concept-drift probe", { x: 0.6, y: 2.5, w: 5.6, h: 0.8, fontSize: 14, color: C.text1, margin: 0, isTextBox: true, objectName: "probe label" });
  const chip = (x, y, w, txt, fill, color, name) => {
    sl.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 0.48, rectRadius: 0.1, fill: { color: fill }, line: { type: "none" }, objectName: name + " chip" });
    sl.addText(txt, { x: x + 0.12, y, w: w - 0.24, h: 0.48, fontSize: 13, color, valign: "middle", margin: 0, isTextBox: true, objectName: name + " text" });
  };
  sl.addText("Missed scams", { x: 0.6, y: 3.45, w: 2.8, h: 0.4, fontSize: 15, bold: true, color: C.text2, margin: 0, isTextBox: true, objectName: "missed title" });
  const gp = (cat) => probe.find((r) => r.category === cat).prob.toFixed(2);
  [["Parcel delivery link", "parcel delivery scam"], ["Account phishing", "account phishing"], ["SIM deactivation", "SIM scam"], ["Job offer", "job scam"], ["“Hi Mum” new number", "family impersonation"]]
    .forEach(([t, cat], i) => chip(0.6, 3.9 + i * 0.56, 2.9, `${t} · ${gp(cat)}`, "F7D4D4", HEX.ink, "missed " + i));
  sl.addText("False alarms", { x: 3.7, y: 3.45, w: 2.8, h: 0.4, fontSize: 15, bold: true, color: C.text2, margin: 0, isTextBox: true, objectName: "fa title" });
  [["One-time password", "OTP / verification"], ["Order shipped", "shipping notification"]].forEach(([t, cat], i) => chip(3.7, 3.9 + i * 0.56, 2.6, `${t} · ${gp(cat)}`, "FCE9C8", HEX.ink, "fa " + i));
  sl.addText("6-digit OTP code → “phone number” token → learned shortcut", { x: 3.7, y: 5.1, w: 2.7, h: 0.9, fontSize: 12, italic: true, color: C.accent6, margin: 0, isTextBox: true, objectName: "otp note" });
  const verdicts = [
    [ic.check, C.accent2, "Performance", "F1 0.96, < 1% false alarms on in-distribution SMS"],
    [ic.bolt, C.accent2, "Cost", `~${lat.E2.latency_ms_mean.toFixed(0)} ms, ${lat.E2.size_mb.toFixed(1)} MB, CPU only; fits a phone or a free host`],
    [ic.warn, C.accent4, "Robustness", "degrades gracefully under random obfuscation"],
    [ic.clock, C.accent1, "Drift", "misses modern scam styles → needs recent, local data"],
  ];
  verdicts.forEach(([img, col, t, d], i) => iconCard(sl, 6.8, 1.35 + i * 1.37, 5.9, 1.25, img, col, t, d, "verdict " + i));
  sl.addNotes(`To test real-world suitability I wrote 24 messages in the style of today's common scams and legitimate notifications. They are clearly labelled as author-written, so this is a qualitative probe. The model gets ${probeOK} of 24 right: it misses the parcel-delivery scam, the most reported text scam of 2024, and flags a one-time password, because the six-digit code looks like a phone number, its strongest learned cue. So: performance and cost are fine, robustness is acceptable, but concept drift means it needs recent data before real deployment.`);

  // ---------- 13. Demo ----------
  pres.addSection({ title: "Application" });
  sl = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Application" });
  sl.addText("Demo: the SpamShield app (Streamlit)", { placeholder: "title" });
  sl.addImage({ path: path.join(__dirname, "assets/slide_app_spam.png"), x: 0.6, y: 1.35, w: 5.85, h: 5.25, objectName: "app spam screenshot" });
  sl.addImage({ path: path.join(__dirname, "assets/slide_app_batch.png"), x: 6.85, y: 1.35, w: 5.85, h: 4.06, objectName: "app batch screenshot" });
  sl.addText([
    { text: "Single message: ", options: { bold: true } }, { text: "verdict, probability, safety tip, TF-IDF comparison, red/green word importance, 👍/👎 feedback log", options: { breakLine: true } },
    { text: "Batch: ", options: { bold: true } }, { text: "CSV upload or paste → table + download" },
  ], { x: 6.85, y: 5.55, w: 5.85, h: 1.1, fontSize: 13, color: C.text1, margin: 0, valign: "top", isTextBox: true, objectName: "demo notes" });
  sl.addNotes("Live demo: run 'streamlit run app/app.py'. First paste a prize spam: the verdict, the probability, a safety tip and the word highlighting, where the phone number dominates. Then a normal chat message. Then the batch tab with five messages, including the one-time password, to show the known false alarm honestly. A separate testing mode of the same app guides students through the user study and logs their answers automatically.");

  // ---------- 14. User testing & AI ----------
  sl = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Application" });
  sl.addText("User testing plan and responsible AI use", { placeholder: "title" });
  iconCard(sl, 0.6, 1.4, 6.0, 5.3, ic.clip, C.accent3, "User testing (5 students)",
    "~15 min each, guided inside the app (?mode=test).\n\n1. Judge 10 messages on their own\n2. Judge them again with the app's verdict (4 are deliberate model errors → measures over-trust)\n3. Own message (optional, stored only with consent)\n4. SUS questionnaire\n\nAnswers, times and scores are logged automatically.\n\nResults: to be added after the sessions.", "testing");
  iconCard(sl, 6.85, 1.4, 5.85, 5.3, ic.robot, C.accent2, "How AI (Claude) was used",
    "Scoping, coding, analysis and drafting, all logged in the report.\n\nVerified by: re-running code, smoke tests, scikit-learn metrics, reading every error, numbers inserted from result files.\n\nCaught: a regex that broke “fr33”, a saturated explanation method, an over-mild robustness test, and an AI-drafted log entry that hadn't happened.", "ai");
  sl.addNotes("User testing will compare people's decisions with and without the app, using ten messages of which four are deliberate model errors, so I can see whether people over-trust the app. Five students go through it inside the app, which records their decisions, timings and System Usability Scale answers automatically. AI was used throughout as an assistant; every output was verified by re-running code and checking numbers against the logs, and the errors it introduced are listed in the report.");

  // ---------- 15. Takeaways ----------
  pres.addSection({ title: "Conclusion" });
  sl = pres.addSlide({ masterName: "CLOSING_DARK", sectionTitle: "Conclusion" });
  sl.addText("Takeaways", { placeholder: "title" });
  const tks = [
    ["Over-fitting dominates", "best-validation checkpointing matters more than architecture choice"],
    ["Transfer learning helps", `GloVe gave the best, most stable test F1 (${f3(s("E6").test_f1)})`],
    ["Deep learning ≈ TF-IDF here", "a linear model is competitive and far cheaper, so choose by deployment needs"],
    ["Drift is the real risk", "great on 2011 spam, weak on 2024 scams → collect recent (incl. Indonesian) data"],
  ];
  tks.forEach(([t, d], i) => {
    const x = 0.8 + (i % 2) * 6.0, y = 1.75 + Math.floor(i / 2) * 2.0;
    sl.addText(String(i + 1), { x, y, w: 0.7, h: 0.7, fontSize: 30, bold: true, color: C.accent4, margin: 0, isTextBox: true, fontFace: "Arial", objectName: `takeaway ${i + 1} number` });
    sl.addText(t, { x: x + 0.8, y, w: 4.9, h: 0.55, fontSize: 20, bold: true, color: C.background1, margin: 0, isTextBox: true, objectName: `takeaway ${i + 1} title` });
    sl.addText(d, { x: x + 0.8, y: y + 0.6, w: 4.9, h: 1.0, fontSize: 15, color: C.accent5, margin: 0, valign: "top", isTextBox: true, objectName: `takeaway ${i + 1} text` });
  });
  sl.addText("Thank you! Questions?", { x: 0.8, y: 5.75, w: 7, h: 0.6, fontSize: 24, bold: true, color: C.background1, margin: 0, isTextBox: true, objectName: "thanks" });
  sl.addText("github.com/christli7/spamshield-sms-spam-detection", { x: 0.8, y: 6.35, w: 8, h: 0.45, fontSize: 15, color: C.accent5, margin: 0, isTextBox: true, objectName: "repo link" });
  sl.addNotes("To sum up: over-fitting dominates training, so checkpoint selection matters most; pretrained GloVe embeddings gave the best and most stable results; on this benchmark a classical TF-IDF model is about as good and much cheaper; and the real risk is concept drift: the model needs recent data, including Indonesian messages, before it can protect real users. Thank you, I'm happy to take questions.");

  const out = path.join(ROOT, "report/presentation.pptx");
  await pres.writeFile({ fileName: out });
  await applyTheme(out, THEME);
  console.log("wrote", out);
})();
