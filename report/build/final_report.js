// Technical report (final). Run: node report/build/final_report.js
const fs = require("fs");
const path = require("path");
const D = require("./docgen");
const R = require("./references");
const sectionsA = require("./report_a");
const sectionsB = require("./report_b");
const { P, H1, H2, bullet, table, figure, AlignmentType: A, Paragraph, TextRun } = D;
const RT = A.RIGHT;

const ctx = {
  eda: D.readJSON("outputs/results/eda_stats.json"),
  split: D.readJSON("outputs/results/split_stats.json"),
  card: D.readJSON("outputs/results/final_model_card.json"),
  cls: D.readJSON("outputs/results/classical_baseline.json"),
  lat: D.readJSON("outputs/results/latency.json"),
  S: D.readCSV("outputs/results/summary.csv"),
  rob: D.readCSV("outputs/results/robustness_summary.csv"),
  probe: D.readCSV("outputs/results/probe_predictions.csv"),
  runs: D.readCSV("outputs/results/runs.csv"),
  sweep: D.readCSV("outputs/results/threshold_sweep_val.csv"),
  B: D.readJSON("outputs/logs/B/seed42/run.json").result,
};
// author's manual analysis of each test error (matched by message prefix)
const NOTES = [
  ["Check Out Choose Your Babe", "URL glued to text escaped the URL rule; garbled tokens are unknown"],
  ["Bought one ringtone", "A user *complaining* about spam (forum post): label noise; reads like ham"],
  ["ASKED 3MOBILE", "Complaint about a phone bill, labelled spam (label noise)"],
  ["In The Simpsons Movie", "Premium quiz spam with no number, price or link, so none of the learned cues apply"],
  ["I (Career Tel)", "Service notification with \"FREE SMS\", \"remove\", \"sms NO\": spam-like vocabulary; label debatable"],
  ["Plz note: if anyone calling", "Forwarded chain warning: \"calling\", \"mobile\", \"sim card\" resemble spam"],
  ["Glad to see your reply", "Very short; \"reply\" is a strong spam cue (\"reply STOP\") and dominates"],
  ["Your daily text from me", "\"Your daily text\" matches subscription-spam phrasing"],
];
ctx.errs = D.readCSV("outputs/results/error_analysis.csv").map((e) => {
  const n = NOTES.find(([k]) => e.text.startsWith(k));
  return { ...e, note: n ? n[1] : "" };
});

const card = ctx.card, S = ctx.S;
const E6 = S.find((r) => r.exp === "E6"), R0 = S.find((r) => r.exp === "R0");
const probeE2 = ctx.probe.filter((r) => r.exp === "E2" && r.seed === 42);
const probeOK = probeE2.filter((r) => (r.prob >= 0.5 ? 1 : 0) === r.y).length;

const abstract = [
  new Paragraph({ alignment: A.CENTER, spacing: { after: 120 }, children: [new TextRun({ text: "Abstract", font: "Arial", bold: true, size: 26 })] }),
  P(`Spam and scam text messages cost mobile users time and money, and users usually have to judge suspicious SMS on their own. This project builds **SpamShield**, an end-to-end deep learning system that classifies an English SMS as spam or legitimate, explains which words drove the decision, and runs in a Streamlit web application. Using the UCI SMS Spam Collection (5,574 messages, de-duplicated to 5,171 and split 70/15/15), a BiLSTM baseline was compared with nine single-variable scenarios (learning rate, batch size, optimizer, class weighting, pretrained GloVe embeddings, TextCNN and Transformer architectures, and noise augmentation), each trained with three seeds, plus a TF-IDF + logistic regression reference. Training was dominated by fast over-fitting, so best-validation checkpointing was essential; SGD at the baseline learning rate never left the trivial all-ham solution. The validation-selected model (BiLSTM, learning rate 1e-2) reaches test F1 ${D.f3(card.test_f1)} (precision ${D.f3(card.test_precision)}, recall ${D.f3(card.test_recall)}, false-positive rate ${D.pct(card.test_fpr, 2)}) with ~1 ms CPU latency; GloVe transfer learning gave the best mean test F1 (${D.pm(E6.test_f1, E6.test_f1_std)}), while the classical baseline was competitive (${D.f3(R0.test_f1)}). Robustness tests show graceful degradation under random obfuscation, but a probe of modern scam styles exposes strong concept drift (${probeOK}/24 correct) and shortcut learning, e.g. one-time-password messages flagged as spam. The system is useful as an explainable assistant for classic SMS spam but needs recent training data before real-world deployment.`, { after: 120 }),
  P("**Keywords:** SMS spam detection, smishing, BiLSTM, TextCNN, Transformer, GloVe, transfer learning, concept drift, Streamlit.", { align: A.LEFT }),
  D.pageBreak(),
];

const tocPagesFile = path.join(__dirname, "toc_pages.json");
const tocPages = fs.existsSync(tocPagesFile) ? JSON.parse(fs.readFileSync(tocPagesFile, "utf8")) : {};

const refs = [R.abayomi, R.almeida, R.uci, R.brooke, R.ftc, R.gama, R.geirhos, R.hochreiter, R.kim, R.kingma,
  R.mishra, R.pascanu, R.pennington, R.roy, R.saito, R.salman, R.schuster, R.srivastava, R.vaswani, R.zeiler];

const taskMsgs = D.readCSV("report/user_testing/task_messages.csv");
const perSeed = ["B", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9"].map((e) => {
  const rr = ctx.runs.filter((r) => r.exp === e).sort((a, b) => a.seed - b.seed);
  return [e, ...rr.map((r) => D.f3(r.test_f1)), ...rr.map((r) => String(r.best_epoch))];
});

const appendix = () => [
  D.pageBreak(),
  H1("Appendix A. Contribution Statement"),
  P("This is an individual project. **Christopher Li (2802418992)** was responsible for all components: problem definition, data preparation, model construction, experiment design and execution, analysis, the Streamlit application, user-testing design and all documents. AI assistance is declared in Section 10. Version control: one GitHub repository with a commit history per component (data pipeline, models, evaluation, app, reports)."),
  H1("Appendix B. Application Screenshots"),
  ...figure("outputs/plots/app_spam_result.png", "Check-a-message tab: spam verdict, probability, safety tip, baseline comparison and word-importance explanation (the phone number dominates).", 5.2),
  ...figure("outputs/plots/app_batch.png", "Batch tab: five messages classified at once with downloadable results. Note the one-time-password false alarm (third row).", 5.2),
  H1("Appendix C. Code Snippets"),
  P("Core of the BiLSTM forward pass (`src/model.py`):", { align: A.LEFT }),
  ...["x = self.dropout(self.embedding(ids))                 # (B, T, 100)",
    "packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)",
    "out, _ = self.lstm(packed)                            # bidirectional, 64 units each",
    "out, _ = pad_packed_sequence(out, batch_first=True, total_length=ids.size(1))",
    "out = out.masked_fill(~mask.unsqueeze(-1), -1e4)      # ignore padding",
    "pooled = out.max(dim=1).values                        # (B, 128)",
    "return self.fc(self.dropout(pooled)).squeeze(-1)      # one logit per message"]
    .map((l) => P("`" + l + "`", { align: A.LEFT, after: 0, line: 240 })),
  P("Training step and checkpoint selection (`src/train.py`):", { align: A.LEFT, before: 120 }),
  ...["loss = loss_fn(model(ids), y)                         # BCEWithLogitsLoss",
    "loss.backward()",
    "gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)",
    "optimizer.step()",
    "...",
    "if va_loss < best_val_loss:                           # after every epoch",
    "    best_val_loss, best_state = va_loss, copy.deepcopy(model.state_dict())"]
    .map((l) => P("`" + l + "`", { align: A.LEFT, after: 0, line: 240 })),
  P("Leave-one-word-out explanation in log-odds (`app/model_loader.py`):", { align: A.LEFT, before: 120 }),
  ...["variants = [full] + [full[:i] + full[i+1:] for i in range(len(full))]",
    "logits = self._logits(variants)                       # one batch",
    "importance_i = logits[0] - logits[i + 1]              # > 0: word pushes towards spam"]
    .map((l) => P("`" + l + "`", { align: A.LEFT, after: 0, line: 240 })),
  H1("Appendix D. User-Testing Materials"),
  P("Participants see only the message text. The last two columns are for the facilitator (ground truth and the deployed model's probability); four messages are deliberate model errors.", { align: A.LEFT }),
  ...table([["ID", "Message", "Truth", "Model P(spam)"],
    ...taskMsgs.map((m) => [m.id, m.text.length > 120 ? m.text.slice(0, 120) + "…" : m.text, m.true_label, D.f3(m.model_spam_prob)])],
    [600, 6300, 900, D.TEXT_W - 7800], "Task 1 messages (`report/user_testing/task_messages.csv`).", { size: 15, align: [A.LEFT, A.LEFT, A.LEFT, RT] }),
  P("**SUS items** (1 = strongly disagree … 5 = strongly agree): (1) I would like to use this system frequently; (2) I found it unnecessarily complex; (3) it was easy to use; (4) I would need technical support to use it; (5) the functions were well integrated; (6) there was too much inconsistency; (7) most people would learn it quickly; (8) it was difficult to use; (9) I felt confident using it; (10) I needed to learn a lot first. Score = 2.5 × [Σ(odd − 1) + Σ(5 − even)]. Additional items: usefulness, explanation clarity, trust, intention to use (1–5); open questions on confusing elements and disagreements.", { align: A.LEFT }),
  H1("Appendix E. Per-Seed Results"),
  ...table([["Scenario", "Test F1 s42", "s43", "s44", "Best epoch s42", "s43", "s44"], ...perSeed],
    [1500, 1300, 1000, 1000, 1500, 1000, D.TEXT_W - 7300], "Test F1 and selected epoch for every run (`outputs/results/runs.csv`).", { size: 16, align: [A.LEFT, RT, RT, RT, RT, RT, RT] }),
];

// build the numbered content first so figure/table numbers follow reading order
const content = [
  ...sectionsA(ctx),
  ...sectionsB(ctx),
  H1("References"),
  ...refs.map((x) => P(x, { align: A.LEFT, indent: { left: 400, hanging: 400 }, after: 60, run: { size: 20 } })),
  ...appendix(),
];
fs.writeFileSync(path.join(__dirname, "toc_headings.json"), JSON.stringify(D.HEADINGS.map((h) => h.text)));
const toc = [
  new Paragraph({ spacing: { after: 160 }, children: [new TextRun({ text: "Table of Contents", font: "Arial", bold: true, size: 26 })] }),
  ...D.staticToc(tocPages),
  D.pageBreak(),
];

const body = [
  ...D.coverPage("SpamShield", "Deep Learning-Based SMS Spam and Scam Detection for Everyday Mobile Phone Users", [
    "**Christopher Li** (2802418992)", "Individual project", "COMP6826001 Deep Learning",
    "School of Computer Science, BINUS University", "Odd Semester 2026/2027", "December 2026",
    "Repository: https://github.com/christli7/spamshield-sms-spam-detection"]),
  ...abstract,
  ...toc,
  ...content,
];

D.save(D.makeDoc(body, "SpamShield Technical Report, Christopher Li (2802418992)"),
  `${D.ROOT}/report/technical_report.docx`);
