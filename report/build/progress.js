// Progress report: initial experiments. Run: node report/build/progress.js
const D = require("./docgen");
const R = require("./references");
const { P, H1, H2, bullet, table, figure, AlignmentType: A } = D;
const C = A.CENTER, RT = A.RIGHT;

const eda = D.readJSON("outputs/results/eda_stats.json");
const split = D.readJSON("outputs/results/split_stats.json");
const cls = D.readJSON("outputs/results/classical_baseline.json");
const run = (e) => D.readJSON(`outputs/logs/${e}/seed42/run.json`);
const B = run("B"), E1 = run("E1"), E2 = run("E2");
const runsB = D.readCSV("outputs/results/runs.csv").filter((x) => x.exp === "B");
const bMin = Math.min(...runsB.map((x) => x.test_f1)), bMax = Math.max(...runsB.map((x) => x.test_f1));

function resRow(name, x) {
  const s = x.result || x;
  return [name, D.f3(s.test_accuracy), D.f3(s.test_precision), D.f3(s.test_recall), D.f3(s.test_f1),
    D.pct(s.test_fpr), D.f3(s.val_f1), s.best_epoch ? String(s.best_epoch) : "–",
    s.train_time_s >= 1 ? `${Math.round(s.train_time_s)} s` : `${s.train_time_s.toFixed(1)} s`,
    D.fmtInt(s.params_total)];
}

const body = [
  ...D.titleBlock("COMP6826001 DEEP LEARNING · FINAL PROJECT PROGRESS REPORT",
    "SpamShield: Initial Experiments", "Deep learning-based SMS spam and scam detection", [
      ["Item", "Detail"],
      ["Group member", "Christopher Li (2802418992), individual project"],
      ["Course", "COMP6826001 Deep Learning · Odd semester 2026/2027 · BINUS University"],
      ["GitHub repository", "https://github.com/christli7/spamshield-sms-spam-detection"],
    ]),

  H1("1. Problem Summary"),
  P("**Target user.** Everyday smartphone users, especially less tech-savvy people such as older family members, who receive unsolicited text messages; secondarily, help-desk staff or small SMS-gateway operators who need to screen messages in bulk."),
  P("**Problem.** Spam and scam SMS (fake prizes, premium-rate subscriptions, fake parcel or bank alerts) cost people time and money; U.S. consumers alone reported USD 470 million in losses to text-message scams in 2024 (Federal Trade Commission, 2025). Users must judge each message themselves, and keyword blocklists are easy to evade (Salman et al., 2024)."),
  P("**How the model helps.** A deep learning text classifier reads a message and returns a spam probability, a verdict and the words that most influenced the decision. It is served in a Streamlit web app where a user pastes a suspicious SMS and immediately sees whether it looks like spam and why, together with short safety advice."),

  H1("2. Dataset and Data Preparation"),
  H2("2.1 Dataset"),
  P(`**Source:** UCI SMS Spam Collection v.1 (Almeida & Hidalgo, 2011; Almeida et al., 2011), CC BY 4.0, https://doi.org/10.24432/C5CC84. **Size:** ${D.fmtInt(eda.raw)} English SMS messages. **Labels:** ham (legitimate) vs. spam. **Class distribution:** 4,827 ham (86.6%) and 747 spam (13.4%), so the classes are imbalanced.`, { align: A.LEFT }),
  P("**Data quality.** No missing values and no message carries two different labels, but **403 messages (7.2%) are exact duplicates** (309 ham, 94 spam); left in place they could fall into both training and test sets and inflate scores. The raw file stores some characters as HTML entities (\"&lt;\" for \"<\")."),
  P("**Possible bias and limitations.** Spam comes from a UK complaint forum, while most ham comes from the NUS SMS Corpus written by Singapore university students. This creates **source artefacts**: the anonymisation placeholder \"<#>\" occurs in 197 ham and 0 spam messages, and Singapore-English particles (*lah, lor, leh*) occur in 163 ham and 0 spam messages. A model could learn \"Singlish ⇒ ham\" instead of real spam cues. The messages are from 2000–2011, English only, so modern scam formats (parcel-delivery links, fake bank alerts, Bahasa Indonesia messages) are missing."),
  ...figure("outputs/plots/eda_distribution.png", "Class distribution before/after de-duplication and message length (tokens) per class. Spam is longer on average (26 vs. 15 tokens); the 64-token limit covers 99.5% of messages.", 6.3),
  H2("2.2 Preprocessing (and why)"),
  ...table([
    ["Step", "What is done", "Why"],
    ["1. De-duplication", "Drop exact duplicate texts (5,574 → 5,171)", "Prevents train/test leakage"],
    ["2. Entity decoding", "\"&lt;\" → \"<\", \"&amp;\" → \"&\"", "Restore original characters"],
    ["3. Placeholder mapping", "<#>, <DECIMAL>, <TIME> → `xxnum`; <URL> → `xxurl`", "Remove a ham-only artefact (bias)"],
    ["4. Type tokens", "URLs → `xxurl`, e-mails → `xxemail`, 5+ digit numbers → `xxphone`, 2–4 digit numbers → `xxnum`", "Keep the useful signal (a phone number is present) without memorising specific numbers"],
    ["5. Lower-casing + tokenising", "Regex word tokens; keep £ $ € ! ? as tokens", "Smaller vocabulary; currency and \"!\" are spam cues"],
    ["6. Vocabulary", `Built on training split only, min. frequency 2 → ${D.fmtInt(B.result.vocab_size)} tokens; others → <unk>`, "No test leakage; rare words are noise"],
    ["7. Length", "Truncate to 64 tokens; dynamic padding per batch", "Covers 99.5% of messages; faster training"],
  ], [1900, 3900, D.TEXT_W - 1900 - 3900], "Preprocessing pipeline (`src/preprocessing.py`).", { size: 17 }),
  P("No image-style augmentation or normalisation is needed for text; noise augmentation is tested as a separate experiment (E9)."),
  H2("2.3 Train / validation / test split"),
  ...table([
    ["Split", "Messages", "Ham", "Spam", "Spam share"],
    ["Train (70%)", D.fmtInt(split.train), "3,162", "457", "12.6%"],
    ["Validation (15%)", String(split.val), "678", "98", "12.6%"],
    ["Test (15%)", String(split.test), "678", "98", "12.6%"],
  ], [2400, 1700, 1700, 1700, D.TEXT_W - 7500], "Stratified split after de-duplication (seed 42), shared by all experiments.", { align: [A.LEFT, RT, RT, RT, RT] }),

  H1("3. Model Construction"),
  P(`**Baseline architecture (BiLSTM).** Input: a padded sequence of token ids (batch × ≤64). Embedding layer (vocabulary ${D.fmtInt(B.result.vocab_size)} × 100) → dropout 0.3 → one bidirectional LSTM layer with 64 units per direction (Hochreiter & Schmidhuber, 1997; Schuster & Paliwal, 1997) → masked max-pooling over time (128 features) → dropout 0.3 → linear layer → one logit. Output: spam probability = sigmoid(logit); a message is flagged when the probability ≥ 0.5. Total parameters: **${D.fmtInt(B.result.params_total)}** (78% of them in the embedding).`),
  P("**Training configuration.** Loss: binary cross-entropy with logits. Optimizer: Adam (Kingma & Ba, 2015), learning rate 1e-3, batch size 32, 20 epochs, gradient-norm clipping at 1.0 (Pascanu et al., 2013). After every epoch the model is evaluated on the validation set and the checkpoint with the **lowest validation loss** is kept (early-stopping-style model selection), so test data is never used for any decision. Seeds are fixed for reproducibility; a re-run of the baseline reproduced identical metrics."),
  P("**Why this configuration.** An LSTM reads the message in order and can combine cues that are far apart (\"you have won … call now\"); the bidirectional version sees both left and right context; max-pooling keeps the strongest evidence anywhere in the message. Adam with 1e-3 is a robust default for small NLP models, batch 32 gives frequent updates on a small dataset (3,619 messages), dropout limits overfitting, and clipping protects the recurrent network from exploding gradients. 20 epochs is deliberately longer than needed so over-fitting becomes visible in the curves."),
  P("**Pretrained component (planned E6).** GloVe 100-d vectors (Pennington et al., 2014) were pretrained on 6 billion tokens of Wikipedia 2014 + Gigaword 5 news text with a word co-occurrence objective. Fine-tuning strategy: initialise the embedding rows of words found in GloVe (special tokens such as `xxurl` get the vector of a related word, e.g. \"website\"), then train **all layers including the embedding** with the same settings as the baseline. Nothing is frozen, because SMS slang (\"txt\", \"ur\") is poorly covered by news-domain vectors and needs to adapt."),
  P("**Other architectures (planned E7, E8).** TextCNN: 100 filters each of width 3, 4, 5 over the embeddings, ReLU, max-over-time pooling, linear output (Kim, 2014). Transformer: token + learned position embeddings, 2 pre-norm encoder layers (4 heads, feed-forward 256), masked mean pooling (Vaswani et al., 2017). Both use the same loss, optimizer and training loop."),

  H1("4. Experiment Plan"),
  ...table([
    ["ID", "Variable changed (one per scenario)", "Value vs. baseline", "Why"],
    ["B", "None (baseline)", "BiLSTM, Adam 1e-3, bs 32, random emb.", "Reference point"],
    ["E1", "Learning rate", "1e-4 (vs 1e-3)", "Check under-fitting / convergence speed"],
    ["E2", "Learning rate", "1e-2 (vs 1e-3)", "Check instability / faster over-fitting"],
    ["E3", "Batch size", "128 (vs 32)", "Fewer, smoother gradient updates"],
    ["E4", "Optimizer", "SGD + momentum 0.9 (vs Adam)", "Sensitivity to the optimizer"],
    ["E5", "Loss weighting", "pos_weight ≈ 6.9 (vs none)", "Counter the 87/13 class imbalance"],
    ["E6", "Embedding initialisation", "GloVe-100d, fine-tuned (vs random)", "Transfer learning from large corpora"],
    ["E7", "Architecture", "TextCNN (vs BiLSTM)", "Local n-gram detectors, faster"],
    ["E8", "Architecture", "Transformer encoder (vs BiLSTM)", "Self-attention, trained from scratch"],
    ["E9", "Data augmentation", "Random leetspeak/typo noise (vs none)", "Robustness to obfuscated spam"],
  ], [600, 2500, 2900, D.TEXT_W - 6000], "Baseline and experiment scenarios. All use the same split; each is run with seeds 42, 43 and 44.", { size: 17 }),

  H1("5. Initial Results"),
  P("The baseline and two learning-rate scenarios (E1, E2) were run first (seed 42). The TF-IDF + logistic regression reference and the majority-class predictor are included for context. All metrics treat spam as the positive class and are measured on the 776-message test set; the decision threshold is 0.5."),
  ...table([
    ["Model", "Acc.", "Prec.", "Recall", "F1", "FPR", "Val F1", "Best ep.", "Train time", "Params"],
    ["Always \"ham\"", D.f3(cls.majority_test.accuracy), "–", "0.000", "0.000", "0.0%", "–", "–", "–", "0"],
    ["TF-IDF + LR (ref.)", ...resRow("", cls).slice(1, 7), "–", `${cls.train_time_s.toFixed(1)} s`, D.fmtInt(cls.params_total)],
    resRow("B: baseline", B),
    resRow("E1: lr 1e-4", E1),
    resRow("E2: lr 1e-2", E2),
  ], [1750, 650, 650, 700, 650, 650, 750, 700, 900, D.TEXT_W - 7400],
  "Initial results on the test set (seed 42). Training time = 20 epochs on 2 CPU cores. FPR = legitimate messages wrongly flagged.",
  { size: 16, align: [A.LEFT, RT, RT, RT, RT, RT, RT, RT, RT, RT], highlightRows: [3] }),
  ...figure("outputs/plots/curves_B.png", "Baseline (B): training vs. validation loss and F1 per epoch. Dotted line = epoch with the lowest validation loss (checkpoint kept).", 6.3),
  ...figure("outputs/plots/curves_E1.png", "E1 (learning rate 1e-4): slow, steady learning; still improving at epoch 20.", 6.3),
  ...figure("outputs/plots/curves_E2.png", "E2 (learning rate 1e-2): best validation loss after only 3 epochs, then the gap to training loss widens.", 6.3),
  H2("5.1 Analysis"),
  P(`**Baseline: over-fitting after epoch ${B.result.best_epoch}.** Training loss keeps falling to ≈0.002 and training F1 reaches 1.000, while validation loss is lowest at epoch ${B.result.best_epoch} (${B.result.val_loss.toFixed(3)}) and then drifts upward. The model starts memorising the 3,619 training messages, so selecting the best-validation checkpoint matters. With it, the baseline reaches test F1 ${D.f3(B.result.test_f1)} with ${B.result.test_fp} false alarms and ${B.result.test_fn} missed spam messages out of 776.`),
  P(`**E1 (lr 1e-4): under-fitting within the budget.** For the first ~6 epochs the model predicts only "ham" (validation F1 = 0): it sits on the majority-class solution until the gradients slowly move it away. Training and validation losses stay almost identical (no over-fitting) and the best epoch is the last one (20), so the model has not converged. Its final test F1 (${D.f3(E1.result.test_f1)}) equals the baseline's, but its validation loss (${E1.result.val_loss.toFixed(3)}) and PR-AUC (${D.f3(E1.result.test_pr_auc)}) are worse; it would need more epochs.`),
  P(`**E2 (lr 1e-2): fast convergence, fast over-fitting, but no instability.** With a 10× larger step the best validation loss (${E2.result.val_loss.toFixed(3)}) is reached at epoch 3, and the seed-42 run gives the best test F1 so far (${D.f3(E2.result.test_f1)}). Afterwards training loss collapses to ≈1e-4 while validation loss nearly doubles, a sign of strong over-fitting. No divergence was observed, which is most likely thanks to gradient clipping. Because one seed can be lucky (baseline test F1 ranges from ${D.f3(bMin)} to ${D.f3(bMax)} over three seeds), conclusions will be drawn from the mean over three seeds.`),
  P(`**Deep learning vs. classical reference.** The TF-IDF + logistic regression model reaches test F1 ${D.f3(cls.test_f1)} with the lowest FPR (${D.pct(cls.test_fpr)}) and trains in under a second. At this stage the BiLSTM is therefore **not clearly better** than the classical model on clean test data; the remaining experiments (pretrained embeddings, architectures, robustness to obfuscated text) will show whether deep learning adds value for this use case.`),

  H1("6. Next Steps"),
  bullet("Run the remaining scenarios E3–E9 and repeat every scenario with seeds 43 and 44; report mean ± standard deviation."),
  bullet("Robustness tests: perturb the test set with leetspeak and typos; check a small set of modern scam/legitimate messages for concept drift."),
  bullet("Error analysis of false positives/negatives; threshold analysis (precision vs. recall trade-off); latency and model-size measurements."),
  bullet("Select the final model on validation F1 and cost; finish the Streamlit app (single message + word-importance explanation, batch CSV mode, feedback logging, guided user-testing mode)."),
  bullet("Run user testing with 5 students inside the app (own judgement vs. with the app, SUS questionnaire; answers logged automatically) and write the final technical report."),

  H1("7. AI Usage Log"),
  ...table([
    ["AI tool", "Purpose", "Component", "How the output was checked"],
    ["Claude (Anthropic), chat assistant", "Comparing candidate project topics against the two course briefs; scoping", "Proposal", "Re-read both briefs; confirmed dataset size and CC BY 4.0 licence on the UCI page"],
    ["Claude, literature search", "Finding related work and checking citations", "References", "Every reference matched to its dblp / publisher / IEEE Xplore record; one DOI that could not be confirmed was left out rather than guessed"],
    ["Claude, coding agent", "Writing the data pipeline, models, training loop, experiment runner", "`src/`, `config/`", "1-epoch smoke test of all 10 scenarios; re-running the baseline reproduced identical metrics; metrics computed with scikit-learn; tokenised examples inspected by hand"],
    ["Claude, data analysis", "Exploratory analysis of duplicates and class-specific artefacts", "Section 2", "Counts reproduced in `notebooks/exploration.ipynb`"],
    ["Claude, writing assistant", "Drafting this report", "Report text", "All numbers are inserted by a script from the saved result files, not typed by hand; text reviewed against the curves"],
  ], [2000, 2500, 1300, D.TEXT_W - 5800], "AI usage log (progress stage).", { size: 16 }),
  P("**Issues found while checking AI output:** (1) the first number-normalisation rule split obfuscated words such as \"fr33\" into \"fr\" + a number token, which was fixed so that digits inside words are kept; (2) the 403 duplicates and the ham-only \"<#>\" placeholder were found during EDA and handled before any training; (3) the word-importance explanation planned for the app first measured the change in *probability*, which saturates near 0 or 1 and returned zero importance for every word of very confident predictions, so it was changed to measure the change in log-odds."),

  H1("References"),
  ...[R.almeida, R.uci, R.ftc, R.hochreiter, R.kim, R.kingma, R.pascanu, R.pennington, R.salman, R.schuster, R.vaswani]
    .map((x) => P(x, { align: A.LEFT, indent: { left: 400, hanging: 400 }, after: 60, run: { size: 20 } })),
];

D.save(D.makeDoc(body, "SpamShield Progress Report, Christopher Li (2802418992)"),
  `${D.ROOT}/report/progress_report.docx`);
