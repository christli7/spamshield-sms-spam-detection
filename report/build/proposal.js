// Project proposal (checkpoint). Run: node report/build/proposal.js
const D = require("./docgen");
const R = require("./references");
const { P, H1, H2, bullet, table, AlignmentType: A } = D;

const eda = D.readJSON("outputs/results/eda_stats.json");
const split = D.readJSON("outputs/results/split_stats.json");
const C = A.CENTER;

const body = [
  ...D.titleBlock("COMP6826001 DEEP LEARNING · FINAL PROJECT PROPOSAL",
    "SpamShield: Deep Learning-Based SMS Spam and Scam Detection",
    "for everyday mobile phone users", [
      ["Item", "Detail"],
      ["Group member", "Christopher Li (2802418992), individual project"],
      ["Course / class", "COMP6826001 Deep Learning, Undergraduate"],
      ["Term", "Odd semester, academic year 2026/2027, BINUS University"],
      ["Repository", "https://github.com/christli7/spamshield-sms-spam-detection"],
    ]),

  H1("1. Project Title and Problem Statement"),
  P("**Title.** SpamShield: Deep Learning-Based SMS Spam and Scam Detection for Everyday Mobile Phone Users."),
  P("**Target users.** (1) Everyday smartphone users who receive unsolicited text messages, especially less tech-savvy users such as older family members, and (2) secondary stakeholders such as campus IT help-desks or small SMS-gateway operators who need to screen many messages at once."),
  P("**Problem.** Unwanted SMS ranges from annoying premium-rate promotions to scams that steal money or personal data. Text scams are growing: the U.S. Federal Trade Commission reports that consumers lost USD 470 million to scams that started with a text message in 2024, more than five times the 2020 figure, with fake parcel-delivery, bank-alert and unpaid-toll messages among the most common (Federal Trade Commission, 2025). Users currently have to judge each message by themselves, and simple keyword blocklists are easy to evade by rewording or misspelling (Salman et al., 2024)."),
  P("**Proposed solution and usage scenario.** A user who receives a suspicious SMS copies it into the SpamShield web app. A trained deep learning text classifier returns a verdict (spam/legitimate), a spam probability, the words that drove the decision and short safety advice. A batch mode lets an operator classify a CSV of messages."),
  P("**Why deep learning fits.** SMS spam is a short-text classification problem with informal spelling, slang and abbreviations (\"txt\", \"ur\", \"2nite\"). Neural text models learn their own features from raw word sequences instead of relying on hand-written keyword rules, can use word order and context (\"call now to claim\"), and can reuse knowledge from pretrained word embeddings. Prior work reports that CNN and LSTM models filter SMS spam effectively (Roy et al., 2020). Because SMS spam is also a known benchmark for classical methods (Almeida et al., 2011), the project will explicitly test whether deep learning is *actually* better than a classical TF-IDF baseline, rather than assuming it."),

  H1("2. Dataset Source and Description"),
  P("**Source.** UCI SMS Spam Collection v.1 (Almeida & Hidalgo, 2011), https://archive.ics.uci.edu/dataset/228/sms+spam+collection, licensed CC BY 4.0, so it may be used and redistributed with attribution. The original tab-separated file is downloaded from a public GitHub mirror of the same file because the UCI host is not reachable from the training environment; the record count was checked against UCI (5,574).", { align: A.LEFT }),
  ...table([
    ["Property", "Value"],
    ["Data type", "English SMS text (one message per row) + binary label"],
    ["Size", `${D.fmtInt(eda.raw)} messages: 4,827 ham (86.6%), 747 spam (13.4%)`],
    ["Classes", "2: ham (legitimate) and spam"],
    ["Origin", "Spam: Grumbletext UK complaint forum; ham: NUS SMS Corpus (Singapore students), Caroline Tagg's thesis corpus, SMS Spam Corpus v0.1"],
    ["Initial quality check", `${eda.dup_removed} exact duplicate messages (${D.pct(eda.dup_removed / eda.raw)}), no missing values, HTML-escaped anonymisation placeholders (e.g. "&lt;#&gt;") that appear only in ham`],
  ], [2600, D.TEXT_W - 2600], "Dataset summary."),
  P(`**Split.** Exact duplicates are removed *before* splitting so the same message cannot appear in both training and test sets. The remaining ${D.fmtInt(split.n_dedup)} messages are split once with a fixed seed into stratified **70% train / 15% validation / 15% test** (${D.fmtInt(split.train)} / ${split.val} / ${split.test}); every experiment uses this identical split.`),
  P("**Preprocessing plan.** Decode HTML entities; map anonymisation placeholders to a generic number token (so they cannot act as a \"ham\" shortcut); replace URLs, e-mail addresses, long digit strings (phone numbers/short codes) and other numbers with type tokens; lower-case; word-level tokenisation; vocabulary built from the training split only (minimum frequency 2); truncate/pad to 64 tokens (covers 99.5% of messages)."),

  H1("3. Selected Deep Learning Methods and Baseline"),
  P("Three deep learning architectures, all implemented in PyTorch with a sigmoid output and binary cross-entropy loss, plus non-deep references:"),
  bullet("**BiLSTM (deep learning baseline):** 100-d embedding → bidirectional LSTM (64 units per direction) → max-pooling over time → linear output (Hochreiter & Schmidhuber, 1997)."),
  bullet("**TextCNN:** parallel 1-D convolutions with kernel sizes 3/4/5 (100 filters each) and max-over-time pooling (Kim, 2014)."),
  bullet("**Transformer encoder:** 2 self-attention layers, 4 heads, learned positional embeddings, trained from scratch (Vaswani et al., 2017)."),
  bullet("**Transfer learning variant:** the BiLSTM initialised with pretrained GloVe 100-d word vectors (Pennington et al., 2014) and fine-tuned."),
  bullet("**Non-deep references:** TF-IDF (word 1–2-grams) + logistic regression, and a majority-class predictor (always \"ham\")."),
  P("**Experiment scenarios.** The baseline uses Adam, learning rate 1e-3, batch size 32, 20 epochs (best epoch chosen by validation loss), dropout 0.3, gradient clipping 1.0, unweighted loss and no augmentation. Each scenario changes **exactly one** variable; each run is repeated with three random seeds (42, 43, 44) to measure variance.", { before: 60 }),
  ...table([
    ["ID", "Variable changed", "Baseline value", "Scenario value", "Purpose"],
    ["B", "None", "n/a", "n/a", "Reference configuration"],
    ["E1", "Learning rate", "1e-3", "1e-4", "Under-fitting / slower convergence?"],
    ["E2", "Learning rate", "1e-3", "1e-2", "Instability / overshooting?"],
    ["E3", "Batch size", "32", "128", "Fewer, smoother updates"],
    ["E4", "Optimizer", "Adam", "SGD + momentum 0.9", "Sensitivity to optimizer"],
    ["E5", "Loss weighting", "unweighted", "class-weighted (≈6.9× spam)", "Effect of class imbalance"],
    ["E6", "Embedding init.", "random", "GloVe 100-d (fine-tuned)", "Transfer learning"],
    ["E7", "Architecture", "BiLSTM", "TextCNN", "Local n-gram features"],
    ["E8", "Architecture", "BiLSTM", "Transformer encoder", "Self-attention from scratch"],
    ["E9", "Data augmentation", "none", "random leetspeak/typo noise", "Robustness to obfuscation"],
  ], [600, 1650, 1450, 2350, D.TEXT_W - 600 - 1650 - 1450 - 2350], "Planned baseline and experiment scenarios (one variable per scenario, same split).", { size: 17 }),

  H1("4. Planned Evaluation Metrics"),
  P("Spam is treated as the positive class. Because only about 13% of messages are spam, accuracy alone is misleading (a model that always predicts \"ham\" already reaches ≈87% accuracy), so the main metric is the **F1-score of the spam class**, supported by:"),
  bullet("**Precision** and the **false-positive rate (FPR)**, which is the share of legitimate messages wrongly flagged. Hiding a real message (e.g. a bank notification) is costly, so FPR must stay low."),
  bullet("**Recall:** the share of spam caught; missed scams are the main risk for users."),
  bullet("**Accuracy, PR-AUC and the confusion matrix:** PR-AUC is preferred over ROC-AUC for imbalanced data (Saito & Rehmsmeier, 2015)."),
  bullet("**Cost metrics:** number of parameters, training time, model size and single-message CPU latency, to judge deployment suitability."),
  P("**Success criteria.** Test F1 ≥ 0.93 with FPR ≤ 1%; single-message inference < 100 ms on a laptop CPU; mean System Usability Scale (SUS) score ≥ 68 (\"above average\") in user testing."),

  H1("5. Deployment and User Testing Plan"),
  P("**Deployment.** The best model (chosen on validation F1, then cost) will be served in a **Streamlit** web app that runs locally (`streamlit run app/app.py`) and can be hosted on Streamlit Community Cloud from the GitHub repository. Features: single-message check with verdict, probability and word-importance explanation; adjustable decision threshold; side-by-side comparison with the TF-IDF baseline; batch CSV classification with download; a feedback button that logs whether each prediction was judged correct; and a separate guided user-testing mode that records each participant's answers automatically."),
  P("**User testing.** Five university students take part, each in a ~15-minute session that runs inside the deployed app on a guided testing page. Steps: (1) consent, name and NIM; (2) judge 10 prepared messages (spam, ham and tricky cases, including some the model gets wrong) using only their own judgement; (3) judge the same messages again with SpamShield's verdict and word highlighting; (4) optionally check one of their own recent SMS (its text is stored only with consent); (5) a short questionnaire. **Measures**, recorded automatically by the app: decision accuracy without vs. with the app, how often participants follow or correct the model, time per part, the 10-item SUS questionnaire (Brooke, 1996), 5-point ratings of usefulness, explanation clarity, trust and intention to use, and open comments on failure cases. The facilitator exports all results as a CSV file from a password-protected results page."),

  H1("References"),
  ...[R.almeida, R.uci, R.brooke, R.ftc, R.hochreiter, R.kim, R.pennington, R.roy, R.saito, R.salman, R.vaswani]
    .map((r) => P(r, { align: A.LEFT, indent: { left: 400, hanging: 400 }, after: 60, run: { size: 20 } })),
];

D.save(D.makeDoc(body, "SpamShield Project Proposal, Christopher Li (2802418992)"),
  `${D.ROOT}/report/proposal.docx`);
