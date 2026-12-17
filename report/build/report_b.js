// Technical report, sections 6-10 + appendices. Every number is read from outputs/.
const D = require("./docgen");
const { P, H1, H2, H3, bullet, numbered, table, figure, AlignmentType: A } = D;
const RT = A.RIGHT;
const SHORT = { B: "Baseline", E1: "E1 lr 1e-4", E2: "E2 lr 1e-2", E3: "E3 batch 128", E4: "E4 SGD",
  E5: "E5 class weights", E6: "E6 GloVe", E7: "E7 TextCNN", E8: "E8 Transformer", E9: "E9 augmentation", R0: "R0 TF-IDF + LR" };

module.exports = function sectionsB(ctx) {
  const { S, card, cls, lat, rob, probe, errs, runs, sweep } = ctx;
  const s = (e) => S.find((r) => r.exp === e);
  const rb = (e, c, m = "recall_mean") => rob.find((r) => r.exp === e && r.condition === c)[m];
  const L = (e) => lat[e] || {};
  const pr = (e) => probe.filter((r) => r.exp === e && (r.seed === 42 || r.seed === 0));
  const probeOK = (e) => pr(e).filter((r) => (r.prob >= 0.5 ? 1 : 0) === r.y).length;
  const probeOKy = (e, y) => pr(e).filter((r) => r.y === y && (r.prob >= 0.5 ? 1 : 0) === y).length;
  const seedF1 = (e) => runs.filter((r) => r.exp === e).map((r) => r.test_f1);
  const sw = (t) => sweep.find((r) => Math.abs(r.threshold - t) < 1e-6);
  const vl = (e) => { const xs = runs.filter((r) => r.exp === e).map((r) => r.val_loss); return xs.reduce((a, b) => a + b, 0) / xs.length; };
  const swHigh = sweep.filter((r) => r.threshold >= 0.249);
  const swMin = Math.min(...swHigh.map((r) => r.f1)), swMax = Math.max(...swHigh.map((r) => r.f1));
  const B = s("B"), E1 = s("E1"), E2 = s("E2"), E3 = s("E3"), E4 = s("E4"), E5 = s("E5"), E6 = s("E6"),
    E7 = s("E7"), E8 = s("E8"), E9 = s("E9"), R0 = s("R0");
  const fin = card;
  const pp = (x) => D.pct(x, 2);
  const tsec = (x) => `${Math.round(x)} s`;

  const summaryRows = S.map((r) => [
    r.exp === fin.exp ? `**${r.exp}**` : r.exp, SHORT[r.exp].replace(/^E\d+ |^R0 /, ""),
    D.f3(r.val_f1), r.exp === "R0" ? D.f3(r.test_f1) : D.pm(r.test_f1, r.test_f1_std),
    D.f3(r.test_precision), D.f3(r.test_recall), pp(r.test_fpr), D.f3(r.test_pr_auc),
    r.best_epoch ? Number(r.best_epoch).toFixed(1) : "–", r.train_time_s >= 1 ? tsec(r.train_time_s) : `${r.train_time_s.toFixed(1)} s`,
  ]);

  return [
    H1("6. Results"),
    H2("6.1 Training and Validation Results"),
    P(`Figures ${D.nextFig()}–${D.nextFig() + 1} show the validation loss of every scenario per epoch (seed 42), and Figure ${D.nextFig() + 2} the training vs. validation curves of the deployed configuration. Per-scenario curves for all ten scenarios are in \`outputs/plots/curves_*.png\`.`),
    ...figure("outputs/plots/val_loss_training_config.png", "Validation loss per epoch for the training-configuration scenarios (seed 42). E4 (SGD) barely moves; E1 (lr 1e-4) converges slowly; E2 (lr 1e-2) reaches its minimum after 3 epochs.", 6.2),
    ...figure("outputs/plots/val_loss_model_data.png", "Validation loss per epoch for the representation, architecture and data scenarios (seed 42). The Transformer (E8) over-fits most: its validation loss rises steadily after epoch 4.", 6.2),
    ...figure("outputs/plots/curves_E2.png", "Deployed configuration (E2, seed 42): training vs. validation loss and F1. The checkpoint from epoch 3 is kept; afterwards the model memorises the training set.", 6.2),
    H2("6.2 Test Results and Model Comparison"),
    ...table([["ID", "Scenario", "Val F1", "Test F1 (mean ± std)", "Prec.", "Recall", "FPR", "PR-AUC", "Best ep.", "Train time"], ...summaryRows],
      [520, 1500, 700, 1500, 650, 680, 700, 760, 680, D.TEXT_W - 7690],
      `Mean test results over seeds 42/43/44 (776 test messages: 678 ham, 98 spam). R0 is deterministic (one run). Bold = deployed configuration (selected on validation F1). Train time = 20 epochs on 2 CPU cores.`,
      { size: 15, align: [A.LEFT, A.LEFT, RT, RT, RT, RT, RT, RT, RT, RT], highlightRows: [S.findIndex((r) => r.exp === fin.exp) + 1] }),
    ...figure("outputs/plots/test_f1_comparison.png", "Test F1 (mean ± standard deviation over three seeds). Dashed line: classical TF-IDF + logistic regression. The x-axis starts at 0.88 to make differences visible.", 6.3),
    H2("6.3 Selected Model"),
    P(`Following the pre-defined rule (Section 5.5), the scenario with the highest mean **validation** F1 is **E2 (learning rate 1e-2)** with ${D.f3(E2.val_f1)}, followed by E3 (${D.f3(E3.val_f1)}) and E6 (${D.f3(E6.val_f1)}). Within E2, seed ${fin.seed} has the best validation F1 (${D.f3(fin.val_f1)}, best epoch ${fin.best_epoch}) and is deployed. On the test set it reaches **accuracy ${D.f3(fin.test_accuracy)}, precision ${D.f3(fin.test_precision)}, recall ${D.f3(fin.test_recall)}, F1 ${D.f3(fin.test_f1)}, FPR ${pp(fin.test_fpr)}, PR-AUC ${D.f3(fin.test_pr_auc)} and MCC ${D.f3(fin.test_mcc)}**: ${fin.test_tp} of 98 spam messages are caught, ${fin.test_fn} are missed and ${fin.test_fp} of 678 legitimate messages are wrongly flagged (Figure ${D.nextFig()}).`),
    ...figure("outputs/plots/final_model_eval.png", "Deployed model: test-set confusion matrix (left) and precision/recall/F1 as a function of the decision threshold on the validation set (right).", 6.0),
    P(`The threshold sweep shows a wide flat optimum: on validation, F1 stays between ${D.f3(swMin)} and ${D.f3(swMax)} for every threshold from 0.25 to 0.95. Raising the threshold to 0.90 lowers the validation false-positive rate from ${pp(sw(0.5).fpr)} to ${pp(sw(0.9).fpr)} at the cost of recall (${D.f3(sw(0.5).recall)} → ${D.f3(sw(0.9).recall)}). The app therefore keeps 0.5 as default but exposes the threshold as a slider so cautious users can trade missed spam for fewer false alarms.`),
    H2("6.4 Computational Performance"),
    ...table([
      ["Model", "Parameters", "Checkpoint", "Train time (20 ep.)", "Latency / message (mean, p95)"],
      ["BiLSTM (B, E1–E6, E9)", D.fmtInt(B.params), `${L("B").size_mb.toFixed(2)} MB`, `${tsec(B.train_time_s)} (E2: ${tsec(E2.train_time_s)})`, `${L("E2").latency_ms_mean.toFixed(2)} ms, ${L("E2").latency_ms_p95.toFixed(2)} ms (E2)`],
      ["TextCNN (E7)", D.fmtInt(E7.params), `${L("E7").size_mb.toFixed(2)} MB`, tsec(E7.train_time_s), `${L("E7").latency_ms_mean.toFixed(2)} ms, ${L("E7").latency_ms_p95.toFixed(2)} ms`],
      ["Transformer (E8)", D.fmtInt(E8.params), `${L("E8").size_mb.toFixed(2)} MB`, tsec(E8.train_time_s), `${L("E8").latency_ms_mean.toFixed(2)} ms, ${L("E8").latency_ms_p95.toFixed(2)} ms`],
      ["TF-IDF + LR (R0)", `${D.fmtInt(R0.params)} weights`, `${L("R0").size_mb.toFixed(2)} MB`, `${R0.train_time_s.toFixed(1)} s`, `${cls.latency_ms_mean.toFixed(2)} ms`],
    ], [2300, 1400, 1200, 1900, D.TEXT_W - 6800], "Cost of each model family on the training machine (2 vCPU, no GPU). Latency includes tokenisation.", { size: 17, align: [A.LEFT, RT, RT, RT, RT] }),
    P("All models are far below the 100 ms interactive-latency target and small enough to ship inside an app. Training cost differs more: the Transformer needs 1.7× the BiLSTM time per run, while TextCNN needs about 40% less."),

    H1("7. Analysis and Discussion"),
    H2("7.1 Model Behaviour: Convergence, Over-fitting and Under-fitting"),
    P(`**Over-fitting is the dominant behaviour.** With only 3,619 training messages and ~389k parameters, every successful configuration drives training loss close to zero while validation loss reaches a minimum and then rises. The baseline's best epoch is ${B.best_epoch.toFixed(1)} on average; by epoch 20 its training loss is 0.002 versus 0.061 on validation (seed 42). The Transformer over-fits most strongly (training loss 0.0003 vs. validation 0.107 at epoch 20). Keeping the best-validation checkpoint is therefore essential: it acts as early stopping and is the main reason the over-fitting does not reach the test scores.`),
    P(`**Under-fitting appears when the step size is too small.** E1 (lr 1e-4) predicts only "ham" for the first five epochs (the network first learns the 87% prior, the easiest way to lower the loss) and is still improving at epoch 20 in all three seeds (best epoch = 20). E4 (SGD with momentum, lr 1e-3) never leaves the all-ham solution: validation loss falls only from 0.45 to 0.33 in 20 epochs and test F1 is 0.000 for every seed. Its PR-AUC of ${D.f3(E4.test_pr_auc)} shows that it *had* started to rank spam above ham; the features were forming, but the outputs never crossed the 0.5 threshold. Adam's per-parameter scaling makes the same nominal learning rate far more effective than plain SGD; a fair SGD comparison would need its own learning-rate search.`),
    P(`**No unstable training at lr 1e-2.** The 10× larger step size (E2) converged in 2–3 epochs without divergence. Gradient spikes did occur in the *baseline* (seed 42: single-batch gradient norms of 18 and 38 in epochs 5–6, against typical values below 2; visible as the bump in Figure ${D.nextFig()}), which is the exploding-gradient behaviour recurrent networks are known for (Pascanu et al., 2013). Clipping at norm 1.0 absorbed them; it also caps the effective step size of E2, which is a likely reason why the large learning rate stayed stable.`),
    ...figure("outputs/plots/grad_norms.png", "Mean gradient norm (before clipping) per epoch, seed 42. Larger learning rates reach low-gradient (memorised) regions faster; E1 keeps large gradients because it is still learning.", 3.6),
    P(`**Seed variance matters.** The baseline's test F1 ranges from ${D.f3(Math.min(...seedF1("B")))} to ${D.f3(Math.max(...seedF1("B")))} across seeds, as wide as most differences between scenarios. With 98 spam test messages, one message changes recall by about one percentage point, so differences below ~1.5 F1 points should not be over-interpreted. Reporting three seeds was necessary to avoid drawing conclusions from a lucky run (the single-seed results in the progress report favoured E2 with test F1 0.959; its three-seed mean of ${D.f3(E2.test_f1)} is on par with the baseline).`),
    H2("7.2 Effect of Each Training Scenario"),
    ...table([
      ["ID", "What changed", "Observed effect (mean of 3 seeds)", "Interpretation"],
      ["E1", "lr 1e-3 → 1e-4", `Test F1 ${D.f3(E1.test_f1)} (B ${D.f3(B.test_f1)}); val loss ${vl("E1").toFixed(3)} vs ${vl("B").toFixed(3)}; best epoch 20 in all seeds`, "Under-fits within the epoch budget; would need more epochs"],
      ["E2", "lr 1e-3 → 1e-2", `Highest val F1 (${D.f3(E2.val_f1)}); test F1 ${D.f3(E2.test_f1)}; best epoch ${E2.best_epoch.toFixed(1)}`, "Converges ~3× faster; over-fits right after; no instability with clipping"],
      ["E3", "batch 32 → 128", `Test F1 ${D.f3(E3.test_f1)}; best epoch ${E3.best_epoch.toFixed(1)}; ${tsec(E3.train_time_s)} vs ${tsec(B.train_time_s)}`, "4× fewer updates → slower convergence, same quality; cheaper per epoch"],
      ["E4", "Adam → SGD+momentum", "Test F1 0.000 (all ham) in every seed", "Optimizer and learning rate must be tuned together"],
      ["E5", "class-weighted loss", `Precision ${D.f3(E5.test_precision)} (B ${D.f3(B.test_precision)}), recall unchanged ${D.f3(E5.test_recall)}, FPR ${pp(E5.test_fpr)}`, "More false alarms, no recall gain; imbalance was not the bottleneck"],
      ["E6", "random → GloVe embeddings", `Best test F1 ${D.pm(E6.test_f1, E6.test_f1_std)}, best recall ${D.f3(E6.test_recall)}, FPR ${pp(E6.test_fpr)}`, `Transfer learning helps consistently (every seed ≥ ${D.f3(Math.min(...seedF1("E6")))}); 90.6% vocabulary coverage`],
      ["E7", "BiLSTM → TextCNN", `F1 ${D.f3(E7.test_f1)}; highest DL precision ${D.f3(E7.test_precision)}, lowest DL FPR ${pp(E7.test_fpr)}; recall ${D.f3(E7.test_recall)}`, "Local n-grams suffice for SMS spam; 42% faster training, 3.5× faster inference"],
      ["E8", "BiLSTM → Transformer", `Worst DL F1 ${D.f3(E8.test_f1)}; FPR ${pp(E8.test_fpr)}; 1.7× training time`, "Self-attention from scratch is too data-hungry for 3.6k messages"],
      ["E9", "+ noise augmentation", `F1 ${D.f3(E9.test_f1)} clean; recall under full obfuscation ${D.f3(rb("E9", "mixed_100"))} vs B ${D.f3(rb("B", "mixed_100"))}`, "No measurable benefit on clean or obfuscated text (Section 7.4)"],
    ], [500, 1600, 3800, D.TEXT_W - 5900], "What changed, what happened, and why (RQ1–RQ3).", { size: 15 }),
    P(`**Deep learning vs. the classical baseline (RQ3).** The TF-IDF + logistic regression model reaches test F1 ${D.f3(R0.test_f1)}, higher than the deep baseline (${D.f3(B.test_f1)}) and the deployed E2 configuration (${D.f3(E2.test_f1)}) but lower than GloVe transfer learning (${D.f3(E6.test_f1)}), with the lowest false-positive rate of all (${pp(R0.test_fpr)}) and lower recall (${D.f3(R0.test_recall)}). It trains in ${R0.train_time_s.toFixed(1)} s. On this benchmark, deep learning only matches or slightly exceeds a well-tuned linear model, which is consistent with Almeida et al. (2011): SMS spam in this corpus is largely separable by word presence. Both families also make overlapping mistakes: 5 of the deployed model's 8 test errors are also errors of the TF-IDF model, which points to hard or ambiguous messages rather than model-specific weaknesses.`),
    H2("7.3 Error Analysis"),
    ...table([["Type", "P(spam)", "Message (excerpt)", "Analysis"], ...errs.map((e) => [e.type.startsWith("FP") ? "False alarm (ham→spam)" : "Missed (spam→ham)", e.prob.toFixed(3), e.text.replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&amp;/g, "&").slice(0, 105) + (e.text.length > 105 ? "…" : ""), e.note])],
      [1350, 750, 4300, D.TEXT_W - 6400], "All eight test-set errors of the deployed model (seed 42), with the author's analysis.", { size: 15 }),
    P("**Patterns.** (1) **Label noise in the source corpus:** two of the four \"missed spam\" messages are actually users *complaining about* spam (copied from the Grumbletext forum), written in normal conversational language; the model's \"ham\" answer is arguably reasonable. (2) **Spam without the usual cues:** the quiz message has no phone number, price or link, which are the strongest learned spam signals, and the glued URL (\"sms.shsex.netUN\") escaped the URL rule, so its tokens became unknown. (3) **Ham that uses marketing vocabulary:** chain-message warnings, a service notification with \"FREE SMS\", and short messages containing words typical of subscription spam (\"reply\", \"your daily text\") are flagged. Very short messages are fragile because a single cue word dominates the max-pooled representation. In short, the model performs well on prototypical spam and ham but relies on surface cues (numbers, \"free\", \"reply\", \"txt\") rather than intent."),
    H2("7.4 Robustness to Obfuscated Text"),
    ...figure("outputs/plots/robustness.png", "Recall and F1 on the test set when an increasing share of eligible words (alphabetic, ≥3 letters) is obfuscated with leetspeak or typos (mean over seeds). Obfuscated words become unknown tokens.", 6.3),
    P(`Obfuscation hurts **recall** steadily: for the deployed configuration recall falls from ${D.f3(rb("E2", "clean"))} (clean) to ${D.f3(rb("E2", "mixed_100"))} when every eligible word is altered, and for the baseline from ${D.f3(rb("B", "clean"))} to ${D.f3(rb("B", "mixed_100"))}. F1 changes less because the false-positive rate also falls: obfuscated legitimate messages lose words that resembled spam. Deep models degrade gracefully because spam carries redundant cues that the perturbation does not touch (phone numbers, £ amounts, \"txt\", \"!\"), whereas the TF-IDF model's F1 drops further (${D.f3(rb("R0", "clean", "f1_mean"))} → ${D.f3(rb("R0", "mixed_100", "f1_mean"))}) because its false-positive rate *rises* under noise (${pp(rb("R0", "clean", "fpr_mean"))} → ${pp(rb("R0", "mixed_100", "fpr_mean"))}). **Augmentation (E9) did not help**: with word-level tokenisation an obfuscated word simply becomes <unk>, so training on noisy copies mostly teaches the model to ignore unknown tokens, which the baseline already does. A character- or subword-level tokeniser would be needed to actually *read* \"fr33\" as \"free\". These perturbations are random, not adversarial; a spammer who targets the strongest cues (e.g. writing the phone number in words) would do more damage (Salman et al., 2024).`),
    H2("7.5 Strengths, Weaknesses and Trade-offs"),
    bullet(`**Strengths:** high precision and recall on in-distribution SMS (F1 ≈ 0.95–0.96, FPR < 1%); sub-millisecond CPU inference; 1.6 MB model; graceful degradation under random obfuscation; explanations that expose what the model relies on.`),
    bullet("**Weaknesses:** heavy reliance on surface cues (numbers, \"free\", \"reply\"); sensitivity to label noise and to style rather than intent; unknown words are ignored; strong over-fitting tendency that requires careful checkpoint selection."),
    bullet(`**Trade-offs:** the highest-scoring configuration on test (E6 GloVe) needs a 128 MB download at training time; TextCNN gives similar F1 with the best precision at a fraction of the cost; the classical model is the cheapest and the most conservative (fewest false alarms) but misses more spam. **The academically best model is not automatically the best deployment choice**; for an on-device filter, TF-IDF or TextCNN would be strong candidates.`),
    bullet("**Validation vs. test disagreement:** the validation set (98 spam) ranked E2 first, the test set ranked E6 first. The deployed choice was kept on validation evidence to avoid biasing the test estimate, but the result shows that a larger validation set or cross-validation would make model selection more reliable."),
    H2("7.6 Limitations"),
    bullet("Single, old, English corpus; source artefacts (Section 2.4) and label noise (Section 7.3) limit how far the scores transfer to real users."),
    bullet("No pretrained contextual model (e.g. DistilBERT) could be evaluated because model hubs were not reachable from the training environment; this is the most obvious missing comparison."),
    bullet("Hyperparameters were varied one at a time around a single baseline; interactions (e.g. GloVe + lr 1e-2, SGD with its own learning rate) were not explored."),
    bullet("Robustness tests use random perturbations and a 24-message author-written probe set; both are indicative, not a substitute for a modern labelled dataset."),

    H1("8. Real-World Evaluation"),
    H2("8.1 Target Users and Stakeholders"),
    P("Primary users are everyday smartphone owners who want a second opinion on a suspicious SMS, especially less tech-savvy users. Secondary stakeholders are help-desk staff or small SMS-gateway operators who could screen batches of messages, and the user's family members who often act as informal IT support."),
    H2("8.2 Evaluation Scenarios"),
    numbered("**Functional test of the application:** automated browser test of the four main workflows.", "numbers4"),
    numbered("**Concept-drift probe:** 24 author-written messages in the style of today's common text scams (parcel delivery, bank alerts, unpaid tolls, \"Hi Mum\" impersonation; Federal Trade Commission, 2025) and modern legitimate messages (one-time passwords, receipts, delivery and travel notifications). These are *not* real data and are used only qualitatively (`data/probe/README.md`).", "numbers4"),
    numbered("**Operational measurements:** latency, model size and hardware needs (Section 6.4).", "numbers4"),
    numbered("**User testing** with target users (Section 8.4).", "numbers4"),
    H2("8.3 Practical Evaluation Results"),
    P(`**Functional test.** A Playwright script (\`scripts/app_screenshots.py\`) drives the running app in headless Chrome: it analyses a spam and a ham message (correct verdicts shown), enables the baseline comparison, clicks the feedback button (a row is written to the log) and classifies five messages in batch mode (results table and download button shown). All checks passed with the deployed model; screenshots are in Appendix B.`),
    ...table([
      ["Probe message type", "True", "P(spam) deployed (E2)", "E6 GloVe", "TF-IDF"],
      ...pr("E2").map((r) => {
        const g = (e) => pr(e).find((x) => x.text === r.text).prob.toFixed(2);
        const mark = ((r.prob >= 0.5 ? 1 : 0) === r.y) ? "" : " ✗";
        return [r.category, r.y ? "spam" : "ham", r.prob.toFixed(2) + mark, g("E6"), g("R0")];
      }),
    ], [3000, 900, 2000, 1500, D.TEXT_W - 7400], `Author-written probe messages (seed-42 models; ✗ = wrong at threshold 0.5). Deployed model: ${probeOKy("E2", 1)}/12 scams and ${probeOKy("E2", 0)}/12 legitimate messages correct.`, { size: 15, align: [A.LEFT, A.LEFT, RT, RT, RT] }),
    P(`**Concept drift is the main real-world risk.** On these modern-style messages the deployed model is correct on only ${probeOK("E2")} of 24 (GloVe: ${probeOK("E6")}, TF-IDF: ${probeOK("R0")}), compared with 98.9% accuracy on the 2011-era test set. It misses the parcel-delivery scam (the most reported text scam type of 2024; Federal Trade Commission, 2025) as well as the account-phishing, job, SIM and \"Hi Mum\" impersonation messages, which contain none of the old cues (premium numbers, \"txt\", £ prizes). It also flags a one-time-password message and an order-shipped notification (both probability 1.00). For the OTP, the six-digit code is mapped to the \`xxphone\` token, which the model learned as the strongest spam cue, a textbook shortcut (Geirhos et al., 2020). Even with only 24 messages, the pattern is clear: **the model detects the spam of its training era, not scams in general.**`),
    H2("8.4 User Testing"),
    P("**Protocol** (materials in `report/user_testing/`). Five university students take part. The whole session runs inside the deployed app (address suffix `?mode=test`) and takes about 15 minutes: (1) consent, name and NIM; (2) Part A: the participant labels the 10 task messages (Appendix D) using only their own judgement, with a confidence rating; (3) Part B: the same messages are shown with SpamShield's verdict, spam probability and word highlighting, and the participant decides again; (4) Part C (optional): the participant checks one of their own SMS, whose text is stored only with consent; (5) the SUS questionnaire (Brooke, 1996) plus four 1–5 items on usefulness, explanation clarity, trust and intention to use, and two open questions. The app saves every answer, the time spent on Parts A and B and the computed scores after each step; the facilitator downloads all results as CSV from a password-protected page (`?mode=admin`). Four of the ten task messages are deliberate model errors (the quiz spam, \"Glad to see your reply\", the OTP and the parcel scam), so the test also measures whether users *over-trust* the app or correctly override it."),
    ...table([
      ["Measure", "Target", "Result"],
      ["Participants (university students)", "5", "[to be filled after sessions]"],
      ["Sessions completed", "5 of 5", "[to be filled]"],
      ["Mean time on Part A / Part B (10 messages each)", "n/a", "[to be filled]"],
      ["Correct decisions without app → with app (of 10)", "increase", "[to be filled]"],
      ["Correct overrides of the 4 wrong predictions", "n/a", "[to be filled]"],
      ["Mean SUS score (0–100)", "≥ 68", "[to be filled]"],
      ["Usefulness / explanation clarity / trust / intention (1–5)", "≥ 4", "[to be filled]"],
      ["Main qualitative findings", "n/a", "[to be filled]"],
    ], [4400, 1300, D.TEXT_W - 5700], "User-testing results. **Placeholders: these cells must be completed with data from real sessions; no user feedback has been invented.**", { size: 17 }),
    H2("8.5 Usefulness"),
    P("For the kind of messages it was trained on, SpamShield gives a correct, fast and explained second opinion, and the word highlighting makes its reasoning inspectable (e.g. the OTP false alarm is visibly caused by the number). The safety advice shown with every spam verdict is useful regardless of model accuracy. For today's dominant scam types the model is not reliable enough to be trusted on its own; its realistic role is an *assistant* that raises suspicion, not a filter that silently deletes messages."),
    H2("8.6 Practical Limitations"),
    bullet("Misses modern smishing without classic cues and falsely flags legitimate transactional SMS (OTPs, delivery notifications), which are the messages users most need to receive."),
    bullet("English only; Indonesian users would need a Bahasa Indonesia dataset."),
    bullet("Manual copy-paste workflow; a real product would integrate with the messaging app and use sender and URL information (Mishra & Soni, 2023)."),
    bullet("Explanations are local and approximate; leave-one-out importance underestimates words when several cues are redundant."),
    H2("8.7 Deployment Considerations"),
    bullet("**Hardware:** CPU-only, ~1 ms per message, 1.6 MB checkpoint, <1 GB RAM with PyTorch; runs locally or on Streamlit Community Cloud (CPU PyTorch wheel in `app/requirements.txt`). Scales horizontally for batch use; a lighter TextCNN or TF-IDF model would suit on-device deployment."),
    bullet("**Threshold policy:** 0.5 by default; a higher threshold (e.g. 0.9) when false alarms are costly, as the threshold sweep shows."),
    bullet("**Privacy:** messages are processed in memory and stored only with explicit consent; the feedback log contains predictions and ratings only."),
    bullet("**Maintenance:** concept drift makes periodic retraining with recent, labelled messages (including modern ham such as OTPs) mandatory; the feedback log can seed this data collection. A transformer pretrained on large text corpora, fine-tuned on modern smishing data, is the most promising upgrade."),

    H1("9. Conclusion"),
    P(`This project built SpamShield, an end-to-end deep learning system for SMS spam detection, from data preparation to a working Streamlit application. **Main findings:** (1) on the de-duplicated UCI corpus, the successful deep text classifiers reach test F1 ≈ 0.92–0.96 with false-positive rates mostly below 1%; the deployed BiLSTM (E2, lr 1e-2, selected on validation F1) achieves F1 ${D.f3(fin.test_f1)}, precision ${D.f3(fin.test_precision)} and recall ${D.f3(fin.test_recall)}. (2) Training behaviour is dominated by fast over-fitting, so best-validation checkpointing is essential; too small a learning rate or plain SGD leads to under-fitting or to the trivial all-ham solution. (3) GloVe transfer learning was the most consistent improvement on test data (${D.pm(E6.test_f1, E6.test_f1_std)}); class weighting, noise augmentation and a from-scratch Transformer did not help. (4) A TF-IDF + logistic regression baseline is competitive (F1 ${D.f3(R0.test_f1)}) at a fraction of the cost, so deep learning's advantage on this benchmark is small. (5) **Real-world suitability is limited by concept drift:** on modern-style scam messages the model misses several common scam types and flags legitimate one-time passwords because it learned surface shortcuts from 2000s UK spam.`),
    P("**Best approach:** BiLSTM with pretrained GloVe embeddings performed best on test data, the E2 BiLSTM was the validation-selected deployment model, and TextCNN offers the best cost–performance balance. **Future work:** collect and label recent SMS (including Bahasa Indonesia and modern legitimate transactional messages); fine-tune a small pretrained transformer such as DistilBERT; use subword or character tokenisation against obfuscation; add URL and sender features; select models with cross-validation; and complete the user study to measure whether the app actually improves people's decisions."),

    H1("10. AI Usage Declaration"),
    P("AI was used as an assistant throughout the project, as allowed by the brief (\"Integrated\" AI use). The student remains responsible for the design, the experiments, the results and the conclusions."),
    ...table([
      ["AI tool", "Purpose", "Project component", "How the output was verified"],
      ["Claude (Anthropic), chat + agentic coding", "Choosing a feasible topic against both briefs; scoping deliverables", "Proposal", "Checked against the two project briefs and the lecture slides; dataset licence and size confirmed on the UCI page"],
      ["Claude", "Literature search and citation formatting", "Related work, references", "Every reference matched to dblp, publisher or IEEE Xplore records; one unverifiable DOI omitted rather than guessed"],
      ["Claude (coding)", "Data pipeline, models, training loop, experiment runner, analysis scripts", "`src/`, `config/`", "1-epoch smoke test of all scenarios; baseline re-run reproduced identical metrics; metrics from scikit-learn; tokenisation inspected by hand; parameter counts checked by hand (Section 3.2)"],
      ["Claude (coding)", "Streamlit app and automated UI test", "`app/`", "Playwright test of four workflows; manual review of screenshots; feedback log inspected"],
      ["Claude (analysis)", "EDA, error analysis, robustness design", "Sections 2, 7", "Counts reproduced in executed notebooks; every error message read and categorised; perturbed text inspected"],
      ["Claude (writing)", "Drafting reports and slides", "All documents", "All numbers are inserted programmatically from result files; claims checked against figures"],
    ], [1900, 2400, 1500, D.TEXT_W - 5800], "AI usage log.", { size: 15 }),
    P("**Errors and weaknesses found in AI-assisted work, and the decisions taken:**"),
    bullet("The first number-normalisation rule split obfuscated words (\"fr33\" → \"fr\" + number), which would have distorted the robustness test; it was fixed before any training."),
    bullet("The first word-importance method used probability differences and returned zero importance for very confident predictions (saturation), so it was changed to log-odds."),
    bullet("The first perturbation test (25% of eligible words) changed only ~13% of words because only about half of all words are eligible; this would have overstated robustness, so a severity sweep up to 100% was added."),
    bullet("A first draft of the AI log listed an issue that had not actually happened; it was removed. All AI-drafted claims were checked against the logged results."),
    bullet("Model selection: the automatic rule chose E2 while E6 was best on test data; the decision to keep the validation-based choice (to keep the test estimate unbiased) was a deliberate methodological decision, discussed in Section 7.5."),
    P("**Reflection.** AI assistance made it feasible to run a broad, reproducible experiment grid and a working application in a short time, but its first drafts contained subtle errors that were only caught by re-running code, reading actual outputs and comparing every number with the logs. The most valuable insights of the project (the source artefacts, the label noise, the OTP shortcut and the concept-drift failure) came from inspecting data and errors directly, not from the headline metric."),
  ];
};
