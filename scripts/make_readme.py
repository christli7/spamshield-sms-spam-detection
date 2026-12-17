"""Write README.md, filling the results table from outputs/results/*.csv|json (no hand-typed numbers)."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
s = pd.read_csv(ROOT / "outputs/results/summary.csv")
card = json.loads((ROOT / "outputs/results/final_model_card.json").read_text())
lat = json.loads((ROOT / "outputs/results/latency.json").read_text())
lat.setdefault("R0", {})["latency_ms_mean"] = json.loads(
    (ROOT / "outputs/results/classical_baseline.json").read_text())["latency_ms_mean"]


def fmt(m, sd=None):
    if pd.isna(m):
        return "–"
    return f"{m:.3f}" if sd is None or pd.isna(sd) else f"{m:.3f} ± {sd:.3f}"


rows = []
for _, r in s.iterrows():
    mark = " **(deployed)**" if r.exp == card["exp"] else ""
    lat_ms = lat.get(r.exp, {}).get("latency_ms_mean")
    rows.append(f"| {r.exp}{mark} | {r['name']} | {fmt(r.val_f1)} | {fmt(r.test_f1, r.get('test_f1_std'))} | "
                f"{fmt(r.test_precision)} | {fmt(r.test_recall)} | {100 * r.test_fpr:.2f}% | "
                f"{int(r.params):,} | {f'{lat_ms:.1f}' if lat_ms else '–'} |")
table = "\n".join(rows)

readme = f"""# SpamShield: Deep Learning SMS Spam & Scam Detection

**Deep Learning, Final Project (BINUS University, odd semester 2026/2027)**
Christopher Li · 2802418992 (individual project)

SpamShield classifies an English SMS message as **spam** or **ham** (legitimate), shows the spam
probability and highlights the words that drove the decision, so that everyday phone users can
decide whether to trust a suspicious text. The project covers the full workflow: data preparation,
ten controlled training experiments (three seeds each), robustness and drift tests, and a working
Streamlit application.

![System architecture](outputs/plots/system_architecture.png)

## Results (test set, 776 unseen messages; mean ± std over seeds 42/43/44)

| ID | Scenario | Val F1 | Test F1 (spam) | Precision | Recall | FPR | Params | Latency (ms) |
|---|---|---|---|---|---|---|---|---|
{table}

FPR = share of legitimate messages wrongly flagged. Latency = one message on 2 CPU cores incl.
tokenisation (seed-42 model). R0 is the non-deep-learning reference (TF-IDF + logistic regression).
The deployed model is chosen on **validation** F1 only: `{card['exp']}` seed {card['seed']}
(test F1 {card['test_f1']:.3f}, precision {card['test_precision']:.3f}, recall {card['test_recall']:.3f}).
Full analysis: [`report/technical_report.pdf`](report/technical_report.pdf).

## Repository guide: what every file does

**Where are the experiments?** The full experiment code is in [`src/`](src) (Python modules, not a
notebook), and the ten scenarios are defined in [`config/experiments.yaml`](config/experiments.yaml).
`python -m src.run_experiments` trains the baseline and E1 to E9 with seeds 42, 43 and 44 (30 runs).
The logs and results of every run are in [`outputs/`](outputs).

```
data/        dataset: raw file, train/val/test split, author-written probe messages
src/         all experiment code: preprocessing, models, training, evaluation, analysis
config/      baseline settings + the 10 experiment scenarios
scripts/     one-off helpers: data download/split, GloVe download, notebooks, screenshots, README
notebooks/   executed notebooks: data exploration and results review
outputs/     trained models, per-run logs, result tables, figures
app/         Streamlit application
report/      proposal, progress report, technical report, slides, user-testing materials
```

### Experiment code: `src/`

| File | What it does |
|---|---|
| `src/run_experiments.py` | Runs the baseline and every scenario (E1 to E9) over seeds 42, 43 and 44 (30 runs) and collects the results in `outputs/results/runs.csv`. Options: `--exps B E6`, `--seeds 42`, `--smoke` (1-epoch test of every scenario). |
| `src/train.py` | One training run: builds the vocabulary from the training split, builds the model, trains with BCE loss, the chosen optimizer and gradient clipping, evaluates train and validation data after every epoch, keeps the epoch with the lowest validation loss, then evaluates on validation and test data. Saves `run.json`, test predictions and the checkpoint. Also `load_checkpoint()`, used by evaluation and the app. Single run: `python -m src.train --exp E6 --seed 42`. |
| `src/model.py` | The three neural architectures: `BiLSTMClassifier` (baseline), `TextCNN` (E7) and `TransformerClassifier` (E8), plus `build_model()`, which creates the one named in the config. |
| `src/preprocessing.py` | Text cleaning and tokenisation: decodes HTML entities, maps anonymisation placeholders, replaces links, e-mails, phone numbers and numbers with type tokens, lower-cases and splits into words. Also the `Vocab` class (vocabulary built on the training split only). |
| `src/data_loader.py` | Loads the raw file, removes duplicate messages, makes the stratified 70/15/15 split, and provides the PyTorch `Dataset` / `DataLoader` with dynamic padding and optional noise augmentation (E9). |
| `src/perturb.py` | Character-level noise (leetspeak such as "fr33", typos). Used for augmentation in E9 and for the robustness tests. |
| `src/embeddings.py` | Loads pretrained GloVe 100-d word vectors and aligns them with the vocabulary for the transfer-learning scenario (E6). |
| `src/evaluate.py` | Metrics with spam as the positive class (accuracy, precision, recall, F1, false-positive rate, PR-AUC, ROC-AUC, MCC, confusion matrix), batch prediction, latency measurement and the confusion-matrix plot. |
| `src/baseline_classical.py` | Non-deep-learning reference R0: TF-IDF (word 1-2 grams) + logistic regression, with C tuned on validation data, plus the majority-class reference. |
| `src/robustness.py` | Robustness and drift tests for every saved model: obfuscated test sets (leetspeak, typos, 25/50/100% of eligible words), the 24 probe messages, and single-message CPU latency and model size. |
| `src/finalize.py` | Selects the deployed model using validation data only (highest mean validation F1, then the best seed), copies it to `outputs/models/final_model.pt`, and writes the error analysis, threshold sweep and model card. |
| `src/analysis.py` | Builds every results table and figure used in the reports: EDA plot, learning curves, validation-loss overviews, gradient norms, test-F1 comparison, confusion matrices, robustness and threshold plots. |
| `src/diagrams.py` | Draws the system-architecture and model-architecture diagrams. |
| `src/utils.py` | Shared helpers: seeding for reproducibility, YAML/JSON reading and writing, merging scenario overrides into the baseline config, parameter counting, repo-relative paths. |
| `src/__init__.py` | Marks `src` as a Python package. |

### Configuration: `config/`

| File | What it does |
|---|---|
| `config/config.yaml` | Baseline (B) settings: data paths, split sizes, max length 64, vocabulary min. frequency, model sizes for all three architectures, Adam, learning rate 1e-3, batch size 32, 20 epochs, dropout 0.3, gradient clipping 1.0, threshold 0.5. |
| `config/experiments.yaml` | The ten scenarios. Each one overrides exactly one setting of the baseline: E1 lr 1e-4, E2 lr 1e-2, E3 batch 128, E4 SGD + momentum, E5 class-weighted loss, E6 GloVe embeddings, E7 TextCNN, E8 Transformer, E9 noise augmentation. |

### Scripts: `scripts/`

| File | What it does |
|---|---|
| `scripts/prepare_data.py` | Step 1 of the pipeline: downloads the dataset if missing, removes duplicates and writes the train/validation/test files to `data/processed/`. |
| `scripts/download_glove.py` | Downloads the GloVe 100-d vectors (about 128 MB, not stored in git) needed for E6. |
| `scripts/make_notebooks.py` | Builds and executes the two notebooks in `notebooks/`. |
| `scripts/app_screenshots.py` | Automated test of the running app in a headless browser (spam, ham, feedback, batch mode) that also saves the screenshots. |
| `scripts/make_readme.py` | Generates this README, filling the results table from `outputs/results/`. |

### Notebooks: `notebooks/`

| File | What it does |
|---|---|
| `notebooks/exploration.ipynb` | Exploratory data analysis: class balance, duplicates, class-specific artefacts, tokenisation examples, message lengths, final split. |
| `notebooks/experiments.ipynb` | Review of the saved experiment results: summary table, figures, per-seed results, robustness, probe set and error analysis. It reads the logs; it does not retrain. |

### Data: `data/`

| File | What it does |
|---|---|
| `data/raw/sms.tsv` | Original UCI SMS Spam Collection (5,574 messages, CC BY 4.0). |
| `data/processed/train.csv`, `val.csv`, `test.csv` | The de-duplicated, stratified split (3,619 / 776 / 776 messages) used by every experiment. |
| `data/probe/probe_messages.csv` | 24 author-written modern scam and legitimate messages used only as a qualitative concept-drift test (not real data). |
| `data/README.md`, `data/probe/README.md` | Dataset source, licence, known issues and an explanation of the probe set. |

### Outputs: `outputs/`

| Path | What it contains |
|---|---|
| `outputs/models/final_model.pt` | The deployed model (E2, seed 42): weights, vocabulary, config and threshold. Loaded by the app. |
| `outputs/models/tfidf_logreg.joblib` | The TF-IDF + logistic regression model, used for the comparison toggle in the app. |
| `outputs/logs/<scenario>/seed<N>/run.json` | Each of the 30 runs: full config, per-epoch training/validation loss, F1, gradient norm and epoch time, and the final metrics. |
| `outputs/logs/<scenario>/seed42/test_predictions.csv` | Test-set probabilities of every seed-42 model (`R0_test_predictions.csv` for TF-IDF). |
| `outputs/logs/run_all.log` | Console log of the full 30-run training session. |
| `outputs/results/runs.csv` | One row per run (30 rows): validation and test metrics, best epoch, training time, parameter count. |
| `outputs/results/summary.csv` | Mean and standard deviation per scenario over the three seeds, plus R0 (the main results table). |
| `outputs/results/classical_baseline.json` | TF-IDF + logistic regression results, tuning of C, latency and the majority-class reference. |
| `outputs/results/final_model_card.json` | Which model was deployed, why, and its validation and test metrics. |
| `outputs/results/error_analysis.csv` | Every test message the deployed model got wrong. |
| `outputs/results/threshold_sweep_val.csv` | Precision, recall, F1 and false-positive rate for thresholds 0.05 to 0.95 (validation set). |
| `outputs/results/robustness_runs.csv`, `robustness_summary.csv` | Metrics on the obfuscated test sets per model and seed, and their means. |
| `outputs/results/perturbation_examples.csv` | Examples of the obfuscated test messages. |
| `outputs/results/probe_predictions.csv` | Every model's predictions on the 24 probe messages. |
| `outputs/results/latency.json` | Single-message CPU latency and checkpoint size per model. |
| `outputs/results/eda_stats.json`, `split_stats.json` | Dataset statistics and split sizes. |
| `outputs/plots/` | All figures: learning curves (`curves_*.png`), validation-loss overviews, gradient norms, test-F1 comparison, confusion matrices, robustness, threshold sweep, EDA, architecture diagrams and app screenshots. |

### Application: `app/`

| File | What it does |
|---|---|
| `app/app.py` | The Streamlit app: check a message (verdict, spam probability, safety tip, word-importance highlighting, optional TF-IDF comparison, feedback buttons), batch check of a CSV, and an "About the model" tab. The sidebar holds the threshold and user-testing fields. |
| `app/model_loader.py` | Loads the final model and vocabulary, runs predictions, and computes the leave-one-word-out explanation in log-odds. |
| `app/requirements.txt` | Minimal packages for the app (used by Streamlit Community Cloud; CPU-only PyTorch). |
| `app/README.md` | How to run and deploy the app. |

### Report: `report/`

| File | What it contains |
|---|---|
| `report/proposal.pdf`, `report/proposal.docx` | Assignment 1: project proposal (PDF to submit, Word file to edit). |
| `report/progress_report.pdf`, `report/progress_report.docx` | Assignment 2: progress report with the first experiments (B, E1, E2). |
| `report/technical_report.pdf`, `report/technical_report.docx` | Final technical report (10 sections + appendices). Fill in the user-testing results (Section 8.4) in the Word file. |
| `report/presentation.pptx`, `report/presentation.pdf` | Final presentation (15 slides with speaker notes) and a PDF copy. |
| `report/README.md` | Short index of the report folder and how to rebuild the documents. |
| `report/user_testing/protocol.md` | User-testing procedure: participants, tasks, timing and what is measured. |
| `report/user_testing/questionnaire.md` | Post-test questionnaire: the 10 SUS items, 4 extra 1-5 ratings and 2 open questions. |
| `report/user_testing/task_messages.csv` | The 10 Task 1 messages with ground truth and the model's probability (facilitator copy). |
| `report/user_testing/task_messages_for_participants.csv` | The same 10 messages without answers (participant copy). |
| `report/user_testing/results_template.csv` | Empty sheet for recording each participant's results and SUS answers. |
| `report/build/proposal.js`, `progress.js`, `final_report.js` | Generate the proposal, the progress report and the technical report (`final_report.js` combines `report_a.js`, Sections 1-5, and `report_b.js`, Sections 6-10). |
| `report/build/slides.js` | Generates the PowerPoint presentation. |
| `report/build/docgen.js`, `references.js` | Shared document layout helpers and the APA reference list. |
| `report/build/build_report.sh` | Two-pass build of the technical report that fills in the page numbers of the contents page. |
| `report/build/toc_headings.json`, `toc_pages.json` | Headings and their page numbers, written by the two-pass build. |
| `report/build/assets/slide_app_spam.png`, `slide_app_batch.png` | Cropped app screenshots used on the demo slide. |

All numbers in the documents are read from `outputs/results/`, not typed by hand.

### Root files

| File | What it does |
|---|---|
| `requirements.txt` | All Python packages for training, experiments and the app. |
| `.gitignore` | Keeps large or regenerable files out of git (GloVe vectors, non-final checkpoints, caches). |
| `LICENSE` | MIT licence for the code (the dataset keeps its CC BY 4.0 licence). |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run app/app.py                               # uses the committed final model
```

The app opens at http://localhost:8501. Tabs: **Check a message** (verdict, probability, word
importance, optional TF-IDF comparison, feedback buttons), **Batch check (CSV)** and **About the model**.
The sidebar holds the decision threshold and the user-testing fields (feedback is written to
`outputs/logs/user_feedback.csv`; message text is stored only if the tester ticks the consent box).

**Deploy on Streamlit Community Cloud:** New app → this repository → main file `app/app.py`
(dependencies in `app/requirements.txt`, CPU-only PyTorch).

## Reproduce every result

```bash
python scripts/prepare_data.py          # de-duplicate + stratified 70/15/15 split (seed 42)
python scripts/download_glove.py        # GloVe 100-d for experiment E6 (~128 MB, git-ignored)
python -m src.run_experiments           # B, E1-E9 x seeds 42/43/44  (~45 min on 2 CPU cores)
python -m src.baseline_classical        # R0: TF-IDF + logistic regression
python -m src.robustness                # perturbed test sets, probe set, latency
python -m src.finalize                  # pick deployed model on validation F1 -> final_model.pt
python -m src.analysis {card['exp']}             # tables + figures in outputs/
python scripts/make_notebooks.py        # re-execute the notebooks
```

Single run: `python -m src.train --exp E6 --seed 42`.

## Data

UCI SMS Spam Collection v.1 (Almeida & Gómez Hidalgo, 2011), 5,574 messages, **CC BY 4.0**,
https://doi.org/10.24432/C5CC84. See [`data/README.md`](data/README.md) for duplicates, imbalance and
the source artefacts handled in preprocessing.

## Limitations

English only, trained on 2000–2011 UK/Singapore messages; newer scam styles and legitimate
transactional messages (one-time passwords, delivery notices) are under-represented, and obfuscated
words become unknown tokens. Treat predictions as advice. Details in Sections 7–8 of the report.

## AI usage

AI assistance (Claude, Anthropic) was used for scoping, coding, analysis and drafting; every number in
the reports is generated from the saved result files. See the AI Usage Declaration in the technical report.

## License

Code: MIT. Dataset: CC BY 4.0 (original authors).
"""
(ROOT / "README.md").write_text(readme, encoding="utf-8")
print("README.md written")
