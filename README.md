# SpamShield — Deep Learning SMS Spam & Scam Detection

**COMP6826001 Deep Learning — Final Project (BINUS University, odd semester 2026/2027)**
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
| B | Baseline (BiLSTM, Adam 1e-3, bs 32, random emb.) | 0.951 | 0.941 ± 0.018 | 0.937 | 0.946 | 0.93% | 389,321 | 1.3 |
| E1 | Lower learning rate (1e-4) | 0.933 | 0.944 ± 0.005 | 0.945 | 0.942 | 0.79% | 389,321 | 1.0 |
| E2 **(deployed)** | Higher learning rate (1e-2) | 0.962 | 0.946 ± 0.011 | 0.937 | 0.956 | 0.93% | 389,321 | 0.9 |
| E3 | Larger batch size (128) | 0.954 | 0.941 ± 0.005 | 0.936 | 0.946 | 0.93% | 389,321 | 0.9 |
| E4 | SGD + momentum 0.9 (lr 1e-3) | 0.007 | 0.000 ± 0.000 | 0.000 | 0.000 | 0.00% | 389,321 | 0.9 |
| E5 | Class-weighted loss | 0.949 | 0.933 ± 0.006 | 0.921 | 0.946 | 1.18% | 389,321 | 0.9 |
| E6 | Pretrained GloVe-100d embeddings | 0.953 | 0.958 ± 0.007 | 0.950 | 0.966 | 0.74% | 389,321 | 1.0 |
| E7 | TextCNN architecture | 0.942 | 0.945 ± 0.008 | 0.961 | 0.929 | 0.54% | 424,801 | 0.3 |
| E8 | Transformer encoder architecture | 0.937 | 0.922 ± 0.008 | 0.901 | 0.946 | 1.52% | 495,613 | 0.7 |
| E9 | Noise augmentation (leet/typo) | 0.952 | 0.944 ± 0.009 | 0.939 | 0.949 | 0.88% | 389,321 | 0.8 |
| R0 | TF-IDF + Logistic Regression | 0.952 | 0.953 | 0.978 | 0.929 | 0.29% | 9,752 | 0.6 |

FPR = share of legitimate messages wrongly flagged. Latency = one message on 2 CPU cores incl.
tokenisation (seed-42 model). R0 is the non-deep-learning reference (TF-IDF + logistic regression).
The deployed model is chosen on **validation** F1 only: `E2` seed 42
(test F1 0.959, precision 0.959, recall 0.959).
Full analysis: [`report/technical_report.pdf`](report/technical_report.pdf).

## Repository structure

```
data/            raw/ (UCI file), processed/ (train/val/test), probe/ (author-written drift probe)
notebooks/       exploration.ipynb (EDA), experiments.ipynb (results review) — both executed
src/             preprocessing, data_loader, model, train, run_experiments, evaluate,
                 baseline_classical, robustness, analysis, finalize, diagrams, utils
config/          config.yaml (baseline) + experiments.yaml (one override per scenario)
outputs/         models/ (final_model.pt, tfidf_logreg.joblib), logs/ (per-run JSON), results/, plots/
app/             app.py (Streamlit UI), model_loader.py, requirements.txt
scripts/         prepare_data, download_glove, make_notebooks, app_screenshots, make_readme
report/          proposal, progress report, technical report (PDF + DOCX), presentation (PPTX),
                 user_testing/ (protocol, SUS form, results template), build/ (document generators)
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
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
python -m src.analysis E2             # tables + figures in outputs/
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
