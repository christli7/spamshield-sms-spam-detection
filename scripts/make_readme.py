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

readme = f"""# SpamShield — Deep Learning SMS Spam & Scam Detection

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
{table}

FPR = share of legitimate messages wrongly flagged. Latency = one message on 2 CPU cores incl.
tokenisation (seed-42 model). R0 is the non-deep-learning reference (TF-IDF + logistic regression).
The deployed model is chosen on **validation** F1 only: `{card['exp']}` seed {card['seed']}
(test F1 {card['test_f1']:.3f}, precision {card['test_precision']:.3f}, recall {card['test_recall']:.3f}).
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
