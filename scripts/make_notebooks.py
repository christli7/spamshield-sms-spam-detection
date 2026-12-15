"""Build and execute the two notebooks (EDA and experiment review) from code cells.

    python scripts/make_notebooks.py
"""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"

SETUP = """import sys, os
sys.path.insert(0, os.path.abspath('..'))
import pandas as pd, numpy as np
pd.set_option('display.max_colwidth', 120)"""

exploration = [
    ("md", "# Exploratory data analysis — SMS Spam Collection\nClass balance, duplicates, "
           "length, surface cues that differ between the two source corpora, and the effect of the "
           "cleaning/tokenisation step."),
    ("code", SETUP),
    ("code", "from src.data_loader import load_raw\nraw = load_raw('data/raw/sms.tsv')  # paths resolve from the repo root\nprint(raw.shape)\nraw.label.value_counts()"),
    ("md", "## Data quality: duplicates, missing values, conflicting labels"),
    ("code", "print('missing:', raw.isna().sum().to_dict())\n"
             "print('exact duplicate texts:', raw.duplicated('text').sum())\n"
             "print(raw[raw.duplicated('text')].label.value_counts().to_dict())\n"
             "print('texts with >1 label:', (raw.groupby('text').label.nunique() > 1).sum())"),
    ("md", "## Surface cues per class (after de-duplication)\nPatterns that occur in only one class "
           "can be genuine spam signals (phone numbers, £) or **artefacts of how the corpus was "
           "built** (anonymisation placeholders, Singlish particles in the Singapore ham)."),
    ("code", "d = raw.drop_duplicates('text')\npatterns = {'&lt;#&gt; placeholder': '&lt;#&gt;', "
             "'Singlish lah/lor/leh': r'\\b(?:lah|lor|leh)\\b', 'URL': r'http|www\\.', '£ sign': '£', "
             "'5+ digit number': r'\\d{5,}', 'word in CAPS (4+)': r'[A-Z]{4,}'}\n"
             "pd.DataFrame({k: d[d.text.str.contains(p, regex=True)].label.value_counts() "
             "for k, p in patterns.items()}).T.fillna(0).astype(int)"),
    ("md", "## Cleaning and tokenisation examples"),
    ("code", "from src.preprocessing import tokenize\nfor t in d[d.label=='spam'].text.head(3).tolist() + "
             "d[d.text.str.contains('&lt;#&gt;')].text.head(2).tolist():\n    print(t)\n    print('  ->', tokenize(t), '\\n')"),
    ("md", "## Length distribution"),
    ("code", "d = d.assign(tokens=d.text.map(lambda t: len(tokenize(t))))\n"
             "d.groupby('label').tokens.describe(percentiles=[.5,.95,.99]).round(1)"),
    ("code", "print('share of messages with <= 64 tokens:', (d.tokens <= 64).mean().round(4))"),
    ("md", "## Final split (written by `scripts/prepare_data.py`)"),
    ("code", "from src.data_loader import load_split\npdir = 'data/processed'\n"
             "pd.DataFrame({s: load_split(pdir, s).label.value_counts() for s in ['train','val','test']}).T"
             ".assign(spam_share=lambda x: (x.spam/(x.ham+x.spam)).round(3))"),
]

experiments = [
    ("md", "# Experiment review\nLoads the logs written by `python -m src.run_experiments` and "
           "`python -m src.robustness`; all numbers in the report come from these files."),
    ("code", SETUP + "\nfrom IPython.display import Image, display\nR = '../outputs/results'"),
    ("md", "## Summary (mean over seeds 42, 43, 44; R0 = TF-IDF + logistic regression)"),
    ("code", "s = pd.read_csv(f'{R}/summary.csv')\ns[['exp','name','val_f1','test_f1','test_f1_std',"
             "'test_precision','test_recall','test_fpr','best_epoch','train_time_s','params']].round(4)"),
    ("code", "display(Image('../outputs/plots/test_f1_comparison.png'))"),
    ("md", "## Training behaviour"),
    ("code", "for f in ['curves_B', 'val_loss_training_config', 'val_loss_model_data', 'grad_norms']:\n"
             "    display(Image(f'../outputs/plots/{f}.png'))"),
    ("md", "## Per-seed results"),
    ("code", "runs = pd.read_csv(f'{R}/runs.csv')\nruns.pivot(index='exp', columns='seed', values='test_f1').round(4)"),
    ("md", "## Robustness to obfuscation (test set perturbed with leetspeak / typos)"),
    ("code", "rob = pd.read_csv(f'{R}/robustness_summary.csv')\n"
             "conds = ['clean','leet','typo','mixed','mixed_50','mixed_100']\n"
             "display(rob.pivot(index='exp', columns='condition', values='f1_mean')[conds].round(3))\n"
             "rob.pivot(index='exp', columns='condition', values='recall_mean')[conds].round(3)"),
    ("md", "## Probe set (author-written modern messages, qualitative)"),
    ("code", "p = pd.read_csv(f'{R}/probe_predictions.csv')\nfin = p[(p.exp=='E2') & (p.seed==42)]"
             "[['category','y','prob','text']].round(3)\nfin"),
    ("md", "## Error analysis of the final model"),
    ("code", "pd.read_csv(f'{R}/error_analysis.csv')"),
]


def build(cells, name):
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src)
                for kind, src in cells]
    NotebookClient(nb, timeout=600, kernel_name="python3",
                   resources={"metadata": {"path": str(NB)}}).execute()
    nbf.write(nb, NB / name)
    print("wrote", NB / name)


if __name__ == "__main__":
    import sys

    which = sys.argv[1:] or ["exploration", "experiments"]
    if "exploration" in which:
        build(exploration, "exploration.ipynb")
    if "experiments" in which:
        build(experiments, "experiments.ipynb")
