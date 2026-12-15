# Data

| Folder | Content |
|---|---|
| `raw/sms.tsv` | UCI **SMS Spam Collection v.1** — 5,574 English SMS, tab-separated `label<TAB>message` (ham / spam). Source: https://archive.ics.uci.edu/dataset/228/sms+spam+collection (DOI 10.24432/C5CC84), licence **CC BY 4.0**. Downloaded from an identical GitHub mirror (`scripts/prepare_data.py`). Small (478 KB) so it is committed for reproducibility. |
| `processed/` | `train.csv`, `val.csv`, `test.csv` produced by `python scripts/prepare_data.py`: exact duplicates removed (403), then a stratified 70/15/15 split with seed 42 → 3,619 / 776 / 776 messages (12.6% spam in each). Columns: `label, y, text` (y = 1 for spam). |
| `probe/` | 24 author-written modern messages used only as a qualitative concept-drift probe. **Not real data** — see `probe/README.md`. |
| `external/` | (git-ignored) GloVe 100-d vectors for experiment E6 — `python scripts/download_glove.py`. |

**Known data issues** (details in the report, Section 2): 7.2% exact duplicates; 87/13 class imbalance;
anonymisation placeholders (`&lt;#&gt;`, `<DECIMAL>`, `<TIME>`) and Singapore-English particles
(*lah, lor*) appear only in ham because ham and spam came from different source corpora; messages date
from 2000–2011 and are English only.
