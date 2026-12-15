# SpamShield app

```bash
pip install -r app/requirements.txt     # or the root requirements.txt
streamlit run app/app.py                # from the repository root
```

* `app.py` – Streamlit UI: *Check a message* (verdict, spam probability, safety tip, optional TF-IDF
  comparison, word-importance highlighting, 👍/👎 feedback), *Batch check (CSV)* and *About the model*.
  Sidebar: decision threshold, explanation/compare toggles, user-testing fields.
* `model_loader.py` – loads `outputs/models/final_model.pt` (weights + vocabulary + config) with the same
  `build_model()` and tokenizer used in training; computes leave-one-word-out explanations in log-odds.

Feedback is appended to `outputs/logs/user_feedback.csv` (git-ignored). Message text is stored only when
the tester ticks *Store message text*.

**Streamlit Community Cloud:** create an app from this repository with main file `app/app.py`; it installs
`app/requirements.txt` (CPU-only PyTorch).
