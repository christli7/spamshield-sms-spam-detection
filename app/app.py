"""SpamShield - Streamlit app for SMS spam / scam detection.

Run from the repository root:
    streamlit run app/app.py
"""
from __future__ import annotations

import csv
import html
import io
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_loader import BASELINE_MODEL, FINAL_MODEL, ROOT, BaselineDetector, SpamDetector  # noqa: E402

FEEDBACK_LOG = ROOT / "outputs/logs/user_feedback.csv"
MODEL_CARD = ROOT / "outputs/results/final_model_card.json"

EXAMPLES = {
    "Choose an example...": "",
    "Prize claim (spam)": "WINNER!! You have been selected to receive a £900 prize reward! "
                          "To claim call 09061701461. Claim code KL341. Valid 12 hours only.",
    "Parcel delivery link (scam style)": "Your package could not be delivered due to an incomplete "
                                         "address. Update your details here: https://parcel-redelivery-help.com",
    "Friend asking about dinner (ham)": "Hey are we still on for dinner tonight? I'll be there around 7",
    "One-time password (ham)": "Your verification code is 482913. Do not share this code with anyone.",
    "Ringtone subscription (spam)": "Get the latest ringtones! Txt TONE to 87121 now. "
                                    "Only 150p per msg. Reply STOP to end",
}

SAFETY_TIPS = ("**Stay safe:** do not click links or call numbers in this message, never share "
               "OTP codes, PINs or passwords, and confirm directly with the official company "
               "or the person if you are unsure.")

st.set_page_config(page_title="SpamShield · SMS spam detector", page_icon="🛡️", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1150px;}
.verdict {border-radius: 14px; padding: 18px 22px; margin: 6px 0 14px 0;}
.verdict h2 {margin: 0 0 4px 0; font-size: 1.6rem;}
.verdict p {margin: 0; font-size: 0.98rem;}
.spam {background: #fdecec; border: 1px solid #f3b4b4; color: #7a1414;}
.ham {background: #e9f7ef; border: 1px solid #a9dcbf; color: #135c33;}
.tok {display: inline-block; padding: 2px 6px; margin: 2px 2px; border-radius: 6px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.92rem;}
.unk {text-decoration: underline dotted #888;}
.legend {font-size: 0.85rem; color: #555;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_detector() -> SpamDetector:
    return SpamDetector(FINAL_MODEL)


@st.cache_resource
def get_baseline():
    """Optional comparison model; the app keeps working if it cannot be loaded
    (e.g. a scikit-learn version that cannot read the saved pipeline)."""
    if not BASELINE_MODEL.exists():
        return None
    try:
        return BaselineDetector(BASELINE_MODEL)
    except Exception:  # noqa: BLE001 - any load failure just disables the comparison
        return None


def token_html(expl: list[tuple[str, float, bool]]) -> str:
    """Colour each word by its leave-one-out importance (red -> spam, green -> legitimate)."""
    if not expl:
        return ""
    scale = max(0.5, max(abs(w) for _, w, _ in expl))
    spans = []
    for tok, w, known in expl:
        a = min(1.0, abs(w) / scale) * 0.85
        colour = f"rgba(220,38,38,{a:.2f})" if w > 0 else f"rgba(22,163,74,{a:.2f})"
        cls = "tok" if known else "tok unk"
        txt_colour = "white" if a > 0.55 else "#111"
        spans.append(f'<span class="{cls}" title="influence {w:+.2f} log-odds" '
                     f'style="background:{colour};color:{txt_colour}">{html.escape(tok)}</span>')
    return " ".join(spans)


def log_feedback(row: dict) -> None:
    FEEDBACK_LOG.parent.mkdir(parents=True, exist_ok=True)
    new = not FEEDBACK_LOG.exists()
    with open(FEEDBACK_LOG, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


if not FINAL_MODEL.exists():
    st.error(f"Model file not found: {FINAL_MODEL}. Train it first (see README).")
    st.stop()

det = get_detector()
baseline = get_baseline()
card = json.loads(MODEL_CARD.read_text()) if MODEL_CARD.exists() else {}

# user testing: <app address>/?mode=test (participants), ?mode=admin (facilitator results page)
MODE = st.query_params.get("mode", "")
if MODE in ("test", "admin"):
    import user_testing

    if MODE == "test":
        user_testing.render(det, token_html)
    else:
        user_testing.render_admin()
    st.stop()

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("⚙️ Settings")
    threshold = st.slider("Spam threshold", 0.05, 0.95, float(det.threshold), 0.05,
                          help="Messages with spam probability ≥ threshold are flagged. Higher = "
                               "fewer false alarms on legitimate SMS but more missed spam.")
    show_expl = st.toggle("Explain prediction (word importance)", value=True)
    compare = st.toggle("Compare with TF-IDF baseline", value=False, disabled=baseline is None,
                        help=None if baseline is not None else "Baseline model could not be loaded.")
    st.divider()
    st.subheader("User testing")
    tester_id = st.text_input("Tester ID (optional)", placeholder="e.g. T03")
    task_id = st.text_input("Task / scenario (optional)", placeholder="e.g. Task 2")
    store_text = st.checkbox("Store message text in feedback log", value=False,
                             help="Off by default for privacy: only the prediction and your "
                                  "feedback are logged.")
    st.divider()
    arch = det.config["model"]["arch"]
    st.caption(f"Model: **{card.get('display_name', arch)}** · "
               f"{det.info['params_total']:,} parameters")
    if card:
        st.caption(f"Test F1 (spam) {card['test_f1']:.3f} · precision {card['test_precision']:.3f} "
                   f"· recall {card['test_recall']:.3f}")

st.title("🛡️ SpamShield")
st.write("Paste an SMS message to check whether it looks like **spam or a scam**. "
         "The deep learning model was trained on 5,171 labelled English SMS messages.")

tab_single, tab_batch, tab_about = st.tabs(["Check a message", "Batch check (CSV)", "About the model"])

# ---------------- single message ----------------
with tab_single:
    choice = st.selectbox("Try an example", list(EXAMPLES))
    if choice != "Choose an example...":
        st.session_state["msg"] = EXAMPLES[choice]
    text = st.text_area("SMS message", key="msg", height=120,
                        placeholder="e.g. Congratulations! You've won a free cruise. Call now…")
    go = st.button("Analyse message", type="primary", disabled=not text.strip())

    if go:
        prob, expl = det.explain(text)
        st.session_state["last"] = {"text": text, "prob": prob, "expl": expl}

    last = st.session_state.get("last")
    if last and last["text"] == text:
        prob, expl = last["prob"], last["expl"]
        is_spam = prob >= threshold
        conf = prob if is_spam else 1 - prob
        level = "high" if conf >= 0.9 else "moderate" if conf >= 0.7 else "low"
        cls, title = ("spam", "🚫 Likely SPAM / scam") if is_spam else ("ham", "✅ Looks legitimate")
        st.markdown(f'<div class="verdict {cls}"><h2>{title}</h2>'
                    f'<p>Spam probability <b>{prob:.1%}</b> · threshold {threshold:.2f} · '
                    f'{level} confidence</p></div>', unsafe_allow_html=True)
        st.progress(min(1.0, max(0.0, prob)), text=f"Spam probability: {prob:.1%}")
        if is_spam:
            st.warning(SAFETY_TIPS)
        elif level == "low":
            st.info("The model is unsure about this message. Treat links and requests for "
                    "money or personal details with caution.")

        if compare and baseline is not None:
            bp = float(baseline.predict([text])[0])
            c1, c2 = st.columns(2)
            c1.metric("Deep learning model", f"{prob:.1%}", "spam" if is_spam else "legitimate",
                      delta_color="inverse" if is_spam else "normal")
            c2.metric("TF-IDF + LogReg baseline", f"{bp:.1%}",
                      "spam" if bp >= threshold else "legitimate",
                      delta_color="inverse" if bp >= threshold else "normal")

        if show_expl and expl:
            st.markdown("**Why?** Words coloured red pushed the prediction towards spam, green "
                        "towards legitimate (leave-one-word-out importance).")
            st.markdown(token_html(expl), unsafe_allow_html=True)
            st.markdown('<span class="legend">Dotted underline = word not in the training '
                        'vocabulary (the model sees it as "unknown"). Numbers, links and phone '
                        'numbers are replaced by type tags.</span>', unsafe_allow_html=True)
            top = sorted(expl, key=lambda x: -abs(x[1]))[:5]
            with st.expander("Top influential words"):
                st.dataframe(pd.DataFrame(
                    [{"word": t, "influence (log-odds)": round(w, 2),
                      "direction": "→ spam" if w > 0 else "→ legitimate"} for t, w, _ in top]),
                    hide_index=True, width="stretch")

        st.markdown("**Was this prediction correct?**")
        f1, f2, _ = st.columns([1, 1, 4])
        fb = None
        if f1.button("👍 Correct"):
            fb = "correct"
        if f2.button("👎 Wrong"):
            fb = "wrong"
        if fb:
            log_feedback({
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "tester_id": tester_id, "task_id": task_id,
                "prediction": "spam" if is_spam else "ham", "spam_probability": round(prob, 4),
                "threshold": threshold, "feedback": fb,
                "message_length": len(text), "message": text if store_text else "",
            })
            st.success("Thanks, your feedback was saved for the user-testing log.")

# ---------------- batch ----------------
with tab_batch:
    st.write("Upload a CSV with a **`text`** column (one SMS per row), or paste one message "
             "per line. Results can be downloaded as CSV.")
    up = st.file_uploader("CSV file", type=["csv"])
    pasted = st.text_area("…or paste messages (one per line)", height=120, key="batch_text")
    texts = []
    if up is not None:
        try:
            df_in = pd.read_csv(up)
            col = "text" if "text" in df_in.columns else df_in.columns[-1]
            texts = df_in[col].astype(str).tolist()
            st.caption(f"Read {len(texts)} rows from column `{col}`.")
        except Exception as exc:  # malformed upload should not crash the app
            st.error(f"Could not read the CSV: {exc}")
    elif pasted.strip():
        texts = [t for t in pasted.splitlines() if t.strip()]
    if texts and st.button("Classify all", type="primary"):
        probs = det.predict(texts)
        res = pd.DataFrame({"text": texts, "spam_probability": probs.round(4),
                            "prediction": ["spam" if p >= threshold else "ham" for p in probs]})
        n_spam = int((res["prediction"] == "spam").sum())
        m1, m2, m3 = st.columns(3)
        m1.metric("Messages", len(res))
        m2.metric("Flagged as spam", n_spam)
        m3.metric("Legitimate", len(res) - n_spam)
        st.dataframe(res, width="stretch", hide_index=True,
                     column_config={"spam_probability": st.column_config.ProgressColumn(
                         "spam probability", min_value=0.0, max_value=1.0, format="%.2f")})
        buf = io.StringIO()
        res.to_csv(buf, index=False)
        st.download_button("Download results CSV", buf.getvalue(), "spamshield_results.csv",
                           "text/csv")

# ---------------- about ----------------
with tab_about:
    st.subheader("How it works")
    st.markdown(
        "1. **Pre-processing** – HTML entities are decoded; links, phone numbers and numbers are "
        "replaced with tags; text is lower-cased and split into words.\n"
        "2. **Model** – each word is mapped to a learned vector; the neural network reads the "
        "sequence and outputs a spam probability.\n"
        "3. **Decision** – the message is flagged when the probability is above the threshold "
        "in the sidebar.\n"
        "4. **Explanation** – each word is removed in turn to see how much the probability changes.")
    if card:
        st.subheader("Test-set performance (776 unseen messages)")
        st.dataframe(pd.DataFrame([{
            "Model": card.get("display_name"), "Accuracy": f"{card['test_accuracy']:.3f}",
            "Precision": f"{card['test_precision']:.3f}", "Recall": f"{card['test_recall']:.3f}",
            "F1 (spam)": f"{card['test_f1']:.3f}",
            "False-alarm rate": f"{card['test_fpr']:.2%}"}]), hide_index=True)
        cm_path = ROOT / card.get("confusion_matrix", "")
        if cm_path.is_file():
            st.image(str(cm_path), width=340)
    st.subheader("Limitations")
    st.markdown(
        "- Trained on **English** SMS from 2000–2011 (UK spam, Singapore ham). Newer scam styles "
        "(parcel-delivery links, fake bank alerts) and other languages such as Bahasa Indonesia "
        "are under-represented, so treat results as advice, not a guarantee.\n"
        "- Words never seen in training are treated as unknown; deliberate misspellings "
        "(e.g. *fr33*) can lower the spam probability.\n"
        "- The app does not store your messages unless you tick the box in the sidebar.")
