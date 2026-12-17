"""Guided user-testing session and password-protected results page.

Open the app with  ?mode=test   (participants) or  ?mode=admin  (facilitator).
Every participant's answers are saved after each step to
outputs/logs/user_testing/<session_id>.json (git-ignored: it holds names and NIMs).
"""
from __future__ import annotations

import html
import io
import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

try:  # timestamps in Western Indonesia Time (WIB, UTC+7)
    from zoneinfo import ZoneInfo

    TZ = ZoneInfo("Asia/Jakarta")
except Exception:  # noqa: BLE001 - no time-zone database on the server
    TZ = timezone.utc


def now_iso() -> str:
    return datetime.now(TZ).isoformat(timespec="seconds")
TASKS_FILE = ROOT / "report/user_testing/task_messages.csv"
LOG_DIR = ROOT / "outputs/logs/user_testing"

STEPS = ["Welcome", "Part A: your own judgement", "Part B: with SpamShield",
         "Part C: your own message (optional)", "Questionnaire", "Done"]
SPAM, LEGIT = "Spam", "Legitimate"
SUS_ITEMS = [
    "I think that I would like to use this system frequently.",
    "I found the system unnecessarily complex.",
    "I thought the system was easy to use.",
    "I think that I would need the support of a technical person to be able to use this system.",
    "I found the various functions in this system were well integrated.",
    "I thought there was too much inconsistency in this system.",
    "I would imagine that most people would learn to use this system very quickly.",
    "I found the system very difficult to use.",
    "I felt very confident using the system.",
    "I needed to learn a lot of things before I could get going with this system.",
]
EXTRA_ITEMS = {
    "usefulness": "The result helped me decide what to do with a suspicious message.",
    "explanation_clarity": "I understood why the app flagged a message (red/green word highlighting).",
    "trust": "I trust the app's verdict.",
    "intention_to_use": "I would use an app like this before replying to or clicking an unknown SMS.",
}


# ---------------------------------------------------------------- helpers
def load_tasks() -> pd.DataFrame:
    return pd.read_csv(TASKS_FILE)


def safe(text: str) -> str:
    """Escape a message for HTML display (and stop $ from being read as LaTeX)."""
    return html.escape(str(text)).replace("$", "&#36;")


def msg_box(mid: str, text: str) -> str:
    return (f'<div class="ut-msg"><span class="ut-id">{mid}</span>{safe(text)}</div>')


def save(ut: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ut["updated_at"] = now_iso()
    (LOG_DIR / f"{ut['session_id']}.json").write_text(
        json.dumps(ut, indent=2, ensure_ascii=False), encoding="utf-8")


def sus_score(answers: list[int]) -> float:
    odd = sum(a - 1 for a in answers[0::2])
    even = sum(5 - a for a in answers[1::2])
    return 2.5 * (odd + even)


def compute_scores(ut: dict) -> dict:
    """Decision accuracy without/with the app and how participants handled model errors."""
    tasks = load_tasks().set_index("id")
    truth = {i: (SPAM if tasks.loc[i, "true_label"] == "spam" else LEGIT) for i in tasks.index}
    out = {}
    if ut.get("partA"):
        out["baseline_correct"] = sum(ut["partA"][i]["answer"] == truth[i] for i in truth)
    if ut.get("partB"):
        model = {i: (SPAM if p >= ut.get("threshold", 0.5) else LEGIT)
                 for i, p in ut["model_probs"].items()}
        wrong = [i for i in truth if model[i] != truth[i]]
        out["with_app_correct"] = sum(ut["partB"][i]["answer"] == truth[i] for i in truth)
        out["followed_model"] = sum(ut["partB"][i]["answer"] == model[i] for i in truth)
        out["model_errors_shown"] = len(wrong)
        out["model_errors_corrected"] = sum(ut["partB"][i]["answer"] == truth[i] for i in wrong)
    return out


def find_session(nim: str):
    """Most recent saved session for this NIM (returns (unfinished, completed))."""
    mine = [u for u in load_all() if u.get("nim") == nim]
    mine.sort(key=lambda u: u.get("updated_at", ""))
    unfinished = [u for u in mine if not u.get("completed")]
    completed = [u for u in mine if u.get("completed")]
    return (unfinished[-1] if unfinished else None), (completed[-1] if completed else None)


def new_session() -> dict:
    return {"session_id": uuid.uuid4().hex[:10], "step": 0,
            "created_at": now_iso()}


def go(ut: dict, step: int) -> None:
    ut["step"] = step
    ut.setdefault("step_started", {})[str(step)] = time.time()
    save(ut)
    st.rerun()


def elapsed(ut: dict, step: int) -> float:
    return round(time.time() - ut.get("step_started", {}).get(str(step), time.time()), 1)


# ---------------------------------------------------------------- participant flow
def render(det, token_html) -> None:
    st.markdown("""<style>
    .ut-msg {background:rgba(128,128,128,0.12);border:1px solid rgba(128,128,128,0.28);color:inherit;
             border-radius:10px;padding:10px 14px;margin:14px 0 6px 0;font-size:1.02rem}
    .ut-id {display:inline-block;background:#2e6fbf;color:#fff;border-radius:6px;padding:0 7px;margin-right:9px;
            font-size:.82rem;font-weight:600}
    .ut-verdict {border-radius:8px;padding:6px 12px;margin:4px 0 6px 0;font-size:.95rem}
    </style>""", unsafe_allow_html=True)
    if "ut" not in st.session_state:
        st.session_state["ut"] = new_session()
    ut = st.session_state["ut"]
    step = ut["step"]
    st.title("SpamShield user testing")
    st.progress(step / (len(STEPS) - 1), text=f"Step {step + 1} of {len(STEPS)}: {STEPS[step]}")
    tasks = load_tasks()

    # ---- 0. welcome, identity and consent
    if step == 0:
        st.write("Thank you for helping to test **SpamShield**, a deep learning app that checks whether "
                 "an SMS looks like spam or a scam. The session takes about 15 minutes. There are no "
                 "right or wrong answers about the app: we are testing the app, not you.")
        with st.form("welcome"):
            name = st.text_input("Full name")
            nim = st.text_input("NIM (student ID)", max_chars=10)
            freq = st.radio("How often do you receive spam or scam SMS?",
                            ["Rarely", "Monthly", "Weekly", "Daily"], index=None, horizontal=True)
            consent = st.checkbox("I agree that my name, NIM and answers are recorded and used, "
                                  "in summarised form, in this course project.")
            ok = st.form_submit_button("Start", type="primary")
        if ok:
            errors = []
            if not name.strip():
                errors.append("Please enter your name.")
            if not (nim.strip().isdigit() and len(nim.strip()) == 10):
                errors.append("NIM must be 10 digits.")
            if freq is None:
                errors.append("Please answer how often you receive spam SMS.")
            if not consent:
                errors.append("Please tick the consent box to continue.")
            for e in errors:
                st.error(e)
            if not errors:
                unfinished, _ = find_session(nim.strip())
                if unfinished is not None:
                    # e.g. the page was reloaded mid-test: continue the same session
                    unfinished["resumed"] = unfinished.get("resumed", 0) + 1
                    st.session_state["ut"] = unfinished
                    go(unfinished, unfinished.get("step", 1) or 1)
                ut.update(name=name.strip(), nim=nim.strip(), spam_frequency=freq, consent=True,
                          started_at=now_iso())
                go(ut, 1)

    # ---- 1. Part A: judge the messages without the app
    elif step == 1:
        st.write("Read each message and decide whether it is **spam/scam** or **legitimate**, using only "
                 "your own judgement. Then rate how sure you are (1 = guessing, 5 = certain).")
        with st.form("partA"):
            for _, m in tasks.iterrows():
                st.markdown(msg_box(m.id, m.text), unsafe_allow_html=True)
                c1, c2 = st.columns([3, 2])
                c1.radio("Your decision", [SPAM, LEGIT], index=None, horizontal=True, key=f"A_{m.id}")
                c2.select_slider("How sure are you?", [1, 2, 3, 4, 5], value=3, key=f"Aconf_{m.id}")
            ok = st.form_submit_button("Submit Part A", type="primary")
        if ok:
            missing = [m for m in tasks.id if st.session_state.get(f"A_{m}") is None]
            if missing:
                st.error(f"Please answer every message (missing: {', '.join(missing)}).")
            else:
                ut["partA"] = {m: {"answer": st.session_state[f"A_{m}"],
                                   "confidence": st.session_state[f"Aconf_{m}"]} for m in tasks.id}
                ut["partA_time_s"] = elapsed(ut, 1)
                go(ut, 2)

    # ---- 2. Part B: same messages, now with the model's verdict and explanation
    elif step == 2:
        if "model_probs" not in ut:
            ut["threshold"] = float(det.threshold)
            ut["model_probs"], ut["_expl"] = {}, {}
            for _, m in tasks.iterrows():
                p, expl = det.explain(m.text)
                ut["model_probs"][m.id] = round(float(p), 4)
                ut["_expl"][m.id] = [[t, float(w), bool(k)] for t, w, k in expl]
            save(ut)
        st.write("Now SpamShield shows its verdict for the same messages. The coloured words show what "
                 "pushed the decision (red = towards spam, green = towards legitimate). Decide again: "
                 "you may agree or disagree with the app.")
        with st.form("partB"):
            for _, m in tasks.iterrows():
                p = ut["model_probs"][m.id]
                is_spam = p >= ut["threshold"]
                st.markdown(msg_box(m.id, m.text), unsafe_allow_html=True)
                cls, label = ("spam", "🚫 SpamShield: likely SPAM") if is_spam else ("ham", "✅ SpamShield: looks legitimate")
                st.markdown(f'<div class="ut-verdict verdict {cls}"><b>{label}</b> · spam probability {p:.0%}</div>'
                            + token_html([tuple(x) for x in ut["_expl"][m.id]]), unsafe_allow_html=True)
                c1, c2 = st.columns([3, 2])
                c1.radio("Your decision", [SPAM, LEGIT], index=None, horizontal=True, key=f"B_{m.id}")
                c2.select_slider("How sure are you?", [1, 2, 3, 4, 5], value=3, key=f"Bconf_{m.id}")
            ok = st.form_submit_button("Submit Part B", type="primary")
        if ok:
            missing = [m for m in tasks.id if st.session_state.get(f"B_{m}") is None]
            if missing:
                st.error(f"Please answer every message (missing: {', '.join(missing)}).")
            else:
                ut["partB"] = {m: {"answer": st.session_state[f"B_{m}"],
                                   "confidence": st.session_state[f"Bconf_{m}"]} for m in tasks.id}
                ut["partB_time_s"] = elapsed(ut, 2)
                ut.update(compute_scores(ut))
                go(ut, 3)

    # ---- 3. Part C: optional own message
    elif step == 3:
        st.write("Optional: paste an SMS you received recently and check it. Nothing is stored unless you "
                 "tick the box below.")
        own = st.text_area("Your message", key="own_msg", height=100)
        if st.button("Analyse my message", disabled=not own.strip()):
            p, expl = det.explain(own)
            st.session_state["own_result"] = (own, float(p), expl)
        res = st.session_state.get("own_result")
        if res and res[0] == own:
            p = res[1]
            cls, label = ("spam", "🚫 likely SPAM") if p >= det.threshold else ("ham", "✅ looks legitimate")
            st.markdown(f'<div class="ut-verdict verdict {cls}"><b>{label}</b> · spam probability {p:.0%}</div>'
                        + token_html(res[2]), unsafe_allow_html=True)
            right = st.radio("Was SpamShield right about this message?", ["Yes", "No", "Not sure"],
                             index=None, horizontal=True, key="own_right")
            store = st.checkbox("Allow storing the text of this message", value=False, key="own_store")
            if st.button("Save and continue", type="primary", disabled=right is None):
                ut["task2"] = {"done": True, "model_right": right, "spam_probability": round(p, 4),
                               "message": own if store else ""}
                ut["task2_time_s"] = elapsed(ut, 3)
                go(ut, 4)
        if st.button("Skip this task"):
            ut["task2"] = {"done": False}
            go(ut, 4)

    # ---- 4. Questionnaire
    elif step == 4:
        st.write("Please rate each statement: **1 = strongly disagree, 5 = strongly agree**.")
        with st.form("questionnaire"):
            st.subheader("System Usability Scale")
            for i, item in enumerate(SUS_ITEMS, 1):
                st.radio(f"{i}. {item}", [1, 2, 3, 4, 5], index=None, horizontal=True, key=f"sus_{i}")
            st.subheader("About SpamShield")
            for k, item in EXTRA_ITEMS.items():
                st.radio(item, [1, 2, 3, 4, 5], index=None, horizontal=True, key=f"x_{k}")
            st.text_area("What was confusing or missing?", key="c_confusing")
            st.text_area("Was there a message where you disagreed with the app? Why?", key="c_disagree")
            ok = st.form_submit_button("Submit questionnaire", type="primary")
        if ok:
            keys = [f"sus_{i}" for i in range(1, 11)] + [f"x_{k}" for k in EXTRA_ITEMS]
            if any(st.session_state.get(k) is None for k in keys):
                st.error("Please answer all rating questions.")
            else:
                sus = [int(st.session_state[f"sus_{i}"]) for i in range(1, 11)]
                ut["sus"] = sus
                ut["sus_score"] = sus_score(sus)
                ut["ratings"] = {k: int(st.session_state[f"x_{k}"]) for k in EXTRA_ITEMS}
                ut["comments"] = {"confusing": st.session_state.get("c_confusing", ""),
                                  "disagree": st.session_state.get("c_disagree", "")}
                ut["questionnaire_time_s"] = elapsed(ut, 4)
                ut["finished_at"] = now_iso()
                ut["completed"] = True
                go(ut, 5)

    # ---- 5. Done
    else:
        st.success(f"Thank you, {ut.get('name', '')}! Your answers have been saved.")
        c1, c2, c3 = st.columns(3)
        c1.metric("Correct without the app", f"{ut.get('baseline_correct', '-')}/10")
        c2.metric("Correct with the app", f"{ut.get('with_app_correct', '-')}/10")
        c3.metric("Your SUS score", f"{ut.get('sus_score', 0):.1f}")
        public = {k: v for k, v in ut.items() if not k.startswith("_")}
        st.download_button("Download my answers (backup copy)", json.dumps(public, indent=2, ensure_ascii=False),
                           f"spamshield_test_{ut.get('nim', ut['session_id'])}.json", "application/json")
        st.caption("Facilitator: click below before the next participant uses this device.")
        if st.button("Start a new participant"):
            for k in list(st.session_state):
                del st.session_state[k]
            st.rerun()


# ---------------------------------------------------------------- facilitator results page
def admin_password() -> str | None:
    try:
        pw = st.secrets.get("ADMIN_PASSWORD")
    except Exception:  # noqa: BLE001 - no secrets file configured
        pw = None
    return pw or os.environ.get("ADMIN_PASSWORD")


def flatten(ut: dict) -> dict:
    row = {
        "session_id": ut["session_id"], "name": ut.get("name", ""), "nim": ut.get("nim", ""),
        "status": "completed" if ut.get("completed") else f"in progress ({STEPS[ut.get('step', 0)]})",
        "started_at": ut.get("started_at", ""), "finished_at": ut.get("finished_at", ""),
        "spam_frequency": ut.get("spam_frequency", ""),
        "baseline_correct": ut.get("baseline_correct"), "with_app_correct": ut.get("with_app_correct"),
        "followed_model": ut.get("followed_model"), "model_errors_shown": ut.get("model_errors_shown"),
        "model_errors_corrected": ut.get("model_errors_corrected"),
        "partA_time_s": ut.get("partA_time_s"), "partB_time_s": ut.get("partB_time_s"),
        "task2_done": ut.get("task2", {}).get("done"), "task2_model_right": ut.get("task2", {}).get("model_right"),
        "sus_score": ut.get("sus_score"),
    }
    sus = ut.get("sus", [])
    for i in range(1, 11):
        row[f"sus_q{i}"] = sus[i - 1] if len(sus) >= i else None
    for k in EXTRA_ITEMS:
        row[k] = ut.get("ratings", {}).get(k)
    row["comment_confusing"] = ut.get("comments", {}).get("confusing", "")
    row["comment_disagree"] = ut.get("comments", {}).get("disagree", "")
    for part in ("partA", "partB"):
        answers = ut.get(part, {})
        for mid in [f"M{i:02d}" for i in range(1, 11)]:
            row[f"{part}_{mid}"] = answers.get(mid, {}).get("answer")
            row[f"{part}_{mid}_conf"] = answers.get(mid, {}).get("confidence")
    row["resumed"] = ut.get("resumed", 0)
    return row


def results_table(sessions: list[dict]) -> pd.DataFrame:
    """One row per session, fixed columns; whole numbers stay whole (9, not 9.0)."""
    return pd.DataFrame([flatten(s) for s in sessions]).convert_dtypes()


def load_all() -> list[dict]:
    if not LOG_DIR.exists():
        return []
    out = []
    for f in sorted(LOG_DIR.glob("*.json")):
        try:
            out.append(json.loads(f.read_text(encoding="utf-8")))
        except Exception:  # noqa: BLE001 - skip a half-written file
            continue
    return out


def render_admin() -> None:
    st.title("SpamShield user testing: results")
    pw = admin_password()
    if not pw:
        st.warning("The results page is disabled until a password is set. On Streamlit Community Cloud: "
                   "app menu → Settings → Secrets, add  ADMIN_PASSWORD = \"your-password\"  and save. "
                   "Locally: set the ADMIN_PASSWORD environment variable.")
        return
    if not st.session_state.get("admin_ok"):
        entered = st.text_input("Password", type="password")
        if st.button("Open results", type="primary"):
            if entered == pw:
                st.session_state["admin_ok"] = True
                st.rerun()
            st.error("Wrong password.")
        return

    sessions = load_all()
    st.caption("Results are stored on the app server and are lost when the app restarts (redeploy, "
               "reboot or a long idle period). Download them after each testing session.")
    if not sessions:
        st.info("No sessions recorded yet. Participants use the app address with ?mode=test")
        return
    rows = results_table(sessions)
    # one result per participant: the latest completed session of each NIM
    done = (rows[rows.status == "completed"].sort_values("finished_at")
            .drop_duplicates("nim", keep="last"))
    unfinished = rows[(rows.status != "completed") & (~rows.nim.isin(done.nim))]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Participants completed", f"{len(done)}")
    if len(unfinished):
        st.caption(f"{len(unfinished)} unfinished session(s) not counted in the summary.")
    if len(done):
        c2.metric("Mean SUS", f"{done.sus_score.mean():.1f}")
        c3.metric("Correct: without → with app",
                  f"{done.baseline_correct.mean():.1f} → {done.with_app_correct.mean():.1f}")
        c4.metric("Model errors corrected",
                  f"{done.model_errors_corrected.sum()} / {done.model_errors_shown.sum()}")
        st.write(f"Mean time Part A: {done.partA_time_s.mean():.0f} s · Part B: "
                 f"{done.partB_time_s.mean():.0f} s")
    st.subheader("Sessions")
    show = ["name", "nim", "status", "baseline_correct", "with_app_correct", "model_errors_corrected",
            "sus_score", "comment_confusing", "comment_disagree"]
    st.dataframe(rows[show], hide_index=True, width="stretch")
    if len(done):
        st.subheader("Questionnaire answers (1 = strongly disagree, 5 = strongly agree)")
        likert = ["sus_q%d" % i for i in range(1, 11)] + list(EXTRA_ITEMS)
        q = done[["name", "nim"] + likert].copy()
        mean = {"name": "Mean", "nim": ""}
        mean.update({c: round(float(done[c].mean()), 2) for c in likert})
        q = pd.concat([q.astype(object), pd.DataFrame([mean])], ignore_index=True)
        st.dataframe(q, hide_index=True, width="stretch")
        with st.expander("Item wording"):
            st.markdown("\n".join(f"- **sus_q{i}**: {t}" for i, t in enumerate(SUS_ITEMS, 1))
                        + "\n" + "\n".join(f"- **{k}**: {t}" for k, t in EXTRA_ITEMS.items()))
    buf = io.StringIO()
    rows.to_csv(buf, index=False)
    c1, c2 = st.columns(2)
    c1.download_button("Download all results (CSV)", buf.getvalue(), "spamshield_user_testing_results.csv",
                       "text/csv", type="primary")
    clean = [{k: v for k, v in s.items() if not k.startswith("_")} for s in sessions]
    c2.download_button("Download raw answers (JSON)", json.dumps(clean, indent=2, ensure_ascii=False),
                       "spamshield_user_testing_raw.json", "application/json")
