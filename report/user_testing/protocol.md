# SpamShield user-testing protocol

**Goal.** Check whether SpamShield helps everyday phone users judge suspicious SMS correctly,
whether the interface is usable, and whether the word highlighting is understandable.

**Participants (8–10).** 4–5 everyday smartphone users (at least two aged 45+, e.g. family members)
and 4–5 university students. Participation is voluntary; no personal data is recorded except an
anonymous tester ID (T01, T02, …), age group and phone-use habits.

**Setup.** Laptop with `streamlit run app/app.py`; facilitator enters the tester ID in the sidebar.
Message text is **not** stored (consent box unticked) unless the participant agrees.

## Procedure (≈15 minutes per participant)

| Step | What happens | What is recorded |
|---|---|---|
| 0. Intro (1 min) | Explain purpose; consent; no right/wrong answers | Tester ID, age group |
| 1. Baseline judgement (3 min) | Participant reads the 10 messages in `task_messages.csv` on paper **without** the app and marks each "spam" or "legit" + confidence 1–5 | Answers sheet |
| 2. Task 1 — app check (4 min) | Participant checks the same 10 messages **with** the app, decides again, clicks 👍/👎 for each prediction | Answers sheet, app feedback log, time on task |
| 3. Task 2 — own messages (2 min, optional) | Participant checks 2–3 of their own recent SMS | Feedback buttons only |
| 4. Task 3 — batch mode (2 min) | Paste/upload the 10 messages in *Batch check* and download the CSV | Success yes/no, time, errors |
| 5. Questionnaire (3 min) | SUS (10 items) + 4 extra Likert items + 2 open questions (`questionnaire.md`) | Form |

## Measures

* **Task success / completion rate** per task; **time on task** (stopwatch).
* **Decision accuracy** before vs. after using the app (against the ground-truth labels).
* **Agreement** of participants with the model, and how often they correctly overrode a wrong prediction.
* **SUS score** (0–100; ≥ 68 = above average).
* **Usefulness, trust, explanation clarity, would-use** (1–5 Likert).
* **Qualitative feedback**: confusing elements, failure cases, feature requests.

Enter results in `results_template.csv` and summarise them in Section 8.4 of the technical report.
**Do not fill in results that were not actually collected.**
