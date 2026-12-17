# SpamShield user-testing protocol

**Goal.** Check whether SpamShield helps people judge suspicious SMS correctly, whether the
interface is usable, and whether the word highlighting is understandable.

**Participants.** 5 university students. Participation is voluntary; each participant gives
consent in the app before starting.

**Where it runs.** Entirely inside the deployed Streamlit app, so no paper forms are needed:

| Page | Address | Who uses it |
|---|---|---|
| Testing session | `<app address>/?mode=test` | each participant |
| Results | `<app address>/?mode=admin` | facilitator only (password) |

**Before the sessions (once).** In Streamlit Community Cloud open the app menu → **Settings** →
**Secrets**, add the line `ADMIN_PASSWORD = "choose-a-password"` and save. Without it the results
page stays locked.

## Session flow (about 15 minutes, recorded automatically)

| Step | What the participant does | What the app records |
|---|---|---|
| 1. Welcome | Enters full name and NIM (10 digits), how often they receive spam SMS, ticks the consent box | name, NIM, spam frequency, start time |
| 2. Part A | Labels the 10 task messages (`task_messages_for_participants.csv`) as spam or legitimate using only their own judgement, with a confidence rating 1-5 | answers, confidence, time on Part A |
| 3. Part B | Sees the same messages with SpamShield's verdict, spam probability and red/green word highlighting, and decides again | answers, confidence, time on Part B |
| 4. Part C (optional) | Checks one of their own recent SMS and says whether SpamShield was right | result; the message text only if they allow it |
| 5. Questionnaire | 10 SUS items, 4 extra 1-5 ratings, 2 open questions (`questionnaire.md`) | all ratings, SUS score, comments, finish time |

At the end the participant sees their own scores and can download a backup copy of their
answers. If several participants use the same device, the facilitator clicks **Start a new
participant** between sessions.

## Measures computed by the app

* **Decision accuracy** without the app (Part A) and with the app (Part B), out of 10.
* **Over-trust:** 4 of the 10 messages are deliberate model errors (M05, M06, M07, M10); the app
  counts how many of these each participant still answered correctly in Part B, and how often
  they followed the model overall.
* **Time** spent on Part A and Part B.
* **SUS score** (0-100; 68 or more is above average).
* **Usefulness, explanation clarity, trust, intention to use** (1-5).
* **Comments:** what was confusing, and disagreements with the app.

## Collecting the results

Open `?mode=admin`, enter the password, and click **Download all results (CSV)** (one row per
participant with every answer and score) and, optionally, **Download raw answers (JSON)**.

**Important:** results are stored on the app server and are lost when the app restarts. A
restart happens on a redeploy (for example after pushing to GitHub), a manual reboot, or after a
long idle period. Run the sessions, then download the results the same day, and do not push to
GitHub while testing is in progress. Each participant's own backup file is a second safety net.

Report the results in Section 8.4 of the technical report. Do not report results that were not
actually collected.

`results_template.csv` and `questionnaire.md` are paper backups in case the app cannot be used.
