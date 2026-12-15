# Report folder

| File | Content |
|---|---|
| `proposal.pdf` / `.docx` | Assignment 1 — project proposal |
| `progress_report.pdf` / `.docx` | Assignment 2 — progress report with initial experiments (B, E1, E2) |
| `technical_report.pdf` / `.docx` | Final technical report (10-section structure + appendices) |
| `presentation.pptx` / `.pdf` | Final presentation slides with speaker notes |
| `user_testing/` | Protocol, questionnaire (SUS + extra items), task messages, results template |
| `build/` | Node.js generators (docx / pptxgenjs). All numbers are read from `outputs/results/` |

Rebuild: `node report/build/proposal.js`, `node report/build/progress.js`,
`bash report/build/build_report.sh` (two-pass, fills the table of contents), `node report/build/slides.js`.
The `.docx` files can be edited directly, e.g. to add the user-testing results in Section 8.4.
