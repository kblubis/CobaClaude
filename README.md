# CobaClaude

Feedback triage tool: reads a CSV of customer feedback, labels each row with
**sentiment**, **topic** and **severity**, then splits the high/critical rows
(the ones needing attention now) from the rest.

## Usage

```bash
python3 label_feedback.py                 # uses data/feedback.csv -> output/
python3 label_feedback.py --input other.csv --outdir results
```

The input CSV must have a header row and a `message` column. Labeling is
rule-based (keyword matching), so it runs offline and is fully deterministic.

## Labels

- **sentiment** — `positive` / `neutral` / `negative`
- **topic** — product area, e.g. `billing`, `auth-login`, `data-loss`,
  `outage-reliability`, `privacy-security`, `bug-crash`, `performance`,
  `feature-request`, `usability-ux`, `docs`, `support`, `notifications`,
  `onboarding`
- **severity** — `low` / `medium` / `high` / `critical`

## Outputs (`output/`)

| File | Contents |
| --- | --- |
| `feedback_labeled.csv` | every row plus the three new columns |
| `feedback_priority.csv` | only `high` + `critical` rows (act now) |
| `feedback_backlog.csv` | the `low` + `medium` rows (the rest) |
