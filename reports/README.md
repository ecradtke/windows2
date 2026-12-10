# Nightly batch reports

`run_reports.py` runs every enabled report in `reports.json`, in order. The **K13 Reports** task
(`scripts\install-reports.cmd`) starts it at 00:00 local time, so each report covers the day that just ended.

For each report it:
1. takes every article in Qdrant whose `group` (the FreshRSS folder, e.g. `TechNews`) matches and whose
   `published_at` falls in the window. `yesterday` means 00:00:00 to 23:59:59 in `REPORT_TZ` (default `America/Chicago`).
   If there are more than `max_articles`, it keeps the ones most relevant to the prompt (embedding search inside the same filter);
2. sends them with the prompt to the local chat model (`/api/chat` on port 11434);
3. adds the real source links, then saves `K13_DATA_DIR\reports\<date>\<id>.md` and `.json`, and writes
   the document `<date>_<id>` to Firestore database `eve42`, collection `k13_reports` (a rerun overwrites it).

## Adding a report
Add an object to the `reports` list:

Current reports: `ai_headlines` (group `TechNews`), `mn_headlines` (group `Minnesota`) and `gas_prices`
("I've got gas!", every group, articles that mention both `gas` and `prices`).

| Key | Required | Meaning |
|---|---|---|
| `id` | yes | File and Firestore document name, e.g. `ai_headlines` |
| `prompt` | yes | What to ask the model |
| `title` | | Heading of the report |
| `group` | | FreshRSS category to filter on (`scripts\k13ctl reports --groups` lists them) |
| `feed` | | Also filter on one feed title |
| `keywords` | | List of words the title or text must mention, e.g. `["gas", "prices"]`. Case-insensitive, word starts: `gas` also matches `gasoline`, `prices` also matches `price` |
| `keyword_match` | | `all` (default, every keyword) or `any` (at least one) |
| `window` | | `yesterday` (default) or `today` |
| `max_articles` | | Default 40 |
| `chars_per_article` | | Characters of each article sent to the model, default 600 |
| `search_query` | | Text used to rank articles when there are too many (default: the prompt) |
| `format` | | Extra formatting instructions appended to the prompt |
| `template` | | Name of a file in `reports/templates` (without `.txt.j2`). The model returns headline + summary items as JSON (checked with Pydantic) and the report is laid out by that Jinja2 file instead of the default Markdown. Used by `ai_headlines` and `mn_headlines` (`headlines`) |
| `enabled` | | `false` skips it in the nightly run |

## Templates
`templates/headlines.txt.j2` lays out the AI and Minnesota reports as

```
Headline1
Summary

Headline2
Summary
```

Edit that file to change the layout; each item has `item.headline` and `item.summary`. The `.md` file then holds
exactly that text, and the `.json` file and Firestore keep the `items` and `sources` lists. If the model's answer
is not valid JSON, it is asked once more, and after that the report is saved in the default format.
Reports without `template` (the gas report) are not affected.

## Commands
```
scripts\k13ctl reports --groups                     categories in Qdrant, with article counts
scripts\k13ctl reports --dry-run                    window + articles, no LLM, nothing saved
scripts\k13ctl reports --no-firestore               full run, local files only
scripts\k13ctl reports                              full run (what the task does)
scripts\k13ctl reports --report ai_headlines --date 2026-12-01
.venv\Scripts\python -m pytest reports\tests -q     offline tests
```
Log of the scheduled runs: `logs\reports.log`.
