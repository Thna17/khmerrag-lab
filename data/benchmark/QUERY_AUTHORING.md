# Author the real Khmer dev and test queries

## Frozen-corpus worksheet

To author questions one at a time, run this from the repository root.

```bash
.venv/bin/python -m scripts.edit_queries
```

The editor opens [query_worksheet.csv](query_worksheet.csv), shows each
passage and the current progress, and saves when you finish the question and
pick `1` for fact, `2` for paraphrase, or `3` for variation. Use `/skip`,
`/back`, or `/edit q_dev_001` at the question prompt to move between rows.
Use `/quit` to exit. The next launch starts at the first unfinished answer.
Press Enter on a saved answer to keep its text while reviewing its category.
Use `/validate` to run the existing converter's checks without writing JSONL.
The editor also runs those checks after the last unanswered row is saved.

If you prefer a spreadsheet, open the worksheet as a UTF-8 CSV and enable
text wrapping in the Khmer passage column. From the repository root, run
`python -m scripts.query_worksheet create` in the project virtual
environment to reproduce the blank worksheet. Worksheet files are local
working artifacts and include the frozen corpus excerpts. The row includes
the source article and pinned revision links. The corpus's CC BY-SA 4.0
attribution terms apply to those excerpts.

The 30-query pilot retains 10 development and 20 test rows from the original
50-row worksheet. Within each topic and split, it keeps the earliest rows
from the original deterministic seed-42 sample. Those rows retain their
query IDs, article groups, evidence and split assignments. IDs can have
gaps where unused rows were removed. The original sample uses one passage
per article, with at least 100 E5 tokens and no exact-duplicate source aliases.

| Topic | Dev | Test |
| --- | ---: | ---: |
| Cambodian history and culture | 4 | 5 |
| Education and general knowledge | 2 | 5 |
| Geography and environment | 2 | 5 |
| Science and technology | 2 | 5 |

For an existing 50-row copy, quit the editor and run
`python -m scripts.query_worksheet shrink`. The command backs up the
original CSV and stops if the pilot would omit any saved entry. Reopen the
editor after migration to load the 30 rows.

Edit only **question** and **question_category**. Write the natural Khmer
question, and select `fact`, `paraphrase`, or `variation`. Save as UTF-8 CSV
with the original header. The converter carries each reserved passage ID
into `seed_passages`. That evidence remains unjudged. If related articles
would lead you to ask the same information need across splits, flag them
for manual review before conversion.

```bash
source .venv/bin/activate
python -m scripts.query_worksheet convert
python -m khmerrag.cli validate --config configs/benchmark.yaml --queries
```

Use `--worksheet data/benchmark/query_worksheet.completed.csv` with
`convert` if you saved your edits to a separate CSV. Conversion checks all 30
reservations, duplicates, splits, seed IDs and required fields before writing
JSONL. It protects a different populated query file from replacement.
Bring the validated queries and their SHA-256 back for review before any
real pooling.

## Direct JSONL authoring

Write the actual queries in [queries.jsonl](queries.jsonl). Copy rows from
[queries.template.jsonl](queries.template.jsonl), fill in the blank fields,
and save as UTF-8 with one JSON object per line. The template contains two
empty rows to show the format. Keep each original Khmer question in the
`text` field.

### Plan the split

Aim for 50–60 queries, with 10–15 dev and 40–45 test. A minimum pilot has
10 dev and 20 test. Across the full set, aim for about 40% direct factual
questions, 40% paraphrases, and 20% terminology or spacing variations.
Cover the four corpus topic areas where practical.

Assign target article or related evidence groups to dev or test before
writing questions. Give related questions the same `group_id` and keep each
group within one split. For example, a group can use `g_kmwiki_<page_id>` when
all its evidence comes from a single article. Use a shared group ID for
closely related articles that support the same information need.

### Write and check each row

| Field | What to enter |
| --- | --- |
| `query_id` | Unique label without spaces, such as `q_dev_001` or `q_test_001`. |
| `text` | A natural Khmer information need you wrote in your own words. |
| `split` | `dev` or `test`. |
| `category` | `fact` for a direct information need, `paraphrase` for a distinct rewording, or `variation` for terminology or spacing. |
| `group_id` | A nonempty group label without spaces. Keep related targets in the same split. |
| `seed_passages` | Exact frozen passage IDs for known evidence. Use `[]` if you have no seed. |

Check the frozen corpus for support and record evidence separately from
query text. Avoid copying an answer sentence. Read the whole set for
near-duplicate information needs, including queries phrased differently.
Reserve test for the locked comparison. A seed passage adds a candidate
for later human review and carries no relevance grade.

To look up evidence, use the [frozen corpus](../processed/corpus.jsonl) and
copy the `passage_id` field from the relevant record. The record also contains
the article title, revision URL and passage text.

### Validate from the repository root

```bash
source .venv/bin/activate
python -m khmerrag.cli validate --config configs/benchmark.yaml --queries
```

On success the command prints the dev/test counts and exact query-file
SHA-256. It checks JSON syntax, required fields, valid splits and categories,
unique IDs, duplicate text after NFC, case and whitespace normalization,
cross-split group overlap, and seed IDs against the frozen corpus. Before
review, check the counts and category mix yourself and read for natural
Khmer and near-duplicate information needs. These checks need human review
even when the command passes.

Bring the completed query file and reported SHA-256 back for review.
Generate real pools only after that review.
