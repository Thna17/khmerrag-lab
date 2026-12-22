# Author the real Khmer dev and test queries

Write the actual queries in [queries.jsonl](queries.jsonl). Copy rows from
[queries.template.jsonl](queries.template.jsonl), fill in the blank fields,
and save as UTF-8 with one JSON object per line. The template contains two
empty rows to show the format. Keep each original Khmer question in the
`text` field.

## Plan the split

Aim for 50–60 queries, with 10–15 dev and 40–45 test. A minimum pilot has
10 dev and 20 test. Across the full set, aim for about 40% direct factual
questions, 40% paraphrases, and 20% terminology or spacing variations.
Cover the four corpus topic areas where practical.

Assign target article or related evidence groups to dev or test before
writing questions. Give related questions the same `group_id` and keep each
group within one split. For example, a group can use `g_kmwiki_<page_id>` when
all its evidence comes from a single article. Use a shared group ID for
closely related articles that support the same information need.

## Write and check each row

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

## Validate from the repository root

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
