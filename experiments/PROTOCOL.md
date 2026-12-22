# KhmerRAG Lab preregistered protocol

Phase 1 records the planned v0.1.0 research design before retrieval runs.
The machine-readable defaults are in `configs/benchmark.yaml`.

## Research questions

- RQ1 asks how Khmer grapheme n-grams affect BM25 retrieval quality, build
  time and storage compared with whitespace tokenization. N-grams may improve
  matching at increased memory and storage cost.
- RQ2 asks how grapheme BM25, compact multilingual dense retrieval and rank
  fusion trade quality for resources. Dense or hybrid search may help
  paraphrases at higher latency.
- RQ3 is an optional separate experiment on the speed, memory and exact
  neighbor overlap of HNSW compared with exact search over the same vectors.

## Retrieval controls

| System | Planned settings |
| --- | --- |
| S1 | NFC and whitespace BM25, k1 = 1.5 and b = 0.75 |
| S2 | NFC and grapheme bigrams and trigrams within whitespace spans, same BM25 parameters |
| S3 | intfloat/multilingual-e5-small, CPU, 384-dimensional L2-normalized float32 vectors, exact cosine by dot product, batch size 4 |
| S4 | Equal-weight reciprocal rank fusion of S2 and S3, 50 candidates per component or all available, k = 60 |

S3 uses the literal prefixes `query: ` and `passage: `. Record the exact
model revision before dense runs. All systems use the same passages and
query text and break ties by passage ID. Each list contributes
1 / (60 + rank) starting at rank 1, with zero contribution for absence.

Sample public Khmer Wikipedia articles from geography, history and culture,
science and technology, and general knowledge and education. Pin revisions,
record attribution and licenses, keep original extraction, normalize with
NFC, and record deterministic deduplication and passage offsets. Target
160–220 E5 tokens with no overlap and enforce the 256-token cap including the
passage prefix. Review at least 15 passages before freezing the corpus.

## Queries and judgments

Plan 50–60 human-written queries with 10–15 dev and 40–45 test. The minimum
pilot has 60 articles, 150 passages and 30 queries, including 10 dev and 20
test. Track fact, paraphrase and terminology or spacing variation categories
with approximate targets of 40%, 40%, and 20%. Keep target groups disjoint
across splits and check for near-duplicate query pairs. Freeze query text
before pooling. Use only dev for tuning, log any changes and lock defaults
before test pooling and scoring.

Pool the union of top 10 from S1–S4 and available seed evidence. Randomize
candidate presentation using seed 42 and hide method, rank and score. A Khmer
reader assigns 2 for direct support, 1 for partial relevance, 0 for
irrelevance, or leaves an unjudged pair blank. Seed evidence undergoes the
same judgment procedure. Seek a second reader for a seeded random 20%
sample and ambiguous cases. Report single-annotator bias if applicable.
Freeze the judged files with their hashes before evaluating the test split.

## Ranking measurements

- Recall@5 divides the relevant retrieved count by the count graded 1 or
  2 in the judged pool.
- MRR@10 uses the reciprocal rank of the first result graded 1 or 2 and
  gives zero if no relevant result appears in the first 10.
- nDCG@10 uses gain 2^grade − 1, logarithmic rank discount, and ideal ordering
  from the judged pool.
- Judgment coverage@10 is the fraction of returned top-10 results with
  explicit grades, including zeros.

Treat unjudged results as nonrelevant for ranking metrics. Exclude queries
with zero judged relevant passages from Recall, MRR and nDCG averages and
report their count and reasons. Retain their judgment coverage. Report
per-query values, overall means and category counts. Use paired quality
differences and, if the sample supports it, 2,000 seeded bootstrap draws
resampling target groups. Interpret quality as descriptive of a pooled pilot.

## Resource measurements

Use native arm64 Python and CPU only. Set two intra-op threads and one
inter-op thread where supported and record actual BLAS and tokenizer settings.
Run one method process at a time. After five non-test warmups, time five
seeded shuffled passes over test queries. Start a monotonic timer at the
in-memory raw query and stop when the ranked IDs are returned. Include
normalization, tokenization, query encoding, search and fusion. Disable query
embedding caching and keep startup, download, file output and annotation
outside the measured request. Use cached artifacts during timed runs.
Report p50 and p95 and the number of requests.

Report startup, index build time, dense embedding time, and persisted index
bytes, with model cache and corpus size separate. Sample the process tree's
RSS at about 50 ms with a pre-load baseline and deduplicated PIDs. Record
memory pressure, swap and failed runs. Stop a run under material swapping
or when process RSS approaches 5–6 GB.

Archive exact config and data hashes, package and model revisions, seed,
batch size, OS/hardware, commit and Git status alongside ranked outputs and
raw measurements. Only measured outputs from frozen benchmark inputs may
support release claims. After the test run, any revised experiment is
exploratory and versioned.
