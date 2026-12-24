# KhmerRAG Lab

KhmerRAG Lab is a CPU-first Khmer retrieval benchmark under development for
Apple M1 with 8 GB of unified memory. Phase 4 adds hybrid retrieval and
blind pooling to the three Phase 3 baselines, with a separate synthetic
smoke fixture.

## Local setup

From the repository root, use native ARM64 Python 3.11 on Apple Silicon.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip install --no-build-isolation --no-deps -e .
python -m pip check
python -m pytest -q
python -m khmerrag.cli --help
python -m khmerrag.cli validate --help
python -m khmerrag.cli validate --config configs/fixture.yaml
```

`requirements.lock` covers the runtime, tokenizer, tests and editable build.
Run the CLI from this checkout.

## Configuration and data

- [configs/benchmark.yaml](configs/benchmark.yaml) records the preregistered
  settings and the corpus, query and qrels paths. The Phase 3 encoder pins
  the actual model revision alongside the verified Phase 2 tokenizer.
- [configs/fixture.yaml](configs/fixture.yaml) uses the synthetic files under
  `data/fixtures/`. Its example qrels are software test expectations.
- YAML paths resolve relative to the config file. To use a different output
  directory, set `output_root` below `results/fixtures/` for fixtures or
  `results/pilot/` for benchmark runs. Run directory names use UTC time and the
  first 12 digits of the config's exact-byte SHA-256. The manifest hash uses
  the exact manifest bytes and fixture validation verifies the listed file
  digests.
- The CLI supports ingestion, corpus validation, index build and search.
  Use `--help` for arguments and phase availability.

## Phase 2 corpus

Keep the [approved source manifest](docs/phase2-article-allowlist.tsv) and
use the exact E5 tokenizer artifact. Downloading this file uses no model
weights or embeddings.

```bash
mkdir -p data/raw/e5
curl -fL --retry 2 --max-time 90 \
  'https://huggingface.co/intfloat/multilingual-e5-small/resolve/614241f622f53c4eeff9890bdc4f31cfecc418b3/tokenizer.json' \
  -o data/raw/e5/tokenizer.json
python -m khmerrag.cli validate --config configs/benchmark.yaml
```

For draft workspaces, the `ingest` command verifies the tokenizer hash and fetches only missing revision
renderings. Supply `--user-agent` with your client name and contact when
running under your own identity. Keep `data/raw/kmwiki/` for byte-identical
offline regeneration. Published HTML for old revisions can change through
template transclusions, so preserve the cached response bytes. The
`fetch-failures.json` cache log records any revisions that exhaust retries.

The frozen v0.1.0 bundle under `data/processed/` includes `corpus.jsonl`, `manifest.json`,
`provenance-report.md`, and `passage-review.md`. Validation reconstructs the
passages from the cached sources and checks artifact hashes, provenance,
offsets, NFC, uniqueness, and E5 token counts. The approved report and sample
retain their pre-freeze wording. The manifest records the freeze, and the
[changelog](experiments/CHANGELOG.md) records the final hashes. The MIT license
covers code. The corpus records the Wikimedia text license and contributor links.

See the [specification](SPEC.md), [article discovery notes](docs/phase2-article-discovery.md)
and [research protocol](experiments/PROTOCOL.md).

## Phase 3 retrieval baselines

The two BM25 indexes and the dense index use the same lexicographically
sorted passage IDs from the verified frozen manifest. Use
`configs/fixture.yaml` for software smoke tests. Fixture and benchmark
indexes have separate roots.

- Whitespace BM25 applies NFC and splits only at whitespace. Punctuation and
  case are preserved, so punctuation attached to a word remains in its token.
- Grapheme BM25 applies NFC and forms overlapping bigrams and trigrams of
  Unicode extended grapheme clusters within each whitespace span. Punctuation
  can participate in grams. A single-cluster span contributes no grams and
  a two-cluster span contributes one bigram.
- Both use k1 = 1.5 and b = 0.75 with
  `log(1 + (N - df + 0.5) / (df + 0.5))` IDF and one contribution per
  distinct query term. A query producing no tokens returns zero results.
  Unmatched passages have score zero. Ties use ascending passage ID.
- Dense search uses multilingual E5 on CPU with `query: ` and `passage: `,
  attention-mask mean pooling and L2-normalized 384-dimensional float32
  vectors. Exact cosine is a NumPy matrix-vector dot product. Blank queries
  return zero results. Inputs over the applicable token limit produce an
  error. See the [E5 model card](https://huggingface.co/intfloat/multilingual-e5-small).

### E5 setup and smoke commands

Use the Phase 2 tokenizer at `data/raw/e5/tokenizer.json` and download the
matching pinned model snapshot. The encoder checks the exact config,
tokenizer, and safetensors hashes and operates offline.

```bash
revision=614241f622f53c4eeff9890bdc4f31cfecc418b3
snapshot="data/raw/e5/$revision"
mkdir -p "$snapshot"
for artifact in config.json model.safetensors; do
  curl -fL --retry 2 "https://huggingface.co/intfloat/multilingual-e5-small/resolve/$revision/$artifact" \
    -o "$snapshot/$artifact.part" || break
  mv "$snapshot/$artifact.part" "$snapshot/$artifact" || break
done

python -m khmerrag.cli build --config configs/fixture.yaml --system all
python -m khmerrag.cli search --config configs/fixture.yaml --system dense --query 'ផ្កាពណ៌ខៀវ' --top-k 10
python -m khmerrag.cli build --config configs/benchmark.yaml --system all
python -m khmerrag.cli search --config configs/benchmark.yaml --system bm25-grapheme --query 'ទន្លេមេគង្គ' --top-k 3
```

`build --system all` builds the three underlying indexes. Hybrid uses the
grapheme BM25 and dense indexes.
Each index directory contains a shared-order ID map, postings or a NumPy
matrix, and `index.json` with exact input hashes and build measurements.
The build timer starts after reading the verified corpus and includes
index serialization and hashing. Dense records model initialization and
corpus encoding separately. Index data bytes include the ordered IDs and
the payload. Process RSS is a lifetime high-water mark for the CLI process.
Measure each system in a fresh build process when comparing peak RSS.

## Phase 4 hybrid search and blind pooling

Hybrid search fuses the top 50 grapheme BM25 and top 50 dense hits, or all
available hits from either component. Each list contributes
`1 / (60 + rank)`, with one-based ranks. Missing candidates contribute
zero and ties use ascending passage ID. Hybrid uses the two existing indexes.

Use the [query authoring guide](data/benchmark/QUERY_AUTHORING.md) and the
[30-passage pilot worksheet](data/benchmark/query_worksheet.csv) or the
[direct JSONL template](data/benchmark/queries.template.jsonl) to fill in
[`data/benchmark/queries.jsonl`](data/benchmark/queries.jsonl). Each row
has a unique `query_id`, original Khmer `text`, `split` (`dev` or `test`),
`category` (`fact`, `paraphrase` or `variation`), `group_id` and an optional
`seed_passages` array of frozen passage IDs. Use the same group ID for related
target articles and keep each group within one split. Validation checks exact
query IDs and detects duplicate text after NFC, case folding and whitespace
normalization. Review near-duplicate information needs manually.

```bash
python -m khmerrag.cli validate --config configs/fixture.yaml --queries
python -m khmerrag.cli search --config configs/fixture.yaml --system hybrid --query 'ផ្កាពណ៌ខៀវ' --top-k 10
python -m khmerrag.cli pool --config configs/fixture.yaml --split dev
python -m khmerrag.cli pool --config configs/fixture.yaml --split test
```

The pool contains the union of the top 10 from each of the four systems plus
any seed passages. Candidate order is shuffled within each query with the
configured seed. Each pool records exact config, corpus, query-file and index
artifact hashes in `pool_audit.json`. Fixture pools live under
`results/fixtures/pools/`. Real pools use per-split directories under
`data/benchmark/pools/`. Repeat generation with the same inputs reports the
existing path to protect the annotator's work.

Share only `pools.tsv` with the annotator. Its candidate ID links to a
separate private audit record. It contains the query text, passage text and
blank relevance field. Import TSV columns as text and preserve quoted
multiline passage cells. The annotator can assign 2 for direct support, 1 for
partial relevance, or 0 for irrelevant. A blank remains unjudged. The pool
contains seed evidence for review and leaves its relevance blank.

Before generating real pools, review the workflow, write and review the human
queries, and record the hash from `validate --config configs/benchmark.yaml
--queries`. After approval to generate real pools, use the benchmark config
with `pool --split dev` or `pool --split test`.

## Automated source-recovery pilot

Run this pilot after building the three underlying indexes with the benchmark
config. It requires the pinned local E5 model and the frozen v0.1.0 corpus.

```bash
.venv/bin/python -m scripts.run_automated_pilot
```

The `automated-known-item-v1` protocol builds 20 lookup queries from the
reserved test passages. Each lookup combines the article title with the
first 32 graphemes of its source passage after whitespace normalization.
Its target is the single passage used to construct it. The script scores
the top results of whitespace BM25, grapheme BM25, exact E5 and RRF hybrid
for recovery of that target. The reserved dev passages are unused.

The local run JSON under `results/pilot/automated-known-item/` records the
lookups, source IDs, rankings, scores and input hashes. The task measures
source recovery with verbatim lexical overlap. Other passages may also be
relevant. These figures should be interpreted as an automated smoke pilot,
separate from any human-validated retrieval results or latency benchmark.

### AI-authored natural Khmer variant

The separate `ai-natural-khmer-v1` pilot uses the same test source passages and
source-recovery metrics with AI-authored Khmer questions instead of excerpt
lookups. Pass the local JSON mapping from reserved test ID to question.

```bash
.venv/bin/python -m scripts.run_automated_pilot --natural-queries results/pilot/ai-natural-khmer/questions-v1.json
```

The run retains the question text and input hash locally. Each target remains
the passage that informed the question. Other passages that answer the question
can also be relevant, so these scores measure recovery of the designated source.

Profile the natural-query pilot sequentially, one process per system.

```bash
for system in bm25-whitespace bm25-grapheme dense hybrid; do
  .venv/bin/python -m scripts.profile_natural_pilot --system "$system" \
    --questions results/pilot/ai-natural-khmer/questions-v1.json || break
done
```

The profiler records cold setup separately, runs five non-test warmups, then
times five seeded shuffles of the 20 queries. Warm timings include query
encoding and fusion where applicable. Sampled process-tree RSS includes
startup and requests. A separate diagnostic pass records designated-source
ranks beyond the timed top 10, up to the hybrid's candidate union.
