# KhmerRAG Lab
## Implementation specification and reproducible research protocol

**Author:** Khemrak Pasey (Bratha)  
**Version:** 1.0 (proposed protocol, not completed research)  
**Date:** 22 December 2026  
**Implementation sprint:** 23–29 December 2026  
**Target:** IRIS@NUS 2027 — Efficient AI Infrastructure and Data Systems  
**Hardware:** Apple Silicon M1, 8 GB unified memory  
**Budget:** $0 recommended; maximum discretionary spend $10.

---

## 1. Executive summary

KhmerRAG Lab is a CPU-first experimental benchmark for Khmer document retrieval. It isolates the retrieval stage of retrieval-augmented generation (RAG) and studies the accuracy, latency, memory and storage trade-offs of different search implementations on constrained hardware.

The project is not a generic document chatbot, a general-purpose linguistic search engine, or a claim to invent Khmer RAG. Its output is a small, transparent research artifact containing a versioned collection, human-assessed queries, multiple retrieval baselines, scripts that reproduce measurements, and a concise discussion of failure modes.

**Research title:** Resource-Efficient Khmer Information Retrieval: A Reproducible Benchmark of Lexical, Dense and Hybrid Search.

**Deliverable by 29 December:** a public repository with code, reproducible data manifest, an actual benchmark run, plots, a report draft, and explicit limitations. If relevance labeling cannot be completed in seven days, release a clearly identified pilot rather than a fabricated or overclaimed benchmark.

### 1.1 Why this fits Bratha

| Existing work | Evidence or experience | How it transfers |
|---|---|---|
| Khmer handwritten word recognition | Khmer language processing, CTC model experiments, held-out evaluation and experiment scripts | Unicode-aware handling; careful partitions; error analysis; repeatable metrics |
| AI Tech Blog Factory | Document ingestion, deduplication, structured pipelines and workflow orchestration | Deterministic corpus ingestion; provenance; modular indexing; validation |
| Company AI Cloud | Practical document-search use case | Motivation for retrieval efficiency; do not ingest employer data or disclose confidential documents |
| KhmerRAG Lab | New independent project | Controlled IR experiments, CPU profiling and research communication |

The OCR repository's README metrics and stored result files appear inconsistent on inspection; resolve the underlying run provenance before citing those metrics in an application. KhmerRAG Lab must prevent this problem by generating every numerical claim from immutable experiment outputs. Do not copy OCR or blog code blindly or change either existing repository.

### 1.2 Scope and non-goals

Must deliver: corpus pipeline, four retrieval configurations, query/qrels workflow, quality and resource evaluation, plots, documentation, tests.

Out of scope: LLM answer generation, fine-tuning an LLM, production vector databases, authentication, SaaS features, web crawling at scale, multilingual comparisons beyond a small optional diagnostic, streaming, Kubernetes, a frontend and OCR integration. A terminal search command is enough. The name RAG Lab describes the downstream purpose; report clearly that this release evaluates retrieval rather than generated answers.

---

## 2. Literature review and research gap

| Prior work | Key idea / evidence | Design implication | Limitation for this project |
|---|---|---|---|
| Robertson and Zaragoza (2009), BM25 | Probabilistic lexical ranking balances matching term frequency, document frequency and length | Use a conventional BM25 implementation, with explicitly defined Khmer tokenization | Does not itself solve Khmer segmentation or semantic matching |
| Thakur et al. (2021), BEIR | Diverse zero-shot retrieval tasks; BM25 remains a competitive baseline; neural approaches have trade-offs | Use meaningful lexical baselines, fixed judgments, ranking metrics | BEIR is not a Khmer low-memory hardware benchmark |
| Wang et al. (2024), Multilingual E5 Text Embeddings | multilingual retrieval embeddings; E5 model family offers size/quality trade-offs | Start with multilingual-e5-small, query/passage prefixes, normalized embeddings | Multilingual coverage does not guarantee high-quality Khmer retrieval |
| Cormack, Clarke and Büttcher (2009), Reciprocal Rank Fusion | Combines ranks without calibrating incompatible scores | Use RRF with a fixed constant of 60 and equal weighting as default | Fusion may improve, worsen or leave quality unchanged; it has additional compute cost |
| Unicode UAX #29 / Khmer NLP segmentation literature | Graphemes and word boundaries require careful treatment across scripts; Khmer whitespace is not a reliable word boundary | Preserve raw text, normalize NFC, compare whitespace and grapheme n-grams; don't call grapheme n-grams true words | N-grams may increase index size and miss meaning |
| Malkov and Yashunin (2018), HNSW | Graph-based approximate nearest-neighbor search can trade exactness for speed and memory | Optional controlled ANN experiment after exact baseline works | Small corpora may not benefit; index construction and storage add costs |
| Ros et al. (2026), Khmer RAG in telecommunications | Khmer QA study compared embeddings and generators with 200 domain QA pairs; BGE-M3 performed strongly among tested embeddings | Cite the direct Khmer precedent; use small E5 for initial resource constraints rather than presume best model | Single domain and end-to-end RAG setup; results cannot be transferred directly to this corpus |
| Thuon (2026), KSE-Web, indexed preprint | Indexed abstract describes Khmer lexical, dense and hybrid search, evaluates character n-gram BM25 and other methods on a much larger collection, with silver judgments partly human verified | Do NOT claim the first Khmer hybrid retrieval comparison; explicitly separate this pilot's systems focus | Full paper was not accessible during specification preparation; verify the preprint and dataset availability before formal citation |
| Jiang et al., RAGO | Systems-level RAG profiling and optimization | Report bottlenecks, resource cost and reproducibility beyond ranking quality | RAGO studies broader RAG systems; this pilot evaluates only retrieval on consumer hardware |

### 2.1 Gap and contribution

The defensible question is not whether Khmer RAG already exists. It is whether a small, locally runnable pipeline can quantify which retrieval choices are worthwhile under specific CPU and memory constraints.

Potential contribution: an open, reproducible, human-assessed Khmer retrieval pilot with matched quality/resource measurements, a segmentation ablation and a documented analysis of failure cases. It is **not yet a proven gap in all literature**, nor sufficient by itself to claim a novel algorithm or publication-ready research.

### 2.2 References to read and verify

1. Robertson & Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond*, 2009. https://doi.org/10.1561/1500000019
2. Thakur et al., *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models*, 2021. https://arxiv.org/abs/2104.08663
3. Wang et al., *Multilingual E5 Text Embeddings: A Technical Report*, 2024. https://arxiv.org/abs/2402.05672
4. E5-small model card and implementation requirements. https://huggingface.co/intfloat/multilingual-e5-small
5. Cormack et al., *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*, 2009. https://doi.org/10.1145/1571941.1572114
6. Unicode Standard Annex #29, Unicode Text Segmentation. https://unicode.org/reports/tr29/
7. Malkov & Yashunin, *Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs*. https://arxiv.org/abs/1603.09320
8. Ros et al., Khmer telecommunications RAG study. https://arxiv.org/abs/2605.22099
9. Thuon, KSE-Web preprint (provisional, indexed abstract only at time of writing). https://arxiv.org/abs/2608.21365
10. NUS IRIS programme and project list. https://nusgs.nus.edu.sg/page/irisnus/ and https://nusgs.nus.edu.sg/wp-content/uploads/2026/12/IRIS_project_list_May_Aug_2027.pdf
11. Wikimedia Terms of Use, content reuse and attribution. https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use

Record the precise citation metadata and access date when drafting the report; do not use a reference merely because it appears in this specification. Check related work before making novelty claims.

---

## 3. Research methodology

### 3.1 Questions and hypotheses

- **RQ1 — Segmentation:** How does grapheme n-gram tokenization change lexical retrieval quality, build time and index storage compared with whitespace tokenization in Khmer? H1: n-grams may improve matching but cost more memory and storage.
- **RQ2 — Retrieval:** What quality/resource trade-offs arise between grapheme BM25, compact multilingual dense retrieval and rank fusion? H2: dense or hybrid methods may help paraphrased queries, but could be slower; lexical retrieval may win overall.
- **RQ3 — Optional systems experiment:** On a fixed dense embedding space, how does approximate nearest-neighbor search compare with exact search? H3: ANN benefits depend on corpus size and may not justify overhead in a small pilot.

None of these hypotheses is a project success threshold. A negative result with valid methodology is valuable.

### 3.2 Experimental matrix

| ID | System | Fixed configuration | Required? |
|---|---|---|---|
| S1 | BM25 whitespace | NFC + whitespace split; k1=1.5; b=0.75 | Yes, intentionally weak control |
| S2 | BM25 graphemes | NFC + grapheme bigrams and trigrams within whitespace-delimited spans; same k1, b | Yes |
| S3 | Dense exact | multilingual-e5-small; CPU; 384-d normalized float32 vectors; exact cosine by matrix dot product | Yes |
| S4 | Hybrid | S2 and S3 retrieve 50 candidates each (or all if fewer), RRF k=60, equal weights | Yes |
| S5 | Dense HNSW | Same vectors as S3; optional hnswlib, seed fixed; vary efSearch on dev only | Stretch |

All methods search identical passages and query text. All use deterministic tie-breaking by passage ID. For hybrid, absent candidate contributes zero; score = sum of 1/(60 + rank) for lists in which it appears. Rank starts at 1. Default configurations are registered BEFORE test scoring. Record any dev-only changes with justification. No tuning after test run; any subsequent changes are a new, explicitly exploratory experiment.

### 3.3 Corpus and labeling protocol

| Stage | Goal | Minimum acceptable |
|---|---|---|
| Sources | 100–150 Khmer Wikipedia articles | 60 articles |
| Passages | approximately 300–600 | 150 |
| Queries | 50–60 human written | 30 total |
| Dev/test | 10–15 dev, 40–45 test | 10 dev, 20 test |
| Judgments | union of top-10 from S1–S4 plus known seed evidence | same pooling policy for all methods |

Targets are planning estimates, not achieved counts. Use Khmer Wikipedia public article text rather than confidential documents. Select roughly balanced topics: Cambodian geography, history/culture, science/technology, general knowledge/education. Topic allocation is approximate and documented, not representative of all Khmer users.

**Acquisition:** use Wikimedia API with polite rate limiting and identifiable user agent; pin article revision IDs, preserve retrieved metadata and extracted text or reproducible extraction artifacts. Respect terms, attribution and article-specific notices. Do not include images, user pages, personal data, or text with uncertain rights. If redistribution is inappropriate, publish a fetch manifest instead. Record title, URL, revision ID, license and attribution link; clearly mark modified excerpts as such. Code license applies only to code, not source content.

**Preprocessing:**
1. Preserve original extracted text and source metadata.
2. NFC normalize, normalize ordinary whitespace and line breaks for indexing, retain Khmer characters and meaningful punctuation/marks; log normalization.
3. Exclude boilerplate and navigation using declared rules, not hand-picking passages after search results.
4. Split by paragraph / sentence where reliable, then tokenizer-based boundaries. Aim ~160–220 E5 tokens per passage, capped at 256 including passage prefix; optional small overlap only if fixed in config. Never silently truncate.
5. Deduplicate normalized text with SHA-256; record removed duplicates and source aliases. Stable IDs incorporate source revision and offsets; write counts and hashes.
6. Inspect a small sample of at least 15 passages, including Khmer combining marks, headings and long text.

**Queries:** write authentic Khmer information needs in your own words. Avoid simply copying a sentence from the relevant passage. Include direct factual questions, paraphrases, and terminology/spacing variations; predefine categories (~40%, 40%, 20% as a target). Record category, topic, target article or evidence seed separately. Keep target article/topic groups from crossing dev and test when feasible; retain group IDs and document overlap limitations. No near-duplicate query pairs across splits. Freeze query text before pooling.

**Judgments:** generate candidate pool by the union of top 10 passages from each locked system plus seed evidence if available. Shuffle candidate order with deterministic seed; hide system names, ranks and scores from the annotator. Bratha manually reads the query and each passage:
- 2: directly answers or strongly supports answer.
- 1: partially helpful/relevant but incomplete.
- 0: irrelevant.
- unjudged: blank, distinct from 0.

Prefer a second Khmer-proficient reviewer for a random 20% sample and all ambiguous cases if available. Record agreement / adjudication; if not possible, disclose single-annotator bias. No LLM-generated final qrels, no relevance labels inferred from source titles, no automatically treating the seed as relevant. If a system fails, repair on dev/smoke before creating the full test pool. Freeze judged files before quality evaluation. Exclude zero-relevant queries from recall/MRR/nDCG averages only under the predeclared policy, report their count and why. Unjudged documents are treated as nonrelevant by standard metrics; report the judgment coverage and pooled nature of recall.

### 3.4 Metrics

| Metric | Definition / interpretation |
|---|---|
| Recall@5 | Retrieved passages with grade >=1 divided by all grade >=1 passages in the judged pool; average over eligible queries |
| MRR@10 | Reciprocal rank of first passage graded >=1, otherwise zero |
| nDCG@10 | DCG with gain 2^grade − 1, normalized by ideal ranked judged gains |
| Judgment coverage@10 | Fraction of top-10 retrieved results with explicit judgments |
| p50 / p95 latency | Median / 95th percentile of warm end-to-end retrieval time per request |
| Build time | Ingested corpus to index creation, report dense embedding time separately |
| Index size | Bytes of persisted search index plus separately reported model cache and corpus |
| Peak RSS | Sampled process-tree memory, record method and baseline; not whole-system RAM or physical memory precisely |
| ANN recall@10 (stretch) | Overlap of ANN top 10 and exact dense top 10; separate from human relevance |

Record quality per query and report overall mean plus category counts. Use paired quality differences and, if sample supports it, a seeded bootstrap confidence interval by query/target group (e.g. 2,000 draws). A small pilot is descriptive, not a strong population-level inference. Avoid claiming statistical significance without a suitable design. Report per-category performance only with sample size and caveats.

### 3.5 Timing protocol

- Native arm64 Python on Mac; CPU-only; two intra-op threads and one inter-op thread if supported. Set BLAS/tokenizer thread configuration consistently and record actual settings.
- Fixed OS, hardware, Python/package/model revisions, config hash, corpus manifest hash, git commit, seed, batch size and memory sampling interval.
- Only one retrieval process at a time. Warm each method with five non-test fixture/dev queries; conduct five shuffled repeats over test queries, seed logged. Do not cache query embeddings in primary measurements.
- Measure from in-memory raw query to returned ranked IDs including normalization, tokenization, query encoding, search and fusion. Exclude startup, model download, file output and human annotation; measure startup and build separately.
- Where possible break down encoding and index search; primary hybrid time includes both component retrievals. Use a monotonic high-resolution clock.
- Sample RSS at ~50 ms from parent plus child processes (deduplicate PIDs, disclose limitations). Capture baseline before load and peak including model/index; avoid comparing per-run metrics with system-wide Activity Monitor values.
- Report latency distributions per method and number of requests. Repeats are repeated measurements of the same queries, not independent relevance observations. Record cold startup separately. Monitor memory pressure and swap; stop a run if it is materially swapping or process RSS approaches ~5–6 GB; record failures without hiding them.
- Warm offline reruns should use cached artifacts only. Avoid downloads, API calls or concurrent builds during timed runs.
- For optional ANN, use identical vectors, queries, candidate counts and timing boundary. If using synthetic scaling vectors, label this a systems-only stress test; never combine synthetic vector results with human-relevance results.

---

## 4. Dataset contract

```text
data/
  raw/                  # source snapshots; normally ignored by git
  processed/
    corpus.jsonl        # stable passage IDs and normalized content
    manifest.json       # source, revision, counts, hashes, license
  benchmark/
    queries.jsonl       # user-written queries, split, category, group
    pools.tsv           # randomized blind judgments; temporary
    qrels.tsv           # manually judged relevance grades
    DATASET_CARD.md
  fixtures/             # tiny synthetic Khmer corpus/queries/qrels, for tests only
```

Example schemas (illustrative only; do not use as experimental data):

```json
{"passage_id":"p_demo","doc_id":"d_demo","revision_id":"123","text":"អត្ថបទគំរូ","title":"Example","source_url":"https://km.wikipedia.org/","start":0,"end":12,"text_sha256":"<sha256>","license":"CC BY-SA 4.0"}
{"query_id":"q_demo","text":"សំណួរគំរូ","split":"dev","category":"fact","group_id":"g_demo","seed_passages":["p_demo"]}
```

qrels TSV: query_id, passage_id, relevance (integer 0, 1, 2). Keep annotation metadata, blind pool mapping, reviewer status and judgment provenance separately. Validator rejects unknown IDs, duplicate pairs, cross-split duplicate query text, invalid grades, duplicate passage IDs, missing license/provenance, empty text, token overflow and inconsistent hashes. Seed passages are validated but never passed to retrievers. Production report excludes fixture data.

Version dataset as v0.1.0; publish a manifest and data card describing sampling, extraction, licensing, annotation, judgment completeness, limitations and regeneration. Pin external source revisions rather than assuming today's article content is unchanged.

---

## 5. Architecture

```text
Public Khmer documents
          |
     fetch + manifest
          |
 normalize -> chunk -> validate
          |
    frozen corpus.jsonl
          |
   +------+--------------------+
   |                           |
BM25 indexes          E5-small passage encoder
(whitespace / ngrams)          |
   |                    float32 .npy matrix + IDs
   |                           |
   +--------> Search API <-----+
                |    |
                |  RRF fusion
                |
written queries -> pool -> blind human judgments -> frozen qrels
                |
        evaluate + CPU profiling
                |
       run.json + CSV + plots
                |
      generated report / README table
```

### 5.1 Technology choices

| Layer | Choice |
|---|---|
| Runtime | Python 3.11 native arm64; venv; pinned dependencies after smoke test |
| Corpus | Python JSONL/TSV, pathlib, requests or httpx for permitted ingestion |
| Normalization | unicodedata + regex grapheme clusters (\\X); no arbitrary stripping of combining marks |
| Lexical | rank-bm25 BM25Okapi or a tested equivalent; serialize trusted local index state in documented format with manifest |
| Dense | sentence-transformers, PyTorch CPU, intfloat/multilingual-e5-small, NumPy |
| Hybrid | Python RRF implementation |
| Evaluation | NumPy + standard-library metrics or small verified IR metric library |
| Profiling | time.perf_counter_ns, psutil |
| Plots | matplotlib (noninteractive backend) |
| Testing | pytest |
| Optional | hnswlib installed only after baseline works; exact NumPy fallback always required |

Use E5 prefixes "query: " and "passage: " even for Khmer; normalize returned vectors to unit L2 norm. Embedding cache key includes corpus SHA, model ID and specific revision, preprocessing config, dtype and dependency version. Model cache lives outside versioned repo; record model license. Build dense embeddings in batches of 4–8 and save float32 matrix, stable passage ordering and ID map. Do not include a large GPU model, Docker Desktop or extra databases in MVP. NumPy exact search is appropriate for hundreds of passages. On M1 8 GB, task-dependent peak memory must be measured rather than presumed.

### 5.2 Repository layout

```text
khmerrag-lab/
  README.md
  SPEC.md
  LICENSE
  pyproject.toml
  requirements.lock
  configs/benchmark.yaml
  khmerrag/
    __init__.py
    cli.py
    config.py
    ingest.py
    normalize.py
    dataset.py
    lexical.py
    dense.py
    hybrid.py
    pool.py
    metrics.py
    benchmark.py
    report.py
  data/
    fixtures/
    benchmark/
  tests/
  scripts/reproduce.sh
  experiments/PROTOCOL.md
  experiments/CHANGELOG.md
  results/
    pilot/                 # actual results only
  docs/
    methodology.md
    research-report.md
    application-summary.md
```

### 5.3 Command contracts

These commands are implementation targets, not claims of existing runnable code. Use Python module invocation consistently. Read paths/parameters from a documented YAML config; explicit output override allowed as documented. Each command supports --help and nonzero error codes on invalid inputs.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pytest -q

python -m khmerrag.cli ingest --config configs/benchmark.yaml
python -m khmerrag.cli validate --config configs/benchmark.yaml
python -m khmerrag.cli build --config configs/benchmark.yaml --system all
python -m khmerrag.cli search --config configs/benchmark.yaml --system hybrid --query "តើអ្វីទៅជាប្រទេសកម្ពុជា?" --top-k 5
python -m khmerrag.cli pool --config configs/benchmark.yaml --split dev
python -m khmerrag.cli pool --config configs/benchmark.yaml --split test
# Human annotation + qrels validation must occur before next command.
python -m khmerrag.cli evaluate --config configs/benchmark.yaml --split test
python -m khmerrag.cli profile --config configs/benchmark.yaml --split test
python -m khmerrag.cli report --config configs/benchmark.yaml
bash scripts/reproduce.sh
```

System values: bm25-whitespace, bm25-grapheme, dense, hybrid, all (all for build/evaluate/profile; search takes one). For test fixture smoke runs use a separate config and separate output root. The reproduction script uses frozen input and cached model, checks hashes, runs validation, builds or verifies indexes, evaluates/profiles and regenerates report. If model files are absent, fail with setup instructions. Never silently substitute synthetic data.

### 5.4 Artifacts per experiment

Run ID (timestamp + config hash); git status/commit; dataset manifest/hash; config snapshot; model ID/revision; dependencies and OS/platform; seed and split. Store ranked retrieval output, per-query metrics, timing observations, build measurements, summary JSON and generated CSV/figures. Distinguish release-quality metrics from smoke results. Do not include absolute machine-specific secrets/paths. Report generation reads machine-readable measured values only and emits "not measured" when absent. Preserve failed run logs and changes in experiments/CHANGELOG.md.

---

## 6. Acceptance criteria

| Gate | Pass criterion | Verification |
|---|---|---|
| Environment | Clean native environment works; package requirements pinned; no paid service | setup log and pytest |
| Dataset | Minimum 60 articles, 150 passages, 30 human queries with 20 held-out test queries or explicitly release incomplete pilot | validator and manifest |
| Provenance | Every real passage links to revision/licensing information, no private employer data; hashes verified | manifest audit |
| Khmer handling | NFC idempotent; grapheme tests preserve combining marks; whitespace and n-gram paths distinct; no hidden truncation | unit tests, samples |
| Relevance | All release-query pools reviewed or incomplete coverage reported; known IDs, explicit grades, separate dev/test | qrels validator; audit |
| Retrieval | All four mandatory systems rank same corpus, return at most k unique valid IDs, deterministic ties, hybrid mathematically verified | fixture unit/integration tests |
| Dense | Correct prefixes, normalized float32 vectors, stable ordering; exact cosine proven on small toy vectors; cached build matches key | numerical and cache tests |
| Metrics | Hand-calculated fixtures match Recall, MRR, nDCG including edge cases; judge coverage shown | unit tests |
| Resource | End-to-end timing, build time, index bytes and RSS measured or explicitly unavailable; CPU-only, no crash/swap-obscured claim | raw profile records and notes |
| Reproducibility | Clean checkout plus prepared dataset/model can rerun offline, stable quality results within floating-point tolerance; latency not required identical | reproduce.sh + independent run log |
| Reporting | Every numerical result generated from run outputs; table includes dataset count, units, method configs, hardware; no invented results | comparison with source JSON/CSV |
| Research | Hypotheses, controls, limitations, dataset card and failure analysis documented; no novelty or superiority claim beyond results | read report |
| Release | Git history, version tag, concise README, 4–6 page-equivalent report, one-page application summary | release review |

No arbitrary accuracy or speed requirement. Quality may be worse than hoped; report that honestly. If minimum dataset, annotations or reproduction gate is missed, label release as preliminary and list outstanding items. Avoid spending time on UI while a required gate is failing.

### Analysis checklist

- Select 6–10 representative successes and failures across methods (define selection rule; include disagreements).
- Identify whether failures reflect segmentation, paraphrase, rare terms, embedding weakness, incomplete evidence or chunking.
- Plot nDCG@10 versus p95 latency; show build time/storage/memory alongside a quality table. Plot with actual values only; no mock charts in research report.
- State the practical recommendation only for this corpus, device and protocol. No generalization to all Khmer documents, server deployments or end-to-end RAG answer quality.

---

## 7. Seven-day implementation roadmap

Assume roughly 2–3 focused hours per day, with more time allocated to annotation. A 30-query pilot is safer than a large unverified corpus. Budget $0 unless a small optional cost is explicitly justified.

| Date | Work and exit condition | Estimated focused time |
|---|---|---|
| Dec 23 | Initialize repository, write protocol, pin deps; fixtures and tests; manually select initial source topics | 2–3 h |
| Dec 24 | Fetch and freeze corpus, normalize/chunk/dedup, validate provenance; sample inspection | 2–3 h |
| Dec 25 | Implement both BM25s; download E5-small once, verify exact dense retrieval and cache; create manual queries | 3–4 h |
| Dec 26 | Implement RRF, pool generation; dev labels, run dev, lock configs; freeze test queries and pools | 3 h |
| Dec 27 | Human-labeled test pools; adjudicate ambiguous items; freeze qrels. Reduce quantity if necessary, not quality | 3–5 h |
| Dec 28 | Run quality/latency/memory, repeat, generate actual plots; analyze failures | 3 h |
| Dec 29 | Run clean reproduction; write research report, dataset card, README and application summary; tag v0.1.0 | 3 h |

A typical pool can contain up to 40 distinct candidates plus evidence per query; hundreds to over a thousand judgments may take longer than one day. Start writing queries and assessing dev labels earlier, enlist a Khmer reviewer if available, and use the minimum pilot if needed. Never speed up by automatically labeling.

### Application calendar

- **Dec 22–23 (parallel):** request KIT transcript and contact two referees now. Give them the programme deadlines and a truthful project summary. Confirm internship dates are compatible with KIT academic schedule.
- **Dec 30–Jan 2:** finish draft CV (up to two A4 pages per programme information supplied), research statement and portfolio links. Share pilot report with referees; ask them to describe observed academic or engineering strengths.
- **Jan 3–5:** review transcript, CV, statement, application fields; validate repository links and check official programme details. If possible, get a faculty member to review the methodology.
- **Jan 6–7:** submit early and confirm reference invitations/receipt as the application portal permits.
- **Jan 8:** application deadline as previously supplied: 10:59 p.m. Cambodia time; do not wait until closing time. Verify current portal dates and timezone.
- **Jan 15:** reference deadline as previously supplied; remind referees appropriately and verify current requirements.

The application must proceed even if the research pilot is incomplete. The transcript, referees, research fit, and statement are higher priority than any optional extension.

---

## 8. Sequential Codex development prompts

Use these in order, in a NEW repository. Save this document as SPEC.md first. Run one prompt per phase, inspect the diff and verify the gate before continuing. Do not paste all prompts together. Codex must never invent achieved results, write human judgments, access the employer's files, or modify the two existing repos.

### Prompt 0 — Common operating instructions (paste at the start of each session if needed)

```text
Act as a rigorous research software engineer building KhmerRAG Lab.
Read SPEC.md completely, then inspect the current repo and git status.
The project is a CPU-first Khmer retrieval benchmark on Apple M1 8 GB.
Research validity and reproducibility outrank UX, complexity or novelty.
Use only a fresh repository and the specified public/synthetic test inputs.
Never fabricate benchmark values, annotation labels, citations, or completed
work. Do not alter frozen corpus, query split, qrels or experiment configs
without an explicit new version and change log. Do not train large models,
use paid APIs, add Docker or build a frontend. Avoid unrelated refactors.

Implement only the phase I request. Keep all paths consistent with SPEC.md.
Use pinned dependencies, deterministic seeds, typed small modules, test
fixtures clearly separated from real data, and actionable CLI errors.
Before finishing, execute appropriate tests and commands if the environment
supports them. Report files changed, exact commands run, actual outputs,
failed or unrun tests, assumptions, memory risks, and the next manual gate.
Do not silently replace real data with fixtures. Stop at manual gates.
```

### Prompt 1 — Scaffold, protocol and tests (Dec 23)

```text
Implement Phase 1 only. Create the repository structure in SPEC.md, package
metadata, README setup instructions, configs/benchmark.yaml, fixture config,
gitignore, and CLI skeleton with help text and command contracts. Create a
tiny, explicitly synthetic Khmer fixture with known passage IDs, queries and
qrels for unit tests (never eligible for release metrics). Implement config
validation, manifest hashing, seed handling and safe output-directory naming.
Create experiments/PROTOCOL.md with preregistered RQs, methods, fixed defaults,
quality metrics, latency boundaries, split and judgment policy. Pin compatible
arm64 Python dependencies after a real installation check when possible.
Create tests for fixture loading and CLI help. No real corpus fetch and no
embeddings yet. Verify pytest and --help, report failures, then stop.
```

### Prompt 2 — Real corpus pipeline (Dec 24)

```text
Implement Phase 2 only: public Khmer Wikipedia ingestion from a human-selected
article allowlist. Require user agent, polite rate limiting, bounded retries,
pinned revision metadata and source attribution/license, with fetch failure logs.
Implement deterministic NFC normalization, paragraph/token-aware chunking
with max 256 E5 tokens including prefix, stable passage IDs/offsets, exact text
dedup and source aliases. Add corpus manifest with hashes and counts;
never fetch private data. Include offline reuse of cached snapshots.
Validate data schema, nonempty text, unique IDs, provenance, no token overflow,
NFC idempotence and combining-mark handling. Add tests using local fixtures.
Run ingest only if network access is available; otherwise give exact commands
and mark pending. Output corpus audit/15-passage review checklist. Stop for
my manual source/provenance and passage review before freezing the corpus.
```

### Prompt 3 — Lexical and dense baselines (Dec 25)

```text
Implement Phase 3 only. Use same frozen corpus/ID map for S1 whitespace BM25
and S2 grapheme bigram/trigram BM25, k1=1.5 b=0.75. Document punctuation and
short-span behavior; handle empty queries gracefully. Implement S3 with
intfloat/multilingual-e5-small on CPU, query/passage prefixes, normalized
float32 vectors, batches 4–8, exact NumPy dot-product cosine and deterministic
ties. Record actual model revision; cache matrix only when corpus hash,
config, model revision and dtype match. Implement build/search commands.
Unit test Unicode tokenization, stable ID order, known cosine scores, rank
ordering, invalid cache and k > corpus size. Run a fixture smoke test;
if E5 cannot be fetched, mark dense integration unverified rather than fake
real output. Record build resources where available. No test data scoring.
Stop for my review and human query writing.
```

### Prompt 4 — Hybrid and blind judgment workflow (Dec 26)

```text
Implement Phase 4 only. Add S4 equal-weight RRF with constant 60 and top 50
per component; test hand-computed fusion and missing candidates. Add query
schema with dev/test groups/categories and validator rejecting duplicate
queries, duplicate cross-split groups when configured, unknown seed passages
and invalid split. Generate a blind randomized pool of the union of top 10
from each baseline plus seed evidence. Output query/passage text and blank
judgment field, but no scores, method names or ranks in annotation view.
Keep audit mapping separate. Implement import/validation of manually entered
qrels (0/1/2) with coverage counts and freeze hash. Do not generate relevance
labels or write test conclusions. Provide a human annotation guide and
commands to run dev pooling, lock config and generate test pool. Stop for
human review. No automatic test tuning.
```

### Prompt 5 — Manual annotation day support (Dec 27)

```text
Implement only useful annotation QA, not additional systems or UI. Verify
that the locked configs and frozen query/passage IDs match pool artifacts.
Provide a simple TSV/CSV workflow for human judgments, validation for unknown
IDs, duplicate judgments, missing/noninteger grades and coverage gaps.
Generate a reviewer progress/count summary and a reproducible subset for
second review, if available. Preserve raw and adjudicated labels separately.
No machine-generated relevance labels, no inferred relevance, no automatic
filling of blanks. Give me the manual steps to complete labels and freeze
qrels; stop until I confirm the human-judged files are available.
```

### Prompt 6 — Evaluation and resource benchmark (Dec 28)

```text
Implement Phase 6 only, after confirming manually judged qrels and frozen
hashes exist. Implement Recall@5, MRR@10, graded nDCG@10, coverage@10,
per-query outputs and eligible-query policy exactly as in SPEC.md; test
against hand-computed examples and zero-relevance cases. Implement separate
fresh-process CPU profiling per method with fixed thread settings, five
warmups, five seeded shuffled repeats, perf_counter timings, process-tree
RSS sampling and baseline, index bytes and build/startup timing. Include
query encoding in dense/hybrid primary latency and disable query cache.
Record hardware, revisions, config/data hashes, seed, commit and actual
failure states. Produce actual summary CSV/JSON and quality-latency plots
from raw artifacts; report only measured figures. Run real benchmark only
when datasets/model available and memory safe. No optimization based on test
results. Stop after reporting commands, results and limits.
```

### Prompt 7 — Reproduction and release (Dec 29)

```text
Implement Phase 7 only. Build scripts/reproduce.sh for offline reruns with
prepared artifacts/model, checking manifests and stopping on missing inputs.
Write dataset card, methodology, report and generated README table sourced
directly from final run artifacts. Include research questions, literature
with verified citations, controlled setup, actual quality/resource results,
failure analysis, limitations and future work. Clearly distinguish fixture
runs and incomplete pilot results. Write a one-page IRIS@NUS application
summary in first person only where facts are supported; do not claim paper
publication or selection likelihood. Run tests and clean-checkout reproduction
if possible; compare quality outputs and document timing variability. Check
license and attribution, git status, secret/private data absence, all links
and report consistency. Report unverified steps. Prepare release notes and
recommend a tag only after gates pass. Do not push, submit or send anything
without my instruction.
```

### Optional extension prompt (after successful release only)

```text
Design a separate versioned experiment: exact cosine versus HNSW over the
same normalized E5 vectors. Pin dependency and seed, choose graph parameters
on dev only, measure ANN overlap with exact, end-to-end p95, index-only
latency, build/storage/RSS. Do not change v0.1.0 data, qrels or reported
results. If scaling with synthetic vectors, report only systems performance
and label synthetic conditions. Fall back to NumPy if ANN build fails.
Produce a separate report and state when ANN adds overhead instead of benefit.
```

---

## 9. Research report structure

1. Abstract: motivation, method, achieved dataset size, actual findings, limitations.
2. Introduction and research questions: why resource-efficient Khmer retrieval matters.
3. Related work: distinguish prior Khmer retrieval and broader RAG systems research.
4. Dataset and annotation: provenance, sampling, splits, label rules, coverage and bias.
5. Methods: baselines, tokenizer, encoder, fusion, runtime and experiment controls.
6. Results: quality/resource table, quality-latency plot, category outcomes and uncertainty.
7. Discussion: trade-offs, failure cases and what would be needed for a broader conclusion.
8. Reproducibility: commit/version, artifact links, setup and commands.
9. References.

Do not write an abstract that presupposes a winner. Example result wording:
"On [actual N] held-out queries from a [actual N] passage pilot, [method] obtained
[measured metric] while requiring [measured latency]. The comparison is limited
by [observed limitations]." Fill from actual outputs only.

## 10. IRIS@NUS positioning

An honest research-interest statement draft (before results are known):

> My interest is in resource-efficient AI infrastructure for low-resource languages. Through my previous Khmer handwriting recognition project, I developed experience with language-specific preprocessing and model evaluation, and through my AI Tech Blog Factory project I worked with structured ingestion and automation pipelines. I am developing KhmerRAG Lab to investigate how lexical segmentation, compact multilingual embeddings and rank fusion affect retrieval quality and computational cost on a memory-constrained CPU. I plan to release the corpus provenance, evaluation protocol, code and measured experiments so that the findings can be checked and reproduced. I hope to deepen my understanding of efficient data systems and experimental methodology through IRIS@NUS.

After completion, replace planning words with true specifics. Add one actual result and a limitation only when verified. The professor should see that you can formulate a question, implement baselines, conduct controlled comparisons, interpret negative results, and communicate evidence.

### Interview preparation

Be ready to explain:
- Why BM25 is a necessary baseline, especially when Khmer segmentation is difficult.
- Why a compact model and exact search are reasonable on an M1 8 GB.
- Why quality and latency must be measured together.
- The difference between recall against pooled judgments and exhaustive recall.
- Why your benchmark is a pilot and what a competing system could improve.
- What specific code and labeling you personally performed, including Codex assistance.

### Final priority

Submit a strong application regardless of whether the pilot reaches its target size. Do the administrative tasks first, finish a valid small research artifact next, and add scale/ANN only if time remains. A transparent negative result is more credible than a beautiful demo with unsupported numbers.

