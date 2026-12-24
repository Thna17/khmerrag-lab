# Experiment changelog

## Phase 1

- Established the v0.1.0 preregistration and created a separate synthetic-v1
  fixture for software tests.
- Chose seed 42, batch size 4 and zero overlap within the options in SPEC.md.
- Benchmark inputs and the exact model revision are pending. No experiment
  has been run.


## Phase 2 draft

- The 100-article allowlist was approved. Its exact SHA-256 anchors the
  dataset inputs for this version.
- Pinned the E5 tokenizer revision and artifact SHA-256 for preprocessing.
  The benchmark YAML remained at its preregistered settings.
- Added exact-revision snapshot acquisition and offline draft generation.
  The pending passage review is recorded in the draft manifest.

## Phase 2 freeze · dataset v0.1.0

- Frozen at 2026-12-22T03:59:42Z after user approval of the 15-passage sample and
  provenance report. The approved review artifacts and corpus bytes were preserved.
- Corpus SHA-256 `eb82a6f9c13ba0f170c56ebe4928523da7800e86dc7df9df7b27638480f9bd84`
- Frozen manifest SHA-256 `99429e11f04dc97283c85189aa50b83fcdd9f7d0a27b7afab984a38d1525c0a5`
- Approved provenance report SHA-256 `93f747ee33073c69e51557692862a2dad06e41e59f64320ff9fe177a7c22a245`
- Approved 15-passage sample SHA-256 `73c81ae816ccb91a875c48c0dc0f3780d88bfed7324709b973738bc4a199a820`

## Phase 3 baselines

- Built against frozen v0.1.0 using a common lexicographically sorted ID map.
- Fixed BM25 IDF to the positive log1p form and query terms to binary
  weighting. Recorded punctuation and short-span handling in the README.
- Pinned the CPU E5 encoder to the Phase 2 tokenizer revision
  `614241f622f53c4eeff9890bdc4f31cfecc418b3` and safetensors SHA-256
  `1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477`.
  The registered benchmark config and frozen dataset bytes were preserved.
- Build metadata is stored per index under `results/pilot/indexes/`.
  Fixture smoke indexes are under `results/fixtures/indexes/`.

## Phase 4 fixture verification

- Added equal-weight RRF with k = 60 over 50 grapheme BM25 and dense candidates.
- Query validation checks IDs, categories, splits, configured group isolation,
  normalized duplicate text and seed references.
- Blind pools combine the top 10 from each of S1–S4 and seed evidence.
  The public-to-annotator worksheet and private audit record use separate files.
- The registered experiment configs and frozen data retain their previous
  bytes. Fixture pools exercise the annotation workflow with blank labels.

## Human query worksheet

- Reserved 50 distinct frozen article groups using seed 42 and topic quotas.
  The worksheet reserves 15 dev and 35 test rows with blank author fields.
- The converter checks the reservations against v0.1.0 and validates the
  human-written questions before creating query JSONL.

## 30-query pilot worksheet

- The authoring target is 10 dev and 20 test queries, following the minimum
  pilot in SPEC.md. The worksheet takes a deterministic subset of the
  original reservations and retains their article groups, IDs and splits.
- The local migration archives the original worksheet and refuses to drop
  saved entries. Query review remains a separate gate before pooling.

## Automated source-recovery pilot

- Approved a separate `automated-known-item-v1` protocol. It derives lookup
  text from 20 reserved test passages and scores recovery of each known source
  across all four retrieval systems.
- Run outputs are local under `results/pilot/automated-known-item/`. The
  pilot uses frozen v0.1.0 and existing index artifacts. Its automatic
  targets provide no human relevance judgments.

## AI-authored natural Khmer pilot

- Added `ai-natural-khmer-v1` for natural, AI-authored questions paired with the
  same 20 source passages as the excerpt-based pilot. Question text and run
  results are stored locally. No annotation pools or human judgments were used.
