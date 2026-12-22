# Phase 2 article discovery

The [allowlist](phase2-article-allowlist.tsv) was approved for Phase 2
acquisition. It retains the exact bytes presented at the approval gate.
It contains 100 main-namespace Khmer Wikipedia pages, allocated as follows.

| Category | Candidates |
| --- | ---: |
| Cambodian history and culture | 25 |
| Geography and environment | 25 |
| Science and technology | 25 |
| Education and general knowledge | 25 |

## Discovery and screening

On 22 December 2026 UTC, 32 successful topical searches against the
[Khmer Wikipedia Action API](https://km.wikipedia.org/w/api.php) returned
377 results, representing 329 distinct page IDs. One initial CirrusSearch
request returned `cirrussearch-too-busy-error`. The resumed search completed.
The queries targeted Cambodian historical periods, arts and festivals,
geography and conservation, the sciences and computing, and education,
language and general reference topics. The list records the first matching
search term and search rank within the assigned category. Category selection
was manual within the API returns. This is purposive topic sampling.

Using batches of page IDs, the API returned metadata and capped introductory
text previews for 146 shortlisted pages. I checked titles and the beginnings
of previews for topic fit and screened for resolved namespace-0 wikitext
pages with `pagelanguage=km`, a visible revision ID and slot hash, at least
180 preview characters and at least 70% Khmer-block characters among Unicode
letters in the preview. I excluded disambiguation, unusable or substantially
non-Khmer introductions and titles with weaker topic fit. The 100 selected
previews have 201–757 characters after trimming, with a minimum Khmer letter
fraction of 73.76%. The API can return slightly more characters than the
requested intro cap. Preview length describes the API sample and article
wikitext bytes describe the source. Passage counts and full-document language
coverage are pending acquisition.

Each TSV row records the returned Khmer title, page ID, exact revision ID
and UTC timestamp, the API's revision-slot SHA-1, the canonical URL, the
revision permalink and a contributor history link. A separate API query
using the exported revision IDs verified all 100 returned titles, revision
IDs, timestamps and slot hashes. This SHA-1 identifies the Wikimedia
revision slot. The acquisition stage will compute separate SHA-256 hashes
for saved source and extracted content.

## Licensing and attribution

The API's site rights record advertises
[Creative Commons Attribution-ShareAlike 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.km)
for Khmer Wikipedia text. I resolved candidate template names on the Khmer
wiki and screened the 100 article pages and the 34 existing corresponding
talk pages for the five templates below. The other 66 talk titles were
missing. The API returned zero matches. During the article-page check,
all current revision IDs still matched the allowlist.

- `ទំព័រគំរូ:Close paraphrasing`
- `ទំព័រគំរូ:Copyvio-revdel`
- `ទំព័រគំរូ:Db-g12`
- `ទំព័រគំរូ:Translated page`
- `ទំព័រគំរូ:ការរំលោភសិទ្ធិអ្នកនិពន្ធ`

This is a first-pass rights screen. Additional attribution and reuse
restrictions can appear outside these templates. During full-text review,
inspect source notices, history and discussion for imported or quoted
material, and exclude text with unresolved rights. Preserve required credits
and identify normalized, chunked text as modified excerpts. Use the
[Wikimedia Terms of Use, §7](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use#7._Licensing_of_Content)
for the reuse and attribution rules.

## API requests

All requests used `action=query`, `format=json`, `formatversion=2` and
`maxlag=5`. The discovery helper used a named User-Agent and waited at
least 1.2 seconds before each request in a batch.

| Check | Parameters beyond the shared parameters |
| --- | --- |
| Edition and copyright | `meta=siteinfo` and `siprop=general\|rightsinfo` |
| Topic search | `list=search`, `srnamespace=0`, `srlimit=12`, `srprop=size`, and the Khmer term as `srsearch` |
| Page and preview | `pageids`, `prop=info\|revisions\|extracts`, `inprop=url`, `rvprop=ids\|timestamp\|slotsha1`, `rvslots=main`, `exintro=1`, `explaintext=1`, `exchars=750`, `exlimit=max` |
| Copyright or attribution notices | `prop=templates`, `tllimit=max`, and the resolved templates as `tltemplates`, by article IDs or corresponding talk titles |
| Exact revision verification | `revids`, `prop=revisions`, `rvprop=ids\|timestamp\|slotsha1` and `rvslots=main` |

Use the revision IDs in the TSV as the prospective source set. Repeating
live search may give a different order or return newly revised pages.
[MediaWiki query documentation](https://www.mediawiki.org/wiki/API:Query)
and the [TextExtracts API documentation](https://www.mediawiki.org/wiki/Extension:TextExtracts#API)
describe the request parameters.

The allowlist SHA-256 is
`0d6421bc595bf60074eacc98c8537e00b84759ce72398e225f32edd92e138340`.
The allowlist contains source metadata only. Corpus status and counts after
acquisition are recorded in the draft manifest and report under
`data/processed/`. The 15-passage sample and provenance report await
manual review before freezing.
