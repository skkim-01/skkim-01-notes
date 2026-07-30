# skkim-01-notes

Notes from real infrastructure and engineering work — install logs,
debugging traces, setup journals, and project retrospectives — alongside
shorter concept notes, forward-looking design snapshots, and a reference
index. Field notes are kept as originally written, with errata appended
where later review found mistakes; see Conventions for where that rule
does not apply.

## Index

- **[pii-designed-2026/](./pii-designed-2026/)** · 2026-04 —
  Design snapshot for a production-oriented Korean PII detection and
  masking architecture. Three documents: the overall design (regex →
  encoder NER pipeline, deterministic per-session mapping, fail-closed),
  a Go + ONNX Runtime + CPU deployment guide, and a decoder-based
  alternative with evaluation methodology. *Forward-looking design, not
  a retrospective.*
- **[2025/](./2025/)** · 2025 —
  Short concept notes taken while reading papers and research text, in
  two tracks: lexical retrieval (TF-IDF → BM25 → vector search → RRF)
  and the probability-model lineage running from Bayes' theorem through
  Markov chains to Diffusion. *Korean bodies.* Unlike the field-note
  folders, later corrections are folded into the body rather than kept
  as Errata.
- **[google-custom-search-mcp-2025/](./google-custom-search-mcp-2025/)** · 2025-06 —
  Single-file MCP server (FastMCP) exposing Google Custom Search together
  with page-body extraction: a reused-chromium browser pool, anti-detection
  context setup, heavy-resource blocking, and trafilatura extraction.
  *A code artifact rather than a note* — kept for the browser-pool and
  crawl-setup pattern.
- **[pii-identification/](./pii-identification/)** · 2024-05 ~ 2024-08 —
  Series documenting an end-to-end Korean-language PII detection model
  project: GPU driver setup, dataset collection, model training, evaluation,
  and service deployment. Organized as a 5-chapter main sequence plus
  Appendix and Notes. *Korean, partially published.* See the
  [series index](./pii-identification/) for the full outline.
- **[papers/](./papers/)** · ongoing —
  Link-only index of papers, standards, and references, grouped by topic
  (architecture, training, retrieval, and so on). PDFs are not hosted here
  for copyright reasons; only links are kept.

## Language policy

The meta layer of this repository (this README, folder names, per-document
summary blocks) is written in English. Document bodies are kept in the
language they were originally written in — mostly Korean.

This is deliberate:

- Translating the bodies would flatten the nuance of the original debugging
  trail. Phrases like "설치를 필수적으로 해야 하는지 모르겠으나 설치함"
  ("not sure if this is strictly required, installed anyway") read
  differently after being smoothed into idiomatic English, and that texture
  is part of what makes these notes honest rather than polished.
- Korean-language field notes on niches such as H100 driver setup are
  relatively scarce online. Preserving the originals keeps them useful for
  Korean-speaking readers without costing English-speaking readers much —
  the summary block at the top of each document explains what the note is
  about and what to expect inside.

## Conventions

- **Top-level folders:** kebab-case English. Typically correspond to a
  project, topic, or multi-document series. A series folder has its own
  `README.md` acting as the series index.
- **Within a series:** Documents are numbered sequentially (`01-`, `02-`,
  …) with kebab-case descriptive names. Ordering reflects project timeline.
- **Index order:** The index in this README is reverse-chronological
  (newest first) so "what's latest" is immediately visible on landing.
  Standing indexes with no single date sit at the end.
- **Preservation:** In the field-note folders the original author's
  judgment, tentative phrasing, and mistakes are preserved in each
  document's body. The body is a historical record.
- **Errata:** In those same folders, errors, outdated steps, and omissions
  discovered after the fact go in a separate `Errata` section at the bottom
  of each document — never by silently editing the original body.
- **Exception, concept notes:** `2025/` collects short concept notes rather
  than a dated work trail, so there is no original session to preserve.
  Corrections found in later review are folded into the body and each note
  is kept readable as one finished piece; what changed when is left to the
  git history.
- **Per-document header:** Each document starts with a short English
  summary block plus a `Language` / original-date line, so readers landing
  from GitHub search can immediately judge relevance.

## Tooling

The docx-to-markdown conversion for each document, and the series-level
README pages, were produced with Claude (Anthropic) assistance under the
explicit goal of preserving the original body text as written; content
edits are logged per document in `본문 수정 내역` and later corrections in
`Errata`. The `2025/` concept notes were revised with the same assistance,
but under the folded-in policy described above rather than the preservation
one.

## License

본 레포의 글과 문서는 [Creative Commons Attribution 4.0
International (CC BY 4.0)](./LICENSE) 라이센스로 배포합니다. 인용·재게시·
번역·개작 모두 허용되나, 저자명(skkim-01)과 원본 링크를 함께 표시해
주시기 바랍니다.

All written content in this repository is licensed under
[CC BY 4.0](./LICENSE). You may share and adapt freely — including
commercially — provided you credit the author (skkim-01) and link back
to the original source.
