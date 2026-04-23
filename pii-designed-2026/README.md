# PII Designed 2026

> 🇰🇷 **한국어 버전**: [README.ko.md](./README.ko.md)

> **Period**: 2026-04 — current design snapshot
>
> **TL;DR** — A small set of design documents describing a production-oriented
> Korean PII detection and masking architecture, written in 2026-04. Three
> documents: (1) the overall design — regex for deterministic entities →
> encoder NER for semantic entities, session-scoped deterministic mapping,
> fail-closed by default; (2) a deployment guide for the encoder NER service
> on Go + ONNX Runtime + CPU; (3) an alternative path built on a PII-capable
> decoder (open-weight + tool-calling), with an evaluation methodology for
> comparing the two approaches. These are forward-looking design snapshots —
> not a project retrospective. Implementation specifics tied to the
> operational stack (hosting, storage keys, audit wiring) are intentionally
> out of scope.

## At a glance

| # | Document | Focus |
|---|---|---|
| 01 | [Design](./01-pii-detection-design.md) | Two-stage sequential pipeline (regex → encoder NER), deterministic per-session mapping, fail-closed policy, entity registration/extension |
| 02 | [NER Deployment](./02-pii-ner-deployment.md) | Go + ONNX Runtime + CPU service: session-pool pattern, tokenizer choice, CGO memory management, Docker multi-stage build, monitoring |
| 03 | [Decoder Alternative](./03-pii-decoder-alternative.md) | PII-capable decoder (open-weight + tool-calling) as alternative path; tool-enforced span validation; evaluation methodology for comparing approaches |

## How the three relate

- **01 is the contract.** It fixes the design constraints (CPU, low-latency, deterministic, fail-closed) and the architecture (regex → encoder NER). 02 and 03 both answer to it.
- **02 is the primary implementation path.** The encoder NER service is the default semantic stage. It's the most operationally boring choice, which is the point.
- **03 is an alternative, not a replacement.** When a target domain has no training data for encoder NER, a PII-capable decoder (defined strictly as *open-weight + tool-calling*) can substitute for the semantic stage, with the regex stage unchanged. Closed-weight APIs are excluded — PII must not cross an external API boundary. 03 also defines the evaluation framework for comparing the two paths.

## Scope boundary

What these documents cover:

- Design decisions and their rationale
- Architecture diagrams and pipeline stages
- Deployment patterns for the encoder NER path
- Alternative path via PII-capable decoder, with evaluation methodology

What they deliberately do not cover:

- Any upstream/downstream system the PII layer integrates with. The PII layer is documented as a standalone component.
- Hosting choices, storage keys, audit logging — these belong to the operational stack, not the design.
- Benchmark numbers. 03 specifies *how* to measure; actual numbers are workload-dependent and must be gathered per deployment.
