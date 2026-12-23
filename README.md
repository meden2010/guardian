<p align="center">
  <img src="assets/guardian-icon.png" alt="Guardian icon" width="112" />
</p>

<h1 align="center">Guardian</h1>

<p align="center">
  <strong>Low-noise, zero-infra, BYOK open-source PR reviewer in Rust</strong> — Elephant–Goldfish orchestration, Tree-sitter AST context, Challenger validation against other bots, and a deterministic 7-stage noise funnel.
</p>

<p align="center">
  <a href="README.es.md">Leer en Español</a> ·
  <a href="docs/ARCHITECTURE.md">Architecture & Modules (ES)</a> ·
  <a href="PRIVACY.md">Privacy & Data Handling</a> ·
  <a href="SECURITY.md">Security Model</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

<p align="center">
  <img src="assets/guardian-processing.svg" alt="Guardian knight slicing incoming bugs" width="336" height="120" />
</p>

## Why Guardian (`v1.4.0`)?

Most AI PR reviewers flood pull requests with style nitpicks, hallucinated line numbers, and repeated comments on every push. Guardian combines **Elephant–Goldfish orchestration** with a **deterministic 7-stage noise funnel** in Rust:

```text
PR Diff + Tree-sitter AST Context (Rust / TS / Python / PHP / Go / SQL) + Open PR Collisions
   │
   ▼
Secret Redaction ([REDACTED:...]) ──▶ Elephant–Goldfish (1 batch <= 4.5k chars, or language/hunk batches)
   │                                   ├─ Subagent 1: Logic, Edge Cases & Performance
   │                                   └─ Subagent 2: Security, Concurrency & Contracts
   ▼
7-Stage Deterministic Funnel + Fix Advisor Auto:
  1. Diff anchor check (drops hallucinated paths/lines)
  2. Introduced-by-PR check (drops legacy code complaints)
  3. Category & severity gate (bug, edge_case, security, concurrency, resource_leak, ...)
  4. Concrete failure scenario required (no vague warnings)
  5. Intra-PR pattern grouping & cross-subagent `(path, line)` deduplication
  6. SHA-256 + GraphQL isResolved deduplication + cross-language suggestion syntax check
  7. Inline `guardian-ignore` & comment cap
   │
   ▼
Atomic PR Review + 1-Click ```suggestion``` + Reactive Challenger (summary & thread replies) + Token Metrics
```

## Key Capabilities

- **Elephant–Goldfish Orchestration:** Small diffs (`<= 4,500` chars) run in a single batch to minimize latency and VRAM swaps; larger PRs are partitioned by language and hunks (capped at 5 batches).
- **Reactive Challenger:** Validates comments from external bots (`CodeRabbit`, `Copilot`, `Qodo`, etc.) both during the PR run and reactively via webhook (`10s` debounce), updating the summary and replying directly in each bot thread (`✅ Validado`, `⚠️ Falso positivo`, `⚠️ Riesgo en sugerencia`).
- **Fix Advisor Auto:** Recommends 3 AI models per finding based on complexity/category with estimated tokens, cost, and a copyable fix prompt.
- **Curated Repo Learning (`guardian learn`):** Extracts resolved/external signals per repository into `.guardian/skills/learned.md` (always read from `base_sha`).
- **Self-Hosted GitHub App (`guardian serve`) or GitHub Action (`meden2010/guardian@v1`):** Run locally with Ollama (`qwen2.5-coder:7b` / `gemma4:e4b`) or any OpenAI-compatible endpoint.

## 5-Minute Quickstart

### 1. Add `.guardian.yml` to your default branch (`main`)

```yaml
version: 1
language: en # or "es"
review:
  min_severity: medium
  max_comments: 6
  ignore_paths:
    - "docs/**"
    - "migrations/**"
limits:
  max_files: 30
rules:
  - id: guard-zero-div
    text: "Always guard against zero divisors in billing and pricing calculations."
behavior:
  suggestions: true
  fail_on_error: false
```

Validate it locally anytime with `guardian validate .guardian.yml`.

### 2. Add `.github/workflows/guardian.yml`

```yaml
name: Guardian Review

on:
  pull_request:
    types: [opened, synchronize, reopened, ready_for_review]

permissions:
  contents: read
  pull-requests: write
  checks: write

concurrency:
  group: guardian-${{ github.event.pull_request.number }}
  cancel-in-progress: true

jobs:
  review:
    runs-on: ubuntu-latest
    steps:
      - uses: meden2010/guardian@v1
        with:
          model: gpt-4o-mini
          api_key: ${{ secrets.GUARDIAN_LLM_API_KEY }}
```

> **Using a local model (Ollama / vLLM) on a private self-hosted runner?**
> Pass `base_url: http://<host>:11434/v1`, `model: qwen2.5-coder:7b`, and `allow_insecure_http: "true"` — zero code leaves your network.

## What Guardian Does NOT Do

- **No style, formatting, or linter rules** — use `clippy`, `eslint`, `ruff`, or `phpstan`.
- **No SaaS backend or telemetry** — your code only travels from your runner to your configured LLM endpoint.
- **No automatic commits** — Guardian posts `COMMENT` reviews and safe 1-click ```` ```suggestion ```` blocks for humans to approve.
- **No untrusted code execution** — never requires `actions/checkout` on PR heads; `.guardian.yml` is always read from `base_sha`.

## CLI Commands & Provider Presets (`--provider`)

Guardian supports `--provider` (`GUARDIAN_LLM_PROVIDER`) presets across OpenAI-compatible APIs, native Anthropic `/v1/messages`, and local subscription CLIs:

- **API / Cloud presets:** `openai`, `anthropic` (`ANTHROPIC_API_KEY`), `nous` (`NOUS_API_KEY` or Hermes OAuth proxy), `xai` (`XAI_API_KEY` or Hermes OAuth proxy), `openrouter`, `gemini`, `ollama`
- **Subscription CLI adapters:** `claude-cli` (`claude -p`), `agy-cli` (`agy`), `hermes-cli` (`hermes`), or `hermes` (Hermes OAuth proxy at `127.0.0.1:8645`)

```bash
# Local staged review with Nous Portal (via `hermes proxy start --provider nous` or NOUS_API_KEY)
guardian review --provider nous --model qwen/qwen4-35b-a3b --staged

# Local review with Anthropic API or Claude Code subscription CLI
guardian review --provider anthropic --model claude-sonnet-4-5 --staged
guardian review --provider claude-cli --model sonnet --staged

# Self-hosted GitHub App webhook server (supports `--deep`, `/guardian review` comments, and concurrency limits)
guardian serve --provider nous --model qwen/qwen4-35b-a3b --deep \
  --app-id 123456 --app-private-key-file ./guardian-rev.pem --webhook-secret "$GUARDIAN_WEBHOOK_SECRET"

guardian review --use nous --staged
guardian providers
guardian learn --pr owner/repo#123 --out .guardian/skills/learned.md
guardian validate .guardian.yml
guardian doctor --provider nous --check-network
guardian eval --offline
```

## Architecture

- [`guardian-core`](crates/guardian-core): Pure Rust library (diff parsing, secret redaction, Tree-sitter AST context for Rust/TS/Python/PHP/Go/SQL, prompt builder, 7-stage filter, Fix Advisor, config validator, SHA-256 fingerprinting).
- [`guardian-cli`](crates/guardian-cli): Single static CLI binary, webhook server (`guardian serve`), Elephant–Goldfish orchestrator, Challenger, `learn`, and GitHub Composite Action (`action.yml`).
- Full walkthrough (ES): [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## License

Dual-licensed under either of:

- Apache License, Version 2.0
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.
