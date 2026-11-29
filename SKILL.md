---
name: guardian-code-review
description: Run local pre-PR code reviews with Guardian (`guardian review --staged` or `--base main`) to detect bugs, security vulnerabilities, concurrency issues, error-handling gaps, and breaking changes with low noise and AI Fix Advisor prompts.
---

# Guardian Local Code Review Skill

Use this skill when the user asks to review staged changes, compare their branch against `main`, or run Guardian locally before opening a Pull Request.

## Prerequisites

- The `guardian` binary is installed on `PATH` (or built via `cargo run -p guardian-pr-cli -- ...`).
- An OpenAI-compatible LLM endpoint is configured via `--base-url` / `GUARDIAN_LLM_BASE_URL` and `--model` / `GUARDIAN_LLM_MODEL` (for example local Ollama at `http://localhost:11434/v1` with `qwen2.5-coder:7b`, or a remote BYOK API with `GUARDIAN_LLM_API_KEY`).

## Standard Workflows

### 1. Review staged changes before committing
```bash
guardian review --staged --dry-run --model "${GUARDIAN_LLM_MODEL:-qwen2.5-coder:7b}" \
  --base-url "${GUARDIAN_LLM_BASE_URL:-http://localhost:11434/v1}"
```

### 2. Review current branch against `main`
```bash
guardian review --base main --dry-run --model "${GUARDIAN_LLM_MODEL:-qwen2.5-coder:7b}" \
  --base-url "${GUARDIAN_LLM_BASE_URL:-http://localhost:11434/v1}"
```

### 3. Deep multi-agent review (parallel Logic + Security/Contracts + Critic verifier)
Add `--deep` when reviewing security-sensitive, concurrent, or migration changes:
```bash
guardian review --base main --deep --dry-run --model "${GUARDIAN_LLM_MODEL:-gpt-4o-mini}"
```

### 4. Validate repository configuration
```bash
guardian validate .guardian.yml
```

## Interpreting Results

- Guardian enforces a 7-stage deterministic noise funnel across 9 categories (`bug`, `edge_case`, `security`, `concurrency`, `resource_leak`, `performance`, `error_handling`, `breaking_change`, `rule_violation`).
- Each finding includes a concrete failure `scenario`, an optional `suggestion`, and an **AI Fix Advisor** block with 3 model options, estimated tokens/cost, and a copyable fix prompt.
- Present findings to the user clearly and ask before applying code fixes unless they explicitly asked you to fix them.
