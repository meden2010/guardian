<p align="center">
  <img src="assets/guardian-icon.png" alt="Icono de Guardian" width="112" />
</p>

<h1 align="center">Guardian</h1>

<p align="center">
  <strong>Revisor de PRs open source en Rust, *zero-infra* y BYOK</strong> — orquestación Elephant–Goldfish, contexto AST con Tree-sitter, Challenger contra otros bots y embudo determinista de 7 etapas.
</p>

<p align="center">
  <a href="README.md">Read in English</a> ·
  <a href="docs/ARCHITECTURE.md">Arquitectura y Módulos</a> ·
  <a href="PRIVACY.md">Privacidad y Datos</a> ·
  <a href="SECURITY.md">Modelo de Seguridad</a> ·
  <a href="CONTRIBUTING.md">Contribuir</a>
</p>

<p align="center">
  <img src="assets/guardian-processing.svg" alt="Caballero de Guardian partiendo bugs entrantes" width="336" height="120" />
</p>

## ¿Por qué Guardian (`v1.3.5`)?

La mayoría de revisores con IA inundan los Pull Requests con reglas de estilo, líneas inventadas y comentarios repetidos en cada commit. Guardian combina la arquitectura **Elephant–Goldfish** con un **embudo determinista de 7 etapas** en Rust:

1. **Anclaje al diff:** descarta rutas o líneas alucinadas por el LLM.
2. **Solo código del PR:** ignora quejas sobre código legado intacto.
3. **Filtro de categoría y severidad:** enfocado en bugs reales (`bug`, `edge_case`, `security`, `concurrency`, `resource_leak`, `breaking_change`, etc.).
4. **Escenario concreto obligatorio:** sin explicaciones vagas ("podría fallar").
5. **Agrupación intra-PR y deduplicación `(path, line)`:** colapsa patrones repetidos entre subagentes.
6. **Deduplicación `SHA-256` + GraphQL `isResolved` + validación de sintaxis:** nunca reabre hilos resueltos y bloquea sugerencias con sintaxis cruzada inválida (ej. `? :` en Go/Python/Rust).
7. **`guardian-ignore` y tope máximo de comentarios** por PR.

## Capacidades principales

- **Elephant–Goldfish:** Diffs pequeños (`<= 4,500` chars) corren en **1 solo lote**; PRs grandes se dividen por lenguaje y hunks (tope `5` lotes) con 2 subagentes (Lógica/Edge Cases y Seguridad/Concurrencia/Contratos).
- **Challenger Reactivo:** Valida comentarios de otros bots (`CodeRabbit`, `Copilot`, `Qodo`, etc.) tanto en la revisión inicial como por webhook (`debounce` de `10s`), actualizando el resumen **y** respondiendo directo en cada hilo (`✅ Validado`, `⚠️ Falso positivo`, `⚠️ Riesgo en sugerencia`).
- **AST Tree-sitter + Colisiones entre PRs:** Soporta **Rust, TypeScript/JS, Python, PHP, Go y SQL** con resolución *cross-file* y aviso de colisiones contra otros PRs abiertos.
- **Fix Advisor Auto + Tokens reales:** Recomienda 3 modelos por hallazgo con costo estimado (`≈`) y reporta los tokens reales consumidos y duración de Guardian.
- **Aprendizaje curado (`guardian learn`):** Extrae señales por repositorio hacia `.guardian/skills/learned.md` (siempre leído desde `base_sha`).

## Inicio rápido en 5 minutos

### 1. Agrega `.guardian.yml` en tu rama principal (`main`)

```yaml
version: 1
language: es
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
    text: "Valida siempre denominadores distintos de cero en cálculos de facturación."
behavior:
  suggestions: true
  fail_on_error: false
```

Puedes validarlo localmente en cualquier momento con `guardian validate .guardian.yml`.

### 2. Agrega `.github/workflows/guardian.yml`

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

> **¿Modelo local con Ollama / vLLM en runner autoalojado?**
> Pasa `base_url: http://<host>:11434/v1`, `model: qwen2.5-coder:7b` y `allow_insecure_http: "true"` — tu código nunca sale de tu red privada.

## Qué NO hace Guardian

- **No revisa estilo, formato ni lint** (usa `clippy`, `eslint`, `ruff` o `phpstan`).
- **No tiene servidor SaaS ni telemetría** (ver [PRIVACY.md](PRIVACY.md)).
- **No hace commits automáticos** — publica revisiones `COMMENT` y bloques nativos ```` ```suggestion ```` de 1 clic para que un humano apruebe.
- **No ejecuta código del PR** — lee `.guardian.yml` exclusivamente desde `base_sha` y archivos pasivamente vía API de GitHub.

## Licencia

Licencia dual `MIT OR Apache-2.0` ([LICENSE-MIT](LICENSE-MIT)).
