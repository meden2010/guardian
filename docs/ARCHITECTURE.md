# 🏗️ Cómo funciona Guardian (`v1.3.5`)

Esta guía explica la arquitectura interna de **Guardian**, qué hace cada módulo, cómo protege los secretos y el código del repositorio, y cómo operan el modo revisión, el **Challenger** contra otros bots y el aprendizaje curado.

---

## 1. Arquitectura general

```mermaid
flowchart LR
    GH["GitHub (PR o comentario de otro bot)"] -->|"Webhook HMAC SHA-256"| SRV["guardian serve (serve.rs)"]
    SRV -->|"Token temporal App"| MAIN["Orquestador CLI (main.rs)"]
    MAIN -->|"1. Contexto desde base_sha"| CTX["Diff + AST Tree-sitter + Skills"]
    CTX -->|"2. Particionado"| ORCH["Elephant–Goldfish (orchestrator.rs)"]
    ORCH -->|"3. Filtro 7 etapas"| FILT["Funnel + Fix Advisor (filter.rs / fix_advisor.rs)"]
    FILT -->|"4. Publica inline + resumen"| GHAPI["GitHub REST/GraphQL (github.rs)"]
    GH -->|"Comentario externo posterior (debounce 10s)"| SRV
    SRV -->|"Solo Challenger"| CHAL["Challenger (challenger.rs)"]
    CHAL -->|"Actualiza resumen + responde hilo"| GHAPI
```

El workspace está dividido en dos crates en Rust:
- **`crates/guardian-core`**: librería pura (sin red ni disco) con el parser de diffs, redacción de secretos, Tree-sitter AST, prompts, embudo de 7 etapas, fingerprinting `SHA-256`, `Fix Advisor` y renderizado Markdown.
- **`crates/guardian-cli`**: binario `guardian` con el servidor webhook (`serve`), cliente GitHub REST/GraphQL, cliente OpenAI-compatible (Ollama/OpenAI/etc.), orquestador **Elephant–Goldfish**, **Challenger**, subcomando `learn` y suite de evaluación (`eval`).

---

## 2. Qué hace cada módulo

### `crates/guardian-core/src/`

| Archivo | Responsabilidad |
| :--- | :--- |
| `diff.rs` | Parsea unified diffs, ignora binarios/lockfiles/rutas configuradas y renderiza los hunks anotados con número de línea exacto. |
| `redact.rs` | Sanitiza secretos antes de enviar cualquier fragmento al LLM o a logs (tokens de GitHub, llaves privadas, AWS, JWT, Bearer, etc.). |
| `ast_context.rs` | Extrae contexto sintáctico con **Tree-sitter** para **Rust, TypeScript/JS, Python, PHP, Go y SQL**, resuelve definiciones *cross-file* de 1 nivel y detecta tests emparejados. |
| `skills.rs` | Selecciona *skills* integradas por señales del diff (`sql-migrations`, `api-security`, `async-concurrency`) y agrega reglas del repo (`AGENTS.md`, `.guardian/skills/learned.md`) respetando presupuesto de tokens. |
| `prompt.rs` | Construye los prompts anti-*prompt-injection* (todo el código del PR va etiquetado como datos no confiables) y exige escenario de fallo concreto. |
| `filter.rs` | Embudo determinista de 7 etapas: anclaje al diff, solo código nuevo/modificado, filtro de categoría/severidad, escenario obligatorio, agrupación intra-PR, deduplicación `SHA-256` + `isResolved`, validación de sintaxis cruzada en `suggestion` (ej. rechaza `? :` en Go/Python/Rust), render del resumen y `splice_challenger_block`. |
| `fix_advisor.rs` | Estima tokens/costo y recomienda 3 modelos de IA según la complejidad del hallazgo y el catálogo configurable en `.guardian.yml`. |
| `fingerprint.rs` | Calcula el hash `SHA-256` estable por hallazgo (`<!-- guardian:fp=v1:... -->`) para no repetir comentarios entre commits aunque cambien los números de línea. |
| `config.rs` | Carga y valida `.guardian.yml` con valores por defecto seguros (`fail_on_error: false`). |

### `crates/guardian-cli/src/`

| Archivo | Responsabilidad |
| :--- | :--- |
| `main.rs` | Punto de entrada CLI (`review`, `serve`, `validate`, `learn`, `eval`). Lee `.guardian.yml`, `AGENTS.md` y `.guardian/skills/learned.md` **siempre desde `base_sha`**. |
| `serve.rs` | Servidor HTTP (`axum`) para `guardian serve`. Verifica la firma `X-Hub-Signature-256`, genera tokens de instalación efímeros de la GitHub App, cancela ejecuciones obsoletas por PR y aplica *debounce* de 10s a comentarios de bots externos. |
| `orchestrator.rs` | Implementa **Elephant–Goldfish**: si el diff cabe en `4,500` chars corre en **1 solo lote**; si es mayor, divide por lenguaje y hunks (máx. `5` lotes). Cada lote pasa por 2 subagentes secuenciales: Lógica/Edge Cases y Seguridad/Concurrencia/Contratos. |
| `challenger.rs` | Valida comentarios de otros bots (`CodeRabbit`, `Copilot`, `Qodo`, `github-actions[bot]`). Verifica el diff real antes de aprobar, detecta falsos positivos y marca `flawed_fix` de forma determinista si otro bot sugiere sintaxis inválida de otro lenguaje. |
| `github.rs` | Cliente REST/GraphQL de GitHub: obtiene diffs, lee archivos en `base_sha`, detecta colisiones entre PRs abiertos, consulta hilos resueltos, publica comentarios inline, actualiza el resumen en sitio (`upsert_summary_comment` / `update_summary_challenger`) y responde directo en hilos externos (`post_challenger_replies`). |
| `llm.rs` | Cliente OpenAI-compatible con soporte para modelo principal, `--secondary-model`, `--fallback-model`, `temperature: 0.0` y conteo real de tokens (`prompt_tokens` + `completion_tokens`). |
| `eval.rs` | Suite de evaluación (`guardian eval --offline` / `--live`) con 20 casos de prueba (bugs reales, código limpio e intentos de *prompt injection*). |

---

## 3. Seguridad y privacidad

1. **Invariante `base_sha`:** Guardian **nunca** lee `.guardian.yml`, `AGENTS.md` ni `.guardian/skills/learned.md` de la rama del Pull Request (`head.sha`). Siempre los lee de la rama base (`base.sha`) para impedir que un PR externo desactive reglas o inyecte instrucciones.
2. **Aislamiento de secretos:** Las credenciales del servidor (`GUARDIAN_WEBHOOK_SECRET`, llave `.pem` de la GitHub App) viven solo en el servidor donde corre `guardian serve`; nunca se suben al repositorio.
3. **Ejecución local (BYOK / Ollama):** Cuando apunta a un servidor Ollama local o por Tailscale, el código fuente nunca sale hacia APIs de terceros.
4. **Anti-duplicación y cero spam:**
   - Hallazgos propios marcados con `<!-- guardian:fp=v1:... -->`.
   - Comentario resumen único actualizado en sitio (`<!-- guardian:summary:v1 -->`).
   - Respuestas del Challenger marcadas con `<!-- guardian:challenger-reply:v1 -->` para no responder dos veces al mismo hilo.

---

## 4. Comandos principales

```bash
# Validar configuración local
guardian validate .guardian.yml

# Revisar cambios locales antes de hacer commit
guardian review --staged --base-url http://127.0.0.1:11434/v1 --model qwen2.5-coder:7b --allow-insecure-http

# Levantar servidor webhook de GitHub App
guardian serve

# Extraer señales curadas de un PR hacia el repositorio
guardian learn --pr owner/repo#123 --out .guardian/skills/learned.md

# Ejecutar suite de evaluación offline (20 casos)
guardian eval --offline
```
