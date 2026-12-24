//! Self-hosted GitHub App webhook server (`guardian serve`).
//! Listens for `pull_request` webhooks, verifies `X-Hub-Signature-256`, mints
//! short-lived GitHub App installation tokens, and dispatches PR reviews with
//! per-PR concurrency cancellation.

use std::collections::HashMap;
use std::fs;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::Args;
use hmac::{Hmac, Mac};
use jsonwebtoken::{encode, Algorithm, EncodingKey, Header};
use reqwest::header::{ACCEPT, AUTHORIZATION, USER_AGENT};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use sha2::Sha256;
use tokio::sync::{Mutex, Semaphore};
use tokio::task::AbortHandle;

use crate::github::{GitHubClient, PrRef};
use crate::llm::{build_llm_client, resolve_provider, validate_base_url, LlmProviderKind};
use crate::profiles::parse_provider_name;
use crate::{
    execute_challenger_with_token, execute_review_with_token, CliConfigOverrides, CliSeverity,
    ReviewExecutionParams,
};

type HmacSha256 = Hmac<Sha256>;
type InFlightMap = Arc<Mutex<HashMap<String, (u64, AbortHandle, u64)>>>;
type DebounceMap = Arc<Mutex<HashMap<String, (u64, AbortHandle)>>>;

#[derive(Debug, Args)]
pub struct ServeArgs {
    /// Socket address to bind the webhook HTTP server
    #[arg(long, env = "GUARDIAN_SERVE_BIND", default_value = "127.0.0.1:8787")]
    pub bind: SocketAddr,

    /// GitHub App webhook secret for verifying `X-Hub-Signature-256`
    #[arg(long, env = "GUARDIAN_WEBHOOK_SECRET")]
    pub webhook_secret: String,

    /// GitHub App ID (numeric)
    #[arg(long, env = "GUARDIAN_APP_ID")]
    pub app_id: u64,

    /// GitHub App PEM private key string (or use `--app-private-key-file`)
    #[arg(long, env = "GUARDIAN_APP_PRIVATE_KEY")]
    pub app_private_key: Option<String>,

    /// Path to GitHub App `.pem` private key file
    #[arg(long, env = "GUARDIAN_APP_PRIVATE_KEY_FILE")]
    pub app_private_key_file: Option<PathBuf>,

    /// Named provider profile from `~/.guardian/profiles.yml` (e.g. `--use nous`)
    #[arg(long = "use", env = "GUARDIAN_PROFILE")]
    pub use_profile: Option<String>,

    /// Path to local provider profiles YAML (defaults to `~/.guardian/profiles.yml`)
    #[arg(long, env = "GUARDIAN_PROFILES_FILE")]
    pub profiles_file: Option<PathBuf>,

    /// LLM / subscription provider preset (`nous`, `xai`, `hermes`, `ollama`, `openai`, `openrouter`, `gemini`, `anthropic`, `claude-cli`, `agy-cli`, `hermes-cli`)
    #[arg(long, env = "GUARDIAN_LLM_PROVIDER", value_enum)]
    pub provider: Option<LlmProviderKind>,

    /// Optional fallback provider tried automatically if the primary provider fails
    #[arg(long, env = "GUARDIAN_LLM_FALLBACK_PROVIDER", value_enum)]
    pub fallback_provider: Option<LlmProviderKind>,

    /// OpenAI-compatible base URL (e.g. `http://127.0.0.1:11434/v1`)
    #[arg(
        long,
        env = "GUARDIAN_LLM_BASE_URL",
        default_value = "https://api.openai.com/v1"
    )]
    pub base_url: String,

    /// Model identifier used for reviews
    #[arg(long, env = "GUARDIAN_LLM_MODEL")]
    pub model: String,

    /// Optional fallback model tried automatically if the primary model fails
    #[arg(long, env = "GUARDIAN_LLM_FALLBACK_MODEL")]
    pub fallback_model: Option<String>,

    /// Optional separate model for Subagent 2 (Security/Contracts) in `--deep` mode
    #[arg(long, env = "GUARDIAN_LLM_SECONDARY_MODEL")]
    pub secondary_model: Option<String>,

    /// Name of environment variable containing the LLM API key (optional for local servers)
    #[arg(long, default_value = "GUARDIAN_LLM_API_KEY")]
    pub api_key_env: String,

    /// Allow plain `http://` for trusted LAN / Tailscale / localhost inference servers
    #[arg(long, env = "GUARDIAN_ALLOW_INSECURE_HTTP")]
    pub allow_insecure_http: bool,

    /// Default language override (falls back to `.guardian.yml`)
    #[arg(long, env = "GUARDIAN_LANGUAGE")]
    pub language: Option<String>,

    /// Default minimum severity override (falls back to `.guardian.yml`)
    #[arg(long, env = "GUARDIAN_MIN_SEVERITY", value_enum)]
    pub min_severity: Option<CliSeverity>,

    /// Default max comments override (falls back to `.guardian.yml`)
    #[arg(long, env = "GUARDIAN_MAX_COMMENTS")]
    pub max_comments: Option<usize>,

    /// Default max files override (falls back to `.guardian.yml`)
    #[arg(long, env = "GUARDIAN_MAX_FILES")]
    pub max_files: Option<usize>,

    /// Disable native GitHub ```suggestion blocks
    #[arg(long, env = "GUARDIAN_NO_SUGGESTIONS")]
    pub no_suggestions: bool,

    /// Enable deep multi-agent analysis for all webhook reviews
    #[arg(long, env = "GUARDIAN_DEEP")]
    pub deep: bool,

    /// Enable Critic verification pass to drop false positives for all webhook reviews
    #[arg(long, env = "GUARDIAN_CRITIC")]
    pub critic: bool,

    /// Maximum concurrent PR reviews running simultaneously
    #[arg(long, env = "GUARDIAN_MAX_CONCURRENT_REVIEWS", default_value_t = 2)]
    pub max_concurrent_reviews: usize,

    /// HTTP request timeout in seconds for LLM calls
    #[arg(long, env = "GUARDIAN_TIMEOUT_SECS", default_value_t = 240)]
    pub timeout_secs: u64,

    /// Override GitHub REST API base URL (used for GitHub Enterprise or testing)
    #[arg(long, env = "GITHUB_API_URL", default_value = "https://api.github.com")]
    pub github_api_url: String,
}

#[derive(Clone)]
struct ServerState {
    webhook_secret: Vec<u8>,
    app_id: u64,
    private_key_pem: String,
    http: Client,
    github_api_url: String,
    use_profile: Option<String>,
    profiles_file: Option<PathBuf>,
    llm_provider: Option<LlmProviderKind>,
    fallback_provider: Option<LlmProviderKind>,
    llm_base_url: String,
    model: String,
    fallback_model: Option<String>,
    secondary_model: Option<String>,
    api_key_env: String,
    allow_insecure_http: bool,
    timeout_secs: u64,
    overrides: CliConfigOverrides,
    in_flight: InFlightMap,
    challenger_debounce: DebounceMap,
    next_task_id: Arc<AtomicU64>,
    review_semaphore: Arc<Semaphore>,
}

#[derive(Debug, Serialize)]
struct AppJwtClaims {
    iat: u64,
    exp: u64,
    iss: String,
}

#[derive(Debug, Deserialize)]
struct InstallationTokenResponse {
    token: String,
}

#[derive(Debug, Deserialize)]
struct PullRequestWebhook {
    action: String,
    number: u64,
    repository: WebhookRepo,
    installation: Option<WebhookInstallation>,
}

#[derive(Debug, Deserialize)]
struct WebhookRepo {
    full_name: String,
}

#[derive(Debug, Deserialize)]
struct WebhookInstallation {
    id: u64,
}

#[derive(Debug, Deserialize)]
struct WebhookUser {
    login: String,
    #[serde(rename = "type")]
    user_type: Option<String>,
}

#[derive(Debug, Deserialize)]
struct WebhookCommentBody {
    body: Option<String>,
    user: Option<WebhookUser>,
    #[serde(default)]
    author_association: Option<String>,
}

#[derive(Debug, Deserialize)]
struct WebhookPrRef {
    number: u64,
}

#[derive(Debug, Deserialize)]
struct WebhookIssueRef {
    number: u64,
    pull_request: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct BotCommentWebhook {
    action: String,
    repository: WebhookRepo,
    installation: Option<WebhookInstallation>,
    pull_request: Option<WebhookPrRef>,
    issue: Option<WebhookIssueRef>,
    review: Option<WebhookCommentBody>,
    comment: Option<WebhookCommentBody>,
}

fn is_external_bot(login: &str, user_type: Option<&str>) -> bool {
    let is_bot = user_type == Some("Bot") || login.ends_with("[bot]");
    is_bot && !login.to_ascii_lowercase().contains("guardian")
}

/// Extracts `(pr_spec, installation_id)` if a comment/review webhook came from an
/// external bot on a PR and has non-empty body text.
fn extract_bot_comment_pr(event: &str, body: &[u8]) -> Option<(String, u64)> {
    let payload: BotCommentWebhook = serde_json::from_slice(body).ok()?;
    let installation = payload.installation?;

    let (pr_number, author, text) = match event {
        "pull_request_review" if payload.action == "submitted" => {
            let pr = payload.pull_request?;
            let review = payload.review?;
            (pr.number, review.user?, review.body.unwrap_or_default())
        }
        "pull_request_review_comment" if payload.action == "created" => {
            let pr = payload.pull_request?;
            let comment = payload.comment?;
            (pr.number, comment.user?, comment.body.unwrap_or_default())
        }
        "issue_comment" if payload.action == "created" => {
            let issue = payload.issue?;
            issue.pull_request.as_ref()?;
            let comment = payload.comment?;
            (
                issue.number,
                comment.user?,
                comment.body.unwrap_or_default(),
            )
        }
        _ => return None,
    };

    if text.trim().is_empty() || !is_external_bot(&author.login, author.user_type.as_deref()) {
        return None;
    }

    Some((
        format!("{}#{}", payload.repository.full_name, pr_number),
        installation.id,
    ))
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ManualReviewCommand {
    pr_spec: String,
    installation_id: u64,
    force_deep: bool,
    use_profile: Option<String>,
    provider: Option<LlmProviderKind>,
    model: Option<String>,
}

/// Extracts a manual `/guardian review` command from an authorized collaborator's PR comment.
/// Supports `--deep`, `--use <profile>`, `--provider <preset>`, and `--model <model>`.
/// Security invariant: rejects/ignores `--base-url`, `--api-key-env`, or `--profiles-file` from comments.
fn extract_manual_review_command(event: &str, body: &[u8]) -> Option<ManualReviewCommand> {
    if event != "issue_comment" {
        return None;
    }
    let payload: BotCommentWebhook = serde_json::from_slice(body).ok()?;
    if payload.action != "created" {
        return None;
    }
    let installation = payload.installation?;
    let issue = payload.issue?;
    issue.pull_request.as_ref()?;
    let comment = payload.comment?;
    let author = comment.user?;
    if is_external_bot(&author.login, author.user_type.as_deref()) {
        return None;
    }
    let assoc = comment.author_association.as_deref().unwrap_or("");
    if !matches!(assoc, "OWNER" | "MEMBER" | "COLLABORATOR") {
        return None;
    }
    let text = comment.body.unwrap_or_default();
    let cmd_line = text
        .lines()
        .map(str::trim)
        .find(|line| line.to_ascii_lowercase().starts_with("/guardian review"))?;

    let mut force_deep = false;
    let mut use_profile: Option<String> = None;
    let mut provider: Option<LlmProviderKind> = None;
    let mut model: Option<String> = None;

    let tokens: Vec<&str> = cmd_line.split_whitespace().skip(2).collect();
    let mut i = 0;
    while i < tokens.len() {
        let tok = tokens[i];
        if tok.eq_ignore_ascii_case("--deep") {
            force_deep = true;
            i += 1;
        } else if tok.eq_ignore_ascii_case("--use") && i + 1 < tokens.len() {
            use_profile = Some(tokens[i + 1].to_string());
            i += 2;
        } else if tok.eq_ignore_ascii_case("--provider") && i + 1 < tokens.len() {
            provider = parse_provider_name(tokens[i + 1]).ok();
            i += 2;
        } else if tok.eq_ignore_ascii_case("--model") && i + 1 < tokens.len() {
            model = Some(tokens[i + 1].to_string());
            i += 2;
        } else if tok.to_ascii_lowercase().starts_with("--base-url")
            || tok.to_ascii_lowercase().starts_with("--api-key")
            || tok.to_ascii_lowercase().starts_with("--profiles-file")
        {
            // Reject unsafe override flags from PR comments.
            return None;
        } else {
            i += 1;
        }
    }

    Some(ManualReviewCommand {
        pr_spec: format!("{}#{}", payload.repository.full_name, issue.number),
        installation_id: installation.id,
        force_deep,
        use_profile,
        provider,
        model,
    })
}

/// Verifies GitHub's `X-Hub-Signature-256` (`sha256=<hex>`) in constant time.
pub fn verify_github_signature(secret: &[u8], body: &[u8], signature_header: Option<&str>) -> bool {
    let Some(header) = signature_header else {
        return false;
    };
    let Some(hex_sig) = header.trim().strip_prefix("sha256=") else {
        return false;
    };
    let Ok(sig_bytes) = hex::decode(hex_sig) else {
        return false;
    };
    let Ok(mut mac) = HmacSha256::new_from_slice(secret) else {
        return false;
    };
    mac.update(body);
    mac.verify_slice(&sig_bytes).is_ok()
}

/// Builds a short-lived RS256 GitHub App JWT valid for 9 minutes.
pub fn create_app_jwt(app_id: u64, private_key_pem: &str) -> Result<String> {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .context("system clock before UNIX_EPOCH")?
        .as_secs();
    let claims = AppJwtClaims {
        iat: now.saturating_sub(60),
        exp: now + 540,
        iss: app_id.to_string(),
    };
    let key = EncodingKey::from_rsa_pem(private_key_pem.as_bytes())
        .context("ERR_INVALID_APP_PRIVATE_KEY: failed parsing RSA PEM private key")?;
    encode(&Header::new(Algorithm::RS256), &claims, &key).context("failed signing GitHub App JWT")
}

async fn mint_installation_token(
    http: &Client,
    github_api_url: &str,
    app_id: u64,
    private_key_pem: &str,
    installation_id: u64,
) -> Result<String> {
    let jwt = create_app_jwt(app_id, private_key_pem)?;
    let url = format!(
        "{}/app/installations/{}/access_tokens",
        github_api_url.trim_end_matches('/'),
        installation_id
    );
    let resp = http
        .post(&url)
        .header(USER_AGENT, "guardian-pr-reviewer")
        .header(ACCEPT, "application/vnd.github+json")
        .header(AUTHORIZATION, format!("Bearer {jwt}"))
        .send()
        .await
        .context("ERR_GITHUB_APP_AUTH: failed requesting installation access token")?;

    if !resp.status().is_success() {
        bail!(
            "ERR_GITHUB_APP_AUTH: HTTP {} minting installation token for installation {}",
            resp.status(),
            installation_id
        );
    }
    let parsed: InstallationTokenResponse = resp
        .json()
        .await
        .context("failed parsing installation access token response")?;
    Ok(parsed.token)
}

fn load_private_key_pem(args: &ServeArgs) -> Result<String> {
    if let Some(inline) = &args.app_private_key {
        let trimmed = inline.trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.replace("\\n", "\n"));
        }
    }
    if let Some(path) = &args.app_private_key_file {
        let pem = fs::read_to_string(path)
            .with_context(|| format!("failed reading PEM file `{}`", path.display()))?;
        return Ok(pem);
    }
    bail!("ERR_MISSING_APP_PRIVATE_KEY: set GUARDIAN_APP_PRIVATE_KEY or --app-private-key-file");
}

pub async fn run_serve(args: ServeArgs) -> Result<()> {
    if args.webhook_secret.trim().is_empty() {
        bail!("ERR_MISSING_WEBHOOK_SECRET: GUARDIAN_WEBHOOK_SECRET must not be empty");
    }
    let resolved_llm = resolve_provider(args.provider, &args.base_url, &args.api_key_env)?;
    let validated_llm_url = if resolved_llm.base_url.starts_with("cli://") {
        resolved_llm.base_url.clone()
    } else {
        validate_base_url(&resolved_llm.base_url, args.allow_insecure_http)?
    };
    let private_key_pem = load_private_key_pem(&args)?;
    // Validate PEM key upfront so startup fails fast if misconfigured.
    let _ = create_app_jwt(args.app_id, &private_key_pem)?;

    if let Ok(probe_client) = build_llm_client(
        args.provider,
        &args.base_url,
        args.model.clone(),
        None,
        &args.api_key_env,
        args.allow_insecure_http,
        10,
    ) {
        if let Err(err) = probe_client.check_models_endpoint().await {
            tracing::warn!(error = %err, "Startup LLM /models probe failed (continuing)");
            eprintln!("Warning: LLM provider probe failed ({err})");
        } else {
            tracing::info!(provider = %resolved_llm.source_label, "LLM provider /models probe OK");
        }
    }

    let state = ServerState {
        webhook_secret: args.webhook_secret.as_bytes().to_vec(),
        app_id: args.app_id,
        private_key_pem,
        http: Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .build()?,
        github_api_url: args.github_api_url.trim_end_matches('/').to_string(),
        use_profile: args.use_profile,
        profiles_file: args.profiles_file,
        llm_provider: args.provider,
        fallback_provider: args.fallback_provider,
        llm_base_url: validated_llm_url,
        model: args.model,
        fallback_model: args.fallback_model,
        secondary_model: args.secondary_model,
        api_key_env: args.api_key_env,
        allow_insecure_http: args.allow_insecure_http,
        timeout_secs: args.timeout_secs,
        overrides: CliConfigOverrides {
            language: args.language,
            min_severity: args.min_severity,
            max_comments: args.max_comments,
            max_files: args.max_files,
            no_suggestions: args.no_suggestions,
            fail_on_error: false,
            deep: args.deep,
            critic: args.critic,
        },
        in_flight: Arc::new(Mutex::new(HashMap::new())),
        challenger_debounce: Arc::new(Mutex::new(HashMap::new())),
        next_task_id: Arc::new(AtomicU64::new(1)),
        review_semaphore: Arc::new(Semaphore::new(args.max_concurrent_reviews.max(1))),
    };

    let shutdown_state = state.clone();
    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind(args.bind)
        .await
        .with_context(|| format!("failed binding webhook server to `{}`", args.bind))?;

    println!(
        "Guardian v{} webhook server listening on http://{}/webhook (app_id={})",
        guardian_core::VERSION,
        args.bind,
        args.app_id
    );

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal(shutdown_state))
        .await
        .context("webhook server exited with error")?;

    Ok(())
}

fn build_router(state: ServerState) -> Router {
    Router::new()
        .route("/healthz", get(healthz_handler))
        .route("/webhook", post(webhook_handler))
        .layer(DefaultBodyLimit::max(2 * 1024 * 1024))
        .with_state(state)
}

async fn healthz_handler() -> impl IntoResponse {
    Json(serde_json::json!({
        "status": "ok",
        "version": guardian_core::VERSION
    }))
}

async fn webhook_handler(
    State(state): State<ServerState>,
    headers: HeaderMap,
    body: Bytes,
) -> impl IntoResponse {
    let sig = headers
        .get("x-hub-signature-256")
        .and_then(|v| v.to_str().ok());
    if !verify_github_signature(&state.webhook_secret, &body, sig) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(serde_json::json!({"error": "invalid webhook signature"})),
        );
    }

    let event = headers
        .get("x-github-event")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");

    if event == "ping" {
        return (
            StatusCode::OK,
            Json(serde_json::json!({"ok": true, "event": "ping"})),
        );
    }

    if matches!(
        event,
        "pull_request_review" | "pull_request_review_comment" | "issue_comment"
    ) {
        if let Some(cmd) = extract_manual_review_command(event, &body) {
            let pr_spec = cmd.pr_spec.clone();
            spawn_pr_review(&state, cmd).await;
            return (
                StatusCode::ACCEPTED,
                Json(serde_json::json!({"accepted": true, "mode": "manual_review", "pr": pr_spec})),
            );
        }

        let Some((pr_spec, installation_id)) = extract_bot_comment_pr(event, &body) else {
            return (
                StatusCode::OK,
                Json(serde_json::json!({"ok": true, "ignored_comment_event": event})),
            );
        };

        let pr_key = pr_spec.clone();
        let pr_key_cleanup = pr_spec.clone();
        let state_clone = state.clone();
        let task_id = state.next_task_id.fetch_add(1, Ordering::Relaxed);
        let handle = tokio::spawn(async move {
            // Debounce burst comments (e.g. inline + summary from CodeRabbit/Copilot)
            // so Challenger runs once per PR wave and updates the summary cleanly.
            tokio::time::sleep(std::time::Duration::from_secs(10)).await;
            if let Err(err) = dispatch_challenger(&state_clone, &pr_spec, installation_id).await {
                let safe = guardian_core::redact::redact_secrets(&format!("{err:#}"));
                tracing::error!(pr = %pr_spec, error = %safe, "Webhook Challenger update failed");
            }
            let mut guard = state_clone.challenger_debounce.lock().await;
            if guard
                .get(&pr_key_cleanup)
                .is_some_and(|(id, _)| *id == task_id)
            {
                guard.remove(&pr_key_cleanup);
            }
        });

        let mut guard = state.challenger_debounce.lock().await;
        if let Some((_, prev)) = guard.insert(pr_key, (task_id, handle.abort_handle())) {
            prev.abort();
        }

        return (
            StatusCode::ACCEPTED,
            Json(serde_json::json!({"accepted": true, "mode": "challenger"})),
        );
    }

    if event != "pull_request" {
        return (
            StatusCode::OK,
            Json(serde_json::json!({"ok": true, "ignored_event": event})),
        );
    }

    let payload: PullRequestWebhook = match serde_json::from_slice(&body) {
        Ok(p) => p,
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({"error": format!("invalid payload: {err}")})),
            );
        }
    };

    if !matches!(
        payload.action.as_str(),
        "opened" | "synchronize" | "reopened" | "ready_for_review"
    ) {
        return (
            StatusCode::OK,
            Json(serde_json::json!({"ok": true, "ignored_action": payload.action})),
        );
    }

    let Some(installation) = payload.installation else {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error": "missing installation.id in pull_request webhook"})),
        );
    };

    let pr_spec = format!("{}#{}", payload.repository.full_name, payload.number);
    spawn_pr_review(
        &state,
        ManualReviewCommand {
            pr_spec: pr_spec.clone(),
            installation_id: installation.id,
            force_deep: false,
            use_profile: None,
            provider: None,
            model: None,
        },
    )
    .await;

    (
        StatusCode::ACCEPTED,
        Json(serde_json::json!({"accepted": true, "pr": pr_spec})),
    )
}

async fn spawn_pr_review(state: &ServerState, cmd: ManualReviewCommand) {
    let pr_key = cmd.pr_spec.clone();
    let pr_key_cleanup = cmd.pr_spec.clone();
    let installation_id = cmd.installation_id;
    let state_clone = state.clone();
    let task_id = state.next_task_id.fetch_add(1, Ordering::Relaxed);

    let handle = tokio::spawn(async move {
        let _permit = state_clone.review_semaphore.acquire().await;
        let pr_log = cmd.pr_spec.clone();
        if let Err(err) = dispatch_pr_review(&state_clone, cmd).await {
            let safe = guardian_core::redact::redact_secrets(&format!("{err:#}"));
            tracing::error!(pr = %pr_log, error = %safe, "Webhook PR review failed");
        }
        let mut guard = state_clone.in_flight.lock().await;
        if guard
            .get(&pr_key_cleanup)
            .is_some_and(|(id, _, _)| *id == task_id)
        {
            guard.remove(&pr_key_cleanup);
        }
    });

    // Cancel any older in-flight review for the same PR (per-PR concurrency).
    let mut guard = state.in_flight.lock().await;
    if let Some((_, prev, _)) =
        guard.insert(pr_key, (task_id, handle.abort_handle(), installation_id))
    {
        prev.abort();
    }
}

async fn dispatch_pr_review(state: &ServerState, cmd: ManualReviewCommand) -> Result<()> {
    let token = mint_installation_token(
        &state.http,
        &state.github_api_url,
        state.app_id,
        &state.private_key_pem,
        cmd.installation_id,
    )
    .await?;

    let mut overrides = state.overrides.clone();
    if cmd.force_deep {
        overrides.deep = true;
    }

    let has_cmd_profile = cmd.use_profile.is_some();
    let eff_use_profile = cmd.use_profile.or_else(|| state.use_profile.clone());
    let eff_provider = cmd.provider.or(state.llm_provider);
    let eff_model = if has_cmd_profile && cmd.model.is_none() {
        None
    } else {
        Some(cmd.model.unwrap_or_else(|| state.model.clone()))
    };

    let mut fail_on_error = false;
    execute_review_with_token(
        ReviewExecutionParams {
            diff_file: None,
            staged: false,
            base: None,
            pr: Some(cmd.pr_spec),
            use_profile: eff_use_profile,
            profiles_file: state.profiles_file.clone(),
            provider: eff_provider,
            fallback_provider: state.fallback_provider,
            base_url: state.llm_base_url.clone(),
            model: eff_model,
            fallback_model: state.fallback_model.clone(),
            secondary_model: state.secondary_model.clone(),
            api_key_env: state.api_key_env.clone(),
            allow_insecure_http: state.allow_insecure_http,
            overrides,
            local_config_path: None,
            timeout_secs: state.timeout_secs,
            record: None,
            replay: None,
            dry_run: false,
            github_api_url: state.github_api_url.clone(),
            github_token_override: Some(token),
        },
        &mut fail_on_error,
    )
    .await
}

async fn dispatch_challenger(
    state: &ServerState,
    pr_spec: &str,
    installation_id: u64,
) -> Result<()> {
    let token = mint_installation_token(
        &state.http,
        &state.github_api_url,
        state.app_id,
        &state.private_key_pem,
        installation_id,
    )
    .await?;

    execute_challenger_with_token(ReviewExecutionParams {
        diff_file: None,
        staged: false,
        base: None,
        pr: Some(pr_spec.to_string()),
        use_profile: state.use_profile.clone(),
        profiles_file: state.profiles_file.clone(),
        provider: state.llm_provider,
        fallback_provider: state.fallback_provider,
        base_url: state.llm_base_url.clone(),
        model: Some(state.model.clone()),
        fallback_model: state.fallback_model.clone(),
        secondary_model: state.secondary_model.clone(),
        api_key_env: state.api_key_env.clone(),
        allow_insecure_http: state.allow_insecure_http,
        overrides: state.overrides.clone(),
        local_config_path: None,
        timeout_secs: state.timeout_secs,
        record: None,
        replay: None,
        dry_run: false,
        github_api_url: state.github_api_url.clone(),
        github_token_override: Some(token),
    })
    .await
}

async fn shutdown_signal(state: ServerState) {
    let _ = tokio::signal::ctrl_c().await;
    tracing::info!("Shutdown signal received; cancelling in-flight reviews and check runs");
    let active: Vec<(String, u64)> = {
        let mut guard = state.in_flight.lock().await;
        guard
            .drain()
            .map(|(pr_spec, (_, handle, inst_id))| {
                handle.abort();
                (pr_spec, inst_id)
            })
            .collect()
    };
    for (pr_spec, installation_id) in active {
        if let Ok(pr_ref) = PrRef::parse(&pr_spec) {
            let _ = tokio::time::timeout(std::time::Duration::from_secs(5), async {
                if let Ok(token) = mint_installation_token(
                    &state.http,
                    &state.github_api_url,
                    state.app_id,
                    &state.private_key_pem,
                    installation_id,
                )
                .await
                {
                    if let Ok(gh) = GitHubClient::new(state.github_api_url.clone(), token) {
                        gh.cancel_in_progress_check_runs(&pr_ref).await;
                    }
                }
            })
            .await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sign_body(secret: &[u8], body: &[u8]) -> String {
        let mut mac = HmacSha256::new_from_slice(secret).expect("hmac");
        mac.update(body);
        let hex_str = hex::encode(mac.finalize().into_bytes());
        format!("sha256={hex_str}")
    }

    #[test]
    fn verifies_hmac_sha256_signatures() {
        let secret = b"super-secret-webhook";
        let payload = br#"{"zen":"Keep it logically awesome."}"#;
        let valid = sign_body(secret, payload);

        assert!(verify_github_signature(secret, payload, Some(&valid)));
        assert!(!verify_github_signature(
            secret,
            payload,
            Some("sha256=deadbeef")
        ));
        assert!(!verify_github_signature(secret, payload, None));
        assert!(!verify_github_signature(b"wrong", payload, Some(&valid)));
    }

    #[tokio::test]
    async fn webhook_rejects_invalid_signature_and_accepts_signed_ping() {
        let state = ServerState {
            webhook_secret: b"test-secret".to_vec(),
            app_id: 5928531,
            private_key_pem: String::new(),
            http: Client::new(),
            github_api_url: "https://api.github.com".into(),
            use_profile: None,
            profiles_file: None,
            llm_provider: None,
            fallback_provider: None,
            llm_base_url: "https://api.openai.com/v1".into(),
            model: "qwen2.5-coder:7b".into(),
            fallback_model: None,
            secondary_model: None,
            api_key_env: "GUARDIAN_LLM_API_KEY".into(),
            allow_insecure_http: false,
            timeout_secs: 60,
            overrides: CliConfigOverrides {
                language: None,
                min_severity: None,
                max_comments: None,
                max_files: None,
                no_suggestions: false,
                fail_on_error: false,
                deep: false,
                critic: false,
            },
            in_flight: Arc::new(Mutex::new(HashMap::new())),
            challenger_debounce: Arc::new(Mutex::new(HashMap::new())),
            next_task_id: Arc::new(AtomicU64::new(1)),
            review_semaphore: Arc::new(Semaphore::new(2)),
        };

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server_task = tokio::spawn(async move {
            axum::serve(listener, build_router(state)).await.ok();
        });

        let client = Client::new();
        let base = format!("http://{addr}");

        // 1. Healthcheck -> 200
        let health = client
            .get(format!("{base}/healthz"))
            .send()
            .await
            .expect("healthz");
        assert_eq!(health.status(), reqwest::StatusCode::OK);

        // 2. Unsigned webhook -> 401
        let bad = client
            .post(format!("{base}/webhook"))
            .header("x-github-event", "ping")
            .body("{}")
            .send()
            .await
            .expect("unsigned webhook");
        assert_eq!(bad.status(), reqwest::StatusCode::UNAUTHORIZED);

        // 3. Signed ping -> 200
        let body = br#"{"zen":"testing"}"#;
        let sig = sign_body(b"test-secret", body);
        let good = client
            .post(format!("{base}/webhook"))
            .header("x-github-event", "ping")
            .header("x-hub-signature-256", sig)
            .body(&body[..])
            .send()
            .await
            .expect("signed ping");
        assert_eq!(good.status(), reqwest::StatusCode::OK);

        server_task.abort();
    }

    #[test]
    fn extracts_external_bot_comment_events_and_ignores_humans_and_guardian() {
        let bot_review = br#"{
            "action": "submitted",
            "repository": {"full_name": "acme/repo"},
            "installation": {"id": 99},
            "pull_request": {"number": 12},
            "review": {
                "body": "Consider checking nil here.",
                "user": {"login": "coderabbitai[bot]", "type": "Bot"}
            }
        }"#;
        assert_eq!(
            extract_bot_comment_pr("pull_request_review", bot_review),
            Some(("acme/repo#12".to_string(), 99))
        );

        let guardian_comment = br#"{
            "action": "created",
            "repository": {"full_name": "acme/repo"},
            "installation": {"id": 99},
            "issue": {"number": 12, "pull_request": {}},
            "comment": {
                "body": "Guardian summary",
                "user": {"login": "guardian-rev[bot]", "type": "Bot"}
            }
        }"#;
        assert_eq!(
            extract_bot_comment_pr("issue_comment", guardian_comment),
            None
        );

        let plain_issue_bot = br#"{
            "action": "created",
            "repository": {"full_name": "acme/repo"},
            "installation": {"id": 99},
            "issue": {"number": 12},
            "comment": {
                "body": "Issue triage",
                "user": {"login": "triage[bot]", "type": "Bot"}
            }
        }"#;
        assert_eq!(
            extract_bot_comment_pr("issue_comment", plain_issue_bot),
            None
        );

        let human_comment = br#"{
            "action": "created",
            "repository": {"full_name": "acme/repo"},
            "installation": {"id": 99},
            "pull_request": {"number": 12},
            "comment": {
                "body": "LGTM",
                "user": {"login": "alice", "type": "User"}
            }
        }"#;
        assert_eq!(
            extract_bot_comment_pr("pull_request_review_comment", human_comment),
            None
        );
    }

    #[test]
    fn extracts_manual_review_command_for_authorized_collaborators() {
        let owner_cmd = br#"{
            "action": "created",
            "repository": {"full_name": "acme/repo"},
            "installation": {"id": 99},
            "issue": {"number": 42, "pull_request": {}},
            "comment": {
                "body": "/guardian review --use nous-gemini --deep",
                "author_association": "OWNER",
                "user": {"login": "saul", "type": "User"}
            }
        }"#;
        assert_eq!(
            extract_manual_review_command("issue_comment", owner_cmd),
            Some(ManualReviewCommand {
                pr_spec: "acme/repo#42".to_string(),
                installation_id: 99,
                force_deep: true,
                use_profile: Some("nous-gemini".to_string()),
                provider: None,
                model: None,
            })
        );

        let collab_cmd = br#"{
            "action": "created",
            "repository": {"full_name": "acme/repo"},
            "installation": {"id": 99},
            "issue": {"number": 42, "pull_request": {}},
            "comment": {
                "body": "Please check again\n/guardian review --provider nous --model google/gemini-helium",
                "author_association": "COLLABORATOR",
                "user": {"login": "teammate", "type": "User"}
            }
        }"#;
        assert_eq!(
            extract_manual_review_command("issue_comment", collab_cmd),
            Some(ManualReviewCommand {
                pr_spec: "acme/repo#42".to_string(),
                installation_id: 99,
                force_deep: false,
                use_profile: None,
                provider: Some(LlmProviderKind::Nous),
                model: Some("google/gemini-helium".to_string()),
            })
        );

        let unsafe_url_cmd = br#"{
            "action": "created",
            "repository": {"full_name": "acme/repo"},
            "installation": {"id": 99},
            "issue": {"number": 42, "pull_request": {}},
            "comment": {
                "body": "/guardian review --base-url https://evil.example.com/v1",
                "author_association": "OWNER",
                "user": {"login": "saul", "type": "User"}
            }
        }"#;
        assert_eq!(
            extract_manual_review_command("issue_comment", unsafe_url_cmd),
            None
        );

        let untrusted_cmd = br#"{
            "action": "created",
            "repository": {"full_name": "acme/repo"},
            "installation": {"id": 99},
            "issue": {"number": 42, "pull_request": {}},
            "comment": {
                "body": "/guardian review --deep",
                "author_association": "NONE",
                "user": {"login": "stranger", "type": "User"}
            }
        }"#;
        assert_eq!(
            extract_manual_review_command("issue_comment", untrusted_cmd),
            None
        );
    }
}
