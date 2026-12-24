//! OpenAI-compatible LLM adapter (`/v1/chat/completions`) with URL safety, retries, and JSON repair.

use std::path::PathBuf;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use clap::ValueEnum;
use guardian_core::parse_llm_output;
use guardian_core::types::LlmReviewOutput;
use reqwest::{Client, StatusCode};
use serde::{Deserialize, Serialize};

pub const DEFAULT_OPENAI_BASE_URL: &str = "https://api.openai.com/v1";
pub const DEFAULT_OLLAMA_BASE_URL: &str = "http://localhost:11434/v1";
pub const DEFAULT_NOUS_BASE_URL: &str = "https://inference-api.nousresearch.com/v1";
pub const DEFAULT_XAI_BASE_URL: &str = "https://api.x.ai/v1";
pub const DEFAULT_OPENROUTER_BASE_URL: &str = "https://openrouter.ai/api/v1";
pub const DEFAULT_GEMINI_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta/openai";
pub const DEFAULT_ANTHROPIC_BASE_URL: &str = "https://api.anthropic.com/v1";
pub const DEFAULT_HERMES_PROXY_URL: &str = "http://127.0.0.1:8645/v1";

/// Supported LLM / subscription provider presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum LlmProviderKind {
    Openai,
    Ollama,
    Nous,
    Xai,
    Hermes,
    Openrouter,
    Gemini,
    Anthropic,
    ClaudeCli,
    AgyCli,
    HermesCli,
}

impl LlmProviderKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Openai => "openai",
            Self::Ollama => "ollama",
            Self::Nous => "nous",
            Self::Xai => "xai",
            Self::Hermes => "hermes",
            Self::Openrouter => "openrouter",
            Self::Gemini => "gemini",
            Self::Anthropic => "anthropic",
            Self::ClaudeCli => "claude-cli",
            Self::AgyCli => "agy-cli",
            Self::HermesCli => "hermes-cli",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedProvider {
    pub base_url: String,
    pub api_key: Option<String>,
    pub source_label: String,
}

fn read_env_nonempty(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn read_hermes_proxy_token() -> Option<String> {
    let home_dir = read_env_nonempty("HERMES_HOME")
        .map(PathBuf::from)
        .or_else(|| read_env_nonempty("HOME").map(|h| PathBuf::from(h).join(".hermes")))?;
    let token_path = home_dir.join("proxy_token");
    std::fs::read_to_string(token_path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Resolves effective `(base_url, api_key, source_label)` from an optional `--provider` preset,
/// explicit `--base-url`, and `--api-key-env` (plus Hermes OAuth proxy fallback for `nous`/`xai`/`hermes`).
pub fn resolve_provider(
    provider: Option<LlmProviderKind>,
    base_url: &str,
    api_key_env: &str,
) -> Result<ResolvedProvider> {
    let trimmed_url = base_url.trim().trim_end_matches('/');
    let is_default_url = trimmed_url == DEFAULT_OPENAI_BASE_URL;
    let env_key = read_env_nonempty(api_key_env);

    match provider {
        None => Ok(ResolvedProvider {
            base_url: trimmed_url.to_string(),
            api_key: env_key,
            source_label: "custom / openai-compatible".to_string(),
        }),
        Some(LlmProviderKind::Openai) => Ok(ResolvedProvider {
            base_url: trimmed_url.to_string(),
            api_key: env_key.or_else(|| read_env_nonempty("OPENAI_API_KEY")),
            source_label: "OpenAI".to_string(),
        }),
        Some(LlmProviderKind::Ollama) => Ok(ResolvedProvider {
            base_url: if is_default_url {
                DEFAULT_OLLAMA_BASE_URL.to_string()
            } else {
                trimmed_url.to_string()
            },
            api_key: env_key,
            source_label: "Ollama (local)".to_string(),
        }),
        Some(LlmProviderKind::Nous) => {
            if let Some(key) = env_key.or_else(|| read_env_nonempty("NOUS_API_KEY")) {
                return Ok(ResolvedProvider {
                    base_url: if is_default_url {
                        DEFAULT_NOUS_BASE_URL.to_string()
                    } else {
                        trimmed_url.to_string()
                    },
                    api_key: Some(key),
                    source_label: "Nous Portal (API key)".to_string(),
                });
            }
            if let Some(proxy_tok) = read_hermes_proxy_token() {
                return Ok(ResolvedProvider {
                    base_url: if is_default_url {
                        DEFAULT_HERMES_PROXY_URL.to_string()
                    } else {
                        trimmed_url.to_string()
                    },
                    api_key: Some(proxy_tok),
                    source_label: "Nous Portal (via Hermes OAuth proxy)".to_string(),
                });
            }
            if !is_default_url {
                return Ok(ResolvedProvider {
                    base_url: trimmed_url.to_string(),
                    api_key: None,
                    source_label: "Nous Portal (custom URL)".to_string(),
                });
            }
            bail!(
                "ERR_NOUS_AUTH: NOUS_API_KEY is not set and ~/.hermes/proxy_token was not found. Set NOUS_API_KEY or run `hermes portal` and `hermes proxy start --provider nous`."
            );
        }
        Some(LlmProviderKind::Xai) => {
            if let Some(key) = env_key.or_else(|| read_env_nonempty("XAI_API_KEY")) {
                return Ok(ResolvedProvider {
                    base_url: if is_default_url {
                        DEFAULT_XAI_BASE_URL.to_string()
                    } else {
                        trimmed_url.to_string()
                    },
                    api_key: Some(key),
                    source_label: "xAI Grok (API key)".to_string(),
                });
            }
            if let Some(proxy_tok) = read_hermes_proxy_token() {
                return Ok(ResolvedProvider {
                    base_url: if is_default_url {
                        DEFAULT_HERMES_PROXY_URL.to_string()
                    } else {
                        trimmed_url.to_string()
                    },
                    api_key: Some(proxy_tok),
                    source_label: "xAI Grok (via Hermes OAuth proxy)".to_string(),
                });
            }
            bail!(
                "ERR_XAI_AUTH: XAI_API_KEY is not set and ~/.hermes/proxy_token was not found. Set XAI_API_KEY or run `hermes proxy start --provider xai`."
            );
        }
        Some(LlmProviderKind::Hermes) => {
            if let Some(key) = env_key.or_else(read_hermes_proxy_token) {
                return Ok(ResolvedProvider {
                    base_url: if is_default_url {
                        DEFAULT_HERMES_PROXY_URL.to_string()
                    } else {
                        trimmed_url.to_string()
                    },
                    api_key: Some(key),
                    source_label: "Hermes OAuth proxy".to_string(),
                });
            }
            bail!(
                "ERR_HERMES_AUTH: ~/.hermes/proxy_token was not found. Start Hermes proxy with `hermes proxy start`."
            );
        }
        Some(LlmProviderKind::Openrouter) => Ok(ResolvedProvider {
            base_url: if is_default_url {
                DEFAULT_OPENROUTER_BASE_URL.to_string()
            } else {
                trimmed_url.to_string()
            },
            api_key: env_key.or_else(|| read_env_nonempty("OPENROUTER_API_KEY")),
            source_label: "OpenRouter".to_string(),
        }),
        Some(LlmProviderKind::Gemini) => Ok(ResolvedProvider {
            base_url: if is_default_url {
                DEFAULT_GEMINI_BASE_URL.to_string()
            } else {
                trimmed_url.to_string()
            },
            api_key: env_key.or_else(|| read_env_nonempty("GEMINI_API_KEY")),
            source_label: "Google Gemini (OpenAI-compat)".to_string(),
        }),
        Some(LlmProviderKind::Anthropic) => {
            let key = env_key.or_else(|| read_env_nonempty("ANTHROPIC_API_KEY"));
            if key.is_none() {
                bail!("ERR_ANTHROPIC_AUTH: ANTHROPIC_API_KEY is not set");
            }
            Ok(ResolvedProvider {
                base_url: if is_default_url {
                    DEFAULT_ANTHROPIC_BASE_URL.to_string()
                } else {
                    trimmed_url.to_string()
                },
                api_key: key,
                source_label: "Anthropic Messages API".to_string(),
            })
        }
        Some(LlmProviderKind::ClaudeCli) => Ok(ResolvedProvider {
            base_url: "cli://claude".to_string(),
            api_key: None,
            source_label: "Claude Code CLI (subscription)".to_string(),
        }),
        Some(LlmProviderKind::AgyCli) => Ok(ResolvedProvider {
            base_url: "cli://agy".to_string(),
            api_key: None,
            source_label: "Antigravity CLI (subscription)".to_string(),
        }),
        Some(LlmProviderKind::HermesCli) => Ok(ResolvedProvider {
            base_url: "cli://hermes".to_string(),
            api_key: None,
            source_label: "Hermes CLI (subscription)".to_string(),
        }),
    }
}

#[derive(Debug, Clone)]
pub struct OpenAiCompatibleConfig {
    pub base_url: String,
    pub model: String,
    /// Optional fallback model tried automatically if the primary model fails.
    pub fallback_model: Option<String>,
    pub api_key: Option<String>,
    pub allow_insecure_http: bool,
    pub timeout_secs: u64,
}

#[derive(Debug, Clone)]
pub struct OpenAiCompatibleClient {
    http: Client,
    cfg: OpenAiCompatibleConfig,
}

#[derive(Debug, Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    temperature: f32,
    response_format: ResponseFormat<'a>,
    messages: Vec<ChatMessage<'a>>,
}

#[derive(Debug, Serialize)]
struct ResponseFormat<'a> {
    #[serde(rename = "type")]
    kind: &'a str,
}

#[derive(Debug, Serialize)]
struct ChatMessage<'a> {
    role: &'a str,
    content: &'a str,
}

#[derive(Debug, Deserialize)]
struct ChatResponse {
    choices: Vec<ChatChoice>,
    #[serde(default)]
    usage: Option<TokenUsage>,
}

#[derive(Debug, Deserialize)]
struct ChatChoice {
    message: ChatChoiceMessage,
}

#[derive(Debug, Deserialize)]
struct ChatChoiceMessage {
    content: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct TokenUsage {
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
}

pub struct LlmCallStats {
    pub output: LlmReviewOutput,
    pub usage: TokenUsage,
    pub calls: usize,
    pub warnings: Vec<String>,
}

/// Validates `base_url` against exfiltration/cleartext rules:
/// - `https://` is always allowed.
/// - `http://localhost` and `http://127.0.0.1` are always allowed.
/// - Other `http://` hosts (such as LAN / Tailscale `100.x.y.z`) require `allow_insecure_http = true`.
pub fn validate_base_url(base_url: &str, allow_insecure_http: bool) -> Result<String> {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.starts_with("https://") {
        return Ok(trimmed.to_string());
    }
    if let Some(rest) = trimmed.strip_prefix("http://") {
        let host_port = rest.split('/').next().unwrap_or("");
        let host = host_port.split(':').next().unwrap_or("");
        if host == "localhost" || host == "127.0.0.1" || allow_insecure_http {
            return Ok(trimmed.to_string());
        }
        bail!(
            "ERR_INSECURE_BASE_URL: plain HTTP base_url `{host}` is rejected by default; use https://, localhost, or pass --allow-insecure-http for trusted LAN/Tailscale hosts"
        );
    }
    bail!("ERR_INVALID_BASE_URL: base_url must start with https:// or http://");
}

/// Detects likely silent context-window truncation (for example, Ollama's default `num_ctx=2048`
/// dropping the tail of a large diff without returning an error).
pub fn detect_context_truncation(
    estimated_prompt_tokens: u64,
    reported_prompt_tokens: u64,
) -> Option<String> {
    if estimated_prompt_tokens >= 1_000
        && reported_prompt_tokens > 0
        && reported_prompt_tokens.saturating_mul(100) < estimated_prompt_tokens.saturating_mul(65)
    {
        return Some(format!(
            "Possible context-window truncation detected (estimated ~{estimated_prompt_tokens} prompt tokens, provider reported {reported_prompt_tokens}); increase `OLLAMA_CONTEXT_LENGTH` / `num_ctx`"
        ));
    }
    None
}

impl OpenAiCompatibleClient {
    pub fn new(mut cfg: OpenAiCompatibleConfig) -> Result<Self> {
        cfg.base_url = validate_base_url(&cfg.base_url, cfg.allow_insecure_http)?;
        if cfg.model.trim().is_empty() {
            bail!("ERR_MISSING_MODEL: LLM model name is required (no silent default)");
        }
        let http = Client::builder()
            .timeout(Duration::from_secs(cfg.timeout_secs.max(5)))
            .build()
            .context("failed to build HTTP client")?;
        Ok(Self { http, cfg })
    }

    pub async fn check_models_endpoint(&self) -> Result<()> {
        let url = format!("{}/models", self.cfg.base_url);
        let mut req = self.http.get(&url);
        if let Some(key) = &self.cfg.api_key {
            req = req.bearer_auth(key);
        }
        let resp = req.send().await.with_context(|| {
            if self.cfg.base_url.contains("127.0.0.1:8645") {
                "failed to reach Hermes proxy at http://127.0.0.1:8645 (start it with: hermes proxy start --provider nous)"
            } else {
                "failed to reach LLM /models endpoint"
            }
        })?;
        if !resp.status().is_success() {
            bail!("LLM /models returned HTTP {}", resp.status());
        }
        Ok(())
    }

    /// Clones this client pointing to a different model identifier (reusing the HTTP pool and fallback).
    pub fn with_model(&self, model: String) -> Self {
        let mut cfg = self.cfg.clone();
        cfg.model = model;
        Self {
            http: self.http.clone(),
            cfg,
        }
    }

    /// Returns `true` when targeting a local/self-hosted inference server (e.g. Ollama on localhost,
    /// loopback, or `:11434`) where concurrent requests can contend for GPU VRAM or queue behind
    /// `OLLAMA_NUM_PARALLEL=1` and trigger timeouts.
    pub fn is_local_endpoint(&self) -> bool {
        let url = self.cfg.base_url.to_ascii_lowercase();
        // Hermes OAuth proxy (`:8645`) forwards to cloud providers (Nous/xAI), not local GPU VRAM.
        if url.contains(":8645") {
            return false;
        }
        if url.contains(":11434") {
            return true;
        }
        let Some(rest) = url
            .strip_prefix("http://")
            .or_else(|| url.strip_prefix("https://"))
        else {
            return false;
        };
        let host_port = rest.split('/').next().unwrap_or("");
        let host = if host_port.starts_with('[') {
            host_port
                .split(']')
                .next()
                .unwrap_or("")
                .trim_start_matches('[')
        } else {
            host_port.split(':').next().unwrap_or("")
        };
        matches!(host, "localhost" | "127.0.0.1" | "::1" | "0.0.0.0")
            || host.starts_with("192.168.")
            || host.starts_with("10.")
            || host.starts_with("100.")
    }

    /// Sends a raw JSON-mode chat request with automatic fallback-model support.
    pub async fn chat_json(
        &self,
        system_prompt: &str,
        user_prompt: &str,
    ) -> Result<(String, TokenUsage)> {
        let msgs = || {
            vec![
                ChatMessage {
                    role: "system",
                    content: system_prompt,
                },
                ChatMessage {
                    role: "user",
                    content: user_prompt,
                },
            ]
        };
        match self.send_chat(&self.cfg.model, msgs()).await {
            Ok(res) => Ok(res),
            Err(primary_err) => {
                if let Some(fb) = self
                    .cfg
                    .fallback_model
                    .as_deref()
                    .map(str::trim)
                    .filter(|m| !m.is_empty() && *m != self.cfg.model)
                {
                    tracing::warn!(
                        primary = %self.cfg.model,
                        fallback = %fb,
                        error = %primary_err,
                        "Primary model failed in chat_json; falling back"
                    );
                    self.send_chat(fb, msgs()).await
                } else {
                    Err(primary_err)
                }
            }
        }
    }

    pub async fn review(&self, system_prompt: &str, user_prompt: &str) -> Result<LlmCallStats> {
        match self
            .review_with_model(&self.cfg.model, system_prompt, user_prompt)
            .await
        {
            Ok(stats) => Ok(stats),
            Err(primary_err) => {
                if let Some(fb) = self
                    .cfg
                    .fallback_model
                    .as_deref()
                    .map(str::trim)
                    .filter(|m| !m.is_empty() && *m != self.cfg.model)
                {
                    tracing::warn!(
                        primary = %self.cfg.model,
                        fallback = %fb,
                        error = %primary_err,
                        "Primary model failed; falling back to secondary model"
                    );
                    self.review_with_model(fb, system_prompt, user_prompt).await
                } else {
                    Err(primary_err)
                }
            }
        }
    }

    async fn review_with_model(
        &self,
        model_name: &str,
        system_prompt: &str,
        user_prompt: &str,
    ) -> Result<LlmCallStats> {
        let estimated_prompt_tokens =
            ((system_prompt.chars().count() + user_prompt.chars().count()) as u64) / 4;
        let (first_text, mut usage) = self
            .send_chat(
                model_name,
                vec![
                    ChatMessage {
                        role: "system",
                        content: system_prompt,
                    },
                    ChatMessage {
                        role: "user",
                        content: user_prompt,
                    },
                ],
            )
            .await?;

        let mut warnings = Vec::new();
        if let Some(trunc_warn) =
            detect_context_truncation(estimated_prompt_tokens, usage.prompt_tokens)
        {
            tracing::warn!(
                estimated_prompt_tokens,
                reported_prompt_tokens = usage.prompt_tokens,
                "{trunc_warn}"
            );
            warnings.push(trunc_warn);
        }

        match parse_llm_output(&first_text) {
            Ok(output) => Ok(LlmCallStats {
                output,
                usage,
                calls: 1,
                warnings,
            }),
            Err(first_err) => {
                tracing::warn!(error = %first_err, "Malformed JSON from LLM; retrying once for repair");
                let repair_prompt = format!(
                    "Your previous response was not valid JSON matching `{{\"findings\": [...]}}` (error: {first_err}). Return ONLY corrected valid JSON."
                );
                let (second_text, retry_usage) = self
                    .send_chat(
                        model_name,
                        vec![
                            ChatMessage {
                                role: "system",
                                content: system_prompt,
                            },
                            ChatMessage {
                                role: "user",
                                content: user_prompt,
                            },
                            ChatMessage {
                                role: "assistant",
                                content: &first_text,
                            },
                            ChatMessage {
                                role: "user",
                                content: &repair_prompt,
                            },
                        ],
                    )
                    .await?;
                usage.prompt_tokens += retry_usage.prompt_tokens;
                usage.completion_tokens += retry_usage.completion_tokens;
                let output = parse_llm_output(&second_text)
                    .context("ERR_LLM_MALFORMED_JSON: retry also returned invalid JSON")?;
                Ok(LlmCallStats {
                    output,
                    usage,
                    calls: 2,
                    warnings,
                })
            }
        }
    }

    async fn send_chat(
        &self,
        model_name: &str,
        messages: Vec<ChatMessage<'_>>,
    ) -> Result<(String, TokenUsage)> {
        let url = format!("{}/chat/completions", self.cfg.base_url);
        let body = ChatRequest {
            model: model_name,
            temperature: 0.1,
            response_format: ResponseFormat {
                kind: "json_object",
            },
            messages,
        };

        let mut attempt = 0u32;
        let max_retries = 3u32;

        loop {
            let mut req = self.http.post(&url).json(&body);
            if let Some(key) = &self.cfg.api_key {
                req = req.bearer_auth(key);
            }

            let resp = req.send().await.with_context(|| {
                if self.cfg.base_url.contains("127.0.0.1:8645") {
                    "ERR_LLM_NETWORK: failed connecting to Hermes proxy at http://127.0.0.1:8645 (start it with: hermes proxy start --provider nous)"
                } else {
                    "ERR_LLM_NETWORK: failed sending chat completion request"
                }
            })?;

            let status = resp.status();
            if status.is_success() {
                let parsed: ChatResponse = resp
                    .json()
                    .await
                    .context("ERR_LLM_ENVELOPE: invalid OpenAI chat response JSON")?;
                let content = parsed
                    .choices
                    .into_iter()
                    .next()
                    .and_then(|c| c.message.content)
                    .unwrap_or_default();
                return Ok((content, parsed.usage.unwrap_or_default()));
            }

            let retryable = status == StatusCode::TOO_MANY_REQUESTS || status.is_server_error();
            if retryable && attempt < max_retries {
                let retry_after_ms = resp
                    .headers()
                    .get("retry-after")
                    .and_then(|h| h.to_str().ok())
                    .and_then(|s| s.parse::<u64>().ok())
                    .map(|secs| secs * 1000)
                    .unwrap_or_else(|| 400 * (1u64 << attempt));
                attempt += 1;
                tracing::warn!(%status, attempt, retry_after_ms, "Transient LLM HTTP error; backing off");
                tokio::time::sleep(Duration::from_millis(retry_after_ms.min(10_000))).await;
                continue;
            }

            let err_body = resp.text().await.unwrap_or_default();
            let snippet: String = err_body.trim().chars().take(240).collect();
            if snippet.is_empty() {
                bail!("ERR_LLM_HTTP: provider returned HTTP {status}");
            }
            bail!("ERR_LLM_HTTP: provider returned HTTP {status}: {snippet}");
        }
    }
}

/// Native Anthropic Messages API client (`/v1/messages`).
#[derive(Debug, Clone)]
pub struct AnthropicClient {
    http: Client,
    base_url: String,
    model: String,
    fallback_model: Option<String>,
    api_key: String,
}

#[derive(Debug, Serialize)]
struct AnthropicCacheControl<'a> {
    #[serde(rename = "type")]
    kind: &'a str,
}

#[derive(Debug, Serialize)]
struct AnthropicSystemBlock<'a> {
    #[serde(rename = "type")]
    kind: &'a str,
    text: &'a str,
    cache_control: AnthropicCacheControl<'a>,
}

#[derive(Debug, Serialize)]
struct AnthropicRequest<'a> {
    model: &'a str,
    max_tokens: u32,
    temperature: f32,
    system: Vec<AnthropicSystemBlock<'a>>,
    messages: Vec<ChatMessage<'a>>,
}

#[derive(Debug, Deserialize)]
struct AnthropicResponse {
    #[serde(default)]
    content: Vec<AnthropicContentBlock>,
    #[serde(default)]
    usage: Option<AnthropicUsage>,
}

#[derive(Debug, Deserialize)]
struct AnthropicContentBlock {
    #[serde(default)]
    text: String,
}

#[derive(Debug, Deserialize)]
struct AnthropicUsage {
    #[serde(default)]
    input_tokens: u64,
    #[serde(default)]
    output_tokens: u64,
    #[serde(default)]
    cache_read_input_tokens: u64,
    #[serde(default)]
    cache_creation_input_tokens: u64,
}

impl AnthropicClient {
    pub fn new(
        base_url: String,
        model: String,
        fallback_model: Option<String>,
        api_key: String,
        timeout_secs: u64,
    ) -> Result<Self> {
        let base_url = validate_base_url(&base_url, false)?;
        if model.trim().is_empty() {
            bail!("ERR_MISSING_MODEL: Anthropic model name is required");
        }
        if api_key.trim().is_empty() {
            bail!("ERR_ANTHROPIC_AUTH: ANTHROPIC_API_KEY is empty");
        }
        let http = Client::builder()
            .timeout(Duration::from_secs(timeout_secs.max(5)))
            .build()
            .context("failed to build Anthropic HTTP client")?;
        Ok(Self {
            http,
            base_url,
            model,
            fallback_model,
            api_key,
        })
    }

    pub fn with_model(&self, model: String) -> Self {
        let mut cloned = self.clone();
        cloned.model = model;
        cloned
    }

    pub async fn chat_json(
        &self,
        system_prompt: &str,
        user_prompt: &str,
    ) -> Result<(String, TokenUsage)> {
        match self
            .send_messages(&self.model, system_prompt, user_prompt)
            .await
        {
            Ok(res) => Ok(res),
            Err(primary_err) => {
                if let Some(fb) = self
                    .fallback_model
                    .as_deref()
                    .map(str::trim)
                    .filter(|m| !m.is_empty() && *m != self.model)
                {
                    tracing::warn!(primary = %self.model, fallback = %fb, error = %primary_err, "Anthropic primary model failed; falling back");
                    self.send_messages(fb, system_prompt, user_prompt).await
                } else {
                    Err(primary_err)
                }
            }
        }
    }

    async fn send_messages(
        &self,
        model_name: &str,
        system_prompt: &str,
        user_prompt: &str,
    ) -> Result<(String, TokenUsage)> {
        let url = format!("{}/messages", self.base_url);
        let body = AnthropicRequest {
            model: model_name,
            max_tokens: 4096,
            temperature: 0.1,
            system: vec![AnthropicSystemBlock {
                kind: "text",
                text: system_prompt,
                cache_control: AnthropicCacheControl { kind: "ephemeral" },
            }],
            messages: vec![ChatMessage {
                role: "user",
                content: user_prompt,
            }],
        };

        let mut attempt = 0u32;
        let max_retries = 3u32;
        loop {
            let resp = self
                .http
                .post(&url)
                .header("x-api-key", &self.api_key)
                .header("anthropic-version", "2023-06-01")
                .json(&body)
                .send()
                .await
                .context("ERR_LLM_NETWORK: failed sending Anthropic /messages request")?;

            let status = resp.status();
            if status.is_success() {
                let parsed: AnthropicResponse = resp
                    .json()
                    .await
                    .context("ERR_LLM_ENVELOPE: invalid Anthropic response JSON")?;
                let text = parsed
                    .content
                    .into_iter()
                    .map(|b| b.text)
                    .collect::<Vec<_>>()
                    .join("\n");
                let usage = parsed
                    .usage
                    .map(|u| {
                        if u.cache_read_input_tokens > 0 || u.cache_creation_input_tokens > 0 {
                            tracing::debug!(
                                cache_read = u.cache_read_input_tokens,
                                cache_creation = u.cache_creation_input_tokens,
                                "Anthropic prompt cache usage"
                            );
                        }
                        TokenUsage {
                            prompt_tokens: u.input_tokens
                                + u.cache_read_input_tokens
                                + u.cache_creation_input_tokens,
                            completion_tokens: u.output_tokens,
                        }
                    })
                    .unwrap_or_default();
                return Ok((text, usage));
            }

            let retryable = status == StatusCode::TOO_MANY_REQUESTS || status.is_server_error();
            if retryable && attempt < max_retries {
                attempt += 1;
                tokio::time::sleep(Duration::from_millis(400 * (1u64 << attempt))).await;
                continue;
            }
            let err_body = resp.text().await.unwrap_or_default();
            let snippet: String = err_body.trim().chars().take(240).collect();
            bail!("ERR_LLM_HTTP: Anthropic returned HTTP {status}: {snippet}");
        }
    }

    pub async fn review(&self, system_prompt: &str, user_prompt: &str) -> Result<LlmCallStats> {
        let (first_text, mut usage) = self.chat_json(system_prompt, user_prompt).await?;
        match parse_llm_output(&first_text) {
            Ok(output) => Ok(LlmCallStats {
                output,
                usage,
                calls: 1,
                warnings: Vec::new(),
            }),
            Err(first_err) => {
                let repair_prompt = format!(
                    "{user_prompt}\n\nYour previous response was not valid JSON ({first_err}). Return ONLY valid JSON matching `{{\"findings\": [...]}}`."
                );
                let (second_text, retry_usage) =
                    self.chat_json(system_prompt, &repair_prompt).await?;
                usage.prompt_tokens += retry_usage.prompt_tokens;
                usage.completion_tokens += retry_usage.completion_tokens;
                let output = parse_llm_output(&second_text).context(
                    "ERR_LLM_MALFORMED_JSON: Anthropic retry also returned invalid JSON",
                )?;
                Ok(LlmCallStats {
                    output,
                    usage,
                    calls: 2,
                    warnings: Vec::new(),
                })
            }
        }
    }
}

/// Subscription-backed CLI subprocess adapter (`claude`, `agy`, `hermes`).
#[derive(Debug, Clone)]
pub struct CliSubprocessClient {
    command: String,
    model: String,
    timeout_secs: u64,
}

impl CliSubprocessClient {
    pub fn new(command: String, model: String, timeout_secs: u64) -> Self {
        Self {
            command,
            model,
            timeout_secs,
        }
    }

    pub fn with_model(&self, model: String) -> Self {
        Self {
            command: self.command.clone(),
            model,
            timeout_secs: self.timeout_secs,
        }
    }

    pub fn check_binary(&self) -> Result<()> {
        let ok = std::process::Command::new(&self.command)
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if !ok {
            bail!(
                "ERR_CLI_PROVIDER: `{}` binary not found or failed `--version`",
                self.command
            );
        }
        Ok(())
    }

    pub async fn chat_json(
        &self,
        system_prompt: &str,
        user_prompt: &str,
    ) -> Result<(String, TokenUsage)> {
        use tokio::io::AsyncWriteExt;

        let full_prompt = format!("{system_prompt}\n\n{user_prompt}");
        let mut cmd = tokio::process::Command::new(&self.command);
        match self.command.as_str() {
            "claude" => {
                cmd.args(["-p", "--output-format", "json"]);
                if !self.model.trim().is_empty() && self.model != "default" {
                    cmd.args(["--model", &self.model]);
                }
            }
            "hermes" => {
                if !self.model.trim().is_empty() && self.model != "default" {
                    cmd.args(["-m", &self.model]);
                }
                cmd.args(["-z", &full_prompt]);
            }
            _ => {
                if !self.model.trim().is_empty() && self.model != "default" {
                    cmd.args(["--model", &self.model]);
                }
            }
        }

        cmd.stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());

        let mut child = cmd
            .spawn()
            .with_context(|| format!("ERR_CLI_PROVIDER: failed spawning `{}`", self.command))?;

        if self.command != "hermes" {
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(full_prompt.as_bytes()).await;
                let _ = stdin.shutdown().await;
            }
        }

        let output = tokio::time::timeout(
            Duration::from_secs(self.timeout_secs.max(10)),
            child.wait_with_output(),
        )
        .await
        .with_context(|| format!("ERR_CLI_TIMEOUT: `{}` timed out", self.command))??;

        if !output.status.success() {
            let err_text = String::from_utf8_lossy(&output.stderr);
            let snippet: String = err_text.trim().chars().take(240).collect();
            bail!(
                "ERR_CLI_PROVIDER: `{}` exited with {}: {}",
                self.command,
                output.status,
                snippet
            );
        }

        let stdout = String::from_utf8_lossy(&output.stdout).to_string();
        let extracted = extract_cli_json_payload(&stdout);
        let usage = TokenUsage {
            prompt_tokens: (full_prompt.chars().count() as u64) / 4,
            completion_tokens: (extracted.chars().count() as u64) / 4,
        };
        Ok((extracted, usage))
    }

    pub async fn review(&self, system_prompt: &str, user_prompt: &str) -> Result<LlmCallStats> {
        let (first_text, mut usage) = self.chat_json(system_prompt, user_prompt).await?;
        match parse_llm_output(&first_text) {
            Ok(output) => Ok(LlmCallStats {
                output,
                usage,
                calls: 1,
                warnings: Vec::new(),
            }),
            Err(first_err) => {
                let repair_prompt = format!(
                    "{user_prompt}\n\nYour previous response was not valid JSON ({first_err}). Return ONLY valid JSON matching `{{\"findings\": [...]}}`."
                );
                let (second_text, retry_usage) =
                    self.chat_json(system_prompt, &repair_prompt).await?;
                usage.prompt_tokens += retry_usage.prompt_tokens;
                usage.completion_tokens += retry_usage.completion_tokens;
                let output = parse_llm_output(&second_text).context(
                    "ERR_LLM_MALFORMED_JSON: CLI provider retry also returned invalid JSON",
                )?;
                Ok(LlmCallStats {
                    output,
                    usage,
                    calls: 2,
                    warnings: Vec::new(),
                })
            }
        }
    }
}

fn extract_cli_json_payload(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
        if let Some(res) = val.get("result").and_then(|v| v.as_str()) {
            return res.to_string();
        }
    }
    trimmed.to_string()
}

/// Unified LLM client abstraction across OpenAI-compatible, native Anthropic, CLI subprocesses,
/// and cross-provider fallback wrappers.
#[derive(Debug, Clone)]
pub enum LlmClient {
    OpenAiCompat(OpenAiCompatibleClient),
    Anthropic(AnthropicClient),
    CliSubprocess(CliSubprocessClient),
    WithFallback {
        primary: Box<LlmClient>,
        fallback: Box<LlmClient>,
        fallback_label: String,
    },
}

impl From<OpenAiCompatibleClient> for LlmClient {
    fn from(c: OpenAiCompatibleClient) -> Self {
        Self::OpenAiCompat(c)
    }
}

impl LlmClient {
    pub fn with_fallback(self, fallback: LlmClient, fallback_label: String) -> Self {
        Self::WithFallback {
            primary: Box::new(self),
            fallback: Box::new(fallback),
            fallback_label,
        }
    }

    pub fn with_model(&self, model: String) -> Self {
        match self {
            Self::OpenAiCompat(c) => Self::OpenAiCompat(c.with_model(model)),
            Self::Anthropic(c) => Self::Anthropic(c.with_model(model)),
            Self::CliSubprocess(c) => Self::CliSubprocess(c.with_model(model)),
            Self::WithFallback {
                primary,
                fallback,
                fallback_label,
            } => Self::WithFallback {
                primary: Box::new(primary.with_model(model)),
                fallback: fallback.clone(),
                fallback_label: fallback_label.clone(),
            },
        }
    }

    pub fn is_local_endpoint(&self) -> bool {
        match self {
            Self::OpenAiCompat(c) => c.is_local_endpoint(),
            Self::Anthropic(_) => false,
            Self::CliSubprocess(_) => true,
            Self::WithFallback { primary, .. } => primary.is_local_endpoint(),
        }
    }

    pub async fn check_models_endpoint(&self) -> Result<()> {
        match self {
            Self::OpenAiCompat(c) => c.check_models_endpoint().await,
            Self::Anthropic(_) => Ok(()),
            Self::CliSubprocess(c) => c.check_binary(),
            Self::WithFallback { primary, .. } => Box::pin(primary.check_models_endpoint()).await,
        }
    }

    pub async fn chat_json(
        &self,
        system_prompt: &str,
        user_prompt: &str,
    ) -> Result<(String, TokenUsage)> {
        match self {
            Self::OpenAiCompat(c) => c.chat_json(system_prompt, user_prompt).await,
            Self::Anthropic(c) => c.chat_json(system_prompt, user_prompt).await,
            Self::CliSubprocess(c) => c.chat_json(system_prompt, user_prompt).await,
            Self::WithFallback {
                primary,
                fallback,
                fallback_label,
            } => match Box::pin(primary.chat_json(system_prompt, user_prompt)).await {
                Ok(res) => Ok(res),
                Err(primary_err) => {
                    tracing::warn!(
                        fallback = %fallback_label,
                        error = %primary_err,
                        "Primary provider failed in chat_json; falling back to secondary provider"
                    );
                    Box::pin(fallback.chat_json(system_prompt, user_prompt)).await
                }
            },
        }
    }

    pub async fn review(&self, system_prompt: &str, user_prompt: &str) -> Result<LlmCallStats> {
        match self {
            Self::OpenAiCompat(c) => c.review(system_prompt, user_prompt).await,
            Self::Anthropic(c) => c.review(system_prompt, user_prompt).await,
            Self::CliSubprocess(c) => c.review(system_prompt, user_prompt).await,
            Self::WithFallback {
                primary,
                fallback,
                fallback_label,
            } => match Box::pin(primary.review(system_prompt, user_prompt)).await {
                Ok(stats) => Ok(stats),
                Err(primary_err) => {
                    tracing::warn!(
                        fallback = %fallback_label,
                        error = %primary_err,
                        "Primary provider failed; falling back to secondary provider"
                    );
                    let mut stats = Box::pin(fallback.review(system_prompt, user_prompt)).await?;
                    stats.warnings.push(format!(
                        "Primary provider failed ({primary_err}); fell back to `{fallback_label}`"
                    ));
                    Ok(stats)
                }
            },
        }
    }
}

/// Builds the appropriate `LlmClient` backend from CLI/provider settings.
pub fn build_llm_client(
    provider: Option<LlmProviderKind>,
    base_url: &str,
    model: String,
    fallback_model: Option<String>,
    api_key_env: &str,
    allow_insecure_http: bool,
    timeout_secs: u64,
) -> Result<LlmClient> {
    let resolved = resolve_provider(provider, base_url, api_key_env)?;
    match provider {
        Some(LlmProviderKind::Anthropic) => Ok(LlmClient::Anthropic(AnthropicClient::new(
            resolved.base_url,
            model,
            fallback_model,
            resolved.api_key.unwrap_or_default(),
            timeout_secs,
        )?)),
        Some(LlmProviderKind::ClaudeCli) => Ok(LlmClient::CliSubprocess(CliSubprocessClient::new(
            "claude".to_string(),
            model,
            timeout_secs,
        ))),
        Some(LlmProviderKind::AgyCli) => Ok(LlmClient::CliSubprocess(CliSubprocessClient::new(
            "agy".to_string(),
            model,
            timeout_secs,
        ))),
        Some(LlmProviderKind::HermesCli) => Ok(LlmClient::CliSubprocess(CliSubprocessClient::new(
            "hermes".to_string(),
            model,
            timeout_secs,
        ))),
        _ => Ok(LlmClient::OpenAiCompat(OpenAiCompatibleClient::new(
            OpenAiCompatibleConfig {
                base_url: resolved.base_url,
                model,
                fallback_model,
                api_key: resolved.api_key,
                allow_insecure_http,
                timeout_secs,
            },
        )?)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[test]
    fn rejects_plain_http_for_non_localhost_unless_opted_in() {
        assert!(validate_base_url("https://api.openai.com/v1", false).is_ok());
        assert!(validate_base_url("http://localhost:11434/v1", false).is_ok());
        assert!(validate_base_url("http://127.0.0.1:11434/v1", false).is_ok());
        assert!(validate_base_url("http://100.82.189.71:11434/v1", false).is_err());
        assert!(validate_base_url("http://100.82.189.71:11434/v1", true).is_ok());
    }

    #[tokio::test]
    async fn retries_once_when_first_llm_response_is_malformed_json() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "choices": [{"message": {"content": "not valid json at all"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5}
            })))
            .up_to_n_times(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "choices": [{"message": {"content": "{\"findings\": []}"}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 4}
            })))
            .mount(&server)
            .await;

        let client = OpenAiCompatibleClient::new(OpenAiCompatibleConfig {
            base_url: format!("{}/v1", server.uri()),
            model: "qwen2.5-coder:14b".to_string(),
            fallback_model: None,
            api_key: None,
            allow_insecure_http: true,
            timeout_secs: 10,
        })
        .expect("client init");

        let stats = client
            .review("sys", "usr")
            .await
            .expect("retry should succeed");
        assert!(stats.output.findings.is_empty());
        assert_eq!(stats.usage.prompt_tokens, 22);
        assert_eq!(stats.calls, 2);
    }

    #[test]
    fn detects_context_truncation_and_local_endpoints() {
        assert!(detect_context_truncation(5_000, 2_048).is_some());
        assert!(detect_context_truncation(5_000, 4_500).is_none());
        assert!(detect_context_truncation(500, 100).is_none());
        assert!(detect_context_truncation(5_000, 0).is_none());

        let local_client = OpenAiCompatibleClient::new(OpenAiCompatibleConfig {
            base_url: "http://localhost:11434/v1".to_string(),
            model: "qwen2.5-coder:7b".to_string(),
            fallback_model: None,
            api_key: None,
            allow_insecure_http: false,
            timeout_secs: 10,
        })
        .expect("local client");
        assert!(local_client.is_local_endpoint());

        let cloud_client = OpenAiCompatibleClient::new(OpenAiCompatibleConfig {
            base_url: "https://api.openai.com/v1".to_string(),
            model: "gpt-4o-mini".to_string(),
            fallback_model: None,
            api_key: None,
            allow_insecure_http: false,
            timeout_secs: 10,
        })
        .expect("cloud client");
        assert!(!cloud_client.is_local_endpoint());

        let hermes_proxy_client = OpenAiCompatibleClient::new(OpenAiCompatibleConfig {
            base_url: DEFAULT_HERMES_PROXY_URL.to_string(),
            model: "qwen/qwen4-35b-a3b".to_string(),
            fallback_model: None,
            api_key: None,
            allow_insecure_http: true,
            timeout_secs: 10,
        })
        .expect("hermes proxy client");
        assert!(!hermes_proxy_client.is_local_endpoint());
    }

    #[tokio::test]
    async fn falls_back_to_fallback_model_when_primary_fails() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(400))
            .up_to_n_times(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "choices": [{"message": {"content": "{\"findings\": []}"}}],
                "usage": {"prompt_tokens": 15, "completion_tokens": 3}
            })))
            .mount(&server)
            .await;

        let client = OpenAiCompatibleClient::new(OpenAiCompatibleConfig {
            base_url: format!("{}/v1", server.uri()),
            model: "qwen2.5-coder:7b".to_string(),
            fallback_model: Some("gemma4:e4b".to_string()),
            api_key: None,
            allow_insecure_http: true,
            timeout_secs: 10,
        })
        .expect("client init");

        let stats = client
            .review("sys", "usr")
            .await
            .expect("fallback model should succeed");
        assert!(stats.output.findings.is_empty());
        assert_eq!(stats.usage.prompt_tokens, 15);
    }

    #[test]
    fn resolves_provider_presets_cleanly() {
        let ollama = resolve_provider(
            Some(LlmProviderKind::Ollama),
            DEFAULT_OPENAI_BASE_URL,
            "GUARDIAN_LLM_API_KEY",
        )
        .expect("ollama preset");
        assert_eq!(ollama.base_url, DEFAULT_OLLAMA_BASE_URL);

        let openrouter = resolve_provider(
            Some(LlmProviderKind::Openrouter),
            DEFAULT_OPENAI_BASE_URL,
            "GUARDIAN_LLM_API_KEY",
        )
        .expect("openrouter preset");
        assert_eq!(openrouter.base_url, DEFAULT_OPENROUTER_BASE_URL);

        let custom = resolve_provider(
            Some(LlmProviderKind::Nous),
            "https://custom-nous.example.com/v1",
            "GUARDIAN_LLM_API_KEY",
        )
        .expect("custom nous url");
        assert_eq!(custom.base_url, "https://custom-nous.example.com/v1");

        let claude_cli = resolve_provider(
            Some(LlmProviderKind::ClaudeCli),
            DEFAULT_OPENAI_BASE_URL,
            "GUARDIAN_LLM_API_KEY",
        )
        .expect("claude-cli preset");
        assert_eq!(claude_cli.base_url, "cli://claude");
    }

    #[tokio::test]
    async fn anthropic_client_sends_messages_and_parses_usage() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "content": [{"type": "text", "text": "{\"findings\": []}"}],
                "usage": {"input_tokens": 42, "output_tokens": 7}
            })))
            .mount(&server)
            .await;

        // `AnthropicClient::new` enforces HTTPS unless localhost; mock server uses 127.0.0.1.
        let client = AnthropicClient {
            http: Client::new(),
            base_url: format!("{}/v1", server.uri()),
            model: "claude-sonnet-4-5".to_string(),
            fallback_model: None,
            api_key: "sk-ant-test".to_string(),
        };
        let stats = client.review("sys", "usr").await.expect("anthropic review");
        assert!(stats.output.findings.is_empty());
        assert_eq!(stats.usage.prompt_tokens, 42);
        assert_eq!(stats.usage.completion_tokens, 7);
    }

    #[test]
    fn extracts_cli_json_from_claude_envelope_and_raw_text() {
        let envelope = r#"{"type":"result","result":"{\"findings\": []}"}"#;
        assert_eq!(extract_cli_json_payload(envelope), r#"{"findings": []}"#);

        let raw = r#"{"findings": []}"#;
        assert_eq!(extract_cli_json_payload(raw), raw);
    }

    #[tokio::test]
    async fn cross_provider_fallback_recovers_and_records_warning() {
        let primary_srv = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(400).set_body_string("quota exceeded"))
            .mount(&primary_srv)
            .await;

        let fallback_srv = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "choices": [{"message": {"content": "{\"findings\": []}"}}],
                "usage": {"prompt_tokens": 25, "completion_tokens": 5}
            })))
            .mount(&fallback_srv)
            .await;

        let primary = LlmClient::from(
            OpenAiCompatibleClient::new(OpenAiCompatibleConfig {
                base_url: format!("{}/v1", primary_srv.uri()),
                model: "qwen/qwen4-35b-a3b".to_string(),
                fallback_model: None,
                api_key: None,
                allow_insecure_http: true,
                timeout_secs: 5,
            })
            .expect("primary"),
        );
        let fallback = LlmClient::from(
            OpenAiCompatibleClient::new(OpenAiCompatibleConfig {
                base_url: format!("{}/v1", fallback_srv.uri()),
                model: "qwen2.5-coder:7b".to_string(),
                fallback_model: None,
                api_key: None,
                allow_insecure_http: true,
                timeout_secs: 5,
            })
            .expect("fallback"),
        );

        let wrapped = primary.with_fallback(fallback, "ollama".to_string());
        let stats = wrapped
            .review("sys", "usr")
            .await
            .expect("fallback should succeed");
        assert!(stats.output.findings.is_empty());
        assert_eq!(stats.usage.prompt_tokens, 25);
        assert!(
            stats
                .warnings
                .iter()
                .any(|w| w.contains("fell back to `ollama`")),
            "expected fallback warning, got {:?}",
            stats.warnings
        );
    }
}
