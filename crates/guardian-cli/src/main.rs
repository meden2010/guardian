pub mod challenger;
pub mod eval;
pub mod github;
pub mod learn;
pub mod llm;
pub mod orchestrator;
pub mod profiles;
pub mod serve;

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use github::{GitHubClient, PrRef, PublishOutcome, PublishReviewParams};
use guardian_core::ast_context::SupportedLanguage;
use guardian_core::config::{apply_repo_config, parse_repo_config};
use guardian_core::diff::parse_unified_diff;
use guardian_core::filter::{
    format_enriched_pr_summary, format_inline_comment_with_advisor, SummaryReport,
};
use guardian_core::types::{
    ChallengerNote, LlmReviewOutput, PrCollision, PrMetadata, ReviewConfig, ReviewStatus,
    ReviewUsageMetrics, Severity,
};
use guardian_core::{finalize_review, prepare_review_with_context, PreparedDiff};
use llm::{
    build_llm_client, resolve_provider, LlmClient, LlmProviderKind, TokenUsage,
    DEFAULT_HERMES_PROXY_URL, DEFAULT_OLLAMA_BASE_URL, DEFAULT_OPENAI_BASE_URL,
};

#[derive(Debug, Parser)]
#[command(
    name = "guardian",
    version,
    about = "Low-noise, zero-infra PR code reviewer in Rust"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum CliSeverity {
    Low,
    Medium,
    High,
    Critical,
}

impl From<CliSeverity> for Severity {
    fn from(val: CliSeverity) -> Self {
        match val {
            CliSeverity::Low => Self::Low,
            CliSeverity::Medium => Self::Medium,
            CliSeverity::High => Self::High,
            CliSeverity::Critical => Self::Critical,
        }
    }
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Review a GitHub Pull Request or local git changes (`--staged`, `--base`, `--diff-file`)
    Review {
        /// Local unified diff path (for offline / dry-run testing)
        #[arg(long)]
        diff_file: Option<PathBuf>,

        /// Review staged local git changes (`git diff --staged`)
        #[arg(long)]
        staged: bool,

        /// Review local git changes against a base ref (`git diff <BASE>...HEAD`)
        #[arg(long)]
        base: Option<String>,

        /// Enable deep multi-agent analysis (overrides `.guardian.yml` `review.deep`)
        #[arg(long, env = "GUARDIAN_DEEP")]
        deep: bool,

        /// Enable Critic verification pass to drop false positives (overrides `.guardian.yml` `review.critic`)
        #[arg(long, env = "GUARDIAN_CRITIC")]
        critic: bool,

        /// GitHub PR (`owner/repo#123` or URL). Auto-detected in GitHub Actions if omitted.
        #[arg(long, env = "GUARDIAN_PR")]
        pr: Option<String>,

        /// Named provider profile from `~/.guardian/profiles.yml` (e.g. `--use nous`)
        #[arg(long = "use", env = "GUARDIAN_PROFILE")]
        use_profile: Option<String>,

        /// Path to local provider profiles YAML (defaults to `~/.guardian/profiles.yml`)
        #[arg(long, env = "GUARDIAN_PROFILES_FILE")]
        profiles_file: Option<PathBuf>,

        /// LLM / subscription provider preset (`nous`, `xai`, `hermes`, `ollama`, `openai`, `openrouter`, `gemini`, `anthropic`, `claude-cli`, `agy-cli`, `hermes-cli`)
        #[arg(long, env = "GUARDIAN_LLM_PROVIDER", value_enum)]
        provider: Option<LlmProviderKind>,

        /// Optional fallback provider tried automatically if the primary provider fails
        #[arg(long, env = "GUARDIAN_LLM_FALLBACK_PROVIDER", value_enum)]
        fallback_provider: Option<LlmProviderKind>,

        /// OpenAI-compatible base URL (e.g. `https://api.openai.com/v1` or `http://100.82.189.71:11434/v1`)
        #[arg(
            long,
            env = "GUARDIAN_LLM_BASE_URL",
            default_value = "https://api.openai.com/v1"
        )]
        base_url: String,

        /// Model identifier (required unless `--replay` is used)
        #[arg(long, env = "GUARDIAN_LLM_MODEL")]
        model: Option<String>,

        /// Optional fallback model tried automatically if the primary model fails
        #[arg(long, env = "GUARDIAN_LLM_FALLBACK_MODEL")]
        fallback_model: Option<String>,

        /// Optional separate model for Subagent 2 (Security/Contracts) in `--deep` mode (runs sequentially for VRAM safety)
        #[arg(long, env = "GUARDIAN_LLM_SECONDARY_MODEL")]
        secondary_model: Option<String>,

        /// Name of environment variable containing the LLM API key (optional for local servers)
        #[arg(long, default_value = "GUARDIAN_LLM_API_KEY")]
        api_key_env: String,

        /// Allow plain `http://` for trusted LAN / Tailscale inference servers
        #[arg(long, env = "GUARDIAN_ALLOW_INSECURE_HTTP")]
        allow_insecure_http: bool,

        /// Language for review comments (e.g. `en`, `es`). Overrides `.guardian.yml`.
        #[arg(long, env = "GUARDIAN_LANGUAGE")]
        language: Option<String>,

        /// Minimum severity to report. Overrides `.guardian.yml`.
        #[arg(long, env = "GUARDIAN_MIN_SEVERITY", value_enum)]
        min_severity: Option<CliSeverity>,

        /// Maximum comments published per PR. Overrides `.guardian.yml`.
        #[arg(long, env = "GUARDIAN_MAX_COMMENTS")]
        max_comments: Option<usize>,

        /// Maximum files analyzed per execution. Overrides `.guardian.yml`.
        #[arg(long, env = "GUARDIAN_MAX_FILES")]
        max_files: Option<usize>,

        /// Disable GitHub native ```suggestion blocks (always render `<details>` instead)
        #[arg(long, env = "GUARDIAN_NO_SUGGESTIONS")]
        no_suggestions: bool,

        /// Local `.guardian.yml` path (only used in `--diff-file` mode; PR mode always reads `base_sha`)
        #[arg(long)]
        config: Option<PathBuf>,

        /// HTTP request timeout in seconds for LLM calls
        #[arg(long, env = "GUARDIAN_TIMEOUT_SECS", default_value_t = 240)]
        timeout_secs: u64,

        /// Record raw redacted LLM response JSON into `<DIR>/llm_response.json`
        #[arg(long)]
        record: Option<PathBuf>,

        /// Replay raw LLM response JSON from `<DIR>/llm_response.json` without calling the LLM
        #[arg(long)]
        replay: Option<PathBuf>,

        /// Run the full pipeline without posting comments to GitHub
        #[arg(long, env = "GUARDIAN_DRY_RUN")]
        dry_run: bool,

        /// Exit with non-zero code on operational errors (default false = fail-open)
        #[arg(long, env = "GUARDIAN_FAIL_ON_ERROR")]
        fail_on_error: bool,

        /// Override GitHub REST API base URL (used for GitHub Enterprise or testing)
        #[arg(long, env = "GITHUB_API_URL", default_value = "https://api.github.com")]
        github_api_url: String,
    },

    /// Validate a `.guardian.yml` repository configuration file
    Validate {
        /// Path to the `.guardian.yml` file to validate
        #[arg(default_value = ".guardian.yml")]
        path: PathBuf,
    },

    /// Run benchmark evaluation suite (`evals/cases`) in live LLM or offline replay mode
    Eval(eval::EvalArgs),

    /// Run a self-hosted GitHub App webhook server listening for PR events
    Serve(serve::ServeArgs),

    /// Extract curated learning rules from PR review threads (`--pr owner/repo#123`)
    Learn(learn::LearnArgs),

    /// Validate environment, URL safety, and LLM / GitHub connectivity
    Doctor {
        /// LLM / subscription provider preset (`nous`, `xai`, `hermes`, `ollama`, `openai`, `openrouter`, `gemini`, `anthropic`, `claude-cli`, `agy-cli`, `hermes-cli`)
        #[arg(long, env = "GUARDIAN_LLM_PROVIDER", value_enum)]
        provider: Option<LlmProviderKind>,

        #[arg(
            long,
            env = "GUARDIAN_LLM_BASE_URL",
            default_value = "https://api.openai.com/v1"
        )]
        base_url: String,

        #[arg(long, env = "GUARDIAN_LLM_MODEL")]
        model: Option<String>,

        #[arg(long, default_value = "GUARDIAN_LLM_API_KEY")]
        api_key_env: String,

        #[arg(long, env = "GUARDIAN_ALLOW_INSECURE_HTTP")]
        allow_insecure_http: bool,

        /// Actively ping `/models` on the configured LLM endpoint
        #[arg(long)]
        check_network: bool,
    },

    /// Inspect available LLM subscriptions, CLIs, API keys, and local profiles
    Providers {
        /// Path to local provider profiles YAML (defaults to `~/.guardian/profiles.yml`)
        #[arg(long, env = "GUARDIAN_PROFILES_FILE")]
        profiles_file: Option<PathBuf>,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    let cli = Cli::parse();
    match cli.command {
        Commands::Doctor {
            provider,
            base_url,
            model,
            api_key_env,
            allow_insecure_http,
            check_network,
        } => {
            run_doctor(
                provider,
                &base_url,
                model.as_deref(),
                &api_key_env,
                allow_insecure_http,
                check_network,
            )
            .await
        }
        Commands::Validate { path } => run_validate(&path),
        Commands::Providers { profiles_file } => run_providers(profiles_file.as_deref()).await,
        Commands::Eval(args) => {
            eval::run_eval(args).await?;
            Ok(())
        }
        Commands::Serve(args) => serve::run_serve(args).await,
        Commands::Learn(args) => learn::run_learn(args).await,
        cmd @ Commands::Review { .. } => {
            let mut fail_on_error = matches!(
                &cmd,
                Commands::Review {
                    fail_on_error: true,
                    ..
                }
            );
            if let Err(err) = run_review(cmd, &mut fail_on_error).await {
                let safe_err = guardian_core::redact::redact_secrets(&format!("{err:#}"));
                eprintln!("::warning::Guardian review did not complete: {safe_err}");
                append_step_summary(&format!(
                    "### Guardian Operator Summary\n- **Status:** Error (`{safe_err}`)\n"
                ));
                if fail_on_error {
                    std::process::exit(1);
                }
            }
            Ok(())
        }
    }
}

async fn run_doctor(
    provider: Option<LlmProviderKind>,
    base_url: &str,
    model: Option<&str>,
    api_key_env: &str,
    allow_insecure_http: bool,
    check_network: bool,
) -> Result<()> {
    let resolved = resolve_provider(provider, base_url, api_key_env)?;
    let validated_url = if resolved.base_url.starts_with("cli://") {
        resolved.base_url.clone()
    } else {
        llm::validate_base_url(&resolved.base_url, allow_insecure_http)?
    };
    let has_llm_key = resolved.api_key.is_some();
    let has_gh_token = std::env::var("GITHUB_TOKEN")
        .map(|v| !v.trim().is_empty())
        .unwrap_or(false);

    println!("Guardian v{} doctor", guardian_core::VERSION);
    println!("  provider       : {}", resolved.source_label);
    println!("  base_url       : {validated_url} (OK)");
    println!(
        "  model          : {}",
        model.unwrap_or("<not set: pass --model or GUARDIAN_LLM_MODEL>")
    );
    println!(
        "  auth           : {}",
        if has_llm_key {
            "present (masked)"
        } else {
            "not set (OK for unauthenticated local models)"
        }
    );
    println!(
        "  GITHUB_TOKEN   : {}",
        if has_gh_token {
            "present (masked)"
        } else {
            "not set (required for --pr mode)"
        }
    );

    if check_network {
        let client = build_llm_client(
            provider,
            base_url,
            model.unwrap_or("doctor-probe").to_string(),
            None,
            api_key_env,
            allow_insecure_http,
            15,
        )?;
        client.check_models_endpoint().await?;
        println!("  LLM /models    : reachable (OK)");
    }

    Ok(())
}

fn run_validate(path: &Path) -> Result<()> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("failed reading config file `{}`", path.display()))?;
    let parsed = parse_repo_config(&raw)?;
    for warning in &parsed.warnings {
        eprintln!("Warning: {warning}");
    }
    let effective = apply_repo_config(&ReviewConfig::default(), &parsed.file);

    println!(
        "Guardian v{} — `{}` is valid",
        guardian_core::VERSION,
        path.display()
    );
    println!("  language       : {}", effective.language);
    println!("  min_severity   : {}", effective.min_severity.as_str());
    println!("  max_comments   : {}", effective.max_comments);
    println!("  max_files      : {}", effective.max_files);
    println!("  suggestions    : {}", effective.suggestions_enabled);
    println!("  skip_drafts    : {}", effective.skip_drafts);
    println!("  skip_bots      : {}", effective.skip_bots);
    println!("  fail_on_error  : {}", effective.fail_on_error);
    println!(
        "  ignore_paths   : {} pattern(s)",
        effective.ignore_paths.len()
    );
    println!("  team rules     : {} rule(s)", effective.rules.len());
    if !parsed.warnings.is_empty() {
        println!("  warnings       : {}", parsed.warnings.len());
    }
    Ok(())
}

async fn run_providers(profiles_file: Option<&Path>) -> Result<()> {
    println!("Guardian v{} — Provider & Subscription Status\n", guardian_core::VERSION);

    println!("API Keys (environment):");
    for (label, env_name) in [
        ("Nous Portal", "NOUS_API_KEY"),
        ("xAI Grok", "XAI_API_KEY"),
        ("Anthropic", "ANTHROPIC_API_KEY"),
        ("OpenAI", "OPENAI_API_KEY"),
        ("Google Gemini", "GEMINI_API_KEY"),
        ("OpenRouter", "OPENROUTER_API_KEY"),
        ("Generic LLM", "GUARDIAN_LLM_API_KEY"),
    ] {
        let present = std::env::var(env_name)
            .map(|v| !v.trim().is_empty())
            .unwrap_or(false);
        let mark = if present { "✓" } else { "·" };
        let status = if present { "configured" } else { "not set" };
        println!("  {mark} {label:<15} ({env_name:<20}) : {status}");
    }

    println!("\nLocal Subscription Proxies & Servers:");
    let http = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(2))
        .build()?;
    let hermes_ok = http
        .get(format!("{DEFAULT_HERMES_PROXY_URL}/models"))
        .send()
        .await
        .is_ok();
    println!(
        "  {} Hermes OAuth Proxy ({DEFAULT_HERMES_PROXY_URL}) : {}",
        if hermes_ok { "✓" } else { "·" },
        if hermes_ok {
            "running"
        } else {
            "offline (start: hermes proxy start --provider nous)"
        }
    );
    let ollama_ok = http
        .get(format!("{DEFAULT_OLLAMA_BASE_URL}/models"))
        .send()
        .await
        .is_ok();
    println!(
        "  {} Ollama Local       ({DEFAULT_OLLAMA_BASE_URL}) : {}",
        if ollama_ok { "✓" } else { "·" },
        if ollama_ok { "running" } else { "offline" }
    );

    println!("\nSubscription CLIs:");
    for (preset, bin, hint) in [
        ("claude-cli", "claude", "claude auth login"),
        ("agy-cli", "agy", "agy auth login"),
        ("hermes-cli", "hermes", "hermes portal"),
    ] {
        let installed = std::process::Command::new(bin)
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        println!(
            "  {} {preset:<12} (`{bin}`) : {}",
            if installed { "✓" } else { "·" },
            if installed {
                "installed"
            } else {
                hint
            }
        );
    }

    println!("\nLocal Profiles:");
    let catalog = profiles::load_profiles(profiles_file)?;
    if catalog.profiles.is_empty() {
        let default_path = profiles::default_profiles_path()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "~/.guardian/profiles.yml".to_string());
        println!("  · none found (create `{default_path}` to enable `--use <profile>`)");
    } else {
        for (name, p) in &catalog.profiles {
            let is_def = catalog.default_profile.as_deref() == Some(name.as_str());
            let fb = p
                .fallback_profile
                .as_deref()
                .map(|f| format!(" -> fallback: {f}"))
                .unwrap_or_default();
            println!(
                "  {} {name:<14} provider={:<10} model={}{fb}",
                if is_def { "★" } else { "•" },
                p.provider,
                p.model.as_deref().unwrap_or("<required>")
            );
        }
    }

    Ok(())
}

#[derive(Debug, Clone)]
pub struct CliConfigOverrides {
    pub language: Option<String>,
    pub min_severity: Option<CliSeverity>,
    pub max_comments: Option<usize>,
    pub max_files: Option<usize>,
    pub no_suggestions: bool,
    pub fail_on_error: bool,
    pub deep: bool,
    pub critic: bool,
}

pub struct ReviewExecutionParams {
    pub diff_file: Option<PathBuf>,
    pub staged: bool,
    pub base: Option<String>,
    pub pr: Option<String>,
    pub use_profile: Option<String>,
    pub profiles_file: Option<PathBuf>,
    pub provider: Option<LlmProviderKind>,
    pub fallback_provider: Option<LlmProviderKind>,
    pub base_url: String,
    pub model: Option<String>,
    pub fallback_model: Option<String>,
    pub secondary_model: Option<String>,
    pub api_key_env: String,
    pub allow_insecure_http: bool,
    pub overrides: CliConfigOverrides,
    pub local_config_path: Option<PathBuf>,
    pub timeout_secs: u64,
    pub record: Option<PathBuf>,
    pub replay: Option<PathBuf>,
    pub dry_run: bool,
    pub github_api_url: String,
    pub github_token_override: Option<String>,
}

fn resolve_effective_config(
    repo_yaml: Option<&str>,
    overrides: &CliConfigOverrides,
) -> Result<ReviewConfig> {
    let mut cfg = ReviewConfig::default();
    if let Some(raw) = repo_yaml {
        let parsed = parse_repo_config(raw)?;
        for warning in &parsed.warnings {
            eprintln!("::warning::{warning}");
        }
        cfg = apply_repo_config(&cfg, &parsed.file);
    }

    if let Some(lang) = &overrides.language {
        if !lang.trim().is_empty() {
            cfg.language = lang.trim().to_string();
        }
    }
    if let Some(sev) = overrides.min_severity {
        cfg.min_severity = sev.into();
    }
    if let Some(max_c) = overrides.max_comments {
        cfg.max_comments = max_c;
    }
    if let Some(max_f) = overrides.max_files {
        cfg.max_files = max_f;
    }
    if overrides.no_suggestions {
        cfg.suggestions_enabled = false;
    }
    if overrides.fail_on_error {
        cfg.fail_on_error = true;
    }
    if overrides.deep {
        cfg.deep = true;
    }
    if overrides.critic {
        cfg.critic = true;
    }
    Ok(cfg)
}

async fn run_review(cmd: Commands, effective_fail_on_error: &mut bool) -> Result<()> {
    let Commands::Review {
        diff_file,
        staged,
        base,
        deep,
        critic,
        pr,
        use_profile,
        profiles_file,
        provider,
        fallback_provider,
        base_url,
        model,
        fallback_model,
        secondary_model,
        api_key_env,
        allow_insecure_http,
        language,
        min_severity,
        max_comments,
        max_files,
        no_suggestions,
        config: local_config_path,
        timeout_secs,
        record,
        replay,
        dry_run,
        fail_on_error,
        github_api_url,
    } = cmd
    else {
        unreachable!()
    };

    execute_review_with_token(
        ReviewExecutionParams {
            diff_file,
            staged,
            base,
            pr,
            use_profile,
            profiles_file,
            provider,
            fallback_provider,
            base_url,
            model,
            fallback_model,
            secondary_model,
            api_key_env,
            allow_insecure_http,
            overrides: CliConfigOverrides {
                language,
                min_severity,
                max_comments,
                max_files,
                no_suggestions,
                fail_on_error,
                deep,
                critic,
            },
            local_config_path,
            timeout_secs,
            record,
            replay,
            dry_run,
            github_api_url,
            github_token_override: None,
        },
        effective_fail_on_error,
    )
    .await
}

/// Runs only the Challenger pass on external bot comments for a PR and splices
/// the updated validation section into Guardian's existing summary comment.
pub async fn execute_challenger_with_token(params: ReviewExecutionParams) -> Result<()> {
    let pr_spec = params
        .pr
        .ok_or_else(|| anyhow::anyhow!("missing PR spec for challenger execution"))?;
    let pr_ref = PrRef::parse(&pr_spec)?;
    let gh_token = match params.github_token_override {
        Some(tok) if !tok.trim().is_empty() => tok,
        _ => std::env::var("GITHUB_TOKEN")
            .context("ERR_MISSING_GITHUB_TOKEN: set GITHUB_TOKEN for challenger")?,
    };
    let gh = GitHubClient::new(params.github_api_url, gh_token)?;
    let external_comments = gh.fetch_external_bot_comments(&pr_ref).await;
    if external_comments.is_empty() {
        return Ok(());
    }

    let pr_info = gh.fetch_pr(&pr_ref).await?;
    let repo_yaml = gh
        .fetch_file_at_ref(&pr_ref, ".guardian.yml", &pr_info.base.sha)
        .await?;
    let config = resolve_effective_config(repo_yaml.as_deref(), &params.overrides)?;
    let raw_diff = gh.fetch_pr_diff(&pr_ref).await?;
    let parsed_diff = parse_unified_diff(&raw_diff, &config);
    let annotated_diff = guardian_core::diff::render_files_for_prompt(&parsed_diff.files);

    let model = params
        .secondary_model
        .as_deref()
        .or(params.model.as_deref())
        .ok_or_else(|| anyhow::anyhow!("ERR_MISSING_MODEL: pass --model"))?
        .to_string();
    let client = build_llm_client(
        params.provider,
        &params.base_url,
        model,
        params.fallback_model,
        &params.api_key_env,
        params.allow_insecure_http,
        params.timeout_secs,
    )?;

    let (notes, _usage) = challenger::validate_external_bot_comments(
        &client,
        &external_comments,
        &annotated_diff,
        None,
        &config.language,
    )
    .await?;

    let updated = gh
        .update_summary_challenger(&pr_ref, &notes, &config.language)
        .await?;
    let replies_posted = gh
        .post_challenger_replies(&pr_ref, &notes, &config.language)
        .await;
    tracing::info!(
        pr = %pr_spec,
        external_comments = external_comments.len(),
        challenger_notes = notes.len(),
        summary_updated = updated,
        replies_posted,
        "Completed webhook Challenger validation"
    );
    Ok(())
}

pub async fn execute_review_with_token(
    params: ReviewExecutionParams,
    effective_fail_on_error: &mut bool,
) -> Result<()> {
    let ReviewExecutionParams {
        diff_file,
        staged,
        base,
        pr,
        use_profile,
        profiles_file,
        provider,
        fallback_provider,
        base_url,
        model,
        fallback_model,
        secondary_model,
        api_key_env,
        allow_insecure_http,
        overrides,
        local_config_path,
        timeout_secs,
        record,
        replay,
        dry_run,
        github_api_url,
        github_token_override,
    } = params;

    let started = Instant::now();

    // Resolve optional local provider profile (`--use <profile>` or `default_profile` when no explicit `--provider`/`--model` set).
    let profile_catalog = profiles::load_profiles(profiles_file.as_deref())?;
    let selected_profile = if use_profile.is_some() || (provider.is_none() && model.is_none()) {
        profile_catalog.resolve(use_profile.as_deref())?
    } else {
        None
    };

    let eff_provider = match (provider, selected_profile) {
        (Some(p), _) => Some(p),
        (None, Some((_, prof))) => Some(prof.parsed_provider()?),
        (None, None) => None,
    };
    let eff_base_url = if base_url.trim().trim_end_matches('/') == DEFAULT_OPENAI_BASE_URL {
        selected_profile
            .and_then(|(_, p)| p.base_url.clone())
            .unwrap_or(base_url)
    } else {
        base_url
    };
    let eff_model = model.or_else(|| selected_profile.and_then(|(_, p)| p.model.clone()));
    let eff_fallback_model =
        fallback_model.or_else(|| selected_profile.and_then(|(_, p)| p.fallback_model.clone()));
    let eff_secondary_model =
        secondary_model.or_else(|| selected_profile.and_then(|(_, p)| p.secondary_model.clone()));
    let eff_api_key_env = if api_key_env == "GUARDIAN_LLM_API_KEY" {
        selected_profile
            .and_then(|(_, p)| p.api_key_env.clone())
            .unwrap_or(api_key_env)
    } else {
        api_key_env
    };
    let eff_allow_insecure = allow_insecure_http
        || selected_profile
            .and_then(|(_, p)| p.allow_insecure_http)
            .unwrap_or(false);

    let model_label = match (&eff_model, &replay) {
        (Some(m), _) => m.clone(),
        (None, Some(_)) => "replay".to_string(),
        (None, None) => {
            anyhow::bail!(
                "ERR_MISSING_MODEL: pass --model (or GUARDIAN_LLM_MODEL / --use <profile>) unless --replay is set"
            )
        }
    };

    // Resolve input source: local (`--diff-file` / `--staged` / `--base`) vs `--pr` / GitHub Actions event.
    let (
        raw_diff,
        metadata,
        config,
        config_source,
        existing_fps,
        resolved_threads,
        file_sources,
        pr_collisions,
        base_repo_skills,
        gh_ctx,
    ) = if diff_file.is_some() || staged || base.is_some() {
        let content = if let Some(path) = diff_file {
            fs::read_to_string(&path)
                .with_context(|| format!("failed reading diff file `{}`", path.display()))?
        } else {
            run_local_git_diff(staged, base.as_deref())?
        };
        let (repo_yaml, src_label) = if let Some(cfg_path) = &local_config_path {
            let raw = fs::read_to_string(cfg_path)
                .with_context(|| format!("failed reading config file `{}`", cfg_path.display()))?;
            (Some(raw), cfg_path.display().to_string())
        } else if Path::new(".guardian.yml").is_file() {
            let raw = fs::read_to_string(".guardian.yml")
                .context("failed reading local `.guardian.yml`")?;
            (Some(raw), ".guardian.yml (local)".to_string())
        } else {
            (None, "defaults".to_string())
        };
        let config = resolve_effective_config(repo_yaml.as_deref(), &overrides)?;
        *effective_fail_on_error = config.fail_on_error;

        // Load local working-tree files for AST context (best effort).
        let preview_parsed = parse_unified_diff(&content, &config);
        let mut sources: HashMap<String, String> = HashMap::new();
        for file in preview_parsed.files.iter().take(20) {
            if SupportedLanguage::from_path(&file.path).is_some() {
                if let Ok(src) = fs::read_to_string(&file.path) {
                    sources.insert(file.path.clone(), src);
                }
            }
        }

        let mut local_skills: Vec<(String, String)> = Vec::new();
        if let Ok(agents_md) = fs::read_to_string("AGENTS.md") {
            local_skills.push(("AGENTS.md".to_string(), agents_md));
        }
        if let Ok(entries) = fs::read_dir(".guardian/skills") {
            let mut paths: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|de| de.path()))
                .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("md"))
                .collect();
            paths.sort();
            for p in paths.into_iter().take(5) {
                if let Ok(body) = fs::read_to_string(&p) {
                    let name = p
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("skill.md")
                        .to_string();
                    local_skills.push((name, body));
                }
            }
        }

        (
            content,
            PrMetadata::default(),
            config,
            src_label,
            HashSet::new(),
            0usize,
            sources,
            Vec::new(),
            local_skills,
            None,
        )
    } else {
        let pr_spec = match pr {
            Some(s) => s,
            None => detect_pr_from_github_env()?,
        };
        let pr_ref = PrRef::parse(&pr_spec)?;
        let gh_token = match github_token_override {
            Some(tok) if !tok.trim().is_empty() => tok,
            _ => std::env::var("GITHUB_TOKEN")
                .context("ERR_MISSING_GITHUB_TOKEN: set GITHUB_TOKEN for PR review")?,
        };
        let gh = GitHubClient::new(github_api_url, gh_token)?;
        let pr_info = gh.fetch_pr(&pr_ref).await?;

        // Security invariant: ALWAYS read `.guardian.yml` from `base.sha`, NEVER from PR `head.sha`.
        let repo_yaml = gh
            .fetch_file_at_ref(&pr_ref, ".guardian.yml", &pr_info.base.sha)
            .await?;
        let config_source = if repo_yaml.is_some() {
            format!(
                ".guardian.yml@{}",
                &pr_info.base.sha[..pr_info.base.sha.len().min(7)]
            )
        } else {
            "defaults".to_string()
        };
        let config = resolve_effective_config(repo_yaml.as_deref(), &overrides)?;
        *effective_fail_on_error = config.fail_on_error;

        if let Some(skip_reason) = pr_info.skip_reason(config.skip_drafts, config.skip_bots) {
            println!("Guardian skipped PR: {skip_reason}");
            append_step_summary(&format!(
                "### Guardian Operator Summary\n- **Status:** Skipped (`{skip_reason}`)\n"
            ));
            return Ok(());
        }

        let head_sha = pr_info.head.sha.clone();
        let check_run_id = if !dry_run {
            let custom_svg = std::env::var("GUARDIAN_PROCESSING_SVG_URL")
                .ok()
                .filter(|s| !s.trim().is_empty());
            let cid = gh
                .start_check_run(&pr_ref, &head_sha, &config.language)
                .await;
            if let Err(e) = gh
                .publish_processing_state(&pr_ref, &config.language, custom_svg.as_deref())
                .await
            {
                tracing::warn!(error = %e, "Could not post initial processing banner");
            }
            cid
        } else {
            None
        };

        let diff_text = gh.fetch_pr_diff(&pr_ref).await?;
        let existing = gh.fetch_existing_fingerprints(&pr_ref).await?;

        // Passively fetch full sources for AST-supported files via GitHub API (no checkout).
        let preview_parsed = parse_unified_diff(&diff_text, &config);
        let mut sources: HashMap<String, String> = HashMap::new();
        for file in preview_parsed.files.iter().take(20) {
            if SupportedLanguage::from_path(&file.path).is_some() {
                if let Ok(Some(src)) = gh.fetch_file_at_ref(&pr_ref, &file.path, &head_sha).await {
                    sources.insert(file.path.clone(), src);
                }
            }
        }

        let preview_paths: Vec<String> = preview_parsed
            .files
            .iter()
            .map(|f| f.path.clone())
            .collect();
        let collisions: Vec<PrCollision> = if !pr_info.base.ref_name.is_empty() {
            gh.fetch_open_pr_collisions(&pr_ref, &pr_info.base.ref_name, &preview_paths)
                .await
        } else {
            Vec::new()
        };

        // Security invariant: ALWAYS read repo skills (`AGENTS.md`, `.guardian/skills/learned.md`)
        // from `base.sha`, NEVER from PR `head.sha`.
        let mut base_skills: Vec<(String, String)> = Vec::new();
        for skill_path in ["AGENTS.md", ".guardian/skills/learned.md"] {
            if let Ok(Some(content)) = gh
                .fetch_file_at_ref(&pr_ref, skill_path, &pr_info.base.sha)
                .await
            {
                base_skills.push((skill_path.to_string(), content));
            }
        }

        (
            diff_text,
            pr_info.to_metadata(),
            config,
            config_source,
            existing.fingerprints,
            existing.resolved_threads,
            sources,
            collisions,
            base_skills,
            Some((gh, pr_ref, head_sha, check_run_id)),
        )
    };

    let prepared = prepare_review_with_context(&raw_diff, &metadata, &config, &file_sources);
    let (
        parsed_diff,
        _prompt,
        ast_context_files,
        redacted_metadata,
        annotated_diff,
        rendered_file_context,
    ) = match prepared {
        PreparedDiff::Skip {
            status: ReviewStatus::Skipped { reason },
            parsed_diff,
        } => {
            println!(
                "Guardian skipped review: {reason} (skipped_files={})",
                parsed_diff.skipped_files.len()
            );
            if !dry_run {
                if let Some((gh, pr_ref, head_sha, check_run_id)) = &gh_ctx {
                    let skip_status = ReviewStatus::Skipped {
                        reason: reason.clone(),
                    };
                    let _ = gh
                        .publish_review(
                            pr_ref,
                            &PublishReviewParams {
                                expected_head_sha: head_sha,
                                status: &skip_status,
                                reviewed_files: &[],
                                skipped_files: &parsed_diff.skipped_files,
                                inline_findings: &[],
                                fallback_findings: &[],
                                pr_collisions: &[],
                                challenger_notes: &[],
                                partial_warnings: &[],
                                deduplicated_count: 0,
                                resolved_threads_count: resolved_threads,
                                model_name: &model_label,
                                language: &config.language,
                                suggestions_enabled: config.suggestions_enabled,
                                fix_advisor: None,
                                review_usage: None,
                            },
                        )
                        .await;
                    if let Some(cid) = check_run_id {
                        gh.complete_check_run(pr_ref, *cid, "neutral", "Skipped", &reason)
                            .await;
                    }
                }
            }
            append_step_summary(&format!(
                "### Guardian Operator Summary\n- **Status:** Skipped (`{reason}`)\n- **Skipped files:** {}\n",
                parsed_diff.skipped_files.len()
            ));
            return Ok(());
        }
        PreparedDiff::Skip { .. } => return Ok(()),
        PreparedDiff::Ready {
            parsed_diff,
            prompt,
            ast_context_files,
            redacted_metadata,
            annotated_diff,
            rendered_file_context,
        } => (
            parsed_diff,
            prompt,
            ast_context_files,
            redacted_metadata,
            annotated_diff,
            rendered_file_context,
        ),
    };

    struct ReviewRunOutput {
        output: LlmReviewOutput,
        usage: TokenUsage,
        llm_calls: usize,
        challenger_notes: Vec<ChallengerNote>,
        partial_warnings: Vec<String>,
    }

    let llm_result: Result<ReviewRunOutput> = async {
        if let Some(replay_dir) = &replay {
            let replay_file = replay_dir.join("llm_response.json");
            let raw = fs::read_to_string(&replay_file).with_context(|| {
                format!("failed reading replay file `{}`", replay_file.display())
            })?;
            let output: LlmReviewOutput =
                serde_json::from_str(&raw).context("invalid JSON in replay file")?;
            Ok(ReviewRunOutput {
                output,
                usage: TokenUsage::default(),
                llm_calls: 0,
                challenger_notes: Vec::new(),
                partial_warnings: Vec::new(),
            })
        } else {
            let mut llm_client: LlmClient = build_llm_client(
                eff_provider,
                &eff_base_url,
                model_label.clone(),
                eff_fallback_model.clone(),
                &eff_api_key_env,
                eff_allow_insecure,
                timeout_secs,
            )?;
            if let Some((fb_name, fb_prof)) =
                selected_profile.and_then(|(_, p)| profile_catalog.get_fallback(p))
            {
                let fb_provider = fb_prof.parsed_provider()?;
                let fb_url = fb_prof
                    .base_url
                    .as_deref()
                    .unwrap_or(DEFAULT_OPENAI_BASE_URL);
                let fb_model = fb_prof
                    .model
                    .clone()
                    .unwrap_or_else(|| model_label.clone());
                let fb_key_env = fb_prof
                    .api_key_env
                    .as_deref()
                    .unwrap_or("GUARDIAN_LLM_API_KEY");
                let fb_insecure = eff_allow_insecure || fb_prof.allow_insecure_http.unwrap_or(false);
                if let Ok(fb_client) = build_llm_client(
                    Some(fb_provider),
                    fb_url,
                    fb_model,
                    fb_prof.fallback_model.clone(),
                    fb_key_env,
                    fb_insecure,
                    timeout_secs,
                ) {
                    llm_client = llm_client.with_fallback(fb_client, fb_name.to_string());
                }
            } else if let Some(fb_prov) = fallback_provider {
                let fb_model = eff_fallback_model
                    .clone()
                    .unwrap_or_else(|| model_label.clone());
                if let Ok(fb_client) = build_llm_client(
                    Some(fb_prov),
                    DEFAULT_OPENAI_BASE_URL,
                    fb_model,
                    None,
                    "GUARDIAN_LLM_API_KEY",
                    eff_allow_insecure,
                    timeout_secs,
                ) {
                    llm_client =
                        llm_client.with_fallback(fb_client, fb_prov.as_str().to_string());
                }
            }
            let secondary_client = eff_secondary_model
                .as_deref()
                .map(str::trim)
                .filter(|m| !m.is_empty() && *m != model_label)
                .map(|m| llm_client.with_model(m.to_string()));

            let orch_out = orchestrator::run_orchestrated_review(
                &llm_client,
                &orchestrator::OrchestratorInput {
                    metadata: &redacted_metadata,
                    parsed_diff: &parsed_diff,
                    annotated_diff: &annotated_diff,
                    file_context: rendered_file_context.as_deref(),
                    base_repo_skills: &base_repo_skills,
                    pr_collisions: &pr_collisions,
                    config: &config,
                    secondary_client: secondary_client.as_ref(),
                    use_critic: config.critic,
                },
            )
            .await?;
            for warn in &orch_out.partial_warnings {
                eprintln!("::warning::Guardian deep review partial warning: {warn}");
            }

            let mut total_usage = orch_out.usage;
            let mut total_calls = orch_out.llm_calls;
            let mut challenger_notes = Vec::new();
            if let Some((gh, pr_ref, _, _)) = &gh_ctx {
                let external_comments = gh.fetch_external_bot_comments(pr_ref).await;
                if !external_comments.is_empty() {
                    let challenger_client = secondary_client.as_ref().unwrap_or(&llm_client);
                    match challenger::validate_external_bot_comments(
                        challenger_client,
                        &external_comments,
                        &annotated_diff,
                        rendered_file_context.as_deref(),
                        &config.language,
                    )
                    .await
                    {
                        Ok((notes, ch_usage)) => {
                            total_calls += 1;
                            total_usage.prompt_tokens += ch_usage.prompt_tokens;
                            total_usage.completion_tokens += ch_usage.completion_tokens;
                            challenger_notes = notes;
                        }
                        Err(e) => {
                            tracing::warn!(error = %e, "External bot Challenger validation failed; continuing without it");
                        }
                    }
                }
            }

            if let Some(rec_dir) = &record {
                fs::create_dir_all(rec_dir)?;
                let pretty = serde_json::to_string_pretty(&orch_out.output)?;
                fs::write(rec_dir.join("llm_response.json"), pretty)?;
            }
            Ok(ReviewRunOutput {
                output: orch_out.output,
                usage: total_usage,
                llm_calls: total_calls,
                challenger_notes,
                partial_warnings: orch_out.partial_warnings,
            })
        }
    }
    .await;

    let ReviewRunOutput {
        output: llm_output,
        usage,
        llm_calls,
        challenger_notes,
        partial_warnings,
    } = match llm_result {
        Ok(pair) => pair,
        Err(err) => {
            if !dry_run {
                if let Some((gh, pr_ref, _, check_run_id)) = &gh_ctx {
                    let safe_reason = guardian_core::redact::redact_secrets(&format!("{err:#}"));
                    gh.publish_error_summary(pr_ref, &safe_reason, &model_label, &config.language)
                        .await;
                    if let Some(cid) = check_run_id {
                        gh.complete_check_run(
                            pr_ref,
                            *cid,
                            "neutral",
                            "Review could not complete",
                            &safe_reason,
                        )
                        .await;
                    }
                }
            }
            return Err(err);
        }
    };

    let (mut filtered, _default_summary_md) = finalize_review(
        llm_output,
        &parsed_diff,
        &config,
        &existing_fps,
        &model_label,
    );
    if !partial_warnings.is_empty() && matches!(filtered.status, ReviewStatus::ReviewedClean) {
        let reason = if config.language.to_ascii_lowercase().starts_with("es") {
            format!(
                "{} subagente(s)/advertencia(s) parciales durante el análisis",
                partial_warnings.len()
            )
        } else {
            format!(
                "{} partial execution warning(s) occurred during analysis",
                partial_warnings.len()
            )
        };
        filtered.status = ReviewStatus::ReviewedPartial { reason };
    }
    let elapsed = started.elapsed();
    let review_usage = if llm_calls > 0 {
        Some(ReviewUsageMetrics {
            prompt_tokens: usage.prompt_tokens,
            completion_tokens: usage.completion_tokens,
            duration_ms: elapsed.as_millis() as u64,
            llm_calls,
        })
    } else {
        None
    };

    let reviewed_paths: Vec<String> = parsed_diff.files.iter().map(|f| f.path.clone()).collect();
    let summary_md = format_enriched_pr_summary(&SummaryReport {
        status: &filtered.status,
        reviewed_files: &reviewed_paths,
        skipped_files: &parsed_diff.skipped_files,
        inline_findings: &filtered.inline_findings,
        fallback_findings: &filtered.summary_fallback_findings,
        pr_collisions: &pr_collisions,
        challenger_notes: &challenger_notes,
        partial_warnings: &partial_warnings,
        deduplicated_count: filtered.trace.dropped_duplicate_existing,
        resolved_threads_count: resolved_threads,
        model_name: &model_label,
        language: &config.language,
        fix_advisor: Some(&config.fix_advisor),
        review_usage,
    });

    if dry_run || gh_ctx.is_none() {
        println!("{summary_md}");
        println!("Funnel: {}", filtered.trace.format_funnel());
        for f in &filtered.inline_findings {
            let formatted = format_inline_comment_with_advisor(
                f,
                &config.language,
                config.suggestions_enabled,
                Some(&config.fix_advisor),
            );
            println!(
                "\n--- INLINE {}:{} [{} | {}] (fp={}) ---\n{formatted}",
                f.path,
                f.line,
                f.severity.as_str(),
                f.category.as_str(),
                &f.fingerprint[..15],
            );
        }
    } else if let Some((gh, pr_ref, head_sha, check_run_id)) = gh_ctx {
        let outcome = gh
            .publish_review(
                &pr_ref,
                &PublishReviewParams {
                    expected_head_sha: &head_sha,
                    status: &filtered.status,
                    reviewed_files: &reviewed_paths,
                    skipped_files: &parsed_diff.skipped_files,
                    inline_findings: &filtered.inline_findings,
                    fallback_findings: &filtered.summary_fallback_findings,
                    pr_collisions: &pr_collisions,
                    challenger_notes: &challenger_notes,
                    partial_warnings: &partial_warnings,
                    deduplicated_count: filtered.trace.dropped_duplicate_existing,
                    resolved_threads_count: resolved_threads,
                    model_name: &model_label,
                    language: &config.language,
                    suggestions_enabled: config.suggestions_enabled,
                    fix_advisor: Some(&config.fix_advisor),
                    review_usage,
                },
            )
            .await?;
        match outcome {
            PublishOutcome::Published {
                inline_posted,
                fallback_posted,
            } => {
                if !challenger_notes.is_empty() {
                    let _ = gh
                        .post_challenger_replies(&pr_ref, &challenger_notes, &config.language)
                        .await;
                }
                let total_posted = inline_posted + fallback_posted;
                if let Some(cid) = check_run_id {
                    let (conclusion, title) = if total_posted > 0 {
                        ("failure", "High-confidence findings reported")
                    } else if !partial_warnings.is_empty() {
                        ("neutral", "Review completed with partial warnings")
                    } else {
                        ("success", "No new high-confidence findings")
                    };
                    gh.complete_check_run(&pr_ref, cid, conclusion, title, &summary_md)
                        .await;
                }
                println!(
                    "Guardian published review on {}#{}: {} inline, {} fallback ({} deduplicated, {} resolved threads respected)",
                    pr_ref.repo,
                    pr_ref.number,
                    inline_posted,
                    fallback_posted,
                    filtered.trace.dropped_duplicate_existing,
                    resolved_threads
                );
            }
            PublishOutcome::AbortedStaleState { reason } => {
                if let Some(cid) = check_run_id {
                    gh.complete_check_run(
                        &pr_ref,
                        cid,
                        "neutral",
                        "Superseded by newer commit",
                        &reason,
                    )
                    .await;
                }
                println!("Guardian aborted publishing stale review: {reason}");
            }
        }
    }

    append_step_summary(&format!(
        "### Guardian Operator Summary\n\
         - **Config:** `{config_source}` (rules: {}, suggestions: {})\n\
         - **Model:** `{model_label}`\n\
         - **Files reviewed:** {} (skipped: {}, AST context: {ast_context_files})\n\
         - **Resolved threads respected:** {resolved_threads}\n\
         - **Funnel:** `{}`\n\
         - **Tokens:** {} in / {} out\n\
         - **Duration:** {:.2}s\n",
        config.rules.len(),
        config.suggestions_enabled,
        parsed_diff.files.len(),
        parsed_diff.skipped_files.len(),
        filtered.trace.format_funnel(),
        usage.prompt_tokens,
        usage.completion_tokens,
        elapsed.as_secs_f64(),
    ));

    Ok(())
}

fn run_local_git_diff(staged: bool, base: Option<&str>) -> Result<String> {
    let mut cmd = std::process::Command::new("git");
    cmd.arg("diff");
    if staged {
        cmd.arg("--staged");
    } else if let Some(base_ref) = base {
        let range = format!("{base_ref}...HEAD");
        cmd.arg(range);
    }
    let output = cmd
        .output()
        .context("ERR_GIT_DIFF: failed running `git diff`")?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        anyhow::bail!(
            "ERR_GIT_DIFF: `git diff` exited non-zero: {}",
            stderr.trim()
        );
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn detect_pr_from_github_env() -> Result<String> {
    let repo = std::env::var("GITHUB_REPOSITORY")
        .context("neither --pr/--diff-file nor GITHUB_REPOSITORY was provided")?;
    let event_path = std::env::var("GITHUB_EVENT_PATH")
        .context("GITHUB_EVENT_PATH is not set; pass --pr owner/repo#number")?;
    let raw = fs::read_to_string(&event_path).context("failed reading GITHUB_EVENT_PATH")?;
    let json: serde_json::Value =
        serde_json::from_str(&raw).context("invalid JSON in GITHUB_EVENT_PATH")?;
    let number = json
        .get("pull_request")
        .and_then(|pr| pr.get("number"))
        .and_then(|n| n.as_u64())
        .or_else(|| json.get("number").and_then(|n| n.as_u64()))
        .ok_or_else(|| {
            anyhow::anyhow!("could not find pull_request.number in GITHUB_EVENT_PATH")
        })?;
    Ok(format!("{repo}#{number}"))
}

fn append_step_summary(markdown: &str) {
    if let Ok(path) = std::env::var("GITHUB_STEP_SUMMARY") {
        if !path.trim().is_empty() {
            let _ = fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .and_then(|mut f| std::io::Write::write_all(&mut f, markdown.as_bytes()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_precedence_defaults_then_repo_then_cli() {
        let yaml = r#"
version: 1
language: es
review:
  min_severity: high
  max_comments: 5
  skip_drafts: false
  critic: true
limits:
  max_files: 20
behavior:
  suggestions: true
  fail_on_error: false
"#;
        let overrides = CliConfigOverrides {
            language: Some("en".to_string()),
            min_severity: None,
            max_comments: Some(3),
            max_files: None,
            no_suggestions: true,
            fail_on_error: true,
            deep: false,
            critic: false,
        };

        let effective = resolve_effective_config(Some(yaml), &overrides).expect("resolve");
        assert_eq!(effective.language, "en"); // CLI overrides .guardian.yml
        assert_eq!(effective.min_severity, Severity::High); // from .guardian.yml
        assert_eq!(effective.max_comments, 3); // CLI overrides .guardian.yml
        assert_eq!(effective.max_files, 20); // from .guardian.yml
        assert!(!effective.skip_drafts); // from .guardian.yml
        assert!(effective.skip_bots); // default
        assert!(!effective.suggestions_enabled); // CLI --no-suggestions wins
        assert!(effective.fail_on_error); // CLI --fail-on-error wins
        assert!(effective.critic); // from .guardian.yml
    }
}
