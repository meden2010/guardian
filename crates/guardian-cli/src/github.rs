//! Lightweight GitHub REST adapter for fetching PR diffs, fingerprints, and publishing atomic reviews.

use std::collections::{HashMap, HashSet};
use std::time::Duration;

use anyhow::{bail, Context, Result};
use guardian_core::filter::{
    format_enriched_pr_summary, format_inline_comment_with_advisor, format_processing_summary,
    SummaryReport, SUMMARY_MARKER,
};
use guardian_core::fingerprint::extract_fingerprints;
use guardian_core::types::{
    ChallengerNote, FixAdvisorConfig, PrCollision, PrMetadata, ReviewStatus, ReviewUsageMetrics,
    SkipFileReason, ValidatedFinding,
};
use reqwest::header::{ACCEPT, AUTHORIZATION, USER_AGENT};
use reqwest::{Client, StatusCode};
use serde::{Deserialize, Serialize};

pub const CHECK_RUN_NAME: &str = "Guardian Review";
const MAX_GITHUB_COMMENT_CHARS: usize = 60_000;

/// Truncates a Markdown comment body safely below GitHub's 65,536-character limit.
pub fn clamp_github_comment_body(body: &str) -> String {
    if body.chars().count() <= MAX_GITHUB_COMMENT_CHARS {
        return body.to_string();
    }
    let suffix =
        "\n\n> ⚠️ *Summary truncated to stay within GitHub's 65,536-character comment limit.*\n";
    let budget = MAX_GITHUB_COMMENT_CHARS.saturating_sub(suffix.chars().count());
    let mut out: String = body.chars().take(budget).collect();
    if let Some(last_nl) = out.rfind('\n') {
        out.truncate(last_nl);
    }
    out.push_str(suffix);
    out
}

pub struct PublishReviewParams<'a> {
    pub expected_head_sha: &'a str,
    pub status: &'a ReviewStatus,
    pub reviewed_files: &'a [String],
    pub skipped_files: &'a [(String, SkipFileReason)],
    pub inline_findings: &'a [ValidatedFinding],
    pub fallback_findings: &'a [ValidatedFinding],
    pub pr_collisions: &'a [PrCollision],
    pub challenger_notes: &'a [ChallengerNote],
    pub partial_warnings: &'a [String],
    pub deduplicated_count: usize,
    pub resolved_threads_count: usize,
    pub model_name: &'a str,
    pub language: &'a str,
    pub suggestions_enabled: bool,
    pub fix_advisor: Option<&'a FixAdvisorConfig>,
    pub review_usage: Option<ReviewUsageMetrics>,
}

/// Review comment posted by another bot reviewer on the PR (e.g. CodeRabbit, Copilot, Qodo).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalBotComment {
    pub id: u64,
    pub reviewer: String,
    pub path: String,
    pub line: Option<u32>,
    pub body: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrRef {
    pub owner: String,
    pub repo: String,
    pub number: u64,
}

impl PrRef {
    /// Parses `owner/repo#123` or `https://github.com/owner/repo/pull/123`.
    pub fn parse(spec: &str) -> Result<Self> {
        let trimmed = spec.trim().trim_end_matches('/');
        if let Some(rest) = trimmed
            .strip_prefix("https://github.com/")
            .or_else(|| trimmed.strip_prefix("http://github.com/"))
        {
            let parts: Vec<&str> = rest.split('/').collect();
            if parts.len() >= 4 && parts[2] == "pull" {
                let number = parts[3]
                    .parse::<u64>()
                    .context("invalid PR number in GitHub URL")?;
                return Ok(Self {
                    owner: parts[0].to_string(),
                    repo: parts[1].to_string(),
                    number,
                });
            }
        }

        if let Some((repo_slug, num_str)) = trimmed.split_once('#') {
            if let Some((owner, repo)) = repo_slug.split_once('/') {
                let number = num_str.parse::<u64>().context("invalid PR number")?;
                if !owner.is_empty() && !repo.is_empty() {
                    return Ok(Self {
                        owner: owner.to_string(),
                        repo: repo.to_string(),
                        number,
                    });
                }
            }
        }

        bail!("ERR_INVALID_PR_SPEC: expected `owner/repo#123` or `https://github.com/owner/repo/pull/123`");
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct PullRequestInfo {
    pub state: String,
    #[serde(default)]
    pub draft: bool,
    pub title: Option<String>,
    pub body: Option<String>,
    pub head: GitRefSha,
    pub base: GitRefSha,
    pub user: PrUser,
    #[serde(default)]
    pub labels: Vec<PrLabel>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GitRefSha {
    pub sha: String,
    #[serde(rename = "ref", default)]
    pub ref_name: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PrUser {
    #[serde(rename = "type")]
    pub kind: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PrLabel {
    pub name: String,
}

impl PullRequestInfo {
    pub fn to_metadata(&self) -> PrMetadata {
        PrMetadata {
            title: self.title.clone().unwrap_or_default(),
            description: self.body.clone().unwrap_or_default(),
        }
    }

    /// Evaluates automatic skip conditions (`draft`, `bot`, `guardian-skip`, vs `guardian-review`).
    pub fn skip_reason(&self, skip_drafts: bool, skip_bots: bool) -> Option<String> {
        let force_review = self.labels.iter().any(|l| l.name == "guardian-review");
        if force_review {
            return None;
        }
        if self.state != "open" {
            return Some(format!("SKIP_NOT_OPEN: PR state is `{}`", self.state));
        }
        if self.labels.iter().any(|l| l.name == "guardian-skip") {
            return Some("SKIP_LABEL: PR has `guardian-skip` label".to_string());
        }
        if skip_drafts && self.draft {
            return Some("SKIP_DRAFT: PR is in draft state".to_string());
        }
        if skip_bots && self.user.kind.eq_ignore_ascii_case("Bot") {
            return Some("SKIP_BOT: PR author is a bot account".to_string());
        }
        None
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PublishOutcome {
    Published {
        inline_posted: usize,
        fallback_posted: usize,
    },
    AbortedStaleState {
        reason: String,
    },
}

pub struct GitHubClient {
    http: Client,
    api_base: String,
    token: String,
}

#[derive(Debug, Serialize)]
struct CreateReviewRequest<'a> {
    commit_id: &'a str,
    event: &'a str,
    comments: Vec<InlineReviewComment<'a>>,
}

#[derive(Debug, Serialize)]
struct InlineReviewComment<'a> {
    path: &'a str,
    line: u32,
    side: &'a str,
    body: String,
}

#[derive(Debug, Deserialize)]
struct CommentNode {
    #[serde(default)]
    id: u64,
    #[serde(default)]
    body: String,
}

#[derive(Debug, Clone, Default)]
pub struct ExistingFingerprints {
    pub fingerprints: HashSet<String>,
    pub resolved_threads: usize,
}

#[derive(Debug, Deserialize)]
struct GraphQlResponse {
    data: Option<GraphQlData>,
}

#[derive(Debug, Deserialize)]
struct GraphQlData {
    repository: Option<GraphQlRepo>,
}

#[derive(Debug, Deserialize)]
struct GraphQlRepo {
    #[serde(rename = "pullRequest")]
    pull_request: Option<GraphQlPr>,
}

#[derive(Debug, Deserialize)]
struct GraphQlPr {
    #[serde(rename = "reviewThreads")]
    review_threads: GraphQlThreadConnection,
}

#[derive(Debug, Deserialize)]
struct GraphQlThreadConnection {
    #[serde(default)]
    nodes: Vec<GraphQlThread>,
}

#[derive(Debug, Deserialize)]
struct GraphQlThread {
    #[serde(rename = "isResolved", default)]
    is_resolved: bool,
    comments: GraphQlCommentConnection,
}

#[derive(Debug, Deserialize)]
struct GraphQlCommentConnection {
    #[serde(default)]
    nodes: Vec<GraphQlComment>,
}

#[derive(Debug, Deserialize)]
struct GraphQlComment {
    #[serde(default)]
    body: String,
}

#[derive(Debug, Serialize)]
struct CommentBody<'a> {
    body: &'a str,
}

impl GitHubClient {
    pub fn new(api_base: String, token: String) -> Result<Self> {
        if token.trim().is_empty() {
            bail!("ERR_MISSING_GITHUB_TOKEN: GITHUB_TOKEN is empty");
        }
        let http = Client::builder()
            .timeout(Duration::from_secs(60))
            .build()
            .context("failed to build GitHub HTTP client")?;
        Ok(Self {
            http,
            api_base: api_base.trim_end_matches('/').to_string(),
            token,
        })
    }

    pub async fn fetch_pr(&self, pr: &PrRef) -> Result<PullRequestInfo> {
        let url = format!(
            "{}/repos/{}/{}/pulls/{}",
            self.api_base, pr.owner, pr.repo, pr.number
        );
        let resp = self
            .http
            .get(&url)
            .header(USER_AGENT, "guardian-pr-reviewer")
            .header(ACCEPT, "application/vnd.github+json")
            .header(AUTHORIZATION, format!("Bearer {}", self.token))
            .send()
            .await
            .context("ERR_GITHUB_NETWORK: failed fetching PR metadata")?;

        if resp.status() == StatusCode::FORBIDDEN || resp.status() == StatusCode::UNAUTHORIZED {
            bail!(
                "ERR_GITHUB_PERMISSIONS: HTTP {} reading PR metadata (check GITHUB_TOKEN permissions)",
                resp.status()
            );
        }
        if !resp.status().is_success() {
            bail!("ERR_GITHUB_HTTP: GET PR returned HTTP {}", resp.status());
        }
        resp.json::<PullRequestInfo>()
            .await
            .context("failed parsing GitHub PR metadata")
    }

    pub async fn fetch_pr_diff(&self, pr: &PrRef) -> Result<String> {
        let url = format!(
            "{}/repos/{}/{}/pulls/{}",
            self.api_base, pr.owner, pr.repo, pr.number
        );
        let resp = self
            .http
            .get(&url)
            .header(USER_AGENT, "guardian-pr-reviewer")
            .header(ACCEPT, "application/vnd.github.v3.diff")
            .header(AUTHORIZATION, format!("Bearer {}", self.token))
            .send()
            .await
            .context("ERR_GITHUB_NETWORK: failed fetching PR diff")?;

        if resp.status() == StatusCode::NOT_ACCEPTABLE
            || resp.status() == StatusCode::PAYLOAD_TOO_LARGE
        {
            tracing::warn!(
                status = %resp.status(),
                "PR diff exceeded GitHub single-diff endpoint limit; falling back to paginated /files API"
            );
            return self.fetch_pr_diff_paginated(pr).await;
        }
        if !resp.status().is_success() {
            bail!("ERR_GITHUB_DIFF_HTTP: HTTP {}", resp.status());
        }
        resp.text().await.context("failed reading PR diff text")
    }

    /// Fallback for large PRs (>20k lines / >300 files) where GitHub's `.diff` endpoint returns
    /// HTTP 406 Not Acceptable: paginates `/pulls/{number}/files` and reconstructs a unified diff.
    async fn fetch_pr_diff_paginated(&self, pr: &PrRef) -> Result<String> {
        #[derive(Deserialize)]
        struct PaginatedPrFile {
            filename: String,
            #[serde(default)]
            previous_filename: Option<String>,
            #[serde(default)]
            status: String,
            #[serde(default)]
            patch: Option<String>,
        }

        let mut unified = String::new();
        for page in 1..=30u32 {
            let url = format!(
                "{}/repos/{}/{}/pulls/{}/files?per_page=100&page={}",
                self.api_base, pr.owner, pr.repo, pr.number, page
            );
            let resp = self
                .http
                .get(&url)
                .header(USER_AGENT, "guardian-pr-reviewer")
                .header(ACCEPT, "application/vnd.github+json")
                .header(AUTHORIZATION, format!("Bearer {}", self.token))
                .send()
                .await
                .context("ERR_GITHUB_NETWORK: failed fetching paginated PR files")?;

            if !resp.status().is_success() {
                bail!(
                    "ERR_GITHUB_DIFF_HTTP: paginated /files returned HTTP {}",
                    resp.status()
                );
            }

            let files: Vec<PaginatedPrFile> = resp
                .json()
                .await
                .context("failed parsing paginated PR files JSON")?;
            let count = files.len();
            for f in files {
                let Some(patch) = f.patch else {
                    continue;
                };
                if patch.trim().is_empty() {
                    continue;
                }
                let old_path = f.previous_filename.as_deref().unwrap_or(&f.filename);
                let a_header = if f.status == "added" {
                    "/dev/null".to_string()
                } else {
                    format!("a/{old_path}")
                };
                let b_header = if f.status == "removed" {
                    "/dev/null".to_string()
                } else {
                    format!("b/{}", f.filename)
                };
                unified.push_str(&format!(
                    "diff --git a/{old_path} b/{}\n--- {a_header}\n+++ {b_header}\n{patch}\n",
                    f.filename
                ));
            }
            if count < 100 {
                break;
            }
        }
        Ok(unified)
    }

    /// Passively fetches raw file contents at `git_ref` via GitHub Contents API (no checkout).
    /// Rejects path traversal (`..`, leading `/`, `\`) and skips files larger than 200 KB.
    pub async fn fetch_file_at_ref(
        &self,
        pr: &PrRef,
        path: &str,
        git_ref: &str,
    ) -> Result<Option<String>> {
        let clean = path.trim();
        if clean.is_empty()
            || clean.starts_with('/')
            || clean.contains("..")
            || clean.contains('\\')
        {
            bail!("ERR_UNSAFE_FILE_PATH: rejected unsafe repository path `{clean}`");
        }

        let url = format!(
            "{}/repos/{}/{}/contents/{}?ref={}",
            self.api_base, pr.owner, pr.repo, clean, git_ref
        );
        let resp = self
            .http
            .get(&url)
            .header(USER_AGENT, "guardian-pr-reviewer")
            .header(ACCEPT, "application/vnd.github.raw+json")
            .header(AUTHORIZATION, format!("Bearer {}", self.token))
            .send()
            .await
            .context("ERR_GITHUB_NETWORK: failed fetching file contents")?;

        if resp.status() == StatusCode::NOT_FOUND {
            return Ok(None);
        }
        if !resp.status().is_success() {
            tracing::warn!(path = clean, status = %resp.status(), "Could not fetch file context");
            return Ok(None);
        }

        let text = resp.text().await.context("failed reading file body")?;
        if text.len() > 200_000 {
            return Ok(None);
        }
        Ok(Some(text))
    }

    /// Reads existing PR review threads via GraphQL (including `isResolved: true` threads)
    /// and merges with REST review/issue comments to extract all `<!-- guardian:fp=... -->` hashes.
    pub async fn fetch_existing_fingerprints(&self, pr: &PrRef) -> Result<ExistingFingerprints> {
        let mut result = ExistingFingerprints::default();

        // 1. GraphQL query for `reviewThreads { isResolved }` (not exposed by REST).
        let gql_url = format!("{}/graphql", self.api_base);
        let gql_query = r#"
            query($owner: String!, $repo: String!, $number: Int!) {
                repository(owner: $owner, name: $repo) {
                    pullRequest(number: $number) {
                        reviewThreads(first: 100) {
                            nodes {
                                isResolved
                                comments(first: 20) {
                                    nodes { body }
                                }
                            }
                        }
                    }
                }
            }
        "#;
        let gql_body = serde_json::json!({
            "query": gql_query,
            "variables": {
                "owner": pr.owner,
                "repo": pr.repo,
                "number": pr.number,
            }
        });

        if let Ok(resp) = self
            .http
            .post(&gql_url)
            .header(USER_AGENT, "guardian-pr-reviewer")
            .header(ACCEPT, "application/vnd.github+json")
            .header(AUTHORIZATION, format!("Bearer {}", self.token))
            .json(&gql_body)
            .send()
            .await
        {
            if resp.status().is_success() {
                if let Ok(parsed) = resp.json::<GraphQlResponse>().await {
                    if let Some(threads) = parsed
                        .data
                        .and_then(|d| d.repository)
                        .and_then(|r| r.pull_request)
                        .map(|p| p.review_threads.nodes)
                    {
                        for thread in threads {
                            let mut thread_has_fp = false;
                            for comment in thread.comments.nodes {
                                for fp in extract_fingerprints(&comment.body) {
                                    result.fingerprints.insert(fp);
                                    thread_has_fp = true;
                                }
                            }
                            if thread.is_resolved && thread_has_fp {
                                result.resolved_threads += 1;
                            }
                        }
                    }
                }
            }
        }

        // 2. REST comments (covers fallback summary comments and degrades gracefully if GraphQL fails).
        let review_comments_url = format!(
            "{}/repos/{}/{}/pulls/{}/comments?per_page=100",
            self.api_base, pr.owner, pr.repo, pr.number
        );
        let issue_comments_url = format!(
            "{}/repos/{}/{}/issues/{}/comments?per_page=100",
            self.api_base, pr.owner, pr.repo, pr.number
        );

        for url in [review_comments_url, issue_comments_url] {
            let resp = self
                .http
                .get(&url)
                .header(USER_AGENT, "guardian-pr-reviewer")
                .header(ACCEPT, "application/vnd.github+json")
                .header(AUTHORIZATION, format!("Bearer {}", self.token))
                .send()
                .await
                .context("ERR_GITHUB_NETWORK: failed fetching existing PR comments")?;

            if resp.status().is_success() {
                let items: Vec<CommentNode> = resp.json().await.unwrap_or_default();
                for item in items {
                    for fp in extract_fingerprints(&item.body) {
                        result.fingerprints.insert(fp);
                    }
                }
            }
        }

        Ok(result)
    }

    /// Starts a native GitHub Check Run (`Guardian Review`) in `in_progress` state.
    /// Degrades gracefully (`None`) when running with a classic PAT or without `checks: write`.
    pub async fn start_check_run(&self, pr: &PrRef, head_sha: &str, language: &str) -> Option<u64> {
        let is_es = language.trim().to_ascii_lowercase().starts_with("es");
        let (title, summary) = if is_es {
            (
                "Analizando Pull Request...",
                "Guardian está revisando cambios lógicos, contexto AST y *edge cases*.",
            )
        } else {
            (
                "Analyzing Pull Request...",
                "Guardian is reviewing logical changes, AST context, and runtime edge cases.",
            )
        };

        let url = format!(
            "{}/repos/{}/{}/check-runs",
            self.api_base, pr.owner, pr.repo
        );
        let payload = serde_json::json!({
            "name": CHECK_RUN_NAME,
            "head_sha": head_sha,
            "status": "in_progress",
            "output": {
                "title": title,
                "summary": summary,
            }
        });

        let resp = self
            .http
            .post(&url)
            .header(USER_AGENT, "guardian-pr-reviewer")
            .header(ACCEPT, "application/vnd.github+json")
            .header(AUTHORIZATION, format!("Bearer {}", self.token))
            .json(&payload)
            .send()
            .await
            .ok()?;

        if !resp.status().is_success() {
            tracing::debug!(
                status = %resp.status(),
                "Check Run API unavailable for current token; continuing without native Check Run"
            );
            return None;
        }

        let val: serde_json::Value = resp.json().await.ok()?;
        val.get("id").and_then(|v| v.as_u64())
    }

    /// Completes a previously created GitHub Check Run (`Guardian Review`).
    pub async fn complete_check_run(
        &self,
        pr: &PrRef,
        check_run_id: u64,
        conclusion: &str,
        title: &str,
        summary: &str,
    ) {
        let url = format!(
            "{}/repos/{}/{}/check-runs/{}",
            self.api_base, pr.owner, pr.repo, check_run_id
        );
        let payload = serde_json::json!({
            "status": "completed",
            "conclusion": conclusion,
            "output": {
                "title": title,
                "summary": summary,
            }
        });

        if let Ok(resp) = self
            .http
            .patch(&url)
            .header(USER_AGENT, "guardian-pr-reviewer")
            .header(ACCEPT, "application/vnd.github+json")
            .header(AUTHORIZATION, format!("Bearer {}", self.token))
            .json(&payload)
            .send()
            .await
        {
            if !resp.status().is_success() {
                tracing::warn!(status = %resp.status(), "Failed completing Check Run");
            }
        }
    }

    /// Best-effort cleanup on webhook server shutdown: marks any `in_progress` `Guardian Review`
    /// check runs on `pr`'s current HEAD commit as `cancelled` to avoid orphaned checks.
    pub async fn cancel_in_progress_check_runs(&self, pr: &PrRef) {
        let Ok(info) = self.fetch_pr(pr).await else {
            return;
        };
        let list_url = format!(
            "{}/repos/{}/{}/commits/{}/check-runs?check_name=Guardian%20Review&status=in_progress",
            self.api_base, pr.owner, pr.repo, info.head.sha
        );
        let Ok(resp) = self
            .http
            .get(&list_url)
            .header(USER_AGENT, "guardian-pr-reviewer")
            .header(ACCEPT, "application/vnd.github+json")
            .header(AUTHORIZATION, format!("Bearer {}", self.token))
            .send()
            .await
        else {
            return;
        };
        if !resp.status().is_success() {
            return;
        }
        #[derive(Deserialize)]
        struct CheckRunsList {
            #[serde(default)]
            check_runs: Vec<CheckRunItem>,
        }
        #[derive(Deserialize)]
        struct CheckRunItem {
            id: u64,
        }
        let Ok(parsed) = resp.json::<CheckRunsList>().await else {
            return;
        };
        for run in parsed.check_runs {
            self.complete_check_run(
                pr,
                run.id,
                "cancelled",
                "Review interrupted by server restart",
                "Guardian webhook server shut down while this review was in progress. Comment `/guardian review` to re-run.",
            )
            .await;
        }
    }

    /// Posts or updates the fixed PR summary comment with the animated `"⏳ Procesando..."` banner.
    pub async fn publish_processing_state(
        &self,
        pr: &PrRef,
        language: &str,
        svg_url: Option<&str>,
    ) -> Result<()> {
        let body = format_processing_summary(language, svg_url);
        self.upsert_summary_comment(pr, &body).await
    }

    /// Best-effort cleanup so a PR comment never stays stuck on `"⏳ Procesando..."` if an error occurs.
    pub async fn publish_error_summary(
        &self,
        pr: &PrRef,
        reason: &str,
        model_name: &str,
        language: &str,
    ) {
        let status = ReviewStatus::Error {
            reason: reason.to_string(),
        };
        let md = format_enriched_pr_summary(&SummaryReport {
            status: &status,
            reviewed_files: &[],
            skipped_files: &[],
            inline_findings: &[],
            fallback_findings: &[],
            pr_collisions: &[],
            challenger_notes: &[],
            partial_warnings: &[],
            deduplicated_count: 0,
            resolved_threads_count: 0,
            model_name,
            language,
            fix_advisor: None,
            review_usage: None,
        });
        let _ = self.upsert_summary_comment(pr, &md).await;
    }

    /// Checks up to 15 open non-draft PRs targeting `base_ref` for overlapping modified files (Level 1 collision check).
    /// Degrades gracefully to an empty list on any API error.
    pub async fn fetch_open_pr_collisions(
        &self,
        pr: &PrRef,
        base_ref: &str,
        reviewed_paths: &[String],
    ) -> Vec<PrCollision> {
        if reviewed_paths.is_empty() {
            return Vec::new();
        }
        let target_set: HashSet<&str> = reviewed_paths.iter().map(String::as_str).collect();
        let list_url = format!(
            "{}/repos/{}/{}/pulls?state=open&base={}&per_page=15",
            self.api_base, pr.owner, pr.repo, base_ref
        );
        let Ok(resp) = self
            .http
            .get(&list_url)
            .header(USER_AGENT, "guardian-pr-reviewer")
            .header(ACCEPT, "application/vnd.github+json")
            .header(AUTHORIZATION, format!("Bearer {}", self.token))
            .send()
            .await
        else {
            return Vec::new();
        };
        if !resp.status().is_success() {
            return Vec::new();
        }

        #[derive(Deserialize)]
        struct OpenPrItem {
            number: u64,
            #[serde(default)]
            title: String,
            #[serde(default)]
            draft: bool,
        }
        #[derive(Deserialize)]
        struct PrFileItem {
            filename: String,
        }

        let open_prs: Vec<OpenPrItem> = resp.json().await.unwrap_or_default();
        let mut collisions = Vec::new();

        for other in open_prs {
            if other.number == pr.number || other.draft {
                continue;
            }
            let files_url = format!(
                "{}/repos/{}/{}/pulls/{}/files?per_page=100",
                self.api_base, pr.owner, pr.repo, other.number
            );
            let Ok(f_resp) = self
                .http
                .get(&files_url)
                .header(USER_AGENT, "guardian-pr-reviewer")
                .header(ACCEPT, "application/vnd.github+json")
                .header(AUTHORIZATION, format!("Bearer {}", self.token))
                .send()
                .await
            else {
                continue;
            };
            if !f_resp.status().is_success() {
                continue;
            }
            let files: Vec<PrFileItem> = f_resp.json().await.unwrap_or_default();
            let overlapping: Vec<String> = files
                .into_iter()
                .map(|f| f.filename)
                .filter(|f| target_set.contains(f.as_str()))
                .collect();
            if !overlapping.is_empty() {
                collisions.push(PrCollision {
                    pr_number: other.number,
                    pr_title: other.title,
                    overlapping_files: overlapping,
                });
            }
        }

        collisions
    }

    /// Fetches up to 8 inline review comments posted by external bot reviewers (non-Guardian).
    /// Degrades gracefully to an empty list on any API error.
    pub async fn fetch_external_bot_comments(&self, pr: &PrRef) -> Vec<ExternalBotComment> {
        let url = format!(
            "{}/repos/{}/{}/pulls/{}/comments?per_page=50",
            self.api_base, pr.owner, pr.repo, pr.number
        );
        let Ok(resp) = self
            .http
            .get(&url)
            .header(USER_AGENT, "guardian-pr-reviewer")
            .header(ACCEPT, "application/vnd.github+json")
            .header(AUTHORIZATION, format!("Bearer {}", self.token))
            .send()
            .await
        else {
            return Vec::new();
        };
        if !resp.status().is_success() {
            return Vec::new();
        }

        #[derive(Deserialize)]
        struct BotUser {
            #[serde(default)]
            login: String,
            #[serde(rename = "type", default)]
            kind: String,
        }
        #[derive(Deserialize)]
        struct PullCommentItem {
            id: u64,
            #[serde(default)]
            path: String,
            #[serde(default)]
            line: Option<u32>,
            #[serde(default)]
            body: String,
            user: Option<BotUser>,
        }

        let items: Vec<PullCommentItem> = resp.json().await.unwrap_or_default();
        items
            .into_iter()
            .filter(|c| {
                !c.body.contains("<!-- guardian:fp=")
                    && !c.body.contains("<!-- guardian:summary:")
                    && !c
                        .body
                        .contains(guardian_core::filter::CHALLENGER_REPLY_MARKER)
                    && c.user.as_ref().is_some_and(|u| {
                        u.kind == "Bot" || u.login.to_ascii_lowercase().ends_with("[bot]")
                    })
            })
            .take(8)
            .map(|c| ExternalBotComment {
                id: c.id,
                reviewer: c
                    .user
                    .map(|u| u.login)
                    .unwrap_or_else(|| "external-bot".to_string()),
                path: c.path,
                line: c.line,
                body: c.body,
            })
            .collect()
    }

    /// Atomically publishes inline review comments + upserts the single fixed summary comment.
    /// Re-verifies `state == "open"` and `head.sha` before posting, and falls back to summary on HTTP 422.
    pub async fn publish_review(
        &self,
        pr: &PrRef,
        params: &PublishReviewParams<'_>,
    ) -> Result<PublishOutcome> {
        let latest = self.fetch_pr(pr).await?;
        if latest.state != "open" {
            return Ok(PublishOutcome::AbortedStaleState {
                reason: format!("PR is now `{}`", latest.state),
            });
        }
        if latest.head.sha != params.expected_head_sha {
            return Ok(PublishOutcome::AbortedStaleState {
                reason: format!(
                    "PR head moved from `{}` to `{}` during review",
                    params.expected_head_sha, latest.head.sha
                ),
            });
        }

        let mut combined_fallback: Vec<ValidatedFinding> = params.fallback_findings.to_vec();
        let mut inline_posted = 0usize;

        if !params.inline_findings.is_empty() {
            let comments: Vec<InlineReviewComment<'_>> = params
                .inline_findings
                .iter()
                .map(|f| InlineReviewComment {
                    path: &f.path,
                    line: f.line,
                    side: "RIGHT",
                    body: format_inline_comment_with_advisor(
                        f,
                        params.language,
                        params.suggestions_enabled,
                        params.fix_advisor,
                    ),
                })
                .collect();

            let review_url = format!(
                "{}/repos/{}/{}/pulls/{}/reviews",
                self.api_base, pr.owner, pr.repo, pr.number
            );
            let payload = CreateReviewRequest {
                commit_id: params.expected_head_sha,
                event: "COMMENT",
                comments,
            };

            let resp = self
                .http
                .post(&review_url)
                .header(USER_AGENT, "guardian-pr-reviewer")
                .header(ACCEPT, "application/vnd.github+json")
                .header(AUTHORIZATION, format!("Bearer {}", self.token))
                .json(&payload)
                .send()
                .await
                .context("ERR_GITHUB_NETWORK: failed posting PR review")?;

            if resp.status().is_success() {
                inline_posted = params.inline_findings.len();
            } else if resp.status() == StatusCode::UNPROCESSABLE_ENTITY {
                tracing::warn!("GitHub rejected inline line positions (HTTP 422); routing findings to summary fallback");
                combined_fallback.extend_from_slice(params.inline_findings);
            } else if resp.status() == StatusCode::FORBIDDEN
                || resp.status() == StatusCode::UNAUTHORIZED
            {
                bail!(
                    "ERR_GITHUB_PERMISSIONS: HTTP {} posting PR review (fork PR without write token?)",
                    resp.status()
                );
            } else {
                bail!("ERR_GITHUB_REVIEW_HTTP: HTTP {}", resp.status());
            }
        }

        let effective_inline = if inline_posted > 0 {
            params.inline_findings
        } else {
            &[]
        };
        let summary_md = format_enriched_pr_summary(&SummaryReport {
            status: params.status,
            reviewed_files: params.reviewed_files,
            skipped_files: params.skipped_files,
            inline_findings: effective_inline,
            fallback_findings: &combined_fallback,
            pr_collisions: params.pr_collisions,
            challenger_notes: params.challenger_notes,
            partial_warnings: params.partial_warnings,
            deduplicated_count: params.deduplicated_count,
            resolved_threads_count: params.resolved_threads_count,
            model_name: params.model_name,
            language: params.language,
            fix_advisor: params.fix_advisor,
            review_usage: params.review_usage,
        });
        self.upsert_summary_comment(pr, &summary_md).await?;

        Ok(PublishOutcome::Published {
            inline_posted,
            fallback_posted: combined_fallback.len(),
        })
    }

    async fn upsert_summary_comment(&self, pr: &PrRef, body: &str) -> Result<()> {
        let clamped_body = clamp_github_comment_body(body);
        let body = clamped_body.as_str();
        let list_url = format!(
            "{}/repos/{}/{}/issues/{}/comments?per_page=100",
            self.api_base, pr.owner, pr.repo, pr.number
        );
        let list_resp = self
            .http
            .get(&list_url)
            .header(USER_AGENT, "guardian-pr-reviewer")
            .header(ACCEPT, "application/vnd.github+json")
            .header(AUTHORIZATION, format!("Bearer {}", self.token))
            .send()
            .await
            .context("failed listing PR issue comments")?;

        if list_resp.status().is_success() {
            let existing: Vec<CommentNode> = list_resp.json().await.unwrap_or_default();
            if let Some(found) = existing
                .into_iter()
                .find(|c| c.body.contains(SUMMARY_MARKER))
            {
                let patch_url = format!(
                    "{}/repos/{}/{}/issues/comments/{}",
                    self.api_base, pr.owner, pr.repo, found.id
                );
                let patch_resp = self
                    .http
                    .patch(&patch_url)
                    .header(USER_AGENT, "guardian-pr-reviewer")
                    .header(ACCEPT, "application/vnd.github+json")
                    .header(AUTHORIZATION, format!("Bearer {}", self.token))
                    .json(&CommentBody { body })
                    .send()
                    .await
                    .context("failed updating fixed summary comment")?;
                if patch_resp.status().is_success() {
                    return Ok(());
                }
            }
        }

        let create_url = format!(
            "{}/repos/{}/{}/issues/{}/comments",
            self.api_base, pr.owner, pr.repo, pr.number
        );
        let create_resp = self
            .http
            .post(&create_url)
            .header(USER_AGENT, "guardian-pr-reviewer")
            .header(ACCEPT, "application/vnd.github+json")
            .header(AUTHORIZATION, format!("Bearer {}", self.token))
            .json(&CommentBody { body })
            .send()
            .await
            .context("failed creating PR summary comment")?;

        if !create_resp.status().is_success() {
            bail!(
                "ERR_GITHUB_COMMENT_HTTP: HTTP {} creating summary comment",
                create_resp.status()
            );
        }
        Ok(())
    }

    /// Updates an existing Guardian summary comment with fresh Challenger notes.
    /// Returns `Ok(false)` if no Guardian summary comment exists yet on the PR.
    pub async fn update_summary_challenger(
        &self,
        pr: &PrRef,
        notes: &[ChallengerNote],
        language: &str,
    ) -> Result<bool> {
        let list_url = format!(
            "{}/repos/{}/{}/issues/{}/comments?per_page=100",
            self.api_base, pr.owner, pr.repo, pr.number
        );
        let list_resp = self
            .http
            .get(&list_url)
            .header(USER_AGENT, "guardian-pr-reviewer")
            .header(ACCEPT, "application/vnd.github+json")
            .header(AUTHORIZATION, format!("Bearer {}", self.token))
            .send()
            .await
            .context("failed listing PR issue comments for challenger update")?;

        if !list_resp.status().is_success() {
            return Ok(false);
        }
        let existing: Vec<CommentNode> = list_resp.json().await.unwrap_or_default();
        let Some(found) = existing
            .into_iter()
            .find(|c| c.body.contains(SUMMARY_MARKER))
        else {
            return Ok(false);
        };

        let updated = guardian_core::filter::splice_challenger_block(&found.body, notes, language);
        if updated == found.body {
            return Ok(true);
        }

        let patch_url = format!(
            "{}/repos/{}/{}/issues/comments/{}",
            self.api_base, pr.owner, pr.repo, found.id
        );
        let patch_resp = self
            .http
            .patch(&patch_url)
            .header(USER_AGENT, "guardian-pr-reviewer")
            .header(ACCEPT, "application/vnd.github+json")
            .header(AUTHORIZATION, format!("Bearer {}", self.token))
            .json(&CommentBody { body: &updated })
            .send()
            .await
            .context("failed patching summary comment with challenger notes")?;
        if !patch_resp.status().is_success() {
            bail!(
                "ERR_GITHUB_COMMENT_HTTP: HTTP {} patching summary comment",
                patch_resp.status()
            );
        }
        Ok(true)
    }

    /// Posts direct threaded replies under each external bot's inline PR review comment,
    /// updating Guardian's existing reply (`CHALLENGER_REPLY_MARKER`) in-place via PATCH
    /// if the verdict/summary changed, and skipping unchanged threads.
    pub async fn post_challenger_replies(
        &self,
        pr: &PrRef,
        notes: &[ChallengerNote],
        language: &str,
    ) -> usize {
        if notes.is_empty() {
            return 0;
        }

        #[derive(Deserialize)]
        struct ReplyCheckItem {
            id: u64,
            #[serde(default)]
            in_reply_to_id: Option<u64>,
            #[serde(default)]
            body: String,
        }

        let mut existing_replies: HashMap<u64, (u64, String)> = HashMap::new();
        let list_url = format!(
            "{}/repos/{}/{}/pulls/{}/comments?per_page=100",
            self.api_base, pr.owner, pr.repo, pr.number
        );
        if let Ok(resp) = self
            .http
            .get(&list_url)
            .header(USER_AGENT, "guardian-pr-reviewer")
            .header(ACCEPT, "application/vnd.github+json")
            .header(AUTHORIZATION, format!("Bearer {}", self.token))
            .send()
            .await
        {
            if resp.status().is_success() {
                let existing: Vec<ReplyCheckItem> = resp.json().await.unwrap_or_default();
                for item in existing {
                    if let Some(parent_id) = item.in_reply_to_id {
                        if item
                            .body
                            .contains(guardian_core::filter::CHALLENGER_REPLY_MARKER)
                        {
                            existing_replies.insert(parent_id, (item.id, item.body));
                        }
                    }
                }
            }
        }

        let mut posted = 0usize;
        for note in notes.iter().take(8) {
            let Some(comment_id) = note.comment_id else {
                continue;
            };
            let reply_body = guardian_core::filter::format_challenger_reply(note, language);
            if let Some((reply_id, existing_body)) = existing_replies.get(&comment_id) {
                if existing_body.trim() == reply_body.trim() {
                    continue;
                }
                let patch_url = format!(
                    "{}/repos/{}/{}/pulls/comments/{reply_id}",
                    self.api_base, pr.owner, pr.repo
                );
                match self
                    .http
                    .patch(&patch_url)
                    .header(USER_AGENT, "guardian-pr-reviewer")
                    .header(ACCEPT, "application/vnd.github+json")
                    .header(AUTHORIZATION, format!("Bearer {}", self.token))
                    .json(&CommentBody { body: &reply_body })
                    .send()
                    .await
                {
                    Ok(r) if r.status().is_success() => {
                        existing_replies.insert(comment_id, (*reply_id, reply_body));
                        posted += 1;
                    }
                    Ok(r) => {
                        tracing::warn!(
                            comment_id,
                            reply_id,
                            status = %r.status(),
                            "Failed updating Challenger threaded reply"
                        );
                    }
                    Err(err) => {
                        tracing::warn!(
                            comment_id,
                            reply_id,
                            error = %err,
                            "Error updating Challenger threaded reply"
                        );
                    }
                }
                continue;
            }
            let reply_url = format!(
                "{}/repos/{}/{}/pulls/{}/comments/{}/replies",
                self.api_base, pr.owner, pr.repo, pr.number, comment_id
            );
            match self
                .http
                .post(&reply_url)
                .header(USER_AGENT, "guardian-pr-reviewer")
                .header(ACCEPT, "application/vnd.github+json")
                .header(AUTHORIZATION, format!("Bearer {}", self.token))
                .json(&CommentBody { body: &reply_body })
                .send()
                .await
            {
                Ok(r) if r.status().is_success() => {
                    let created_id = r
                        .json::<ReplyCheckItem>()
                        .await
                        .map(|item| item.id)
                        .unwrap_or(0);
                    existing_replies.insert(comment_id, (created_id, reply_body));
                    posted += 1;
                }
                Ok(r) => {
                    tracing::warn!(
                        comment_id,
                        status = %r.status(),
                        "Failed posting Challenger threaded reply"
                    );
                }
                Err(err) => {
                    tracing::warn!(
                        comment_id,
                        error = %err,
                        "Error posting Challenger threaded reply"
                    );
                }
            }
        }

        posted
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use guardian_core::fingerprint::{compute_fingerprint, format_fp_marker};
    use guardian_core::types::{FindingCategory, Severity};
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[test]
    fn parses_pr_specs() {
        let a = PrRef::parse("meden2010/guardian#42").expect("slug");
        assert_eq!(
            a,
            PrRef {
                owner: "meden2010".into(),
                repo: "guardian".into(),
                number: 42
            }
        );

        let b = PrRef::parse("https://github.com/meden2010/guardian/pull/7/").expect("url");
        assert_eq!(b.number, 7);
    }

    #[tokio::test]
    async fn fetches_existing_fingerprints_from_review_and_issue_comments() {
        let server = MockServer::start().await;
        let fp1 = compute_fingerprint("src/a.rs", "a / b", FindingCategory::Bug);
        let fp2 = compute_fingerprint("src/b.rs", "arr[i]", FindingCategory::EdgeCase);

        Mock::given(method("GET"))
            .and(path("/repos/meden2010/guardian/pulls/5/comments"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([
                {"id": 1, "body": format!("{}\nInline comment", format_fp_marker(&fp1))}
            ])))
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path("/repos/meden2010/guardian/issues/5/comments"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([
                {"id": 2, "body": format!("{SUMMARY_MARKER}\n- {} fallback", format_fp_marker(&fp2))}
            ])))
            .mount(&server)
            .await;

        let gh = GitHubClient::new(server.uri(), "tok".into()).expect("gh init");
        let pr = PrRef::parse("meden2010/guardian#5").expect("pr");
        let fps = gh.fetch_existing_fingerprints(&pr).await.expect("fps");
        assert!(fps.fingerprints.contains(&fp1));
        assert!(fps.fingerprints.contains(&fp2));
        assert_eq!(fps.fingerprints.len(), 2);
        assert_eq!(fps.resolved_threads, 0);
    }

    #[tokio::test]
    async fn fetches_resolved_thread_fingerprints_via_graphql() {
        let server = MockServer::start().await;
        let fp_resolved = compute_fingerprint("src/app.ts", "x / y", FindingCategory::EdgeCase);

        Mock::given(method("POST"))
            .and(path("/graphql"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "data": {
                    "repository": {
                        "pullRequest": {
                            "reviewThreads": {
                                "nodes": [
                                    {
                                        "isResolved": true,
                                        "comments": {
                                            "nodes": [
                                                { "body": format!("{}\nResolved finding", format_fp_marker(&fp_resolved)) }
                                            ]
                                        }
                                    }
                                ]
                            }
                        }
                    }
                }
            })))
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path("/repos/meden2010/guardian/pulls/8/comments"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([])))
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path("/repos/meden2010/guardian/issues/8/comments"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([])))
            .mount(&server)
            .await;

        let gh = GitHubClient::new(server.uri(), "tok".into()).expect("gh init");
        let pr = PrRef::parse("meden2010/guardian#8").expect("pr");
        let fps = gh.fetch_existing_fingerprints(&pr).await.expect("fps");
        assert!(fps.fingerprints.contains(&fp_resolved));
        assert_eq!(fps.resolved_threads, 1);
    }

    #[tokio::test]
    async fn fetches_raw_file_and_rejects_path_traversal() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/repos/meden2010/guardian/contents/src/app.ts"))
            .respond_with(ResponseTemplate::new(200).set_body_string("export const ok = 1;\n"))
            .mount(&server)
            .await;

        let gh = GitHubClient::new(server.uri(), "tok".into()).expect("gh init");
        let pr = PrRef::parse("meden2010/guardian#5").expect("pr");

        let ok = gh
            .fetch_file_at_ref(&pr, "src/app.ts", "abc123")
            .await
            .expect("valid file");
        assert_eq!(ok.as_deref(), Some("export const ok = 1;\n"));

        let bad = gh.fetch_file_at_ref(&pr, "../etc/passwd", "abc123").await;
        assert!(bad.is_err());
    }

    #[tokio::test]
    async fn aborts_publish_when_head_sha_changes_mid_run() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/repos/meden2010/guardian/pulls/1"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "state": "open",
                "draft": false,
                "title": "Test",
                "body": "",
                "head": {"sha": "new_sha_999"},
                "base": {"sha": "base_sha_000"},
                "user": {"type": "User"},
                "labels": []
            })))
            .mount(&server)
            .await;

        let gh = GitHubClient::new(server.uri(), "test_tok".into()).expect("gh init");
        let pr = PrRef::parse("meden2010/guardian#1").expect("pr");
        let files = vec!["src/lib.rs".to_string()];
        let outcome = gh
            .publish_review(
                &pr,
                &PublishReviewParams {
                    expected_head_sha: "old_sha_111",
                    status: &ReviewStatus::ReviewedClean,
                    reviewed_files: &files,
                    skipped_files: &[],
                    inline_findings: &[],
                    fallback_findings: &[],
                    pr_collisions: &[],
                    challenger_notes: &[],
                    partial_warnings: &[],
                    deduplicated_count: 0,
                    resolved_threads_count: 0,
                    model_name: "qwen2.5-coder:14b",
                    language: "es",
                    suggestions_enabled: true,
                    fix_advisor: None,
                    review_usage: None,
                },
            )
            .await
            .expect("publish call");

        assert!(matches!(outcome, PublishOutcome::AbortedStaleState { .. }));
    }

    #[tokio::test]
    async fn manages_check_run_lifecycle_and_processing_banner() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/repos/meden2010/guardian/check-runs"))
            .respond_with(ResponseTemplate::new(201).set_body_json(serde_json::json!({"id": 777})))
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("PATCH"))
            .and(path("/repos/meden2010/guardian/check-runs/777"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"id": 777})))
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path("/repos/meden2010/guardian/issues/9/comments"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([])))
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/repos/meden2010/guardian/issues/9/comments"))
            .respond_with(ResponseTemplate::new(201).set_body_json(serde_json::json!({"id": 888})))
            .expect(1)
            .mount(&server)
            .await;

        let gh = GitHubClient::new(server.uri(), "app_tok".into()).expect("gh init");
        let pr = PrRef::parse("meden2010/guardian#9").expect("pr");

        let check_id = gh.start_check_run(&pr, "sha_999", "es").await;
        assert_eq!(check_id, Some(777));

        gh.publish_processing_state(&pr, "es", None)
            .await
            .expect("processing banner posted");

        gh.complete_check_run(&pr, 777, "success", "Clean", "0 findings")
            .await;
    }

    #[tokio::test]
    async fn falls_back_to_summary_comment_on_http_422_and_edits_existing_marker() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/repos/meden2010/guardian/pulls/2"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "state": "open",
                "draft": false,
                "title": "Test",
                "body": "",
                "head": {"sha": "sha_abc"},
                "base": {"sha": "sha_base"},
                "user": {"type": "User"},
                "labels": []
            })))
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/repos/meden2010/guardian/pulls/2/reviews"))
            .respond_with(ResponseTemplate::new(422))
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path("/repos/meden2010/guardian/issues/2/comments"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([
                {"id": 555, "body": "<!-- guardian:summary:v1 -->\nOld summary"}
            ])))
            .mount(&server)
            .await;

        Mock::given(method("PATCH"))
            .and(path("/repos/meden2010/guardian/issues/comments/555"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({"id": 555})))
            .expect(1)
            .mount(&server)
            .await;

        let gh = GitHubClient::new(server.uri(), "test_tok".into()).expect("gh init");
        let pr = PrRef::parse("meden2010/guardian#2").expect("pr");
        let finding = ValidatedFinding {
            path: "src/lib.rs".into(),
            line: 10,
            also_at_lines: Vec::new(),
            fingerprint: compute_fingerprint("src/lib.rs", "a / b", FindingCategory::Bug),
            code_snippet: "a / b".into(),
            category: FindingCategory::Bug,
            severity: Severity::High,
            scenario: "When b == 0, division panics.".into(),
            message: "Check for zero divisor.".into(),
            suggestion: None,
        };

        let files = vec!["src/lib.rs".to_string()];
        let outcome = gh
            .publish_review(
                &pr,
                &PublishReviewParams {
                    expected_head_sha: "sha_abc",
                    status: &ReviewStatus::ReviewedWithFindings,
                    reviewed_files: &files,
                    skipped_files: &[],
                    inline_findings: &[finding],
                    fallback_findings: &[],
                    pr_collisions: &[],
                    challenger_notes: &[],
                    partial_warnings: &[],
                    deduplicated_count: 0,
                    resolved_threads_count: 0,
                    model_name: "qwen2.5-coder:14b",
                    language: "es",
                    suggestions_enabled: true,
                    fix_advisor: None,
                    review_usage: None,
                },
            )
            .await
            .expect("422 fallback should succeed");

        assert_eq!(
            outcome,
            PublishOutcome::Published {
                inline_posted: 0,
                fallback_posted: 1
            }
        );
    }

    #[test]
    fn clamps_oversized_github_summary_comments_below_limit() {
        let huge = "line\n".repeat(20_000);
        let clamped = clamp_github_comment_body(&huge);
        assert!(clamped.chars().count() <= MAX_GITHUB_COMMENT_CHARS);
        assert!(clamped.contains("truncated"));
    }

    #[tokio::test]
    async fn challenger_replies_patch_when_verdict_changes_and_skip_when_unchanged() {
        use guardian_core::types::ChallengerVerdict;

        let server = MockServer::start().await;
        let gh = GitHubClient::new(server.uri(), "ghs_test".to_string()).expect("client");
        let pr = PrRef {
            owner: "acme".into(),
            repo: "app".into(),
            number: 12,
        };

        let valid_note = ChallengerNote {
            comment_id: Some(100),
            reviewer: "coderabbitai[bot]".into(),
            path: "src/app.ts".into(),
            line: Some(10),
            verdict: ChallengerVerdict::Valid,
            summary: String::new(),
        };
        let fp_note = ChallengerNote {
            comment_id: Some(200),
            reviewer: "coderabbitai[bot]".into(),
            path: "src/app.ts".into(),
            line: Some(20),
            verdict: ChallengerVerdict::FalsePositive,
            summary: "Ya existe guard en el diff.".into(),
        };
        let unchanged_body = guardian_core::filter::format_challenger_reply(&valid_note, "es");
        let stale_body = guardian_core::filter::format_challenger_reply(
            &ChallengerNote {
                verdict: ChallengerVerdict::Valid,
                summary: String::new(),
                ..fp_note.clone()
            },
            "es",
        );

        Mock::given(method("GET"))
            .and(path("/repos/acme/app/pulls/12/comments"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([
                { "id": 1001, "in_reply_to_id": 100, "body": unchanged_body },
                { "id": 1002, "in_reply_to_id": 200, "body": stale_body }
            ])))
            .mount(&server)
            .await;

        Mock::given(method("PATCH"))
            .and(path("/repos/acme/app/pulls/comments/1002"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({ "id": 1002 })),
            )
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/repos/acme/app/pulls/12/comments/300/replies"))
            .respond_with(
                ResponseTemplate::new(201).set_body_json(serde_json::json!({ "id": 1003 })),
            )
            .expect(1)
            .mount(&server)
            .await;

        let new_note = ChallengerNote {
            comment_id: Some(300),
            reviewer: "coderabbitai[bot]".into(),
            path: "src/app.ts".into(),
            line: Some(30),
            verdict: ChallengerVerdict::FlawedFix,
            summary: "Rompe tipos.".into(),
        };

        let updated = gh
            .post_challenger_replies(&pr, &[valid_note, fp_note, new_note], "es")
            .await;
        assert_eq!(updated, 2);
    }
}
