//! Curated learning extractor (`guardian learn --pr owner/repo#123`).
//!
//! Inspects PR review comments (accepted vs ignored/dismissed) and prints curated
//! Markdown rules ready to be reviewed by humans and committed into `.guardian/skills/learned.md`
//! on `main` (preserving Guardian's `base_sha`-only security model).

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Args;
use guardian_core::redact::redact_secrets;

use crate::github::{GitHubClient, PrRef};

#[derive(Debug, Args)]
pub struct LearnArgs {
    /// GitHub PR (`owner/repo#123` or URL) to extract curated rules from
    #[arg(long)]
    pub pr: String,

    /// Optional output file to append curated rules (e.g. `.guardian/skills/learned.md`)
    #[arg(long)]
    pub out: Option<PathBuf>,

    /// Override GitHub REST API base URL
    #[arg(long, env = "GITHUB_API_URL", default_value = "https://api.github.com")]
    pub github_api_url: String,
}

pub async fn run_learn(args: LearnArgs) -> Result<()> {
    let token = std::env::var("GITHUB_TOKEN")
        .context("ERR_MISSING_GITHUB_TOKEN: set GITHUB_TOKEN for `guardian learn`")?;
    let pr_ref = PrRef::parse(&args.pr)?;
    let gh = GitHubClient::new(args.github_api_url, token)?;

    let existing = gh.fetch_existing_fingerprints(&pr_ref).await?;
    let external = gh.fetch_external_bot_comments(&pr_ref).await;

    let learned = format_curated_learning_markdown(
        &args.pr,
        existing.resolved_threads,
        existing.fingerprints.len(),
        &external,
    );

    if let Some(out_path) = &args.out {
        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut existing_body = std::fs::read_to_string(out_path).unwrap_or_default();
        if !existing_body.is_empty() && !existing_body.ends_with('\n') {
            existing_body.push('\n');
        }
        existing_body.push_str(&learned);
        std::fs::write(out_path, existing_body)?;
        println!(
            "Guardian learn wrote curated summary to `{}` (commit to `main` so `base_sha` picks it up).",
            out_path.display()
        );
    } else {
        println!("{learned}");
    }

    Ok(())
}

pub fn format_curated_learning_markdown(
    pr_spec: &str,
    resolved_threads: usize,
    guardian_fingerprints: usize,
    external_comments: &[crate::github::ExternalBotComment],
) -> String {
    let mut out = format!(
        "## Learned Review Signals ({pr_spec})\n\n\
         - Guardian threads tracked: **{guardian_fingerprints}** (resolved by author: **{resolved_threads}**)\n\
         - External bot comments observed: **{}**\n",
        external_comments.len()
    );

    if !external_comments.is_empty() {
        out.push_str("\n### External Reviewer Patterns to Review\n");
        for c in external_comments.iter().take(5) {
            let first_line = redact_secrets(&c.body)
                .lines()
                .map(str::trim)
                .find(|l| !l.is_empty() && !l.starts_with("<!--"))
                .unwrap_or("")
                .chars()
                .take(140)
                .collect::<String>();
            out.push_str(&format!(
                "- `[{}]` `{}`: {}\n",
                c.reviewer, c.path, first_line
            ));
        }
    }
    out.push('\n');
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::github::ExternalBotComment;

    #[test]
    fn formats_curated_learning_markdown_safely() {
        let ext = vec![ExternalBotComment {
            id: 1,
            reviewer: "coderabbitai[bot]".into(),
            path: "src/api.ts".into(),
            line: Some(12),
            body: "Use parameterized queries instead of interpolation.".into(),
        }];
        let md = format_curated_learning_markdown("meden2010/guardian#10", 2, 4, &ext);
        assert!(md.contains("Guardian threads tracked: **4**"));
        assert!(md.contains("coderabbitai[bot]"));
        assert!(md.contains("src/api.ts"));
    }
}
