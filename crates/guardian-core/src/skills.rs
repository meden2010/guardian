//! Signal-gated built-in review skills and `base_sha`-only repository skill composition
//! with a strict character/token budget so prompts stay focused and low-noise.

use crate::redact::redact_secrets;

/// Maximum combined character budget (~750 tokens) for injected `<review_skills>`.
pub const MAX_SKILLS_CHARS: usize = 3_000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuiltinSkill {
    pub id: &'static str,
    pub title: &'static str,
    pub checklist: &'static str,
}

const SQL_MIGRATION_SKILL: BuiltinSkill = BuiltinSkill {
    id: "sql-migrations",
    title: "SQL & Database Migrations",
    checklist: "- Flag `ADD COLUMN ... NOT NULL` without `DEFAULT` on existing tables.\n\
                - Flag `DROP COLUMN` / `DROP TABLE` / destructive `ALTER TYPE` that break running app versions during rolling deploys.\n\
                - Flag unindexed foreign keys or non-concurrent index builds (`CREATE INDEX` without `CONCURRENTLY` on large tables when PostgreSQL is evident).",
};

const API_SECURITY_SKILL: BuiltinSkill = BuiltinSkill {
    id: "api-security",
    title: "Web / API Security (OWASP)",
    checklist: "- Verify parameterized queries (flag string interpolation/concatenation in SQL/NoSQL).\n\
                - Verify authentication & authorization/tenant ownership checks on new or modified routes/handlers.\n\
                - Flag unvalidated URLs passed to outbound HTTP clients (SSRF), unsafe file path joins (path traversal), or raw HTML injection (XSS).",
};

const ASYNC_CONCURRENCY_SKILL: BuiltinSkill = BuiltinSkill {
    id: "async-concurrency",
    title: "Async & Concurrency Safety",
    checklist: "- Flag blocking locks (`std::sync::MutexGuard`) held across `.await` points or blocking I/O on async executor threads.\n\
                - Flag check-then-act race conditions on shared state or database balances without locks/transactions/atomic updates.\n\
                - Flag spawned tasks or channels without error propagation or cancellation/timeout handling.",
};

/// Selects built-in skills strictly by concrete diff signals (file paths, extensions, and code tokens)
/// and appends optional `base_sha`-sourced repository skills (`AGENTS.md`, `.guardian/skills/*.md`)
/// within `MAX_SKILLS_CHARS`.
pub fn select_and_render_skills(
    reviewed_paths: &[String],
    redacted_diff: &str,
    base_repo_skills: &[(String, String)],
) -> Option<String> {
    let mut selected: Vec<&BuiltinSkill> = Vec::new();
    let lower_diff = redacted_diff.to_ascii_lowercase();

    let has_sql = reviewed_paths.iter().any(|p| {
        let lp = p.to_ascii_lowercase();
        lp.ends_with(".sql") || lp.contains("migration") || lp.contains("schema")
    }) || lower_diff.contains("alter table")
        || lower_diff.contains("create table");
    if has_sql {
        selected.push(&SQL_MIGRATION_SKILL);
    }

    let has_api_or_auth = reviewed_paths.iter().any(|p| {
        let lp = p.to_ascii_lowercase();
        lp.contains("route")
            || lp.contains("controller")
            || lp.contains("handler")
            || lp.contains("auth")
            || lp.contains("api/")
            || lp.contains("middleware")
    }) || lower_diff.contains("select * from")
        || lower_diff.contains("innerhtml")
        || lower_diff.contains("dangerouslysetinnerhtml")
        || lower_diff.contains("authorization");
    if has_api_or_auth {
        selected.push(&API_SECURITY_SKILL);
    }

    let has_concurrency = lower_diff.contains(".await")
        || lower_diff.contains("mutex")
        || lower_diff.contains("rwlock")
        || lower_diff.contains("tokio::spawn")
        || lower_diff.contains("promise.all")
        || lower_diff.contains("goroutine")
        || lower_diff.contains("sync.mutex");
    if has_concurrency {
        selected.push(&ASYNC_CONCURRENCY_SKILL);
    }

    let mut out = String::new();
    for skill in selected {
        let block = format!(
            "### [{}] {}\n{}\n\n",
            skill.id, skill.title, skill.checklist
        );
        if out.len() + block.len() <= MAX_SKILLS_CHARS {
            out.push_str(&block);
        }
    }

    // Repository skills (ALWAYS sourced from `base_sha`, never PR head).
    for (name, raw_content) in base_repo_skills {
        let redacted = redact_secrets(raw_content);
        let trimmed = redacted.trim();
        if trimmed.is_empty() {
            continue;
        }
        let header = format!("### [repo:{name}]\n");
        let remaining = MAX_SKILLS_CHARS.saturating_sub(out.len() + header.len() + 2);
        if remaining < 80 {
            break;
        }
        let snippet: String = trimmed.chars().take(remaining).collect();
        out.push_str(&header);
        out.push_str(&snippet);
        out.push_str("\n\n");
    }

    let trimmed = out.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activates_only_matching_signal_skills_and_respects_budget() {
        let paths = vec!["migrations/001.sql".to_string()];
        let diff = "+ALTER TABLE invoices ADD COLUMN tenant_id UUID NOT NULL;\n";
        let rendered = select_and_render_skills(&paths, diff, &[]).expect("sql skill");
        assert!(rendered.contains("[sql-migrations]"));
        assert!(!rendered.contains("[async-concurrency]"));

        // Clean plain Rust math diff activates no built-in skills.
        let clean = select_and_render_skills(
            &["src/math.rs".to_string()],
            "+pub fn add(a: i32, b: i32) -> i32 { a + b }\n",
            &[],
        );
        assert!(clean.is_none());
    }

    #[test]
    fn truncates_large_repo_skills_within_token_budget() {
        let huge = "rule line\n".repeat(1_000);
        let rendered = select_and_render_skills(
            &["src/app.rs".to_string()],
            "+tokio::spawn(async move {});\n",
            &[("AGENTS.md".to_string(), huge)],
        )
        .expect("skills");
        assert!(rendered.contains("[async-concurrency]"));
        assert!(rendered.contains("[repo:AGENTS.md]"));
        assert!(rendered.len() <= MAX_SKILLS_CHARS);
    }
}
