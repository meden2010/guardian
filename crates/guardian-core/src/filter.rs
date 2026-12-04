//! Deterministic 7-stage noise-filtering pipeline and PR comment/summary formatters.

use std::collections::HashSet;

use crate::diff::{DiffMatch, ParsedDiff};
use crate::fingerprint::{compute_fingerprint, format_fp_marker};
use crate::types::{
    ChallengerNote, ChallengerVerdict, DropReason, DroppedFinding, FilterTrace, FixAdvisorConfig,
    LlmFinding, PrCollision, ReviewConfig, ReviewStatus, ReviewUsageMetrics, Severity,
    SkipFileReason, ValidatedFinding,
};

pub const SUMMARY_MARKER: &str = "<!-- guardian:summary:v1 -->";

pub const DEFAULT_PROCESSING_SVG_URL: &str =
    "https://raw.githubusercontent.com/meden2010/guardian/main/assets/guardian-processing.svg";

/// Structured inputs for rendering the enriched PR summary comment.
pub struct SummaryReport<'a> {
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
    pub fix_advisor: Option<&'a FixAdvisorConfig>,
    pub review_usage: Option<ReviewUsageMetrics>,
}

#[derive(Debug, Clone)]
pub struct FilteredReview {
    pub status: ReviewStatus,
    pub inline_findings: Vec<ValidatedFinding>,
    pub summary_fallback_findings: Vec<ValidatedFinding>,
    pub trace: FilterTrace,
}

pub fn filter_findings(
    candidates: Vec<LlmFinding>,
    parsed_diff: &ParsedDiff,
    config: &ReviewConfig,
    existing_fingerprints: &HashSet<String>,
) -> FilteredReview {
    let mut trace = FilterTrace {
        generated: candidates.len(),
        ..FilterTrace::default()
    };

    let mut raw_inline: Vec<ValidatedFinding> = Vec::new();
    let mut raw_fallback: Vec<ValidatedFinding> = Vec::new();

    for cand in candidates {
        // Stage 1: Deterministic validation against the redacted diff.
        let (resolved_line, matched_line_text, route_to_inline) =
            match parsed_diff.validate_finding(&cand.path, cand.line, &cand.code_snippet) {
                DiffMatch::Inline {
                    resolved_line,
                    line_content,
                    ..
                } => (resolved_line, line_content, true),
                DiffMatch::FallbackRemovedLine { line_content } => (cand.line, line_content, false),
                DiffMatch::PathNotFound => {
                    trace.dropped_outside_diff += 1;
                    trace.drops.push(DroppedFinding {
                        path: cand.path,
                        line: cand.line,
                        reason: DropReason::OutsideDiffPath,
                    });
                    continue;
                }
                DiffMatch::SnippetMismatch => {
                    trace.dropped_outside_diff += 1;
                    trace.drops.push(DroppedFinding {
                        path: cand.path,
                        line: cand.line,
                        reason: DropReason::OutsideDiffSnippet,
                    });
                    continue;
                }
            };

        // Stage 2: Relevance to current change (no pre-existing legacy issues).
        if !cand.introduced_by_change {
            trace.dropped_legacy += 1;
            trace.drops.push(DroppedFinding {
                path: cand.path,
                line: resolved_line,
                reason: DropReason::LegacyNotIntroduced,
            });
            continue;
        }

        // Stage 3: Category & severity gate.
        if !cand.category.is_allowed(&config.enabled_categories) {
            trace.dropped_category_or_severity += 1;
            trace.drops.push(DroppedFinding {
                path: cand.path,
                line: resolved_line,
                reason: DropReason::UnsupportedCategory,
            });
            continue;
        }
        if cand.severity < config.min_severity {
            trace.dropped_category_or_severity += 1;
            trace.drops.push(DroppedFinding {
                path: cand.path,
                line: resolved_line,
                reason: DropReason::BelowSeverity,
            });
            continue;
        }

        // Stage 4: Concrete failure scenario check.
        if !has_concrete_scenario(&cand.scenario) {
            trace.dropped_missing_scenario += 1;
            trace.drops.push(DroppedFinding {
                path: cand.path,
                line: resolved_line,
                reason: DropReason::MissingScenario,
            });
            continue;
        }

        // Stage 7a: Inline escape hatch (`guardian-ignore`) before grouping/dedup.
        if has_guardian_ignore(&matched_line_text) {
            trace.dropped_ignored_inline += 1;
            trace.drops.push(DroppedFinding {
                path: cand.path,
                line: resolved_line,
                reason: DropReason::IgnoredInline,
            });
            continue;
        }

        let normalized_path = cand
            .path
            .trim_start_matches("b/")
            .trim_start_matches("./")
            .to_string();

        let fingerprint = compute_fingerprint(&normalized_path, &matched_line_text, cand.category);

        // Stage 6: Cross-commit deduplication against existing PR comments.
        if existing_fingerprints.contains(&fingerprint) {
            trace.dropped_duplicate_existing += 1;
            trace.drops.push(DroppedFinding {
                path: normalized_path,
                line: resolved_line,
                reason: DropReason::DuplicateExistingComment,
            });
            continue;
        }

        let validated = ValidatedFinding {
            path: normalized_path,
            line: resolved_line,
            also_at_lines: Vec::new(),
            fingerprint,
            code_snippet: matched_line_text,
            category: cand.category,
            severity: cand.severity,
            scenario: cand.scenario.trim().to_string(),
            message: cand.message.trim().to_string(),
            suggestion: cand.suggestion.filter(|s| !s.trim().is_empty()),
        };

        if route_to_inline {
            raw_inline.push(validated);
        } else {
            raw_fallback.push(validated);
        }
    }

    // Sort highest severity first before Stage 5 grouping so highest-severity item becomes anchor.
    raw_inline.sort_by_key(|a| std::cmp::Reverse(a.severity));
    raw_fallback.sort_by_key(|a| std::cmp::Reverse(a.severity));

    // Stage 5: Intra-PR grouping of repeated patterns within the same file & category.
    let mut valid_inline = group_intra_pr(raw_inline, &mut trace);
    let mut valid_fallback = group_intra_pr(raw_fallback, &mut trace);

    // Stage 7b: Enforce max_comments across inline + fallback (prioritizing inline).
    let mut budget = config.max_comments;
    if valid_inline.len() > budget {
        let excess = valid_inline.split_off(budget);
        for dropped in excess {
            trace.dropped_over_max_comments += 1;
            trace.drops.push(DroppedFinding {
                path: dropped.path,
                line: dropped.line,
                reason: DropReason::OverMaxComments,
            });
        }
        budget = 0;
    } else {
        budget -= valid_inline.len();
    }

    if valid_fallback.len() > budget {
        let excess = valid_fallback.split_off(budget);
        for dropped in excess {
            trace.dropped_over_max_comments += 1;
            trace.drops.push(DroppedFinding {
                path: dropped.path,
                line: dropped.line,
                reason: DropReason::OverMaxComments,
            });
        }
    }

    trace.published_inline = valid_inline.len();
    trace.published_fallback = valid_fallback.len();

    let truncated_files = parsed_diff
        .skipped_files
        .iter()
        .filter(|(_, r)| *r == SkipFileReason::OverMaxFiles)
        .count();

    let status = if truncated_files > 0 {
        ReviewStatus::ReviewedPartial {
            reason: format!(
                "Reviewed {} files ({} skipped due to max_files={})",
                parsed_diff.files.len(),
                truncated_files,
                config.max_files
            ),
        }
    } else if valid_inline.is_empty() && valid_fallback.is_empty() {
        ReviewStatus::ReviewedClean
    } else {
        ReviewStatus::ReviewedWithFindings
    };

    FilteredReview {
        status,
        inline_findings: valid_inline,
        summary_fallback_findings: valid_fallback,
        trace,
    }
}

fn group_intra_pr(items: Vec<ValidatedFinding>, trace: &mut FilterTrace) -> Vec<ValidatedFinding> {
    let mut grouped: Vec<ValidatedFinding> = Vec::new();

    for cand in items {
        let existing_anchor = grouped.iter_mut().find(|anchor| {
            anchor.path == cand.path
                && anchor.category == cand.category
                && (anchor.fingerprint == cand.fingerprint
                    || messages_share_pattern(&anchor.message, &cand.message))
        });

        if let Some(anchor) = existing_anchor {
            if cand.line != anchor.line && !anchor.also_at_lines.contains(&cand.line) {
                anchor.also_at_lines.push(cand.line);
                anchor.also_at_lines.sort_unstable();
            }
            trace.grouped_intra_pr += 1;
            trace.drops.push(DroppedFinding {
                path: cand.path,
                line: cand.line,
                reason: DropReason::GroupedIntraPr,
            });
        } else {
            grouped.push(cand);
        }
    }

    grouped
}

/// Checks if two finding messages in the same file/category describe the same repeated bug pattern
/// (>= 60% Jaccard overlap on significant words of length >= 4).
fn messages_share_pattern(a: &str, b: &str) -> bool {
    let words_a: HashSet<String> = significant_words(a);
    let words_b: HashSet<String> = significant_words(b);
    if words_a.len() < 3 || words_b.len() < 3 {
        return a.trim().eq_ignore_ascii_case(b.trim());
    }
    let inter = words_a.intersection(&words_b).count();
    let union = words_a.union(&words_b).count();
    union > 0 && (inter * 100 / union) >= 60
}

fn significant_words(s: &str) -> HashSet<String> {
    s.split(|c: char| !c.is_alphanumeric() && c != '_')
        .map(str::to_lowercase)
        .filter(|w| w.len() >= 4)
        .collect()
}

/// Formats an individual inline PR comment using GitHub-native Markdown alerts and a hidden fingerprint marker.
/// Emits a native 1-click ```` ```suggestion ```` block only when `suggestions_enabled` is true and
/// the suggestion passes range & code-safety validation, plus the default Fix Advisor.
pub fn format_inline_comment(
    finding: &ValidatedFinding,
    language: &str,
    suggestions_enabled: bool,
) -> String {
    format_inline_comment_with_advisor(
        finding,
        language,
        suggestions_enabled,
        Some(&crate::types::FixAdvisorConfig::default()),
    )
}

/// Formats an individual inline PR comment with an optional configurable Fix Advisor block.
pub fn format_inline_comment_with_advisor(
    finding: &ValidatedFinding,
    language: &str,
    suggestions_enabled: bool,
    fix_advisor: Option<&crate::types::FixAdvisorConfig>,
) -> String {
    let is_es = is_spanish(language);
    let (alert, sev_icon, sev_label) = match finding.severity {
        crate::types::Severity::Critical => ("CAUTION", "🔴", "Critical"),
        crate::types::Severity::High => ("WARNING", "🟠", "High"),
        crate::types::Severity::Medium => ("IMPORTANT", "🟣", "Medium"),
        crate::types::Severity::Low => ("NOTE", "🔵", "Low"),
    };

    let cat_label = finding.category.as_str();
    let scenario_label = if is_es {
        "Escenario de fallo"
    } else {
        "Failure scenario"
    };
    let suggestion_label = if is_es {
        "💡 Sugerencia de corrección"
    } else {
        "💡 Suggested fix"
    };
    let footer = if is_es {
        "<sub>Silencia falsos positivos agregando `guardian-ignore` en esta línea.</sub>"
    } else {
        "<sub>Suppress false positives by adding `guardian-ignore` on this line.</sub>"
    };

    let also_lines_note = if finding.also_at_lines.is_empty() {
        String::new()
    } else {
        let joined = finding
            .also_at_lines
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        if is_es {
            format!(" *(también en línea(s): {joined})*")
        } else {
            format!(" *(also on line(s): {joined})*")
        }
    };

    let msg_quoted = quote_multiline(&finding.message);
    let scenario_quoted = quote_multiline(&finding.scenario);

    let mut body = format!(
        "{fp_marker}\n\
         > [!{alert}]\n\
         > {sev_icon} **{sev_label}** · `{cat_label}`{also_lines_note}\n\
         >\n\
         > {msg_quoted}\n\
         >\n\
         > **{scenario_label}:** `{scenario_quoted}`\n",
        fp_marker = format_fp_marker(&finding.fingerprint),
    );

    if let Some(sugg) = &finding.suggestion {
        let trimmed = sugg.trim_end();
        if suggestions_enabled && is_applicable_code_suggestion(trimmed, finding) {
            body.push_str("\n```suggestion\n");
            body.push_str(trimmed);
            body.push_str("\n```\n");
        } else {
            body.push_str(&format!(
                "\n<details>\n<summary>{suggestion_label}</summary>\n\n```\n{trimmed}\n```\n\n</details>\n"
            ));
        }
    }

    if let Some(advisor_cfg) = fix_advisor.filter(|c| c.enabled) {
        let advice = crate::fix_advisor::build_fix_advice(finding, advisor_cfg, language);
        body.push_str(&crate::fix_advisor::render_fix_advisor_markdown(
            &advice, language,
        ));
    }

    body.push('\n');
    body.push_str(footer);
    body
}

/// Validates that a suggestion is safe to emit as a 1-click GitHub `suggestion` block:
/// single-line target (not grouped across multiple lines), no nested code fences, concise,
/// and looks like code rather than natural-language prose.
fn is_applicable_code_suggestion(sugg: &str, finding: &ValidatedFinding) -> bool {
    let trimmed = sugg.trim();
    if trimmed.is_empty()
        || !finding.also_at_lines.is_empty()
        || trimmed.contains("```")
        || trimmed.lines().count() > 4
    {
        return false;
    }

    let lower = trimmed.to_ascii_lowercase();
    let prose_prefixes = [
        "add ",
        "check ",
        "consider ",
        "change ",
        "use ",
        "make sure ",
        "ensure ",
        "validate ",
        "handle ",
        "añadir ",
        "agregar ",
        "verificar ",
        "comprobar ",
        "cambiar ",
        "considera ",
        "asegúrate ",
        "validar ",
    ];
    if prose_prefixes.iter().any(|p| lower.starts_with(p)) {
        return false;
    }

    // Reject obvious cross-language syntax hallucinations (e.g. C/JS ternary `? :` in Go/Python/Rust).
    if has_cross_language_syntax_error(&finding.path, trimmed).is_some() {
        return false;
    }

    true
}

/// Detects obvious cross-language syntax errors in a code snippet for `path`
/// (e.g., C/JS ternary `? :` or `===` inside Go/Python/Rust files).
pub fn has_cross_language_syntax_error(path: &str, code: &str) -> Option<&'static str> {
    let ext = path.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
    let has_c_ternary = code.contains(" ? ") && code.contains(" : ");
    if matches!(ext.as_str(), "go" | "py" | "rs") && has_c_ternary {
        return Some("ternary `? :` operator is invalid syntax in this language");
    }
    if matches!(ext.as_str(), "py" | "rs" | "go") && code.contains("===") {
        return Some("strict equality `===` is invalid syntax in this language");
    }
    None
}

/// Formats the fixed PR summary comment (`<!-- guardian:summary:v1 -->`) with GitHub Alerts.
/// Formats the temporary `"⏳ Procesando..."` PR summary card shown while Guardian runs.
/// Uses the same `SUMMARY_MARKER` so the final summary replaces it in-place with zero extra comment spam.
pub fn format_processing_summary(language: &str, svg_url: Option<&str>) -> String {
    let is_es = is_spanish(language);
    let banner_url = svg_url
        .map(str::trim)
        .filter(|u| !u.is_empty())
        .unwrap_or(DEFAULT_PROCESSING_SVG_URL);

    let (title, body, footer) = if is_es {
        (
            "🛡️ Guardian · Analizando Pull Request...",
            "⏳ **Procesando revisión...** Analizando diff, contexto AST y posibles *edge cases*.",
            format!(
                "<sub>🛡️ **Guardian** `v{ver}` · Este comentario se actualizará automáticamente al finalizar</sub>",
                ver = crate::VERSION
            ),
        )
    } else {
        (
            "🛡️ Guardian · Analyzing Pull Request...",
            "⏳ **Review in progress...** Analyzing diff, AST context, and runtime edge cases.",
            format!(
                "<sub>🛡️ **Guardian** `v{ver}` · This comment will update automatically when complete</sub>",
                ver = crate::VERSION
            ),
        )
    };

    format!(
        "{SUMMARY_MARKER}\n\
         > [!NOTE]\n\
         > ### {title}\n\
         >\n\
         > {body}\n\
         >\n\
         > <img src=\"{banner_url}\" alt=\"Guardian knight slicing incoming bugs\" width=\"336\" height=\"120\" />\n\
         \n---\n{footer}\n"
    )
}

const CHALLENGER_START_MARKER: &str = "<!-- guardian:challenger:start -->";
const CHALLENGER_END_MARKER: &str = "<!-- guardian:challenger:end -->";
pub const CHALLENGER_REPLY_MARKER: &str = "<!-- guardian:challenger-reply:v1 -->";

/// Formats a direct threaded reply for an external bot's inline PR review comment.
pub fn format_challenger_reply(note: &ChallengerNote, language: &str) -> String {
    let is_es = is_spanish(language);
    let body = match note.verdict {
        ChallengerVerdict::Valid => {
            if is_es {
                format!(
                    "✅ **Validado por Guardian** (`{}`)\n\nEl hallazgo y el enfoque propuesto son consistentes con el diff.",
                    note.reviewer
                )
            } else {
                format!(
                    "✅ **Validated by Guardian** (`{}`)\n\nThe finding and proposed approach are consistent with the diff.",
                    note.reviewer
                )
            }
        }
        ChallengerVerdict::FlawedFix => {
            if is_es {
                format!(
                    "⚠️ **Riesgo detectado por Guardian en la sugerencia de `{}`**\n\n{}",
                    note.reviewer, note.summary
                )
            } else {
                format!(
                    "⚠️ **Guardian flagged a risk in `{}`'s suggestion**\n\n{}",
                    note.reviewer, note.summary
                )
            }
        }
        ChallengerVerdict::FalsePositive => {
            if is_es {
                format!(
                    "⚠️ **Falso positivo detectado por Guardian** (`{}`)\n\n{}",
                    note.reviewer, note.summary
                )
            } else {
                format!(
                    "⚠️ **False positive flagged by Guardian** (`{}`)\n\n{}",
                    note.reviewer, note.summary
                )
            }
        }
    };
    format!("{CHALLENGER_REPLY_MARKER}\n{body}")
}

pub fn render_challenger_block(notes: &[ChallengerNote], language: &str) -> String {
    if notes.is_empty() {
        return String::new();
    }
    let is_es = is_spanish(language);
    let heading = if is_es {
        "⚔️ **Validación de otros reviewers:**"
    } else {
        "⚔️ **External reviewer check:**"
    };
    let mut buf = format!("{CHALLENGER_START_MARKER}\n>\n> {heading}\n");
    for note in notes.iter().take(8) {
        let loc = match note.line {
            Some(ln) => format!("`{}:{ln}`", note.path),
            None => format!("`{}`", note.path),
        };
        match note.verdict {
            ChallengerVerdict::Valid => {
                let lbl = if is_es { "Validado" } else { "Validated" };
                buf.push_str(&format!(
                    "> - ✅ **{lbl}** (`{}` en {loc})\n",
                    note.reviewer
                ));
            }
            ChallengerVerdict::FlawedFix => {
                let lbl = if is_es {
                    "Riesgo en sugerencia"
                } else {
                    "Flawed suggestion"
                };
                buf.push_str(&format!(
                    "> - ⚠️ **{lbl}** (`{}` en {loc}): {}\n",
                    note.reviewer, note.summary
                ));
            }
            ChallengerVerdict::FalsePositive => {
                let lbl = if is_es {
                    "Falso positivo detectado"
                } else {
                    "False positive flagged"
                };
                buf.push_str(&format!(
                    "> - ⚠️ **{lbl}** (`{}` en {loc}): {}\n",
                    note.reviewer, note.summary
                ));
            }
        }
    }
    buf.push_str(&format!("{CHALLENGER_END_MARKER}\n"));
    buf
}

/// Inserts or replaces the Challenger validation section inside an existing Guardian summary comment.
pub fn splice_challenger_block(
    existing_summary: &str,
    notes: &[ChallengerNote],
    language: &str,
) -> String {
    let block = render_challenger_block(notes, language);

    if let (Some(start), Some(end)) = (
        existing_summary.find(CHALLENGER_START_MARKER),
        existing_summary.find(CHALLENGER_END_MARKER),
    ) {
        let after_end = end + CHALLENGER_END_MARKER.len();
        let after_end = if existing_summary[after_end..].starts_with('\n') {
            after_end + 1
        } else {
            after_end
        };
        return format!(
            "{}{}{}",
            &existing_summary[..start],
            block,
            &existing_summary[after_end..]
        );
    }

    if block.is_empty() {
        return existing_summary.to_string();
    }

    for anchor in ["> **Severidad:**", "> **Severity:**", "> <details>"] {
        if let Some(pos) = existing_summary.find(anchor) {
            return format!(
                "{}{}{}",
                &existing_summary[..pos],
                block,
                &existing_summary[pos..]
            );
        }
    }

    format!("{existing_summary}\n{block}")
}

/// Formats the enriched single fixed PR summary comment (`<!-- guardian:summary:v1 -->`).
pub fn format_enriched_pr_summary(report: &SummaryReport<'_>) -> String {
    let is_es = is_spanish(report.language);
    let reviewed_count = report.reviewed_files.len();
    let inline_count = report.inline_findings.len();
    let total = inline_count + report.fallback_findings.len();

    let (alert, status_label, headline) = match report.status {
        ReviewStatus::ReviewedClean => (
            "TIP",
            if is_es { "Limpio" } else { "Clean" },
            if is_es {
                if report.deduplicated_count > 0 {
                    format!(
                        "Sin hallazgos nuevos en **{reviewed_count}** archivo(s) revisado(s) (*{} ya reportado(s) / resuelto(s)*).",
                        report.deduplicated_count
                    )
                } else {
                    format!(
                        "Sin bugs lógicos ni *edge cases* de alta confianza en **{reviewed_count}** archivo(s) revisado(s)."
                    )
                }
            } else if report.deduplicated_count > 0 {
                format!(
                    "No new findings across **{reviewed_count}** reviewed file(s) (*{} previously reported / resolved*).",
                    report.deduplicated_count
                )
            } else {
                format!(
                    "No high-confidence logical bugs or edge cases found across **{reviewed_count}** reviewed file(s)."
                )
            },
        ),
        ReviewStatus::ReviewedWithFindings => (
            "IMPORTANT",
            if is_es {
                "Revisado con hallazgos"
            } else {
                "Reviewed with findings"
            },
            if is_es {
                format!(
                    "Se detectaron **{total}** hallazgo(s) nuevo(s) de alta confianza en **{reviewed_count}** archivo(s) revisado(s)."
                )
            } else {
                format!(
                    "Detected **{total}** new high-confidence finding(s) across **{reviewed_count}** reviewed file(s)."
                )
            },
        ),
        ReviewStatus::ReviewedPartial { reason } => (
            "WARNING",
            if is_es {
                "Revisado parcialmente"
            } else {
                "Partially reviewed"
            },
            if is_es {
                format!("Revisión parcial — {reason}.")
            } else {
                format!("Partially reviewed — {reason}.")
            },
        ),
        ReviewStatus::Skipped { reason } => (
            "NOTE",
            if is_es { "Omitido" } else { "Skipped" },
            if is_es {
                format!("Revisión omitida — {reason}.")
            } else {
                format!("Review skipped — {reason}.")
            },
        ),
        ReviewStatus::Error { reason } => (
            "CAUTION",
            "Error",
            if is_es {
                format!("No se pudo completar la revisión — {reason}.")
            } else {
                format!("Review could not complete — {reason}.")
            },
        ),
    };

    // Severity breakdown across inline + fallback findings
    let mut crit = 0usize;
    let mut high = 0usize;
    let mut med = 0usize;
    let mut low = 0usize;
    for f in report
        .inline_findings
        .iter()
        .chain(report.fallback_findings.iter())
    {
        match f.severity {
            Severity::Critical => crit += 1,
            Severity::High => high += 1,
            Severity::Medium => med += 1,
            Severity::Low => low += 1,
        }
    }

    let severity_block = if total > 0 {
        let sev_label = if is_es { "Severidad" } else { "Severity" };
        let all_findings: Vec<ValidatedFinding> = report
            .inline_findings
            .iter()
            .chain(report.fallback_findings.iter())
            .cloned()
            .collect();
        let default_advisor = FixAdvisorConfig::default();
        let advisor_cfg = report.fix_advisor.unwrap_or(&default_advisor);
        let (est_tokens, est_usd) = if advisor_cfg.enabled {
            crate::fix_advisor::estimate_total_fix_cost(&all_findings, advisor_cfg, report.language)
        } else {
            (0, 0.0)
        };
        let fix_est_line = if advisor_cfg.enabled {
            let cost_str = crate::fix_advisor::format_cost_usd(est_usd, false, is_es);
            if is_es {
                format!(
                    "> **Costo estimado de corrección (IA):** ≈{est_tokens} tokens · {cost_str}\n"
                )
            } else {
                format!("> **Estimated AI fix cost:** ≈{est_tokens} tokens · {cost_str}\n")
            }
        } else {
            String::new()
        };
        format!(
            ">\n> **{sev_label}:** 🔴 Critical: **{crit}** · 🟠 High: **{high}** · 🟣 Medium: **{med}** · 🔵 Low: **{low}**\n{fix_est_line}"
        )
    } else {
        String::new()
    };

    let title = if is_es {
        "🛡️ Guardian · Revisión de Código"
    } else {
        "🛡️ Guardian · Code Review"
    };
    let details_title = if is_es {
        "Detalles de la ejecución"
    } else {
        "Run details"
    };
    let (h_metric, h_val, r_status, r_files, r_skipped, r_inline, r_dedup, r_resolved, r_model) =
        if is_es {
            (
                "Métrica",
                "Valor",
                "Estado",
                "Archivos revisados",
                "Archivos omitidos",
                "Comentarios inline nuevos",
                "Duplicados omitidos",
                "Hilos resueltos respetados",
                "Modelo",
            )
        } else {
            (
                "Metric",
                "Value",
                "Status",
                "Files reviewed",
                "Skipped files",
                "New inline comments",
                "Deduplicated skipped",
                "Resolved threads respected",
                "Model",
            )
        };

    let skipped_row = if !report.skipped_files.is_empty() {
        format!("> | **{r_skipped}** | {} |\n", report.skipped_files.len())
    } else {
        String::new()
    };
    let dedup_row = if report.deduplicated_count > 0 {
        format!("> | **{r_dedup}** | {} |\n", report.deduplicated_count)
    } else {
        String::new()
    };
    let resolved_row = if report.resolved_threads_count > 0 {
        format!(
            "> | **{r_resolved}** | {} |\n",
            report.resolved_threads_count
        )
    } else {
        String::new()
    };

    let impact_block = if !report.reviewed_files.is_empty() {
        let areas = summarize_impact_areas(report.reviewed_files);
        let area_label = if is_es {
            "Áreas impactadas"
        } else {
            "Impacted areas"
        };
        format!(">\n> **{area_label}:** {}\n", areas.join(" · "))
    } else {
        String::new()
    };

    let collision_block = if !report.pr_collisions.is_empty() {
        let heading = if is_es {
            "⚠️ **Posible colisión con PRs abiertos:**"
        } else {
            "⚠️ **Potential overlap with open PRs:**"
        };
        let mut buf = format!(">\n> {heading}\n");
        for col in report.pr_collisions.iter().take(5) {
            let files = col
                .overlapping_files
                .iter()
                .take(4)
                .map(|p| format!("`{p}`"))
                .collect::<Vec<_>>()
                .join(", ");
            let extra = if col.overlapping_files.len() > 4 {
                format!(" (+{})", col.overlapping_files.len() - 4)
            } else {
                String::new()
            };
            buf.push_str(&format!(
                "> - **#{}** (*{}*): {files}{extra}\n",
                col.pr_number, col.pr_title
            ));
        }
        buf
    } else {
        String::new()
    };

    let challenger_block = render_challenger_block(report.challenger_notes, report.language);

    let partial_warnings_block = if !report.partial_warnings.is_empty() {
        let heading = if is_es {
            "⚠️ **Advertencias de ejecución parcial:**"
        } else {
            "⚠️ **Partial execution warnings:**"
        };
        let mut buf = format!(">\n> {heading}\n");
        for w in report.partial_warnings.iter().take(5) {
            buf.push_str(&format!("> - {w}\n"));
        }
        if report.partial_warnings.len() > 5 {
            let extra = report.partial_warnings.len() - 5;
            if is_es {
                buf.push_str(&format!("> - *...y {extra} advertencia(s) más*\n"));
            } else {
                buf.push_str(&format!("> - *...and {extra} more warning(s)*\n"));
            }
        }
        buf
    } else {
        String::new()
    };

    let usage_rows = if let Some(u) = report.review_usage {
        let (tok_lbl, dur_lbl) = if is_es {
            ("Tokens de revisión (Guardian)", "Duración")
        } else {
            ("Review tokens (Guardian)", "Duration")
        };
        let secs = (u.duration_ms as f64) / 1000.0;
        let calls_word = if is_es { "llamadas LLM" } else { "LLM calls" };
        format!(
            "> | **{tok_lbl}** | {} in + {} out = **{} total** |\n\
             > | **{dur_lbl}** | {secs:.2}s ({} {calls_word}) |\n",
            u.prompt_tokens,
            u.completion_tokens,
            u.total_tokens(),
            u.llm_calls,
        )
    } else {
        String::new()
    };

    let mut out = format!(
        "{SUMMARY_MARKER}\n\
         > [!{alert}]\n\
         > ### {title}\n\
         >\n\
         > {headline}\n\
         {impact_block}\
         {collision_block}\
         {partial_warnings_block}\
         {challenger_block}\
         {severity_block}\
         >\n\
         > <details>\n\
         > <summary>⚙️ {details_title}</summary>\n\
         >\n\
         > | {h_metric} | {h_val} |\n\
         > | :--- | :--- |\n\
         > | **{r_status}** | {status_label} |\n\
         > | **{r_files}** | {reviewed_count} |\n\
         {skipped_row}\
         > | **{r_inline}** | {inline_count} |\n\
         {dedup_row}\
         {resolved_row}\
         > | **{r_model}** | `{model_name}` |\n\
         {usage_rows}\
         > </details>\n",
        model_name = report.model_name
    );

    if !report.reviewed_files.is_empty() {
        let rev_lbl = if is_es {
            format!("📂 Archivos revisados ({reviewed_count})")
        } else {
            format!("📂 Reviewed files ({reviewed_count})")
        };
        out.push_str(&format!("\n<details>\n<summary>{rev_lbl}</summary>\n\n"));
        for path in report.reviewed_files {
            out.push_str(&format!("- `{path}`\n"));
        }
        out.push_str("\n</details>\n");
    }

    if !report.skipped_files.is_empty() {
        let skip_lbl = if is_es {
            format!("⏭️ Archivos omitidos ({})", report.skipped_files.len())
        } else {
            format!("⏭️ Skipped files ({})", report.skipped_files.len())
        };
        out.push_str(&format!("\n<details>\n<summary>{skip_lbl}</summary>\n\n"));
        for (path, reason) in report.skipped_files {
            out.push_str(&format!(
                "- `{path}` *({})*\n",
                format_skip_file_reason(*reason, is_es)
            ));
        }
        out.push_str("\n</details>\n");
    }

    if !report.fallback_findings.is_empty() {
        let fallback_heading = if is_es {
            "#### Hallazgos adicionales (fuera de rango inline del diff)"
        } else {
            "#### Additional Findings (outside inline diff range)"
        };
        let scen_lbl = if is_es { "Escenario" } else { "Scenario" };
        out.push_str(&format!("\n{fallback_heading}\n\n"));
        for f in report.fallback_findings {
            out.push_str(&format!(
                "- {fp} **`{path}:{line}`** `{sev}` · `{cat}`: {msg} *({scen_lbl}: {scenario})*\n",
                fp = format_fp_marker(&f.fingerprint),
                path = f.path,
                line = f.line,
                sev = f.severity.as_str().to_uppercase(),
                cat = f.category.as_str(),
                msg = f.message,
                scenario = f.scenario,
            ));
        }
    }

    let footer = if is_es {
        format!(
            "\n---\n<sub>🛡️ **Guardian** `v{ver}` · Enfoque estricto en bugs lógicos y *edge cases*</sub>\n",
            ver = crate::VERSION
        )
    } else {
        format!(
            "\n---\n<sub>🛡️ **Guardian** `v{ver}` · Strictly focused on logical bugs and edge cases</sub>\n",
            ver = crate::VERSION
        )
    };
    out.push_str(&footer);
    out
}

fn format_skip_file_reason(reason: SkipFileReason, is_es: bool) -> &'static str {
    match (reason, is_es) {
        (SkipFileReason::Binary, true) => "archivo binario",
        (SkipFileReason::Binary, false) => "binary file",
        (SkipFileReason::Lockfile, true) => "lockfile",
        (SkipFileReason::Lockfile, false) => "lockfile",
        (SkipFileReason::Generated, true) => "código generado",
        (SkipFileReason::Generated, false) => "generated code",
        (SkipFileReason::Documentation, true) => "documentación / markdown",
        (SkipFileReason::Documentation, false) => "documentation / markdown",
        (SkipFileReason::Fixture, true) => "fixture de pruebas",
        (SkipFileReason::Fixture, false) => "test fixture",
        (SkipFileReason::SensitivePath, true) => "ruta sensible protegida",
        (SkipFileReason::SensitivePath, false) => "protected sensitive path",
        (SkipFileReason::ConfiguredIgnore, true) => "excluido por ignore_paths",
        (SkipFileReason::ConfiguredIgnore, false) => "excluded by ignore_paths",
        (SkipFileReason::OverMaxFiles, true) => "excede límite max_files",
        (SkipFileReason::OverMaxFiles, false) => "exceeds max_files limit",
    }
}

fn has_concrete_scenario(scenario: &str) -> bool {
    let trimmed = scenario.trim();
    if trimmed.len() < 6 {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    !matches!(
        lower.as_str(),
        "none" | "n/a" | "unknown" | "might fail" | "could fail" | "podría fallar"
    )
}

fn is_spanish(language: &str) -> bool {
    language.trim().to_ascii_lowercase().starts_with("es")
}

/// Groups reviewed file paths by top-level directory/module for a compact impact overview.
fn summarize_impact_areas(paths: &[String]) -> Vec<String> {
    let mut counts: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for path in paths {
        let mut parts = path.split('/');
        let first = parts.next().unwrap_or("");
        let area = match parts.next() {
            Some(second) if first == "crates" || first == "packages" || first == "apps" => {
                format!("{first}/{second}")
            }
            Some(_) => first.to_string(),
            None => "root".to_string(),
        };
        *counts.entry(area).or_insert(0) += 1;
    }
    counts
        .into_iter()
        .map(|(area, n)| format!("`{area}` ({n})"))
        .collect()
}

fn quote_multiline(text: &str) -> String {
    text.trim().replace('\n', "\n> ")
}

fn has_guardian_ignore(line: &str) -> bool {
    line.contains("guardian-ignore")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diff::parse_unified_diff;
    use crate::fingerprint::extract_fingerprints;
    use crate::types::{FindingCategory, Severity};

    const DIFF: &str = "\
diff --git a/src/lib.rs b/src/lib.rs
--- a/src/lib.rs
+++ b/src/lib.rs
@@ -1,3 +1,7 @@
 pub fn divide(a: i64, b: i64, c: i64) -> i64 {
+    let _x = a / b; // guardian-ignore
+    let y = a / b;
+    let z = c / b;
+    y + z
 }
";

    fn base_finding(line: u32, snippet: &str) -> LlmFinding {
        LlmFinding {
            path: "src/lib.rs".to_string(),
            line,
            code_snippet: snippet.to_string(),
            category: FindingCategory::EdgeCase,
            severity: Severity::High,
            introduced_by_change: true,
            scenario: "When b == 0, integer division panics at runtime.".to_string(),
            message: "Guard against b == 0 before integer division.".to_string(),
            suggestion: None,
        }
    }

    #[test]
    fn funnel_enforces_validation_grouping_dedup_ignore_and_caps() {
        let config = ReviewConfig {
            max_comments: 2,
            ..ReviewConfig::default()
        };
        let parsed = parse_unified_diff(DIFF, &config);

        let hallucinated = base_finding(99, "nonexistent_call()");
        let ignored = base_finding(2, "let _x = a / b; // guardian-ignore");
        let mut legacy = base_finding(3, "let y = a / b;");
        legacy.introduced_by_change = false;

        // Two findings in the same file/category with the same pattern -> Stage 5 merges line 4 into line 3!
        let valid_line_3 = base_finding(3, "let y = a / b;");
        let valid_line_4 = base_finding(4, "let z = c / b;");

        let res = filter_findings(
            vec![hallucinated, ignored, legacy, valid_line_3, valid_line_4],
            &parsed,
            &config,
            &HashSet::new(),
        );

        assert_eq!(res.trace.generated, 5);
        assert_eq!(res.trace.dropped_outside_diff, 1);
        assert_eq!(res.trace.dropped_ignored_inline, 1);
        assert_eq!(res.trace.dropped_legacy, 1);
        assert_eq!(res.trace.grouped_intra_pr, 1);
        assert_eq!(res.inline_findings.len(), 1);
        assert_eq!(res.inline_findings[0].line, 3);
        assert_eq!(res.inline_findings[0].also_at_lines, vec![4]);

        let inline_md = format_inline_comment(&res.inline_findings[0], "es", true);
        assert!(inline_md
            .contains("> [!WARNING]\n> 🟠 **High** · `edge_case` *(también en línea(s): 4)*"));

        // Extract fingerprint from formatted comment and verify Stage 6 suppresses it on re-run!
        let existing_fps: HashSet<String> = extract_fingerprints(&inline_md).into_iter().collect();
        assert_eq!(existing_fps.len(), 1);

        let rerun = filter_findings(
            vec![base_finding(3, "let y = a / b;")],
            &parsed,
            &config,
            &existing_fps,
        );
        assert_eq!(rerun.trace.dropped_duplicate_existing, 1);
        assert!(rerun.inline_findings.is_empty());
        assert_eq!(rerun.status, ReviewStatus::ReviewedClean);
    }

    #[test]
    fn formats_native_suggestion_for_code_and_details_for_prose() {
        let mut finding = ValidatedFinding {
            path: "src/lib.rs".into(),
            line: 3,
            also_at_lines: Vec::new(),
            fingerprint: "v1:deadbeef".into(),
            code_snippet: "let y = a / b;".into(),
            category: FindingCategory::EdgeCase,
            severity: Severity::High,
            scenario: "When b == 0, division panics.".into(),
            message: "Guard against zero divisor.".into(),
            suggestion: Some("let y = a.checked_div(b).unwrap_or(0);".into()),
        };

        let native = format_inline_comment(&finding, "es", true);
        assert!(native.contains("```suggestion\nlet y = a.checked_div(b).unwrap_or(0);\n```"));

        let disabled = format_inline_comment(&finding, "es", false);
        assert!(!disabled.contains("```suggestion"));
        assert!(disabled.contains("<details>"));

        finding.suggestion = Some("Check if b is zero before dividing.".into());
        let prose = format_inline_comment(&finding, "es", true);
        assert!(!prose.contains("```suggestion"));
        assert!(prose.contains("<details>"));
    }

    #[test]
    fn formats_processing_and_enriched_summary_with_severity_and_file_lists() {
        let processing = format_processing_summary("es", None);
        assert!(processing.starts_with(SUMMARY_MARKER));
        assert!(processing.contains("guardian-processing.svg"));
        assert!(processing.contains("Procesando revisión"));

        let finding = ValidatedFinding {
            path: "src/billing.ts".into(),
            line: 12,
            also_at_lines: Vec::new(),
            fingerprint: "v1:abcd".into(),
            code_snippet: "total / qty".into(),
            category: FindingCategory::Bug,
            severity: Severity::Critical,
            scenario: "qty == 0".into(),
            message: "Division by zero.".into(),
            suggestion: None,
        };
        let reviewed = vec!["src/billing.ts".to_string()];
        let skipped = vec![("Cargo.lock".to_string(), SkipFileReason::Lockfile)];

        let collisions = vec![PrCollision {
            pr_number: 42,
            pr_title: "feat/billing-v2".into(),
            overlapping_files: vec!["src/billing.ts".into()],
        }];

        let summary = format_enriched_pr_summary(&SummaryReport {
            status: &ReviewStatus::ReviewedWithFindings,
            reviewed_files: &reviewed,
            skipped_files: &skipped,
            inline_findings: &[finding],
            fallback_findings: &[],
            pr_collisions: &collisions,
            challenger_notes: &[],
            partial_warnings: &[],
            deduplicated_count: 2,
            resolved_threads_count: 1,
            model_name: "qwen2.5-coder:7b",
            language: "es",
            fix_advisor: None,
            review_usage: Some(ReviewUsageMetrics {
                prompt_tokens: 1200,
                completion_tokens: 240,
                duration_ms: 4500,
                llm_calls: 2,
            }),
        });

        assert!(summary.starts_with(SUMMARY_MARKER));
        assert!(summary.contains("🔴 Critical: **1**"));
        assert!(summary.contains("Áreas impactadas"));
        assert!(summary.contains("Posible colisión con PRs abiertos"));
        assert!(summary.contains("**#42**"));
        assert!(summary.contains("Costo estimado de corrección"));
        assert!(summary.contains("**Duplicados omitidos** | 2"));
        assert!(summary.contains("**Hilos resueltos respetados** | 1"));
        assert!(summary.contains("📂 Archivos revisados (1)"));
        assert!(summary.contains("⏭️ Archivos omitidos (1)"));
        assert!(summary.contains("`Cargo.lock` *(lockfile)*"));

        let notes = vec![ChallengerNote {
            comment_id: Some(101),
            reviewer: "coderabbitai[bot]".to_string(),
            path: "src/lib.rs".to_string(),
            line: Some(12),
            verdict: ChallengerVerdict::Valid,
            summary: "ok".to_string(),
        }];
        let spliced = splice_challenger_block(&summary, &notes, "es");
        assert!(spliced.contains("⚔️ **Validación de otros reviewers:**"));
        assert!(spliced.contains("coderabbitai[bot]"));

        let updated_notes = vec![ChallengerNote {
            comment_id: Some(102),
            reviewer: "copilot[bot]".to_string(),
            path: "src/main.rs".to_string(),
            line: Some(4),
            verdict: ChallengerVerdict::FalsePositive,
            summary: "ya está validado".to_string(),
        }];
        let respliced = splice_challenger_block(&spliced, &updated_notes, "es");
        assert!(!respliced.contains("coderabbitai[bot]"));
        assert!(respliced.contains("copilot[bot]"));
    }

    #[test]
    fn renders_partial_warnings_and_new_skip_reasons() {
        let reviewed = vec!["src/app.ts".to_string()];
        let skipped = vec![
            ("AGENTS.md".to_string(), SkipFileReason::Documentation),
            (
                "tests/fixtures/sample.json".to_string(),
                SkipFileReason::Fixture,
            ),
        ];
        let warnings = vec![
            "logic_resilience subagent failed: timeout".to_string(),
            "Possible context-window truncation detected".to_string(),
        ];
        let status = ReviewStatus::ReviewedPartial {
            reason: "2 partial execution warning(s) occurred during analysis".to_string(),
        };

        let summary = format_enriched_pr_summary(&SummaryReport {
            status: &status,
            reviewed_files: &reviewed,
            skipped_files: &skipped,
            inline_findings: &[],
            fallback_findings: &[],
            pr_collisions: &[],
            challenger_notes: &[],
            partial_warnings: &warnings,
            deduplicated_count: 0,
            resolved_threads_count: 0,
            model_name: "qwen2.5-coder:7b",
            language: "en",
            fix_advisor: None,
            review_usage: None,
        });

        assert!(summary.contains("> [!WARNING]"));
        assert!(summary.contains("Partially reviewed"));
        assert!(summary.contains("⚠️ **Partial execution warnings:**"));
        assert!(summary.contains("logic_resilience subagent failed: timeout"));
        assert!(summary.contains("Possible context-window truncation detected"));
        assert!(summary.contains("`AGENTS.md` *(documentation / markdown)*"));
        assert!(summary.contains("`tests/fixtures/sample.json` *(test fixture)*"));
    }
}
