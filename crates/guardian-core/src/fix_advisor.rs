//! Deterministic Fix Advisor: builds a copy-pasteable AI fix prompt, recommends
//! at least 3 configurable model profiles, and estimates token + USD fix cost
//! with zero extra LLM calls.

use crate::types::{FindingCategory, FixAdvisorConfig, Severity, ValidatedFinding};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixComplexity {
    Simple,
    Medium,
    Complex,
}

impl FixComplexity {
    pub fn label(self, is_es: bool) -> &'static str {
        match (self, is_es) {
            (Self::Simple, true) => "Baja",
            (Self::Simple, false) => "Low",
            (Self::Medium, true) => "Media",
            (Self::Medium, false) => "Medium",
            (Self::Complex, true) => "Alta",
            (Self::Complex, false) => "High",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelCostEstimate {
    pub tier: String,
    pub model: String,
    pub recommended: bool,
    pub is_local: bool,
    pub estimated_input_tokens: u64,
    pub estimated_output_tokens: u64,
    pub estimated_cost_usd: f64,
}

impl ModelCostEstimate {
    pub fn total_tokens(&self) -> u64 {
        self.estimated_input_tokens + self.estimated_output_tokens
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FixAdvice {
    pub complexity: FixComplexity,
    pub prompt: String,
    pub estimated_input_tokens: u64,
    pub estimated_output_tokens: u64,
    pub options: Vec<ModelCostEstimate>,
    pub recommended_index: usize,
}

impl FixAdvice {
    pub fn total_tokens(&self) -> u64 {
        self.estimated_input_tokens + self.estimated_output_tokens
    }

    pub fn recommended(&self) -> Option<&ModelCostEstimate> {
        self.options.get(self.recommended_index)
    }
}

/// Classifies fix complexity deterministically from finding category, severity, and shape.
pub fn classify_complexity(finding: &ValidatedFinding) -> FixComplexity {
    if finding.severity == Severity::Critical
        || matches!(
            finding.category,
            FindingCategory::Security
                | FindingCategory::Concurrency
                | FindingCategory::BreakingChange
        )
    {
        return FixComplexity::Complex;
    }

    if finding.suggestion.is_some()
        && finding.also_at_lines.is_empty()
        && finding.severity <= Severity::Medium
    {
        return FixComplexity::Simple;
    }

    FixComplexity::Medium
}

/// Builds a copy-pasteable fix prompt and estimates tokens + USD cost across configured models.
pub fn build_fix_advice(
    finding: &ValidatedFinding,
    config: &FixAdvisorConfig,
    language: &str,
) -> FixAdvice {
    let is_es = language.trim().to_ascii_lowercase().starts_with("es");
    let complexity = classify_complexity(finding);
    let prompt = build_fix_prompt(finding, is_es);

    let prompt_tokens = ((prompt.chars().count() as u64) / 4).max(80);
    let (context_overhead, output_tokens) = match complexity {
        FixComplexity::Simple => (900_u64, 450_u64),
        FixComplexity::Medium => (1_800_u64, 1_100_u64),
        FixComplexity::Complex => (3_200_u64, 2_200_u64),
    };
    let input_tokens = prompt_tokens + context_overhead;

    let models = if config.models.is_empty() {
        FixAdvisorConfig::default().models
    } else {
        config.models.clone()
    };

    let recommended_index = pick_recommended_index(&models, complexity);

    let options = models
        .iter()
        .enumerate()
        .map(|(idx, profile)| {
            let cost = if profile.is_local {
                0.0
            } else {
                ((input_tokens as f64) / 1_000_000.0) * profile.input_usd_per_1m
                    + ((output_tokens as f64) / 1_000_000.0) * profile.output_usd_per_1m
            };
            ModelCostEstimate {
                tier: profile.tier.clone(),
                model: profile.model.clone(),
                recommended: idx == recommended_index,
                is_local: profile.is_local,
                estimated_input_tokens: input_tokens,
                estimated_output_tokens: output_tokens,
                estimated_cost_usd: cost,
            }
        })
        .collect();

    FixAdvice {
        complexity,
        prompt,
        estimated_input_tokens: input_tokens,
        estimated_output_tokens: output_tokens,
        options,
        recommended_index,
    }
}

/// Estimates aggregate fix tokens and recommended USD cost across all findings in a PR.
pub fn estimate_total_fix_cost(
    findings: &[ValidatedFinding],
    config: &FixAdvisorConfig,
    language: &str,
) -> (u64, f64) {
    let mut total_tokens = 0_u64;
    let mut total_usd = 0.0_f64;
    for f in findings {
        let advice = build_fix_advice(f, config, language);
        total_tokens += advice.total_tokens();
        if let Some(rec) = advice.recommended() {
            total_usd += rec.estimated_cost_usd;
        }
    }
    (total_tokens, total_usd)
}

/// Renders a compact 1-line summary + collapsible `<details>` block with 3 model options and copyable prompt.
pub fn render_fix_advisor_markdown(advice: &FixAdvice, language: &str) -> String {
    let is_es = language.trim().to_ascii_lowercase().starts_with("es");
    let total_tok = advice.total_tokens();
    let comp_label = advice.complexity.label(is_es);

    let rec_snippet = if let Some(rec) = advice.recommended() {
        let cost_str = format_cost_usd(rec.estimated_cost_usd, rec.is_local, is_es);
        if is_es {
            format!("Recomendado: `{}` ({cost_str})", rec.model)
        } else {
            format!("Recommended: `{}` ({cost_str})", rec.model)
        }
    } else {
        String::new()
    };

    let header_line = if is_es {
        format!(
            "🤖 **Fix con IA** · Complejidad: `{comp_label}` · ~{total_tok} tokens est. · {rec_snippet}"
        )
    } else {
        format!(
            "🤖 **AI Fix Advisor** · Complexity: `{comp_label}` · ~{total_tok} est. tokens · {rec_snippet}"
        )
    };

    let summary_label = if is_es {
        "Ver 3 modelos, costos estimados y prompt de solución"
    } else {
        "View 3 model options, estimated costs, and fix prompt"
    };

    let table_header = if is_es {
        "| Perfil | Modelo (ejemplo) | Tokens est. | Costo est. |\n| :--- | :--- | ---: | ---: |\n"
    } else {
        "| Tier | Model (example) | Est. tokens | Est. cost |\n| :--- | :--- | ---: | ---: |\n"
    };

    let mut rows = String::new();
    for opt in &advice.options {
        let tier_display = format_tier_label(&opt.tier, opt.recommended, is_es);
        let cost_display = format_cost_usd(opt.estimated_cost_usd, opt.is_local, is_es);
        rows.push_str(&format!(
            "| {tier_display} | `{}` | ~{} | {cost_display} |\n",
            opt.model,
            opt.total_tokens()
        ));
    }

    let prompt_heading = if is_es {
        "**Prompt sugerido para copiar:**"
    } else {
        "**Copy-paste fix prompt:**"
    };

    let disclaimer = if is_es {
        "<sub>*Tokens y costos son estimados; puedes personalizar modelos y tarifas en `.guardian.yml` (`fix_advisor`).</sub>"
    } else {
        "<sub>*Tokens and costs are estimates; customize models and pricing in `.guardian.yml` (`fix_advisor`).</sub>"
    };

    let safe_prompt = advice.prompt.replace("```", "'''");

    format!(
        "\n{header_line}\n\n<details>\n<summary>{summary_label}</summary>\n\n{table_header}{rows}\n{prompt_heading}\n\n```text\n{safe_prompt}\n```\n\n{disclaimer}\n</details>\n"
    )
}

fn pick_recommended_index(
    models: &[crate::types::ModelPriceProfile],
    complexity: FixComplexity,
) -> usize {
    if models.is_empty() {
        return 0;
    }
    let find_tier = |needle: &str| {
        models
            .iter()
            .position(|m| m.tier.eq_ignore_ascii_case(needle))
    };
    match complexity {
        FixComplexity::Simple => find_tier("fast").unwrap_or(0),
        FixComplexity::Medium => find_tier("balanced").unwrap_or(1.min(models.len() - 1)),
        FixComplexity::Complex => find_tier("reasoning")
            .or_else(|| find_tier("balanced"))
            .unwrap_or(1.min(models.len() - 1)),
    }
}

fn build_fix_prompt(finding: &ValidatedFinding, is_es: bool) -> String {
    let lines_info = if finding.also_at_lines.is_empty() {
        format!("{}", finding.line)
    } else {
        let extras = finding
            .also_at_lines
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        format!("{} (also: {extras})", finding.line)
    };

    if is_es {
        let mut p = format!(
            "Corrige el siguiente hallazgo de `{cat}` (severidad `{sev}`) en `{path}` línea {lines_info}:\n\
             \n\
             Código afectado:\n\
             {snippet}\n\
             \n\
             Problema detectado:\n\
             {msg}\n\
             \n\
             Escenario de fallo:\n\
             {scenario}\n\
             \n\
             Requisitos:\n\
             1. Aplica el cambio mínimo y seguro sin romper contratos ni callers existentes.\n\
             2. Agrega o actualiza un test unitario que reproduzca y verifique este escenario de fallo.",
            cat = finding.category.as_str(),
            sev = finding.severity.as_str(),
            path = finding.path,
            snippet = finding.code_snippet.trim(),
            msg = finding.message.trim(),
            scenario = finding.scenario.trim(),
        );
        if let Some(sugg) = &finding.suggestion {
            p.push_str(&format!("\n\nReferencia de corrección:\n{}", sugg.trim()));
        }
        p
    } else {
        let mut p = format!(
            "Fix the following `{cat}` finding (severity `{sev}`) in `{path}` at line {lines_info}:\n\
             \n\
             Affected code:\n\
             {snippet}\n\
             \n\
             Issue:\n\
             {msg}\n\
             \n\
             Failure scenario:\n\
             {scenario}\n\
             \n\
             Requirements:\n\
             1. Apply the minimal safe fix without breaking existing callers or contracts.\n\
             2. Add or update a unit test covering this failure scenario.",
            cat = finding.category.as_str(),
            sev = finding.severity.as_str(),
            path = finding.path,
            snippet = finding.code_snippet.trim(),
            msg = finding.message.trim(),
            scenario = finding.scenario.trim(),
        );
        if let Some(sugg) = &finding.suggestion {
            p.push_str(&format!("\n\nSuggested reference:\n{}", sugg.trim()));
        }
        p
    }
}

fn format_tier_label(tier: &str, recommended: bool, is_es: bool) -> String {
    let base = match (tier.to_ascii_lowercase().as_str(), is_es) {
        ("fast", true) => "⚡ Rápido / Económico",
        ("fast", false) => "⚡ Fast / Budget",
        ("balanced", true) => "⚖️ Balanceado",
        ("balanced", false) => "⚖️ Balanced",
        ("reasoning", true) => "🧠 Razonamiento",
        ("reasoning", false) => "🧠 Reasoning",
        ("local", true) => "💻 Local (privado)",
        ("local", false) => "💻 Local (private)",
        _ => tier,
    };
    if recommended {
        if is_es {
            format!("⭐ **{base} *(recomendado)***")
        } else {
            format!("⭐ **{base} *(recommended)***")
        }
    } else {
        base.to_string()
    }
}

pub fn format_cost_usd(cost_usd: f64, is_local: bool, _is_es: bool) -> String {
    if is_local || cost_usd == 0.0 {
        return "$0.00 (local)".to_string();
    }
    if cost_usd < 0.001 {
        format!("~${cost_usd:.4} USD")
    } else {
        format!("~${cost_usd:.3} USD")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_finding(
        category: FindingCategory,
        severity: Severity,
        suggestion: Option<&str>,
    ) -> ValidatedFinding {
        ValidatedFinding {
            path: "src/billing.rs".to_string(),
            line: 42,
            also_at_lines: Vec::new(),
            fingerprint: "abc123".to_string(),
            code_snippet: "let unit = total / qty;".to_string(),
            category,
            severity,
            scenario: "qty = 0 panics with division by zero".to_string(),
            message: "Guard against zero divisor before dividing.".to_string(),
            suggestion: suggestion.map(str::to_string),
        }
    }

    #[test]
    fn generates_three_model_options_and_prompt() {
        let finding = sample_finding(FindingCategory::ErrorHandling, Severity::High, None);
        let advice = build_fix_advice(&finding, &FixAdvisorConfig::default(), "es");
        assert_eq!(advice.complexity, FixComplexity::Medium);
        assert_eq!(advice.options.len(), 3);
        assert!(advice
            .options
            .iter()
            .any(|o| o.is_local && o.estimated_cost_usd == 0.0));
        assert!(advice.prompt.contains("src/billing.rs"));
        assert!(advice.prompt.contains("qty = 0"));

        let md = render_fix_advisor_markdown(&advice, "es");
        assert!(md.contains("<details>"));
        assert!(md.contains("Ver 3 modelos, costos estimados y prompt de solución"));
        assert!(md.contains("qwen2.5-coder:7b"));
    }

    #[test]
    fn simple_finding_recommends_fast_tier_and_security_is_complex() {
        let simple = sample_finding(
            FindingCategory::EdgeCase,
            Severity::Medium,
            Some("let unit = total.checked_div(qty).unwrap_or(0);"),
        );
        let simple_advice = build_fix_advice(&simple, &FixAdvisorConfig::default(), "en");
        assert_eq!(simple_advice.complexity, FixComplexity::Simple);
        assert_eq!(simple_advice.recommended().unwrap().tier, "fast");

        let sec = sample_finding(FindingCategory::Security, Severity::High, None);
        let sec_advice = build_fix_advice(&sec, &FixAdvisorConfig::default(), "en");
        assert_eq!(sec_advice.complexity, FixComplexity::Complex);
    }
}
