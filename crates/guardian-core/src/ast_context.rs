//! Tree-sitter AST intra-file & cross-file context extractor for Rust, TypeScript/TSX,
//! Python, PHP, Go, and SQL.
//!
//! Operates strictly in memory on already-redacted source text (never executes PR code).

use std::collections::{HashMap, HashSet};

use tree_sitter::{Language, Node, Parser};

const MAX_IMPORT_LINES: usize = 25;
const MAX_SCOPE_LINES: usize = 120;
const MAX_CROSS_FILE_DEFS: usize = 12;
const MAX_DEF_SNIPPET_LINES: usize = 15;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SupportedLanguage {
    Rust,
    TypeScript,
    Tsx,
    Python,
    Php,
    Go,
    Sql,
}

impl SupportedLanguage {
    pub fn from_path(path: &str) -> Option<Self> {
        let ext = path.rsplit('.').next()?.to_ascii_lowercase();
        match ext.as_str() {
            "rs" => Some(Self::Rust),
            "ts" | "mts" | "cts" | "js" | "mjs" | "cjs" => Some(Self::TypeScript),
            "tsx" | "jsx" => Some(Self::Tsx),
            "py" => Some(Self::Python),
            "php" => Some(Self::Php),
            "go" => Some(Self::Go),
            "sql" => Some(Self::Sql),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::TypeScript => "typescript",
            Self::Tsx => "tsx",
            Self::Python => "python",
            Self::Php => "php",
            Self::Go => "go",
            Self::Sql => "sql",
        }
    }

    fn ts_language(self) -> Option<Language> {
        match self {
            Self::Rust => Some(tree_sitter_rust::LANGUAGE.into()),
            Self::TypeScript => Some(tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into()),
            Self::Tsx => Some(tree_sitter_typescript::LANGUAGE_TSX.into()),
            Self::Python => Some(tree_sitter_python::LANGUAGE.into()),
            Self::Php => Some(tree_sitter_php::LANGUAGE_PHP.into()),
            Self::Go => Some(tree_sitter_go::LANGUAGE.into()),
            Self::Sql => None,
        }
    }

    fn is_import_node(self, kind: &str) -> bool {
        match self {
            Self::Rust => matches!(kind, "use_declaration" | "extern_crate_declaration"),
            Self::TypeScript | Self::Tsx => matches!(kind, "import_statement" | "import_alias"),
            Self::Python => matches!(kind, "import_statement" | "import_from_statement"),
            Self::Php => matches!(
                kind,
                "namespace_definition"
                    | "namespace_use_declaration"
                    | "require_expression"
                    | "require_once_expression"
                    | "include_expression"
                    | "include_once_expression"
            ),
            Self::Go => matches!(kind, "package_clause" | "import_declaration"),
            Self::Sql => false,
        }
    }

    fn is_primary_scope(self, kind: &str) -> bool {
        match self {
            Self::Rust => matches!(kind, "function_item"),
            Self::TypeScript | Self::Tsx => matches!(
                kind,
                "function_declaration" | "method_definition" | "arrow_function"
            ),
            Self::Python => matches!(kind, "function_definition"),
            Self::Php => matches!(kind, "method_declaration" | "function_definition"),
            Self::Go => matches!(kind, "function_declaration" | "method_declaration"),
            Self::Sql => false,
        }
    }

    fn is_fallback_scope(self, kind: &str) -> bool {
        match self {
            Self::Rust => matches!(
                kind,
                "impl_item" | "struct_item" | "enum_item" | "trait_item"
            ),
            Self::TypeScript | Self::Tsx => matches!(
                kind,
                "class_declaration" | "interface_declaration" | "lexical_declaration"
            ),
            Self::Python => matches!(kind, "class_definition"),
            Self::Php => matches!(kind, "class_declaration" | "trait_declaration"),
            Self::Go => matches!(kind, "type_declaration"),
            Self::Sql => false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnclosingScope {
    pub start_line: u32,
    pub end_line: u32,
    pub kind: String,
    pub numbered_code: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileContext {
    pub path: String,
    pub language: &'static str,
    pub imports: Vec<String>,
    pub scopes: Vec<EnclosingScope>,
}

/// Extracts top-level imports and enclosing function/class scopes around `changed_lines` (1-based).
pub fn extract_file_context(
    path: &str,
    redacted_source: &str,
    changed_lines: &[u32],
) -> Option<FileContext> {
    let lang = SupportedLanguage::from_path(path)?;
    if redacted_source.trim().is_empty() || changed_lines.is_empty() {
        return None;
    }

    if lang == SupportedLanguage::Sql {
        return extract_sql_context(path, redacted_source, changed_lines);
    }

    let mut parser = Parser::new();
    parser.set_language(&lang.ts_language()?).ok()?;
    let tree = parser.parse(redacted_source, None)?;
    let root = tree.root_node();

    let source_lines: Vec<&str> = redacted_source.lines().collect();
    if source_lines.is_empty() {
        return None;
    }

    let mut imports = Vec::new();
    collect_imports(root, lang, redacted_source, &mut imports);

    // Collect unique enclosing scopes for each changed line (1-based).
    let mut raw_ranges: Vec<(u32, u32, String)> = Vec::new();
    for &line_1based in changed_lines {
        if line_1based == 0 || (line_1based as usize) > source_lines.len() {
            continue;
        }
        let row = (line_1based - 1) as usize;
        if let Some(scope_node) = find_enclosing_scope(root, row, lang) {
            let start = scope_node.start_position().row as u32 + 1;
            let end = scope_node.end_position().row as u32 + 1;
            let kind = scope_node.kind().to_string();
            if !raw_ranges.iter().any(|(s, e, _)| *s <= start && *e >= end) {
                raw_ranges.push((start, end, kind));
            }
        }
    }

    raw_ranges.sort_by_key(|(s, _, _)| *s);
    raw_ranges.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1);

    let mut scopes = Vec::new();
    for (start, end, kind) in raw_ranges {
        let (clamped_start, clamped_end) =
            clamp_scope_window(start, end, changed_lines, MAX_SCOPE_LINES as u32);
        let numbered_code = render_numbered_slice(&source_lines, clamped_start, clamped_end);
        scopes.push(EnclosingScope {
            start_line: clamped_start,
            end_line: clamped_end,
            kind,
            numbered_code,
        });
    }

    if imports.is_empty() && scopes.is_empty() {
        return None;
    }

    Some(FileContext {
        path: path.to_string(),
        language: lang.as_str(),
        imports,
        scopes,
    })
}

/// Renders extracted AST contexts into a compact prompt block.
pub fn render_contexts_for_prompt(contexts: &[FileContext]) -> String {
    let mut out = String::new();
    for ctx in contexts {
        out.push_str(&format!("=== File: {} ({}) ===\n", ctx.path, ctx.language));
        if !ctx.imports.is_empty() {
            out.push_str("-- Imports --\n");
            for imp in &ctx.imports {
                out.push_str(imp);
                out.push('\n');
            }
        }
        for scope in &ctx.scopes {
            out.push_str(&format!(
                "-- Enclosing {} (lines {}-{}) --\n",
                scope.kind, scope.start_line, scope.end_line
            ));
            out.push_str(&scope.numbered_code);
        }
        out.push('\n');
    }
    out
}

fn collect_imports(
    node: Node<'_>,
    lang: SupportedLanguage,
    source: &str,
    imports: &mut Vec<String>,
) {
    if imports.len() >= MAX_IMPORT_LINES {
        return;
    }
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if imports.len() >= MAX_IMPORT_LINES {
            break;
        }
        if lang.is_import_node(child.kind()) {
            if let Ok(text) = child.utf8_text(source.as_bytes()) {
                let first_line = text.trim().lines().next().unwrap_or("").trim();
                if !first_line.is_empty() {
                    imports.push(first_line.to_string());
                }
            }
        } else if lang == SupportedLanguage::Php && child.kind() == "program" {
            collect_imports(child, lang, source, imports);
        }
    }
}

fn find_enclosing_scope<'a>(
    root: Node<'a>,
    row_0based: usize,
    lang: SupportedLanguage,
) -> Option<Node<'a>> {
    let point = tree_sitter::Point {
        row: row_0based,
        column: 0,
    };
    let mut current = root.descendant_for_point_range(point, point)?;
    let mut fallback: Option<Node<'a>> = None;

    loop {
        let kind = current.kind();
        if lang.is_primary_scope(kind) {
            // For TypeScript `const foo = (...) => { ... }`, prefer the parent declaration if present.
            if kind == "arrow_function" {
                if let Some(p) = current.parent() {
                    if let Some(gp) = p.parent() {
                        if gp.kind() == "lexical_declaration" || gp.kind() == "export_statement" {
                            return Some(gp);
                        }
                    }
                }
            }
            return Some(current);
        }
        if fallback.is_none() && lang.is_fallback_scope(kind) {
            fallback = Some(current);
        }
        match current.parent() {
            Some(parent) => current = parent,
            None => return fallback,
        }
    }
}

fn clamp_scope_window(start: u32, end: u32, changed_lines: &[u32], max_lines: u32) -> (u32, u32) {
    if end.saturating_sub(start) < max_lines {
        return (start, end);
    }
    let focus = changed_lines
        .iter()
        .copied()
        .find(|&ln| ln >= start && ln <= end)
        .unwrap_or(start);
    let half = max_lines / 2;
    let win_start = focus.saturating_sub(half).max(start);
    let win_end = (win_start + max_lines - 1).min(end);
    (win_start, win_end)
}

fn render_numbered_slice(lines: &[&str], start_1based: u32, end_1based: u32) -> String {
    let mut out = String::new();
    let start_idx = start_1based.saturating_sub(1) as usize;
    let end_idx = (end_1based as usize).min(lines.len());
    for (offset, line) in lines[start_idx..end_idx].iter().enumerate() {
        let ln = start_1based + offset as u32;
        out.push_str(&format!("{ln:>5} | {line}\n"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_typescript_imports_and_enclosing_function() {
        let src = "\
import { Invoice } from './types';

export function splitAmount(total: number, seats: number): number {
  if (seats <= 0) {
    return 0;
  }
  const adjusted = total - 10;
  return adjusted / seats;
}
";
        let ctx = extract_file_context("src/billing.ts", src, &[8]).expect("ts context");
        assert_eq!(ctx.language, "typescript");
        assert_eq!(ctx.imports, vec!["import { Invoice } from './types';"]);
        assert_eq!(ctx.scopes.len(), 1);
        assert_eq!(ctx.scopes[0].start_line, 3);
        assert!(ctx.scopes[0].numbered_code.contains("if (seats <= 0)"));
    }

    #[test]
    fn extracts_rust_use_and_function_item() {
        let src = "\
use std::collections::HashMap;

pub fn safe_div(a: i64, b: i64) -> Option<i64> {
    if b == 0 {
        return None;
    }
    Some(a / b)
}
";
        let ctx = extract_file_context("src/math.rs", src, &[7]).expect("rust context");
        assert_eq!(ctx.language, "rust");
        assert_eq!(ctx.imports, vec!["use std::collections::HashMap;"]);
        assert_eq!(ctx.scopes.len(), 1);
        assert!(ctx.scopes[0].numbered_code.contains("if b == 0"));
    }

    #[test]
    fn extracts_python_imports_and_function_definition() {
        let src = "\
from decimal import Decimal

def unit_price(total: Decimal, qty: int) -> Decimal:
    if qty <= 0:
        raise ValueError('invalid qty')
    return total / qty
";
        let ctx = extract_file_context("src/pricing.py", src, &[6]).expect("py context");
        assert_eq!(ctx.language, "python");
        assert_eq!(ctx.imports, vec!["from decimal import Decimal"]);
        assert_eq!(ctx.scopes.len(), 1);
        assert!(ctx.scopes[0].numbered_code.contains("if qty <= 0:"));
    }

    #[test]
    fn extracts_php_namespace_use_and_method() {
        let src = "\
<?php
namespace App\\Services;

use App\\Models\\Order;

class BillingService {
    public function split(float $total, int $seats): float {
        if ($seats <= 0) {
            return 0.0;
        }
        return $total / $seats;
    }
}
";
        let ctx = extract_file_context("app/Services/BillingService.php", src, &[11])
            .expect("php context");
        assert_eq!(ctx.language, "php");
        assert!(ctx
            .imports
            .iter()
            .any(|i| i.contains("use App\\Models\\Order;")));
        assert_eq!(ctx.scopes.len(), 1);
        assert!(ctx.scopes[0].numbered_code.contains("if ($seats <= 0)"));
    }

    #[test]
    fn extracts_go_imports_and_function_context() {
        let src = "\
package billing

import \"errors\"

func Split(total int, seats int) (int, error) {
    if seats <= 0 {
        return 0, errors.New(\"invalid seats\")
    }
    return total / seats, nil
}
";
        let ctx = extract_file_context("pkg/billing.go", src, &[9]).expect("go context");
        assert_eq!(ctx.language, "go");
        assert!(ctx.imports.iter().any(|i| i.contains("package billing")));
        assert_eq!(ctx.scopes.len(), 1);
        assert!(ctx.scopes[0].numbered_code.contains("if seats <= 0"));
    }

    #[test]
    fn extracts_sql_statement_scope_and_cross_file_definitions() {
        let sql = "\
CREATE TABLE invoices (
    id UUID PRIMARY KEY,
    total BIGINT NOT NULL
);

ALTER TABLE invoices ADD COLUMN tenant_id UUID NOT NULL;
";
        let ctx = extract_file_context("migrations/001.sql", sql, &[6]).expect("sql context");
        assert_eq!(ctx.language, "sql");
        assert_eq!(ctx.scopes.len(), 1);
        assert!(ctx.scopes[0].numbered_code.contains("ALTER TABLE invoices"));

        let diff = "+let x = calculate_discount(plan);\n";
        let syms = extract_referenced_symbols(diff);
        assert!(syms.contains(&"calculate_discount".to_string()));

        let mut repo = HashMap::new();
        repo.insert(
            "src/pricing.rs".to_string(),
            "pub fn calculate_discount(plan: &BillingPlan) -> u64 {\n    plan.rate\n}\n"
                .to_string(),
        );
        let defs = extract_cross_file_definitions(&syms, &repo, &HashSet::new());
        assert_eq!(defs.len(), 1);
        assert_eq!(defs[0].symbol, "calculate_discount");
        assert_eq!(defs[0].path, "src/pricing.rs");

        let paired = detect_paired_tests(
            &["src/billing.ts".to_string()],
            &[
                "src/billing.ts".to_string(),
                "src/billing.test.ts".to_string(),
            ],
        );
        assert_eq!(paired, vec!["src/billing.test.ts".to_string()]);
    }
}

/// Deterministic SQL DDL/DML statement extractor around changed lines.
fn extract_sql_context(
    path: &str,
    redacted_source: &str,
    changed_lines: &[u32],
) -> Option<FileContext> {
    let lines: Vec<&str> = redacted_source.lines().collect();
    if lines.is_empty() {
        return None;
    }

    let mut stmt_ranges: Vec<(u32, u32)> = Vec::new();
    let mut start: Option<u32> = None;
    for (idx, line) in lines.iter().enumerate() {
        let lineno = (idx + 1) as u32;
        let trimmed = line.trim();
        if start.is_none() && !trimmed.is_empty() && !trimmed.starts_with("--") {
            start = Some(lineno);
        }
        if let Some(s) = start {
            if trimmed.ends_with(';') || idx + 1 == lines.len() {
                stmt_ranges.push((s, lineno));
                start = None;
            }
        }
    }

    let mut scopes = Vec::new();
    for (s, e) in stmt_ranges {
        if changed_lines.iter().any(|&cl| cl >= s && cl <= e) {
            let (cs, ce) = clamp_scope_window(s, e, changed_lines, MAX_SCOPE_LINES as u32);
            scopes.push(EnclosingScope {
                start_line: cs,
                end_line: ce,
                kind: "sql_statement".to_string(),
                numbered_code: render_numbered_slice(&lines, cs, ce),
            });
        }
    }

    if scopes.is_empty() {
        return None;
    }

    Some(FileContext {
        path: path.to_string(),
        language: "sql",
        imports: Vec::new(),
        scopes,
    })
}

/// A cross-file symbol signature/definition resolved from another repository file (1-level lookup).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrossFileDefinition {
    pub symbol: String,
    pub path: String,
    pub start_line: u32,
    pub snippet: String,
}

/// Extracts candidate function and PascalCase type/struct/interface identifiers referenced in added diff lines.
pub fn extract_referenced_symbols(diff_text: &str) -> Vec<String> {
    const NOISE: &[&str] = &[
        "if", "for", "while", "match", "switch", "return", "let", "const", "var", "fn", "func",
        "def", "class", "struct", "enum", "trait", "impl", "pub", "async", "await", "new", "try",
        "catch", "Some", "None", "Ok", "Err", "Vec", "String", "Option", "Result", "Box", "Arc",
        "Mutex", "HashMap", "HashSet", "Self", "Error", "Promise", "Array", "Object", "Record",
        "Number", "Boolean", "Date", "JSON", "Math", "console", "println", "format", "assert",
    ];
    let noise: HashSet<&str> = NOISE.iter().copied().collect();
    let mut seen = HashSet::new();
    let mut out = Vec::new();

    for line in diff_text.lines() {
        if !line.starts_with('+') || line.starts_with("+++") {
            continue;
        }
        let code = &line[1..];
        let bytes = code.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
                let start = i;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let ident = &code[start..i];
                let followed_by_paren = code[i..].trim_start().starts_with('(');
                let is_pascal_type = ident.len() >= 4
                    && ident.chars().next().is_some_and(|c| c.is_ascii_uppercase())
                    && ident.chars().any(|c| c.is_ascii_lowercase());
                if ident.len() >= 3
                    && (followed_by_paren || is_pascal_type)
                    && !noise.contains(ident)
                    && seen.insert(ident.to_string())
                {
                    out.push(ident.to_string());
                    if out.len() >= 40 {
                        return out;
                    }
                }
            } else {
                i += 1;
            }
        }
    }
    out
}

/// Resolves 1-level definitions/signatures for referenced symbols across repository files.
pub fn extract_cross_file_definitions(
    symbols: &[String],
    repo_files: &HashMap<String, String>,
    exclude_paths: &HashSet<String>,
) -> Vec<CrossFileDefinition> {
    let mut defs = Vec::new();
    let mut found_symbols = HashSet::new();

    let mut sorted_paths: Vec<&String> = repo_files.keys().collect();
    sorted_paths.sort();

    for sym in symbols {
        if defs.len() >= MAX_CROSS_FILE_DEFS {
            break;
        }
        if found_symbols.contains(sym.as_str()) {
            continue;
        }
        let patterns = [
            format!("fn {sym}("),
            format!("fn {sym}<"),
            format!("struct {sym}"),
            format!("enum {sym}"),
            format!("trait {sym}"),
            format!("type {sym} "),
            format!("interface {sym}"),
            format!("class {sym}"),
            format!("function {sym}("),
            format!("def {sym}("),
            format!("func {sym}("),
            format!("CREATE TABLE {sym}"),
        ];

        'files: for path in &sorted_paths {
            if exclude_paths.contains(path.as_str()) {
                continue;
            }
            let Some(src) = repo_files.get(*path) else {
                continue;
            };
            let lines: Vec<&str> = src.lines().collect();
            for (idx, line) in lines.iter().enumerate() {
                let trimmed = line.trim();
                if patterns.iter().any(|p| trimmed.contains(p.as_str())) {
                    let start = (idx + 1) as u32;
                    let end = (idx + MAX_DEF_SNIPPET_LINES).min(lines.len()) as u32;
                    defs.push(CrossFileDefinition {
                        symbol: sym.clone(),
                        path: (*path).clone(),
                        start_line: start,
                        snippet: render_numbered_slice(&lines, start, end),
                    });
                    found_symbols.insert(sym.as_str());
                    break 'files;
                }
            }
        }
    }
    defs
}

/// Renders cross-file symbol definitions for `<file_context>`.
pub fn render_cross_file_definitions(defs: &[CrossFileDefinition]) -> String {
    if defs.is_empty() {
        return String::new();
    }
    let mut out = String::from("=== Cross-File Referenced Definitions ===\n");
    for def in defs {
        out.push_str(&format!(
            "-- `{}` in {} (line {}) --\n{}",
            def.symbol, def.path, def.start_line, def.snippet
        ));
    }
    out.push('\n');
    out
}

/// Detects paired test files present in `all_pr_paths` for any modified source file.
pub fn detect_paired_tests(reviewed_paths: &[String], all_pr_paths: &[String]) -> Vec<String> {
    let mut matched = Vec::new();
    let mut seen = HashSet::new();

    for src in reviewed_paths {
        let file_name = src.rsplit('/').next().unwrap_or(src);
        let stem = file_name.split('.').next().unwrap_or("");
        if stem.len() < 2 {
            continue;
        }
        let stem_lower = stem.to_ascii_lowercase();
        for candidate in all_pr_paths {
            if candidate == src {
                continue;
            }
            let cand_lower = candidate.to_ascii_lowercase();
            let looks_like_test = cand_lower.contains("test") || cand_lower.contains("spec");
            if looks_like_test && cand_lower.contains(&stem_lower) && seen.insert(candidate.clone())
            {
                matched.push(candidate.clone());
            }
        }
    }
    matched
}
