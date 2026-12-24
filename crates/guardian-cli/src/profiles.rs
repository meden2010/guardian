//! Local provider profile catalog (`~/.guardian/profiles.yml`) for multi-subscription selection
//! (`--use <profile>`) and cross-provider fallback chains.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::Deserialize;

use crate::llm::LlmProviderKind;

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ProfilesFile {
    #[serde(default)]
    pub default_profile: Option<String>,
    #[serde(default)]
    pub profiles: BTreeMap<String, ProviderProfile>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ProviderProfile {
    pub provider: String,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub api_key_env: Option<String>,
    #[serde(default)]
    pub fallback_model: Option<String>,
    #[serde(default)]
    pub secondary_model: Option<String>,
    #[serde(default)]
    pub fallback_profile: Option<String>,
    #[serde(default)]
    pub allow_insecure_http: Option<bool>,
}

impl ProviderProfile {
    pub fn parsed_provider(&self) -> Result<LlmProviderKind> {
        parse_provider_name(&self.provider)
    }
}

pub fn parse_provider_name(raw: &str) -> Result<LlmProviderKind> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "openai" => Ok(LlmProviderKind::Openai),
        "ollama" => Ok(LlmProviderKind::Ollama),
        "nous" => Ok(LlmProviderKind::Nous),
        "xai" | "grok" => Ok(LlmProviderKind::Xai),
        "hermes" => Ok(LlmProviderKind::Hermes),
        "openrouter" => Ok(LlmProviderKind::Openrouter),
        "gemini" => Ok(LlmProviderKind::Gemini),
        "anthropic" | "claude" => Ok(LlmProviderKind::Anthropic),
        "claude-cli" => Ok(LlmProviderKind::ClaudeCli),
        "agy-cli" | "antigravity" => Ok(LlmProviderKind::AgyCli),
        "hermes-cli" => Ok(LlmProviderKind::HermesCli),
        other => bail!(
            "ERR_UNKNOWN_PROVIDER: unsupported provider `{other}` (expected nous, xai, hermes, ollama, openai, openrouter, gemini, anthropic, claude-cli, agy-cli, hermes-cli)"
        ),
    }
}

/// Default profile catalog location (`~/.guardian/profiles.yml`).
pub fn default_profiles_path() -> Option<PathBuf> {
    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())?;
    Some(PathBuf::from(home).join(".guardian").join("profiles.yml"))
}

/// Loads and validates a profiles YAML file. If `explicit_path` is `None` and the default
/// `~/.guardian/profiles.yml` does not exist, returns an empty catalog.
pub fn load_profiles(explicit_path: Option<&Path>) -> Result<ProfilesFile> {
    let path = match explicit_path {
        Some(p) => p.to_path_buf(),
        None => match default_profiles_path() {
            Some(p) if p.is_file() => p,
            _ => return Ok(ProfilesFile::default()),
        },
    };
    let raw = fs::read_to_string(&path)
        .with_context(|| format!("ERR_PROFILES_READ: failed reading `{}`", path.display()))?;
    parse_profiles_yaml(&raw)
}

pub fn parse_profiles_yaml(raw: &str) -> Result<ProfilesFile> {
    let parsed: ProfilesFile =
        serde_yaml::from_str(raw).context("ERR_PROFILES_YAML: invalid profiles YAML")?;
    validate_profiles(&parsed)?;
    Ok(parsed)
}

fn validate_profiles(file: &ProfilesFile) -> Result<()> {
    if let Some(def) = &file.default_profile {
        if !file.profiles.contains_key(def) {
            bail!("ERR_PROFILE_NOT_FOUND: default_profile `{def}` is not defined in `profiles`");
        }
    }
    for (name, prof) in &file.profiles {
        prof.parsed_provider()
            .with_context(|| format!("invalid provider in profile `{name}`"))?;
        // Detect cycles in `fallback_profile` chains.
        let mut seen = HashSet::new();
        seen.insert(name.as_str());
        let mut cur = prof.fallback_profile.as_deref();
        while let Some(next_name) = cur {
            if !seen.insert(next_name) {
                bail!("ERR_PROFILE_CYCLE: cyclic fallback_profile detected at `{next_name}`");
            }
            let Some(next_prof) = file.profiles.get(next_name) else {
                bail!(
                    "ERR_PROFILE_NOT_FOUND: profile `{name}` references unknown fallback_profile `{next_name}`"
                );
            };
            cur = next_prof.fallback_profile.as_deref();
        }
    }
    Ok(())
}

impl ProfilesFile {
    /// Resolves `(profile_name, profile)` using explicit `--use` or `default_profile`.
    pub fn resolve<'a>(
        &'a self,
        requested: Option<&str>,
    ) -> Result<Option<(&'a str, &'a ProviderProfile)>> {
        if let Some(name) = requested.map(str::trim).filter(|s| !s.is_empty()) {
            let Some((k, v)) = self.profiles.get_key_value(name) else {
                let available: Vec<&str> = self.profiles.keys().map(String::as_str).collect();
                bail!(
                    "ERR_PROFILE_NOT_FOUND: profile `{name}` not found (available: [{}])",
                    available.join(", ")
                );
            };
            return Ok(Some((k.as_str(), v)));
        }
        if let Some(def) = self.default_profile.as_deref() {
            if let Some((k, v)) = self.profiles.get_key_value(def) {
                return Ok(Some((k.as_str(), v)));
            }
        }
        Ok(None)
    }

    pub fn get_fallback<'a>(
        &'a self,
        profile: &ProviderProfile,
    ) -> Option<(&'a str, &'a ProviderProfile)> {
        let fb = profile.fallback_profile.as_deref()?;
        self.profiles
            .get_key_value(fb)
            .map(|(k, v)| (k.as_str(), v))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_profiles_and_resolves_default_and_fallback() {
        let yaml = r#"
default_profile: nous
profiles:
  nous:
    provider: nous
    model: qwen/qwen4-35b-a3b
    fallback_profile: ollama
  ollama:
    provider: ollama
    base_url: http://127.0.0.1:11434/v1
    model: qwen2.5-coder:7b
  claude:
    provider: claude-cli
    model: sonnet
"#;
        let parsed = parse_profiles_yaml(yaml).expect("valid profiles");
        let (name, prof) = parsed.resolve(None).expect("resolve").expect("default");
        assert_eq!(name, "nous");
        assert_eq!(prof.parsed_provider().unwrap(), LlmProviderKind::Nous);
        let (fb_name, fb_prof) = parsed.get_fallback(prof).expect("fallback");
        assert_eq!(fb_name, "ollama");
        assert_eq!(fb_prof.parsed_provider().unwrap(), LlmProviderKind::Ollama);

        let (c_name, c_prof) = parsed.resolve(Some("claude")).unwrap().unwrap();
        assert_eq!(c_name, "claude");
        assert_eq!(
            c_prof.parsed_provider().unwrap(),
            LlmProviderKind::ClaudeCli
        );
    }

    #[test]
    fn rejects_cyclic_fallback_profile_and_missing_profile() {
        let cyclic = r#"
profiles:
  a:
    provider: nous
    fallback_profile: b
  b:
    provider: ollama
    fallback_profile: a
"#;
        let err = parse_profiles_yaml(cyclic).unwrap_err().to_string();
        assert!(err.contains("ERR_PROFILE_CYCLE"));

        let missing = r#"
profiles:
  a:
    provider: nous
"#;
        let parsed = parse_profiles_yaml(missing).unwrap();
        let err = parsed.resolve(Some("nope")).unwrap_err().to_string();
        assert!(err.contains("ERR_PROFILE_NOT_FOUND"));
    }
}
