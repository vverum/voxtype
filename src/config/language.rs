//! Language configuration.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Language tokens accepted by the Cohere Transcribe checkpoint.
pub const COHERE_LANGUAGES: &[&str] = &[
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
];

/// Language configuration supporting single language or array of allowed languages
///
/// Supports three modes:
/// - Single language: `language = "en"` - use this specific language
/// - Auto-detect: `language = "auto"` - let Whisper detect from all languages
/// - Constrained auto-detect: `language = ["en", "fr"]` - detect from allowed set
#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(untagged)]
pub enum LanguageConfig {
    /// Single language code (e.g., "en", "fr", "auto")
    Single(String),
    /// Array of allowed language codes for constrained auto-detection
    Multiple(Vec<String>),
}

impl Default for LanguageConfig {
    fn default() -> Self {
        LanguageConfig::Single("en".to_string())
    }
}

impl LanguageConfig {
    /// Convert to a vector of language codes
    pub fn as_vec(&self) -> Vec<String> {
        match self {
            LanguageConfig::Single(s) => vec![s.clone()],
            LanguageConfig::Multiple(v) => v.clone(),
        }
    }

    /// Check if this is the "auto" setting (unconstrained auto-detection)
    pub fn is_auto(&self) -> bool {
        matches!(self, LanguageConfig::Single(s) if s == "auto")
    }

    /// Check if multiple languages are configured (constrained auto-detection)
    pub fn is_multiple(&self) -> bool {
        matches!(self, LanguageConfig::Multiple(v) if v.len() > 1)
    }

    /// Get the first/primary language (used for fallback or single-language mode)
    pub fn primary(&self) -> &str {
        match self {
            LanguageConfig::Single(s) => s,
            LanguageConfig::Multiple(v) => v.first().map(|s| s.as_str()).unwrap_or("en"),
        }
    }

    /// Parse from a comma-separated string (used for CLI argument passing)
    ///
    /// Examples:
    /// - "en" -> Single("en")
    /// - "auto" -> Single("auto")
    /// - "en,fr,de" -> Multiple(["en", "fr", "de"])
    pub fn from_comma_separated(s: &str) -> Self {
        let parts: Vec<String> = s.split(',').map(|p| p.trim().to_string()).collect();
        if parts.len() == 1 {
            LanguageConfig::Single(parts.into_iter().next().unwrap())
        } else {
            LanguageConfig::Multiple(parts)
        }
    }
}

pub fn parse_language_weights(s: &str) -> Result<BTreeMap<String, f32>, String> {
    let mut weights = BTreeMap::new();
    for pair in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let (lang, weight) = pair
            .split_once('=')
            .ok_or_else(|| format!("expected LANG=WEIGHT, got {pair:?}"))?;
        let lang = lang.trim();
        if lang.is_empty() {
            return Err(format!("missing language code in {pair:?}"));
        }
        let weight: f32 = weight
            .trim()
            .parse()
            .map_err(|_| format!("weight for {lang:?} is not a number: {:?}", weight.trim()))?;
        if !weight.is_finite() || weight < 0.0 {
            return Err(format!(
                "weight for {lang:?} must be zero or positive, got {weight}"
            ));
        }
        weights.insert(lang.to_string(), weight);
    }
    Ok(weights)
}

pub fn format_language_weights(weights: &BTreeMap<String, f32>) -> String {
    weights
        .iter()
        .map(|(lang, weight)| format!("{lang}={weight}"))
        .collect::<Vec<_>>()
        .join(",")
}

pub fn language_weight(weights: &BTreeMap<String, f32>, lang: &str) -> f32 {
    match weights.get(lang) {
        Some(w) if w.is_finite() && *w >= 0.0 => *w,
        _ => 1.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::WhisperConfig;
    use serde::Deserialize;

    #[test]
    fn test_language_config_single() {
        let toml_str = r#"
            [whisper]
            model = "base.en"
            language = "fr"
        "#;

        #[derive(Deserialize)]
        struct TestConfig {
            whisper: WhisperConfig,
        }

        let config: TestConfig = toml::from_str(toml_str).unwrap();
        assert_eq!(
            config.whisper.language,
            LanguageConfig::Single("fr".to_string())
        );
        assert!(!config.whisper.language.is_auto());
        assert!(!config.whisper.language.is_multiple());
        assert_eq!(config.whisper.language.primary(), "fr");
        assert_eq!(config.whisper.language.as_vec(), vec!["fr"]);
    }

    #[test]
    fn test_language_config_auto() {
        let toml_str = r#"
            [whisper]
            model = "large-v3"
            language = "auto"
        "#;

        #[derive(Deserialize)]
        struct TestConfig {
            whisper: WhisperConfig,
        }

        let config: TestConfig = toml::from_str(toml_str).unwrap();
        assert_eq!(
            config.whisper.language,
            LanguageConfig::Single("auto".to_string())
        );
        assert!(config.whisper.language.is_auto());
        assert!(!config.whisper.language.is_multiple());
        assert_eq!(config.whisper.language.primary(), "auto");
    }

    #[test]
    fn test_language_config_array() {
        let toml_str = r#"
            [whisper]
            model = "large-v3-turbo"
            language = ["en", "fr", "de"]
        "#;

        #[derive(Deserialize)]
        struct TestConfig {
            whisper: WhisperConfig,
        }

        let config: TestConfig = toml::from_str(toml_str).unwrap();
        assert_eq!(
            config.whisper.language,
            LanguageConfig::Multiple(vec!["en".to_string(), "fr".to_string(), "de".to_string()])
        );
        assert!(!config.whisper.language.is_auto());
        assert!(config.whisper.language.is_multiple());
        assert_eq!(config.whisper.language.primary(), "en");
        assert_eq!(config.whisper.language.as_vec(), vec!["en", "fr", "de"]);
    }

    #[test]
    fn test_language_config_single_element_array() {
        // A single-element array should not be considered "multiple"
        let toml_str = r#"
            [whisper]
            model = "base.en"
            language = ["en"]
        "#;

        #[derive(Deserialize)]
        struct TestConfig {
            whisper: WhisperConfig,
        }

        let config: TestConfig = toml::from_str(toml_str).unwrap();
        assert!(!config.whisper.language.is_multiple());
        assert_eq!(config.whisper.language.primary(), "en");
    }

    #[test]
    fn test_language_config_default() {
        // Default should be "en"
        let config = LanguageConfig::default();
        assert_eq!(config, LanguageConfig::Single("en".to_string()));
        assert!(!config.is_auto());
        assert!(!config.is_multiple());
        assert_eq!(config.primary(), "en");
    }

    #[test]
    fn language_weights_parse_from_toml() {
        let toml_str = r#"
            [whisper]
            model = "base"
            language = ["en", "ru"]
            language_weights = { en = 1.0, ru = 0.4 }
        "#;

        #[derive(Deserialize)]
        struct TestConfig {
            whisper: WhisperConfig,
        }

        let config: TestConfig = toml::from_str(toml_str).unwrap();
        assert_eq!(config.whisper.language_weights.get("ru"), Some(&0.4));
        assert_eq!(config.whisper.language_weights.get("en"), Some(&1.0));
    }

    #[test]
    fn language_weights_default_to_empty() {
        assert!(WhisperConfig::default().language_weights.is_empty());
    }

    #[test]
    fn language_weights_parse_and_format_round_trip() {
        let weights = parse_language_weights(" en=1 , ru = 0.5,").unwrap();
        assert_eq!(weights.get("en"), Some(&1.0));
        assert_eq!(weights.get("ru"), Some(&0.5));
        assert_eq!(format_language_weights(&weights), "en=1,ru=0.5");
        assert_eq!(
            parse_language_weights(&format_language_weights(&weights)).unwrap(),
            weights
        );
        assert!(parse_language_weights("").unwrap().is_empty());
    }

    #[test]
    fn language_weights_reject_malformed_input() {
        assert!(parse_language_weights("en").is_err());
        assert!(parse_language_weights("=1").is_err());
        assert!(parse_language_weights("en=x").is_err());
        assert!(parse_language_weights("en=-1").is_err());
        assert!(parse_language_weights("en=inf").is_err());
    }

    #[test]
    fn language_weight_defaults_to_one() {
        let mut weights = BTreeMap::new();
        weights.insert("ru".to_string(), 0.25);
        weights.insert("de".to_string(), -2.0);
        assert_eq!(language_weight(&weights, "ru"), 0.25);
        assert_eq!(language_weight(&weights, "en"), 1.0);
        assert_eq!(language_weight(&weights, "de"), 1.0);
    }
}
