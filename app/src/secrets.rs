//! Host-side API key vault (`MIT OR Apache-2.0`).
//!
//! Pure-safe-Rust (`unsafe_code = "forbid"`). Keeps API keys strictly outside
//! `.oas.json` presets and plugin configurations:
//! - Checks process environment variables first (`OAS_*_API_KEY`).
//! - Persists user-entered keys via Windows DPAPI (`CurrentUser` scope) in
//!   `%LOCALAPPDATA%\OpenAvatarStudio\secrets\<provider>.dpapi` with sensitive
//!   values passed via stdin/env (never command-line arguments).
//! - Falls back cleanly to session-only memory on non-Windows hosts or if DPAPI
//!   is unavailable.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SecretProvider {
    OpenAi,
    Gemini,
    Anthropic,
    Custom,
}

impl SecretProvider {
    pub const ALL: [SecretProvider; 4] = [
        SecretProvider::OpenAi,
        SecretProvider::Gemini,
        SecretProvider::Anthropic,
        SecretProvider::Custom,
    ];

    pub fn env_var_name(self) -> &'static str {
        match self {
            SecretProvider::OpenAi => "OAS_OPENAI_API_KEY",
            SecretProvider::Gemini => "OAS_GEMINI_API_KEY",
            SecretProvider::Anthropic => "OAS_ANTHROPIC_API_KEY",
            SecretProvider::Custom => "OAS_CUSTOM_API_KEY",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            SecretProvider::OpenAi => "OpenAI",
            SecretProvider::Gemini => "Google Gemini",
            SecretProvider::Anthropic => "Anthropic",
            SecretProvider::Custom => "Custom OpenAI-Compatible",
        }
    }

    fn file_stem(self) -> &'static str {
        match self {
            SecretProvider::OpenAi => "openai",
            SecretProvider::Gemini => "gemini",
            SecretProvider::Anthropic => "anthropic",
            SecretProvider::Custom => "custom",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SecretSource {
    EnvVar,
    WindowsDpapi,
    SessionMemory,
    Missing,
}

impl SecretSource {
    pub fn label(self) -> &'static str {
        match self {
            SecretSource::EnvVar => "Env Var",
            SecretSource::WindowsDpapi => "Windows DPAPI",
            SecretSource::SessionMemory => "Session Only",
            SecretSource::Missing => "Not Set",
        }
    }
}

/// Wrapper whose `Debug` impl redacts secret material so it never leaks to logs.
#[derive(Clone, PartialEq, Eq)]
pub struct SecretString(String);

impl SecretString {
    pub fn new(value: String) -> Self {
        Self(value)
    }

    pub fn expose(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Debug for SecretString {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("[REDACTED]")
    }
}

#[derive(Default)]
pub struct SecretVault {
    secrets_dir: Option<PathBuf>,
    stored: HashMap<SecretProvider, (SecretString, SecretSource)>,
}

impl SecretVault {
    #[cfg(test)]
    pub fn in_memory() -> Self {
        Self::default()
    }

    pub fn default_secrets_dir() -> Option<PathBuf> {
        std::env::var_os("LOCALAPPDATA")
            .map(|p| PathBuf::from(p).join("OpenAvatarStudio").join("secrets"))
    }

    pub fn load_default() -> Self {
        let dir = Self::default_secrets_dir();
        let mut vault = Self {
            secrets_dir: dir.clone(),
            stored: HashMap::new(),
        };
        if let Some(d) = dir
            && d.is_dir()
        {
            for p in SecretProvider::ALL {
                let path = d.join(format!("{}.dpapi", p.file_stem()));
                if path.is_file()
                    && let Ok(raw) = std::fs::read_to_string(&path)
                    && let Ok(plain) = dpapi_unprotect(raw.trim())
                    && !plain.is_empty()
                {
                    vault
                        .stored
                        .insert(p, (SecretString::new(plain), SecretSource::WindowsDpapi));
                }
            }
        }
        vault
    }

    pub fn source(&self, provider: SecretProvider) -> SecretSource {
        if let Ok(v) = std::env::var(provider.env_var_name())
            && !v.trim().is_empty()
        {
            return SecretSource::EnvVar;
        }
        self.stored
            .get(&provider)
            .map(|(_, s)| *s)
            .unwrap_or(SecretSource::Missing)
    }

    pub fn get(&self, provider: SecretProvider) -> Option<String> {
        if let Ok(v) = std::env::var(provider.env_var_name()) {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
        self.stored
            .get(&provider)
            .map(|(s, _)| s.expose().to_string())
    }

    pub fn set(&mut self, provider: SecretProvider, raw_key: &str) -> Result<SecretSource, String> {
        let key = raw_key.trim();
        if key.is_empty() {
            return Err("API key must not be empty".to_string());
        }
        if key.len() > 2048 || key.chars().any(|c| c.is_control()) {
            return Err("API key contains invalid characters or exceeds length limit".to_string());
        }
        let mut persisted = SecretSource::SessionMemory;
        if let Some(dir) = &self.secrets_dir
            && std::fs::create_dir_all(dir).is_ok()
            && let Ok(blob) = dpapi_protect(key)
        {
            let path = dir.join(format!("{}.dpapi", provider.file_stem()));
            if std::fs::write(&path, blob).is_ok() {
                persisted = SecretSource::WindowsDpapi;
            }
        }
        self.stored
            .insert(provider, (SecretString::new(key.to_string()), persisted));
        Ok(persisted)
    }

    pub fn clear(&mut self, provider: SecretProvider) -> Result<(), String> {
        self.stored.remove(&provider);
        if let Some(dir) = &self.secrets_dir {
            let path = dir.join(format!("{}.dpapi", provider.file_stem()));
            if path.exists() {
                std::fs::remove_file(&path)
                    .map_err(|e| format!("failed removing stored key '{}': {e}", path.display()))?;
            }
        }
        Ok(())
    }
}

/// Recursive audit helper verifying that JSON payloads (such as `.oas.json`
/// presets) contain no API key fields or recognizable key prefixes.
pub fn json_contains_secret_field(val: &serde_json::Value) -> bool {
    match val {
        serde_json::Value::Object(map) => {
            for (k, v) in map {
                let lower = k.to_ascii_lowercase();
                if matches!(
                    lower.as_str(),
                    "api_key"
                        | "apikey"
                        | "secret_key"
                        | "bearer_token"
                        | "access_token"
                        | "authorization"
                        | "openai_api_key"
                        | "gemini_api_key"
                        | "anthropic_api_key"
                ) {
                    return true;
                }
                if json_contains_secret_field(v) {
                    return true;
                }
            }
            false
        }
        serde_json::Value::Array(items) => items.iter().any(json_contains_secret_field),
        serde_json::Value::String(s) => {
            let t = s.trim();
            (t.starts_with("sk-") && t.len() >= 16)
                || (t.starts_with("AIza") && t.len() >= 20)
                || (t.starts_with("sk-ant-") && t.len() >= 20)
        }
        _ => false,
    }
}

#[cfg(target_os = "windows")]
fn dpapi_protect(plain: &str) -> Result<String, String> {
    use std::io::Write;
    use std::os::windows::process::CommandExt as _;
    use std::process::{Command, Stdio};

    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let script = r#"
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Security
$plain = [Console]::In.ReadToEnd()
$bytes = [System.Text.Encoding]::UTF8.GetBytes($plain)
$enc = [System.Security.Cryptography.ProtectedData]::Protect($bytes, $null, [System.Security.Cryptography.DataProtectionScope]::CurrentUser)
[Console]::Out.Write([Convert]::ToBase64String($enc))
"#;
    let mut child = Command::new("powershell.exe")
        .args(["-NoProfile", "-NonInteractive", "-Command", script])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .creation_flags(CREATE_NO_WINDOW)
        .spawn()
        .map_err(|e| format!("DPAPI protect spawn failed: {e}"))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(plain.as_bytes())
            .map_err(|e| format!("DPAPI protect stdin failed: {e}"))?;
    }
    let out = child
        .wait_with_output()
        .map_err(|e| format!("DPAPI protect wait failed: {e}"))?;
    if !out.status.success() {
        return Err("DPAPI protect command failed".to_string());
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

#[cfg(target_os = "windows")]
fn dpapi_unprotect(b64: &str) -> Result<String, String> {
    use std::io::Write;
    use std::os::windows::process::CommandExt as _;
    use std::process::{Command, Stdio};

    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let script = r#"
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Security
$b64 = [Console]::In.ReadToEnd().Trim()
$enc = [Convert]::FromBase64String($b64)
$bytes = [System.Security.Cryptography.ProtectedData]::Unprotect($enc, $null, [System.Security.Cryptography.DataProtectionScope]::CurrentUser)
[Console]::Out.Write([System.Text.Encoding]::UTF8.GetString($bytes))
"#;
    let mut child = Command::new("powershell.exe")
        .args(["-NoProfile", "-NonInteractive", "-Command", script])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .creation_flags(CREATE_NO_WINDOW)
        .spawn()
        .map_err(|e| format!("DPAPI unprotect spawn failed: {e}"))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(b64.as_bytes())
            .map_err(|e| format!("DPAPI unprotect stdin failed: {e}"))?;
    }
    let out = child
        .wait_with_output()
        .map_err(|e| format!("DPAPI unprotect wait failed: {e}"))?;
    if !out.status.success() {
        return Err("DPAPI unprotect command failed".to_string());
    }
    Ok(String::from_utf8_lossy(&out.stdout).to_string())
}

#[cfg(not(target_os = "windows"))]
fn dpapi_protect(_plain: &str) -> Result<String, String> {
    Err("DPAPI unavailable on non-Windows hosts".to_string())
}

#[cfg(not(target_os = "windows"))]
fn dpapi_unprotect(_b64: &str) -> Result<String, String> {
    Err("DPAPI unavailable on non-Windows hosts".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secret_string_redacts_debug_output() {
        let s = SecretString::new("sk-super-secret-value-123456".to_string());
        assert_eq!(format!("{s:?}"), "[REDACTED]");
        assert_eq!(s.expose(), "sk-super-secret-value-123456");
    }

    #[test]
    fn in_memory_vault_sets_gets_and_clears() {
        let mut vault = SecretVault::in_memory();
        let src = vault.set(SecretProvider::OpenAi, "  test-token-value  ").unwrap();
        assert_eq!(src, SecretSource::SessionMemory);
        // Env var takes precedence if set, so only assert fallback when unset.
        if std::env::var(SecretProvider::OpenAi.env_var_name()).is_err() {
            assert_eq!(vault.source(SecretProvider::OpenAi), SecretSource::SessionMemory);
            assert_eq!(vault.get(SecretProvider::OpenAi).as_deref(), Some("test-token-value"));
        }
        assert!(vault.set(SecretProvider::OpenAi, "   ").is_err());
        assert!(vault.set(SecretProvider::OpenAi, "bad\nkey").is_err());
        vault.clear(SecretProvider::OpenAi).unwrap();
        if std::env::var(SecretProvider::OpenAi.env_var_name()).is_err() {
            assert_eq!(vault.source(SecretProvider::OpenAi), SecretSource::Missing);
            assert!(vault.get(SecretProvider::OpenAi).is_none());
        }
    }

    #[test]
    fn detects_secret_fields_and_confirms_clean_preset() {
        assert!(json_contains_secret_field(&serde_json::json!({"api_key": "abc"})));
        assert!(json_contains_secret_field(&serde_json::json!({"nested": {"note": "sk-1234567890abcdef"}})));
        assert!(json_contains_secret_field(&serde_json::json!({"k": "AIzaSyD12345678901234567890"})));
        assert!(!json_contains_secret_field(&serde_json::json!({"name": "Starter Avatar", "gain": 1.2})));

        let default_json = crate::model::AvatarPreset::default()
            .to_canonical_json_string()
            .unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&default_json).unwrap();
        assert!(!json_contains_secret_field(&parsed));
    }
}
