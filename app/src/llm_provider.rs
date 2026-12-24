//! Unified SSE streaming LLM provider router & sentence chunker (`MIT OR Apache-2.0`).
//!
//! Pure-safe-Rust (`unsafe_code = "forbid"`), zero `tokio`: runs blocking `ureq`
//! HTTP/TLS SSE streams on dedicated worker threads with cooperative atomic
//! barge-in cancellation (`turn_generation`).

use crate::secrets::SecretProvider;
use crate::vision::ImageAttachment;
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::Sender;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum LlmProviderKind {
    #[default]
    LlamaServerLocal,
    Ollama,
    LmStudio,
    OpenAiCompat,
    GeminiNative,
    AnthropicNative,
    OpenAiNative,
}

impl LlmProviderKind {
    pub const ALL: [LlmProviderKind; 7] = [
        LlmProviderKind::LlamaServerLocal,
        LlmProviderKind::Ollama,
        LlmProviderKind::LmStudio,
        LlmProviderKind::OpenAiCompat,
        LlmProviderKind::GeminiNative,
        LlmProviderKind::AnthropicNative,
        LlmProviderKind::OpenAiNative,
    ];

    pub fn label(self) -> &'static str {
        match self {
            LlmProviderKind::LlamaServerLocal => "Local llama.cpp (Default)",
            LlmProviderKind::Ollama => "Ollama (Local)",
            LlmProviderKind::LmStudio => "LM Studio (Local)",
            LlmProviderKind::OpenAiCompat => "OpenAI-Compatible (Custom)",
            LlmProviderKind::GeminiNative => "Google Gemini",
            LlmProviderKind::AnthropicNative => "Anthropic Claude",
            LlmProviderKind::OpenAiNative => "OpenAI",
        }
    }

    pub fn default_base_url(self) -> &'static str {
        match self {
            LlmProviderKind::LlamaServerLocal => "http://127.0.0.1:8080/v1",
            LlmProviderKind::Ollama => "http://127.0.0.1:11434/v1",
            LlmProviderKind::LmStudio => "http://127.0.0.1:1234/v1",
            LlmProviderKind::OpenAiCompat => "http://127.0.0.1:8000/v1",
            LlmProviderKind::GeminiNative => "https://generativelanguage.googleapis.com",
            LlmProviderKind::AnthropicNative => "https://api.anthropic.com",
            LlmProviderKind::OpenAiNative => "https://api.openai.com/v1",
        }
    }

    pub fn default_model(self) -> &'static str {
        match self {
            LlmProviderKind::LlamaServerLocal => "local",
            LlmProviderKind::Ollama => "qwen2.5:3b",
            LlmProviderKind::LmStudio => "local-model",
            LlmProviderKind::OpenAiCompat => "default",
            LlmProviderKind::GeminiNative => "gemini-2.5-flash",
            LlmProviderKind::AnthropicNative => "claude-sonnet-4-20250514",
            LlmProviderKind::OpenAiNative => "gpt-4o-mini",
        }
    }

    pub fn secret_provider(self) -> Option<SecretProvider> {
        match self {
            LlmProviderKind::LlamaServerLocal | LlmProviderKind::Ollama | LlmProviderKind::LmStudio => None,
            LlmProviderKind::OpenAiCompat => Some(SecretProvider::Custom),
            LlmProviderKind::GeminiNative => Some(SecretProvider::Gemini),
            LlmProviderKind::AnthropicNative => Some(SecretProvider::Anthropic),
            LlmProviderKind::OpenAiNative => Some(SecretProvider::OpenAi),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatRole {
    System,
    User,
    Assistant,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<ImageAttachment>,
}

impl ChatMessage {
    pub fn text(role: ChatRole, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
            images: Vec::new(),
        }
    }
}

pub fn format_openai_message_json(m: &ChatMessage) -> serde_json::Value {
    if m.images.is_empty() {
        return serde_json::json!({ "role": m.role, "content": m.content });
    }
    let mut parts = vec![serde_json::json!({ "type": "text", "text": m.content })];
    for img in &m.images {
        parts.push(serde_json::json!({
            "type": "image_url",
            "image_url": { "url": img.data_uri() }
        }));
    }
    serde_json::json!({ "role": m.role, "content": parts })
}

pub fn format_anthropic_message_json(m: &ChatMessage) -> serde_json::Value {
    if m.images.is_empty() {
        return serde_json::json!({ "role": m.role, "content": m.content });
    }
    let mut parts: Vec<serde_json::Value> = m
        .images
        .iter()
        .map(|img| {
            serde_json::json!({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": img.mime_type,
                    "data": img.base64_data,
                }
            })
        })
        .collect();
    parts.push(serde_json::json!({ "type": "text", "text": m.content }));
    serde_json::json!({ "role": m.role, "content": parts })
}

pub fn format_gemini_content_json(m: &ChatMessage) -> serde_json::Value {
    let role = if m.role == ChatRole::Assistant {
        "model"
    } else {
        "user"
    };
    let mut parts = vec![serde_json::json!({ "text": m.content })];
    for img in &m.images {
        parts.push(serde_json::json!({
            "inlineData": {
                "mimeType": img.mime_type,
                "data": img.base64_data,
            }
        }));
    }
    serde_json::json!({ "role": role, "parts": parts })
}

#[derive(Debug, Clone, Default)]
pub struct LlmTelemetry {
    pub ttft_ms: u64,
    pub total_ms: u64,
    pub tokens_out: u32,
    pub tok_per_sec: f32,
    pub provider_label: String,
}

#[derive(Debug, Clone)]
pub struct LlmRequest {
    pub provider: LlmProviderKind,
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub messages: Vec<ChatMessage>,
    pub temperature: f32,
    pub max_tokens: u32,
    pub turn_generation: u64,
}

#[derive(Debug, Clone)]
pub enum LlmStreamEvent {
    Token { generation: u64, text: String },
    Done { generation: u64, telemetry: LlmTelemetry },
    Error { generation: u64, message: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SseParseResult {
    Delta(String),
    Done,
    Ignore,
}

pub fn parse_openai_sse_line(line: &str) -> SseParseResult {
    let trimmed = line.trim();
    let Some(data) = trimmed.strip_prefix("data:") else {
        return SseParseResult::Ignore;
    };
    let payload = data.trim();
    if payload.is_empty() {
        return SseParseResult::Ignore;
    }
    if payload == "[DONE]" {
        return SseParseResult::Done;
    }
    let Ok(val) = serde_json::from_str::<serde_json::Value>(payload) else {
        return SseParseResult::Ignore;
    };
    if let Some(text) = val
        .pointer("/choices/0/delta/content")
        .and_then(|v| v.as_str())
        && !text.is_empty()
    {
        return SseParseResult::Delta(text.to_string());
    }
    SseParseResult::Ignore
}

pub fn parse_anthropic_sse_line(line: &str) -> SseParseResult {
    let trimmed = line.trim();
    let Some(data) = trimmed.strip_prefix("data:") else {
        return SseParseResult::Ignore;
    };
    let payload = data.trim();
    if payload.is_empty() {
        return SseParseResult::Ignore;
    }
    let Ok(val) = serde_json::from_str::<serde_json::Value>(payload) else {
        return SseParseResult::Ignore;
    };
    match val.get("type").and_then(|v| v.as_str()) {
        Some("message_stop") => SseParseResult::Done,
        Some("content_block_delta") => {
            if let Some(text) = val.pointer("/delta/text").and_then(|v| v.as_str())
                && !text.is_empty()
            {
                return SseParseResult::Delta(text.to_string());
            }
            SseParseResult::Ignore
        }
        _ => SseParseResult::Ignore,
    }
}

pub fn parse_gemini_sse_line(line: &str) -> SseParseResult {
    let trimmed = line.trim();
    let Some(data) = trimmed.strip_prefix("data:") else {
        return SseParseResult::Ignore;
    };
    let payload = data.trim();
    if payload.is_empty() {
        return SseParseResult::Ignore;
    }
    let Ok(val) = serde_json::from_str::<serde_json::Value>(payload) else {
        return SseParseResult::Ignore;
    };
    if let Some(text) = val
        .pointer("/candidates/0/content/parts/0/text")
        .and_then(|v| v.as_str())
        && !text.is_empty()
    {
        return SseParseResult::Delta(text.to_string());
    }
    SseParseResult::Ignore
}

/// Incremental sentence/clause chunker so gapless TTS begins speaking on the
/// first clause while subsequent LLM tokens continue streaming.
#[derive(Debug, Default)]
pub struct StreamingSentenceChunker {
    buf: String,
}

impl StreamingSentenceChunker {
    pub fn push(&mut self, token: &str) -> Vec<String> {
        self.buf.push_str(token);
        let mut emitted = Vec::new();
        while let Some(cut_byte) = Self::find_split_byte(&self.buf) {
            let head = self.buf[..cut_byte].trim().to_string();
            let rest = self.buf[cut_byte..].trim_start().to_string();
            self.buf = rest;
            if !head.is_empty() {
                emitted.push(head);
            }
        }
        emitted
    }

    pub fn flush(&mut self) -> Option<String> {
        let trimmed = self.buf.trim().to_string();
        self.buf.clear();
        (!trimmed.is_empty()).then_some(trimmed)
    }

    pub fn clear(&mut self) {
        self.buf.clear();
    }

    fn find_split_byte(s: &str) -> Option<usize> {
        let chars: Vec<(usize, char)> = s.char_indices().collect();
        for (i, &(idx, ch)) in chars.iter().enumerate() {
            let next_idx = idx + ch.len_utf8();
            if ch == '\n' && idx >= 12 {
                return Some(next_idx);
            }
            if matches!(ch, '!' | '?') && next_idx >= 12 {
                return Some(next_idx);
            }
            if ch == '.' && next_idx >= 12 {
                let prev = i.checked_sub(1).map(|p| chars[p].1);
                let next = chars.get(i + 1).map(|p| p.1);
                // Avoid splitting numbers like "0.3" or mid-ellipsis/abbreviations like "Dr."
                let is_decimal =
                    prev.is_some_and(|c| c.is_ascii_digit()) && next.is_some_and(|c| c.is_ascii_digit());
                let is_abbr = Self::ends_with_common_abbr(&s[..next_idx]);
                if !is_decimal && !is_abbr && next.is_none_or(|c| c.is_whitespace()) {
                    return Some(next_idx);
                }
            }
            if matches!(ch, ';' | ',')
                && next_idx >= 64
                && chars.get(i + 1).is_some_and(|p| p.1.is_whitespace())
            {
                return Some(next_idx);
            }
        }
        None
    }

    fn ends_with_common_abbr(prefix: &str) -> bool {
        let lower = prefix.to_ascii_lowercase();
        ["dr.", "mr.", "mrs.", "ms.", "prof.", "st.", "e.g.", "i.e.", "vs."]
            .iter()
            .any(|abbr| lower.ends_with(abbr))
    }
}

pub fn spawn_llm_stream(
    req: LlmRequest,
    active_generation: Arc<AtomicU64>,
    tx: Sender<LlmStreamEvent>,
) {
    std::thread::spawn(move || {
        let turn_gen = req.turn_generation;
        if let Err(err) = run_llm_stream(&req, &active_generation, &tx)
            && active_generation.load(Ordering::Acquire) == turn_gen
        {
            let _ = tx.send(LlmStreamEvent::Error {
                generation: turn_gen,
                message: err,
            });
        }
    });
}

fn run_llm_stream(
    req: &LlmRequest,
    active_generation: &AtomicU64,
    tx: &Sender<LlmStreamEvent>,
) -> Result<(), String> {
    let turn_gen = req.turn_generation;
    let started = Instant::now();
    let base = req.base_url.trim_end_matches('/');

    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(180)))
        .build()
        .new_agent();

    let (response, parser): (ureq::http::Response<ureq::Body>, fn(&str) -> SseParseResult) =
        match req.provider {
            LlmProviderKind::AnthropicNative => {
                let api_key = req
                    .api_key
                    .as_deref()
                    .ok_or_else(|| "Anthropic API key missing (set OAS_ANTHROPIC_API_KEY or save in Tab 7)".to_string())?;
                let mut system_parts = Vec::new();
                let mut msgs = Vec::new();
                for m in &req.messages {
                    if m.role == ChatRole::System {
                        system_parts.push(m.content.as_str());
                    } else {
                        msgs.push(format_anthropic_message_json(m));
                    }
                }
                let mut body = serde_json::json!({
                    "model": req.model,
                    "max_tokens": req.max_tokens.clamp(64, 8192),
                    "temperature": req.temperature.clamp(0.0, 2.0),
                    "stream": true,
                    "messages": msgs,
                });
                if !system_parts.is_empty() {
                    body["system"] = serde_json::json!(system_parts.join("\n\n"));
                }
                let resp = agent
                    .post(&format!("{base}/v1/messages"))
                    .header("x-api-key", api_key)
                    .header("anthropic-version", "2023-06-01")
                    .send_json(body)
                    .map_err(|e| format!("Anthropic request failed: {e}"))?;
                (resp, parse_anthropic_sse_line)
            }
            LlmProviderKind::GeminiNative => {
                let api_key = req
                    .api_key
                    .as_deref()
                    .ok_or_else(|| "Gemini API key missing (set OAS_GEMINI_API_KEY or save in Tab 7)".to_string())?;
                let mut system_parts = Vec::new();
                let mut contents = Vec::new();
                for m in &req.messages {
                    if m.role == ChatRole::System {
                        system_parts.push(m.content.as_str());
                    } else {
                        contents.push(format_gemini_content_json(m));
                    }
                }
                let mut body = serde_json::json!({
                    "contents": contents,
                    "generationConfig": {
                        "temperature": req.temperature.clamp(0.0, 2.0),
                        "maxOutputTokens": req.max_tokens.clamp(64, 8192),
                    }
                });
                if !system_parts.is_empty() {
                    body["systemInstruction"] = serde_json::json!({
                        "parts": [{ "text": system_parts.join("\n\n") }]
                    });
                }
                let url = format!("{base}/v1beta/models/{}:streamGenerateContent?alt=sse", req.model);
                let resp = agent
                    .post(&url)
                    .header("x-goog-api-key", api_key)
                    .send_json(body)
                    .map_err(|e| format!("Gemini request failed: {e}"))?;
                (resp, parse_gemini_sse_line)
            }
            _ => {
                let url = format!("{base}/chat/completions");
                let formatted_msgs: Vec<serde_json::Value> =
                    req.messages.iter().map(format_openai_message_json).collect();
                let body = serde_json::json!({
                    "model": req.model,
                    "messages": formatted_msgs,
                    "temperature": req.temperature.clamp(0.0, 2.0),
                    "max_tokens": req.max_tokens.clamp(64, 8192),
                    "stream": true,
                });
                let mut builder = agent.post(&url);
                if let Some(key) = req.api_key.as_deref()
                    && !key.trim().is_empty()
                {
                    builder = builder.header("Authorization", &format!("Bearer {}", key.trim()));
                }
                let resp = builder
                    .send_json(body)
                    .map_err(|e| format!("{} request failed: {e}", req.provider.label()))?;
                (resp, parse_openai_sse_line)
            }
        };

    let reader = BufReader::new(response.into_body().into_reader());
    let mut first_token_ms: Option<u64> = None;
    let mut tokens_out: u32 = 0;

    for line_res in reader.lines() {
        if active_generation.load(Ordering::Acquire) != turn_gen {
            return Ok(());
        }
        let line = line_res.map_err(|e| format!("SSE read error: {e}"))?;
        match parser(&line) {
            SseParseResult::Delta(text) => {
                if first_token_ms.is_none() {
                    first_token_ms = Some(started.elapsed().as_millis() as u64);
                }
                tokens_out = tokens_out.saturating_add(1);
                if tx
                    .send(LlmStreamEvent::Token {
                        generation: turn_gen,
                        text,
                    })
                    .is_err()
                {
                    return Ok(());
                }
            }
            SseParseResult::Done => break,
            SseParseResult::Ignore => {}
        }
    }

    if active_generation.load(Ordering::Acquire) == turn_gen {
        let total_ms = started.elapsed().as_millis() as u64;
        let decode_ms = total_ms.saturating_sub(first_token_ms.unwrap_or(0)).max(1);
        let tok_per_sec = (tokens_out as f32) / (decode_ms as f32 / 1000.0);
        let _ = tx.send(LlmStreamEvent::Done {
            generation: turn_gen,
            telemetry: LlmTelemetry {
                ttft_ms: first_token_ms.unwrap_or(total_ms),
                total_ms,
                tokens_out,
                tok_per_sec,
                provider_label: req.provider.label().to_string(),
            },
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_openai_anthropic_and_gemini_sse_lines() {
        assert_eq!(
            parse_openai_sse_line("data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}"),
            SseParseResult::Delta("Hello".to_string())
        );
        assert_eq!(parse_openai_sse_line("data: [DONE]"), SseParseResult::Done);
        assert_eq!(parse_openai_sse_line(": keep-alive"), SseParseResult::Ignore);

        assert_eq!(
            parse_anthropic_sse_line(
                "data: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"Hi\"}}"
            ),
            SseParseResult::Delta("Hi".to_string())
        );
        assert_eq!(
            parse_anthropic_sse_line("data: {\"type\":\"message_stop\"}"),
            SseParseResult::Done
        );

        assert_eq!(
            parse_gemini_sse_line(
                "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Hey\"}]}}]}"
            ),
            SseParseResult::Delta("Hey".to_string())
        );
    }

    #[test]
    fn sentence_chunker_handles_abbreviations_decimals_and_flush() {
        let mut ch = StreamingSentenceChunker::default();
        assert!(ch.push("Dr. Smith checked version 0.3 ").is_empty());
        let first = ch.push("today. It runs super fast! And ");
        assert_eq!(
            first,
            vec!["Dr. Smith checked version 0.3 today.", "It runs super fast!"]
        );
        assert_eq!(ch.flush().as_deref(), Some("And"));
        assert!(ch.flush().is_none());
    }

    #[test]
    fn multimodal_message_formatters_preserve_text_only_and_attach_images() {
        let txt = ChatMessage::text(ChatRole::User, "Hello");
        assert_eq!(format_openai_message_json(&txt)["content"], "Hello");

        let mut vis = ChatMessage::text(ChatRole::User, "Check lighting");
        vis.images.push(ImageAttachment {
            mime_type: "image/jpeg".to_string(),
            base64_data: "AAAA".to_string(),
            width: 320,
            height: 320,
            label: "viewport".to_string(),
        });
        assert_eq!(
            format_openai_message_json(&vis)["content"][1]["image_url"]["url"],
            "data:image/jpeg;base64,AAAA"
        );
        assert_eq!(
            format_anthropic_message_json(&vis)["content"][0]["source"]["type"],
            "base64"
        );
        assert_eq!(
            format_gemini_content_json(&vis)["parts"][1]["inlineData"]["mimeType"],
            "image/jpeg"
        );
    }
}
