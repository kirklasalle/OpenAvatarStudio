use crate::lipsync::{VisemeTimeline, build_viseme_timeline, load_wav_envelope, parse_sapi_visemes};
use rodio::{Decoder, OutputStream, OutputStreamHandle, Sink};
use std::io::Cursor;

pub struct AudioPlayer {
    stream: Option<(OutputStream, OutputStreamHandle)>,
    sink: Option<Sink>,
    volume: f32,
}

impl Default for AudioPlayer {
    fn default() -> Self {
        Self {
            stream: None,
            sink: None,
            volume: 0.9,
        }
    }
}

impl AudioPlayer {
    fn ensure_stream(&mut self) -> Result<&OutputStreamHandle, String> {
        if self.stream.is_none() {
            let pair = OutputStream::try_default()
                .map_err(|e| format!("audio output unavailable: {e}"))?;
            self.stream = Some(pair);
        }
        self.stream
            .as_ref()
            .map(|(_, h)| h)
            .ok_or_else(|| "audio stream handle missing".to_string())
    }

    pub fn set_volume(&mut self, volume: f32) {
        self.volume = volume.clamp(0.0, 1.0);
        if let Some(sink) = &self.sink {
            sink.set_volume(self.volume);
        }
    }

    pub fn stop(&mut self) {
        if let Some(sink) = self.sink.take() {
            sink.stop();
        }
    }

    pub fn play_wav_bytes(&mut self, wav_bytes: Vec<u8>) -> Result<(), String> {
        self.stop();
        self.enqueue_wav_bytes(wav_bytes)
    }

    /// Appends WAV audio onto the active `rodio::Sink` for gapless sentence
    /// streaming without cutting off the previous utterance.
    pub fn enqueue_wav_bytes(&mut self, wav_bytes: Vec<u8>) -> Result<(), String> {
        let volume = self.volume;
        let source = Decoder::new_wav(Cursor::new(wav_bytes))
            .map_err(|e| format!("audio WAV decode failed: {e}"))?;
        if let Some(sink) = &self.sink
            && !sink.empty()
        {
            sink.set_volume(volume);
            sink.append(source);
            sink.play();
            return Ok(());
        }
        let handle = self.ensure_stream()?;
        let sink = Sink::try_new(handle).map_err(|e| format!("failed to create audio sink: {e}"))?;
        sink.set_volume(volume);
        sink.append(source);
        sink.play();
        self.sink = Some(sink);
        Ok(())
    }

    pub fn is_playing(&self) -> bool {
        self.sink.as_ref().is_some_and(|s| !s.empty())
    }
}

#[derive(Debug, Clone)]
pub struct SapiResult {
    pub wav_bytes: Vec<u8>,
    pub timeline: VisemeTimeline,
    pub duration_secs: f32,
}

/// Maps normalized app speech rate (`0.25..=3.0`) to Windows SAPI integer rate (`-10..=10`).
pub fn rate_to_sapi_int(speech_rate: f32) -> i32 {
    let r = speech_rate.clamp(0.25, 3.0);
    let mapped = if r >= 1.0 {
        ((r - 1.0) / 2.0) * 10.0
    } else {
        ((r - 1.0) / 0.75) * 10.0
    };
    mapped.round().clamp(-10.0, 10.0) as i32
}

/// Maps pitch multiplier (`0.5..=2.0`) to semitone shift (`-10..=10`) for SAPI SSML `<prosody pitch>`.
pub fn pitch_to_sapi_semitones(pitch_scale: f32) -> i32 {
    if !pitch_scale.is_finite() {
        return 0;
    }
    let p = pitch_scale.clamp(0.5, 2.0);
    (12.0 * p.log2()).round().clamp(-10.0, 10.0) as i32
}

fn b64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

/// Pure-Rust base64 decoder for in-memory SAPI WAV output.
pub fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let clean: Vec<u8> = input
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if clean.is_empty() {
        return Ok(Vec::new());
    }
    if !clean.len().is_multiple_of(4) {
        return Err("invalid base64 length".to_string());
    }
    let mut out = Vec::with_capacity(clean.len() / 4 * 3);
    for chunk in clean.chunks(4) {
        let a = b64_val(chunk[0]).ok_or("invalid base64 character")?;
        let b = b64_val(chunk[1]).ok_or("invalid base64 character")?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = b64_val(chunk[2]).ok_or("invalid base64 character")?;
            out.push(((b & 0x0f) << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = b64_val(chunk[3]).ok_or("invalid base64 character")?;
                out.push(((c & 0x03) << 6) | d);
            }
        } else if chunk[3] != b'=' {
            return Err("invalid base64 padding".to_string());
        }
    }
    Ok(out)
}

#[cfg(target_os = "windows")]
pub fn list_sapi_voices() -> Vec<String> {
    use std::os::windows::process::CommandExt as _;
    use std::process::Command;

    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let script = "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; \
                  Add-Type -AssemblyName System.Speech; \
                  $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; \
                  $s.GetInstalledVoices() | Where-Object { $_.Enabled } | ForEach-Object { $_.VoiceInfo.Name }; \
                  $s.Dispose()";
    let Ok(out) = Command::new("powershell.exe")
        .args(["-NoProfile", "-NonInteractive", "-Command", script])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

#[cfg(not(target_os = "windows"))]
pub fn list_sapi_voices() -> Vec<String> {
    Vec::new()
}

#[cfg(target_os = "windows")]
pub fn synthesize_sapi(
    text: &str,
    voice: Option<&str>,
    speech_rate: f32,
    pitch_scale: f32,
) -> Result<SapiResult, String> {
    use std::os::windows::process::CommandExt as _;
    use std::process::Command;

    if text.trim().is_empty() {
        return Err("script text is empty".to_string());
    }
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let rate = rate_to_sapi_int(speech_rate);
    let pitch_st = pitch_to_sapi_semitones(pitch_scale);
    let script = r#"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$voiceName = $env:OAS_TTS_VOICE
if (-not [string]::IsNullOrWhiteSpace($voiceName)) {
    $s.SelectVoice($voiceName)
}
$s.Rate = [int]$env:OAS_TTS_RATE
$pitchSt = [int]$env:OAS_TTS_PITCH
$ms = New-Object System.IO.MemoryStream
$s.SetOutputToWaveStream($ms)
$visemes = New-Object System.Collections.Generic.List[string]
$handler = [System.EventHandler[System.Speech.Synthesis.VisemeReachedEventArgs]] {
    param($sender, $e)
    $visemes.Add(("{0}:{1}" -f $e.AudioPosition.TotalMilliseconds.ToString([System.Globalization.CultureInfo]::InvariantCulture), $e.Viseme))
}
$s.add_VisemeReached($handler)
if ($pitchSt -ne 0) {
    $esc = [System.Security.SecurityElement]::Escape($env:OAS_TTS_TEXT)
    $sign = if ($pitchSt -gt 0) { "+$pitchSt" } else { "$pitchSt" }
    $ssml = "<speak version=`"1.0`" xmlns=`"http://www.w3.org/2001/10/synthesis`" xml:lang=`"en-US`"><prosody pitch=`"${sign}st`">$esc</prosody></speak>"
    try {
        $s.SpeakSsml($ssml)
    } catch {
        $ms.SetLength(0)
        $visemes.Clear()
        $s.Speak($env:OAS_TTS_TEXT)
    }
} else {
    $s.Speak($env:OAS_TTS_TEXT)
}
$s.Dispose()
Write-Output ("VISEMES=" + ($visemes -join ','))
Write-Output ("WAV_B64=" + [Convert]::ToBase64String($ms.ToArray()))
$ms.Dispose()
"#;

    let mut cmd = Command::new("powershell.exe");
    cmd.args(["-NoProfile", "-NonInteractive", "-Command", script])
        .env("OAS_TTS_TEXT", text)
        .env("OAS_TTS_VOICE", voice.unwrap_or(""))
        .env("OAS_TTS_RATE", rate.to_string())
        .env("OAS_TTS_PITCH", pitch_st.to_string())
        .creation_flags(CREATE_NO_WINDOW);

    let out = cmd
        .output()
        .map_err(|e| format!("failed to invoke Windows SAPI synthesizer: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(if stderr.is_empty() {
            "Windows SAPI synthesis failed".to_string()
        } else {
            format!("Windows SAPI error: {stderr}")
        });
    }

    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut visemes_str = "";
    let mut wav_b64 = "";
    for line in stdout.lines() {
        if let Some(rest) = line.strip_prefix("VISEMES=") {
            visemes_str = rest.trim();
        } else if let Some(rest) = line.strip_prefix("WAV_B64=") {
            wav_b64 = rest.trim();
        }
    }
    if wav_b64.is_empty() {
        return Err("Windows SAPI returned no audio payload".to_string());
    }
    let wav_bytes = decode_base64(wav_b64)?;
    let env_dur = load_wav_envelope(&wav_bytes)
        .map(|e| e.duration_secs)
        .unwrap_or(0.0);
    let timeline = if visemes_str.is_empty() {
        build_viseme_timeline(text, speech_rate)
    } else {
        parse_sapi_visemes(visemes_str, env_dur)
    };
    let duration_secs = env_dur.max(timeline.duration_secs);
    Ok(SapiResult {
        wav_bytes,
        timeline,
        duration_secs,
    })
}

#[cfg(not(target_os = "windows"))]
pub fn synthesize_sapi(
    _text: &str,
    _voice: Option<&str>,
    _speech_rate: f32,
    _pitch_scale: f32,
) -> Result<SapiResult, String> {
    Err("Windows SAPI local TTS is only available on Windows hosts.".to_string())
}

#[derive(serde::Serialize)]
struct SapiWorkerRequest<'a> {
    text: &'a str,
    voice: &'a str,
    rate: i32,
    pitch: i32,
}

#[derive(serde::Deserialize)]
struct SapiWorkerResponse {
    ok: bool,
    #[serde(default)]
    visemes: String,
    #[serde(default)]
    wav_b64: String,
    #[serde(default)]
    error: String,
}

/// Persistent background Windows SAPI synthesizer that eliminates the ~450 ms
/// per-utterance `powershell.exe` cold start during streaming LLM dialogue.
#[cfg(target_os = "windows")]
pub struct PersistentSapiWorker {
    child: Option<std::process::Child>,
    stdin: Option<std::process::ChildStdin>,
    stdout: Option<std::io::BufReader<std::process::ChildStdout>>,
}

#[cfg(target_os = "windows")]
impl Default for PersistentSapiWorker {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(target_os = "windows")]
impl PersistentSapiWorker {
    pub fn new() -> Self {
        Self {
            child: None,
            stdin: None,
            stdout: None,
        }
    }

    fn ensure_started(&mut self) -> Result<(), String> {
        if let Some(child) = &mut self.child
            && let Ok(None) = child.try_wait()
        {
            return Ok(());
        }
        self.shutdown();

        use std::os::windows::process::CommandExt as _;
        use std::process::{Command, Stdio};
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let script = r#"
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
while ($null -ne ($line = [Console]::In.ReadLine())) {
    if ([string]::IsNullOrWhiteSpace($line)) { continue }
    try {
        $req = $line | ConvertFrom-Json
        if (-not [string]::IsNullOrWhiteSpace($req.voice)) {
            $s.SelectVoice([string]$req.voice)
        }
        $s.Rate = [int]$req.rate
        $pitchSt = [int]$req.pitch
        $ms = New-Object System.IO.MemoryStream
        $s.SetOutputToWaveStream($ms)
        $visemes = New-Object System.Collections.Generic.List[string]
        $handler = [System.EventHandler[System.Speech.Synthesis.VisemeReachedEventArgs]] {
            param($sender, $e)
            $visemes.Add(("{0}:{1}" -f $e.AudioPosition.TotalMilliseconds.ToString([System.Globalization.CultureInfo]::InvariantCulture), $e.Viseme))
        }
        $s.add_VisemeReached($handler)
        try {
            if ($pitchSt -ne 0) {
                $esc = [System.Security.SecurityElement]::Escape([string]$req.text)
                $sign = if ($pitchSt -gt 0) { "+$pitchSt" } else { "$pitchSt" }
                $ssml = "<speak version=`"1.0`" xmlns=`"http://www.w3.org/2001/10/synthesis`" xml:lang=`"en-US`"><prosody pitch=`"${sign}st`">$esc</prosody></speak>"
                try {
                    $s.SpeakSsml($ssml)
                } catch {
                    $ms.SetLength(0)
                    $visemes.Clear()
                    $s.Speak([string]$req.text)
                }
            } else {
                $s.Speak([string]$req.text)
            }
            $resp = @{ ok = $true; visemes = ($visemes -join ','); wav_b64 = [Convert]::ToBase64String($ms.ToArray()); error = "" } | ConvertTo-Json -Compress
            [Console]::Out.WriteLine($resp)
            [Console]::Out.Flush()
        } finally {
            $s.remove_VisemeReached($handler)
            $ms.Dispose()
        }
    } catch {
        $errResp = @{ ok = $false; visemes = ""; wav_b64 = ""; error = $_.Exception.Message } | ConvertTo-Json -Compress
        [Console]::Out.WriteLine($errResp)
        [Console]::Out.Flush()
    }
}
$s.Dispose()
"#;
        let mut child = Command::new("powershell.exe")
            .args(["-NoProfile", "-NonInteractive", "-Command", script])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW)
            .spawn()
            .map_err(|e| format!("failed spawning persistent SAPI worker: {e}"))?;
        let stdin = child.stdin.take();
        let stdout = child.stdout.take().map(std::io::BufReader::new);
        self.child = Some(child);
        self.stdin = stdin;
        self.stdout = stdout;
        Ok(())
    }

    pub fn synthesize(
        &mut self,
        text: &str,
        voice: Option<&str>,
        speech_rate: f32,
        pitch_scale: f32,
    ) -> Result<SapiResult, String> {
        if text.trim().is_empty() {
            return Err("script text is empty".to_string());
        }
        if let Err(e) = self.ensure_started() {
            return synthesize_sapi(text, voice, speech_rate, pitch_scale)
                .map_err(|e2| format!("{e}; fallback: {e2}"));
        }
        use std::io::{BufRead, Write};
        let req = SapiWorkerRequest {
            text,
            voice: voice.unwrap_or(""),
            rate: rate_to_sapi_int(speech_rate),
            pitch: pitch_to_sapi_semitones(pitch_scale),
        };
        let line = serde_json::to_string(&req).map_err(|e| format!("SAPI JSON encode failed: {e}"))?;
        let write_ok = if let Some(stdin) = &mut self.stdin {
            writeln!(stdin, "{line}").and_then(|()| stdin.flush()).is_ok()
        } else {
            false
        };
        if !write_ok {
            self.shutdown();
            return synthesize_sapi(text, voice, speech_rate, pitch_scale);
        }
        let mut resp_line = String::new();
        let read_ok = if let Some(stdout) = &mut self.stdout {
            stdout.read_line(&mut resp_line).is_ok() && !resp_line.trim().is_empty()
        } else {
            false
        };
        if !read_ok {
            self.shutdown();
            return synthesize_sapi(text, voice, speech_rate, pitch_scale);
        }
        let parsed: SapiWorkerResponse = serde_json::from_str(resp_line.trim())
            .map_err(|e| format!("invalid SAPI worker response JSON: {e}"))?;
        if !parsed.ok || parsed.wav_b64.is_empty() {
            return Err(if parsed.error.is_empty() {
                "SAPI worker returned no audio".to_string()
            } else {
                parsed.error
            });
        }
        let wav_bytes = decode_base64(&parsed.wav_b64)?;
        let env_dur = load_wav_envelope(&wav_bytes)
            .map(|e| e.duration_secs)
            .unwrap_or(0.0);
        let timeline = if parsed.visemes.is_empty() {
            build_viseme_timeline(text, speech_rate)
        } else {
            parse_sapi_visemes(&parsed.visemes, env_dur)
        };
        let duration_secs = env_dur.max(timeline.duration_secs);
        Ok(SapiResult {
            wav_bytes,
            timeline,
            duration_secs,
        })
    }

    pub fn shutdown(&mut self) {
        self.stdin.take();
        self.stdout.take();
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

#[cfg(target_os = "windows")]
impl Drop for PersistentSapiWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(not(target_os = "windows"))]
pub struct PersistentSapiWorker;

#[cfg(not(target_os = "windows"))]
impl Default for PersistentSapiWorker {
    fn default() -> Self {
        Self
    }
}

#[cfg(not(target_os = "windows"))]
impl PersistentSapiWorker {
    pub fn new() -> Self {
        Self
    }

    pub fn synthesize(
        &mut self,
        _text: &str,
        _voice: Option<&str>,
        _speech_rate: f32,
        _pitch_scale: f32,
    ) -> Result<SapiResult, String> {
        Err("Windows SAPI local TTS is only available on Windows hosts.".to_string())
    }

    pub fn shutdown(&mut self) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::export::encode_base64;

    #[test]
    fn base64_decode_round_trips_and_rejects_bad_input() {
        let samples: [&[u8]; 5] = [b"", b"a", b"ab", b"abc", b"RIFF\x00\x01\x02\xffWAVE"];
        for s in samples {
            let enc = encode_base64(s);
            let dec = decode_base64(&enc).unwrap();
            assert_eq!(dec, s);
        }
        assert!(decode_base64("abc").is_err());
        assert!(decode_base64("@@@@").is_err());
    }

    #[test]
    fn sapi_rate_and_pitch_mapping_are_bounded() {
        assert_eq!(rate_to_sapi_int(0.25), -10);
        assert_eq!(rate_to_sapi_int(1.0), 0);
        assert_eq!(rate_to_sapi_int(3.0), 10);
        assert_eq!(rate_to_sapi_int(-5.0), -10);
        assert_eq!(rate_to_sapi_int(99.0), 10);

        assert_eq!(pitch_to_sapi_semitones(1.0), 0);
        assert_eq!(pitch_to_sapi_semitones(0.5), -10);
        assert_eq!(pitch_to_sapi_semitones(2.0), 10);
        assert_eq!(pitch_to_sapi_semitones(f32::NAN), 0);
        assert!(pitch_to_sapi_semitones(1.25) > 0);
    }

    #[test]
    fn audio_player_idle_and_sapi_json_round_trip() {
        let player = AudioPlayer::default();
        assert!(!player.is_playing());
        let req = SapiWorkerRequest {
            text: "Hello \"Kirk\"!\nReady?",
            voice: "",
            rate: 0,
            pitch: 2,
        };
        let encoded = serde_json::to_string(&req).unwrap();
        let val: serde_json::Value = serde_json::from_str(&encoded).unwrap();
        assert_eq!(val["text"], "Hello \"Kirk\"!\nReady?");
        assert_eq!(val["pitch"], 2);
    }
}
