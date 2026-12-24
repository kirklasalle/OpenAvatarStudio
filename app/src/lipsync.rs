pub const MAX_WAV_BYTES: usize = 32 * 1024 * 1024;
pub const MAX_ENVELOPE_SAMPLES: usize = 6000;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Viseme {
    pub jaw_open: f32,
    pub lip_wide: f32,
    pub lip_round: f32,
    pub lip_press: f32,
}

impl Default for Viseme {
    fn default() -> Self {
        Self::REST
    }
}

impl Viseme {
    pub const REST: Self = Self {
        jaw_open: 0.0,
        lip_wide: 0.0,
        lip_round: 0.0,
        lip_press: 0.0,
    };

    pub fn lerp(self, other: Self, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        Self {
            jaw_open: self.jaw_open + (other.jaw_open - self.jaw_open) * t,
            lip_wide: self.lip_wide + (other.lip_wide - self.lip_wide) * t,
            lip_round: self.lip_round + (other.lip_round - self.lip_round) * t,
            lip_press: self.lip_press + (other.lip_press - self.lip_press) * t,
        }
    }

    #[cfg(test)]
    pub fn is_valid(self) -> bool {
        (0.0..=1.0).contains(&self.jaw_open)
            && (0.0..=1.0).contains(&self.lip_wide)
            && (0.0..=1.0).contains(&self.lip_round)
            && (0.0..=1.0).contains(&self.lip_press)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct VisemeKeyframe {
    pub time_secs: f32,
    pub viseme: Viseme,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VisemeTimeline {
    pub keyframes: Vec<VisemeKeyframe>,
    pub duration_secs: f32,
}

impl VisemeTimeline {
    pub fn sample(&self, time_secs: f32) -> Viseme {
        if self.keyframes.is_empty() || time_secs < 0.0 || time_secs >= self.duration_secs {
            return Viseme::REST;
        }
        let mut prev = &self.keyframes[0];
        if time_secs <= prev.time_secs {
            return prev.viseme;
        }
        for next in &self.keyframes[1..] {
            if time_secs <= next.time_secs {
                let span = (next.time_secs - prev.time_secs).max(1e-4);
                let u = ((time_secs - prev.time_secs) / span).clamp(0.0, 1.0);
                // Smoothstep easing for natural lip motion
                let s = u * u * (3.0 - 2.0 * u);
                return prev.viseme.lerp(next.viseme, s);
            }
            prev = next;
        }
        Viseme::REST
    }
}

/// Gapless sequence of `VisemeTimeline` segments synchronized to a continuous
/// `rodio::Sink` audio queue.
#[derive(Debug, Clone, Default)]
pub struct QueuedVisemeTimeline {
    segments: Vec<(f32, VisemeTimeline)>,
    pub total_duration_secs: f32,
}

impl QueuedVisemeTimeline {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn enqueue(&mut self, timeline: VisemeTimeline) {
        let dur = timeline.duration_secs.max(0.0);
        if dur <= 0.0 {
            return;
        }
        let start = self.total_duration_secs;
        self.total_duration_secs += dur;
        self.segments.push((start, timeline));
    }

    pub fn sample(&self, elapsed_secs: f32) -> Option<Viseme> {
        if self.segments.is_empty() || elapsed_secs < 0.0 || elapsed_secs >= self.total_duration_secs {
            return None;
        }
        for (start, tl) in &self.segments {
            let local = elapsed_secs - *start;
            if local >= 0.0 && local < tl.duration_secs {
                return Some(tl.sample(local));
            }
        }
        Some(Viseme::REST)
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.segments.is_empty()
    }

    #[cfg(test)]
    pub fn clear(&mut self) {
        self.segments.clear();
        self.total_duration_secs = 0.0;
    }
}

/// Phoneme timing entry emitted by neural TTS backends (Kokoro-82M / Piper ONNX).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TimedPhoneme {
    pub start_secs: f32,
    pub duration_secs: f32,
    pub phoneme: String,
}

/// Maps both **IPA** (Kokoro/Piper) and stress-marked **ARPAbet** phonemes
/// onto the 22 official Windows SAPI viseme IDs (`0..=21`).
pub fn phoneme_to_sapi_viseme_id(phoneme: &str) -> u32 {
    let cleaned: String = phoneme
        .trim()
        .chars()
        .filter(|c| !matches!(c, '0' | '1' | '2' | 'ˈ' | 'ˌ' | 'ː' | 'ʰ' | 'ʲ' | '/'))
        .collect();
    if cleaned.is_empty() || matches!(cleaned.as_str(), "_" | "sil" | "sp" | "spn" | "." | "," | " ") {
        return 0;
    }
    let upper = cleaned.to_ascii_uppercase();
    // ARPAbet exact lookup
    match upper.as_str() {
        "AA" | "AH" => return 2,
        "AE" => return 1,
        "AO" => return 3,
        "AW" => return 9,
        "AY" => return 11,
        "EH" => return 4,
        "ER" => return 5,
        "EY" => return 4,
        "IH" | "IY" => return 6,
        "OW" => return 8,
        "OY" => return 10,
        "UH" | "UW" => return 7,
        "W" => return 7,
        "Y" => return 6,
        "R" => return 13,
        "L" => return 14,
        "S" | "Z" => return 15,
        "SH" | "ZH" | "CH" | "JH" => return 16,
        "TH" | "DH" => return 17,
        "F" | "V" => return 18,
        "T" | "D" | "N" => return 19,
        "K" | "G" | "NG" => return 20,
        "P" | "B" | "M" => return 21,
        "HH" => return 12,
        _ => {}
    }
    // IPA lookup (Kokoro-82M / Piper espeak-ng)
    match cleaned.as_str() {
        "ɑ" | "ɒ" | "a" => 2,
        "æ" | "ʌ" | "ə" | "ɐ" => 1,
        "ɔ" => 3,
        "eɪ" | "ɛ" | "e" => 4,
        "ɝ" | "ɚ" | "ɜ" => 5,
        "i" | "ɪ" | "j" => 6,
        "u" | "ʊ" | "w" => 7,
        "oʊ" | "o" => 8,
        "aʊ" => 9,
        "ɔɪ" => 10,
        "aɪ" => 11,
        "h" | "ɦ" => 12,
        "ɹ" | "r" | "ɾ" => 13,
        "l" | "ɫ" => 14,
        "s" | "z" => 15,
        "ʃ" | "ʒ" | "tʃ" | "dʒ" => 16,
        "θ" | "ð" => 17,
        "f" | "v" => 18,
        "t" | "d" | "n" => 19,
        "k" | "g" | "ɡ" | "ŋ" => 20,
        "p" | "b" | "m" => 21,
        _ => 0,
    }
}

/// Builds a smooth, bounded `VisemeTimeline` directly from neural TTS phoneme
/// timestamps (Kokoro-82M / Piper ONNX) for frame-accurate lip-sync.
pub fn build_viseme_timeline_from_phonemes(
    phonemes: &[TimedPhoneme],
    fallback_duration_secs: f32,
) -> VisemeTimeline {
    if phonemes.is_empty() {
        let dur = if fallback_duration_secs.is_finite() {
            fallback_duration_secs.max(0.0)
        } else {
            0.0
        };
        return VisemeTimeline {
            keyframes: vec![
                VisemeKeyframe {
                    time_secs: 0.0,
                    viseme: Viseme::REST,
                },
                VisemeKeyframe {
                    time_secs: dur,
                    viseme: Viseme::REST,
                },
            ],
            duration_secs: dur,
        };
    }

    let mut ordered: Vec<&TimedPhoneme> = phonemes
        .iter()
        .filter(|p| p.start_secs.is_finite() && p.duration_secs.is_finite() && p.start_secs >= 0.0)
        .collect();
    ordered.sort_by(|a, b| a.start_secs.total_cmp(&b.start_secs));

    let mut keyframes = Vec::with_capacity(ordered.len() + 2);
    keyframes.push(VisemeKeyframe {
        time_secs: 0.0,
        viseme: Viseme::REST,
    });
    let mut max_end = fallback_duration_secs.max(0.0);
    for p in ordered {
        let dur = p.duration_secs.max(0.015);
        let mid_t = p.start_secs + dur * 0.45;
        let viseme = sapi_viseme_to_viseme(phoneme_to_sapi_viseme_id(&p.phoneme));
        keyframes.push(VisemeKeyframe {
            time_secs: mid_t,
            viseme,
        });
        let end_t = p.start_secs + dur;
        if end_t > max_end {
            max_end = end_t;
        }
    }
    keyframes.push(VisemeKeyframe {
        time_secs: max_end,
        viseme: Viseme::REST,
    });
    VisemeTimeline {
        keyframes,
        duration_secs: max_end,
    }
}

pub fn build_viseme_timeline(text: &str, speech_rate: f32) -> VisemeTimeline {
    let rate = speech_rate.clamp(0.25, 3.0);
    let step = 0.085 / rate;
    let chars: Vec<char> = text.chars().collect();
    let mut keyframes = Vec::with_capacity(chars.len() + 2);
    let mut t = 0.0f32;
    keyframes.push(VisemeKeyframe {
        time_secs: 0.0,
        viseme: Viseme::REST,
    });

    let mut i = 0;
    while i < chars.len() {
        let c = chars[i].to_ascii_lowercase();
        let next = chars.get(i + 1).map(|ch| ch.to_ascii_lowercase());
        let (viseme, mult) = match (c, next) {
            ('o', Some('o')) | ('u', Some('e')) => (
                Viseme {
                    jaw_open: 0.42,
                    lip_wide: 0.0,
                    lip_round: 0.95,
                    lip_press: 0.0,
                },
                1.4,
            ),
            ('e', Some('e')) | ('e', Some('a')) => (
                Viseme {
                    jaw_open: 0.34,
                    lip_wide: 0.9,
                    lip_round: 0.0,
                    lip_press: 0.0,
                },
                1.35,
            ),
            ('a', Some('h')) | ('o', Some('h')) => (
                Viseme {
                    jaw_open: 0.9,
                    lip_wide: 0.25,
                    lip_round: 0.45,
                    lip_press: 0.0,
                },
                1.45,
            ),
            ('t', Some('h')) | ('s', Some('h')) | ('c', Some('h')) => (
                Viseme {
                    jaw_open: 0.26,
                    lip_wide: 0.35,
                    lip_round: 0.4,
                    lip_press: 0.1,
                },
                1.1,
            ),
            ('a', _) => (
                Viseme {
                    jaw_open: 0.82,
                    lip_wide: 0.35,
                    lip_round: 0.1,
                    lip_press: 0.0,
                },
                1.15,
            ),
            ('e', _) | ('i', _) | ('y', _) => (
                Viseme {
                    jaw_open: 0.36,
                    lip_wide: 0.8,
                    lip_round: 0.0,
                    lip_press: 0.0,
                },
                1.05,
            ),
            ('o', _) => (
                Viseme {
                    jaw_open: 0.62,
                    lip_wide: 0.0,
                    lip_round: 0.88,
                    lip_press: 0.0,
                },
                1.15,
            ),
            ('u', _) | ('w', _) => (
                Viseme {
                    jaw_open: 0.35,
                    lip_wide: 0.0,
                    lip_round: 0.9,
                    lip_press: 0.0,
                },
                1.1,
            ),
            ('m', _) | ('b', _) | ('p', _) => (
                Viseme {
                    jaw_open: 0.04,
                    lip_wide: 0.0,
                    lip_round: 0.0,
                    lip_press: 0.95,
                },
                0.9,
            ),
            ('f', _) | ('v', _) => (
                Viseme {
                    jaw_open: 0.16,
                    lip_wide: 0.25,
                    lip_round: 0.0,
                    lip_press: 0.72,
                },
                0.95,
            ),
            ('s', _) | ('z', _) | ('c', _) => (
                Viseme {
                    jaw_open: 0.18,
                    lip_wide: 0.6,
                    lip_round: 0.0,
                    lip_press: 0.15,
                },
                0.85,
            ),
            ('l', _) | ('r', _) | ('n', _) | ('d', _) | ('t', _) | ('g', _) | ('k', _) => (
                Viseme {
                    jaw_open: 0.3,
                    lip_wide: 0.25,
                    lip_round: 0.12,
                    lip_press: 0.0,
                },
                0.8,
            ),
            (' ', _) => (Viseme::REST, 0.7),
            (',', _) | (';', _) | (':', _) => (Viseme::REST, 2.0),
            ('.', _) | ('!', _) | ('?', _) => (Viseme::REST, 3.2),
            _ => {
                i += 1;
                continue;
            }
        };

        let consumed_digraph = matches!(
            (c, next),
            ('o', Some('o'))
                | ('u', Some('e'))
                | ('e', Some('e'))
                | ('e', Some('a'))
                | ('a', Some('h'))
                | ('o', Some('h'))
                | ('t', Some('h'))
                | ('s', Some('h'))
                | ('c', Some('h'))
        );

        t += step * mult;
        keyframes.push(VisemeKeyframe {
            time_secs: t,
            viseme,
        });
        i += if consumed_digraph { 2 } else { 1 };
    }

    t += step * 1.5;
    keyframes.push(VisemeKeyframe {
        time_secs: t,
        viseme: Viseme::REST,
    });

    VisemeTimeline {
        keyframes,
        duration_secs: t,
    }
}

/// Maps all 22 official Windows SAPI 5 viseme IDs (0..=21) to normalized Viseme weights.
pub fn sapi_viseme_to_viseme(sapi_id: u32) -> Viseme {
    match sapi_id {
        0 => Viseme::REST, // silence
        1 => Viseme { jaw_open: 0.65, lip_wide: 0.30, lip_round: 0.15, lip_press: 0.0 }, // ae, ax, ah
        2 => Viseme { jaw_open: 0.90, lip_wide: 0.25, lip_round: 0.20, lip_press: 0.0 }, // aa
        3 => Viseme { jaw_open: 0.72, lip_wide: 0.10, lip_round: 0.65, lip_press: 0.0 }, // ao
        4 => Viseme { jaw_open: 0.45, lip_wide: 0.55, lip_round: 0.05, lip_press: 0.0 }, // ey, eh, uh
        5 => Viseme { jaw_open: 0.38, lip_wide: 0.25, lip_round: 0.45, lip_press: 0.0 }, // er
        6 => Viseme { jaw_open: 0.26, lip_wide: 0.90, lip_round: 0.0, lip_press: 0.0 },  // y, iy, ih, ix
        7 => Viseme { jaw_open: 0.28, lip_wide: 0.0, lip_round: 0.95, lip_press: 0.0 },  // w, uw
        8 => Viseme { jaw_open: 0.55, lip_wide: 0.0, lip_round: 0.85, lip_press: 0.0 },  // ow
        9 => Viseme { jaw_open: 0.75, lip_wide: 0.20, lip_round: 0.45, lip_press: 0.0 }, // aw
        10 => Viseme { jaw_open: 0.58, lip_wide: 0.35, lip_round: 0.55, lip_press: 0.0 }, // oy
        11 => Viseme { jaw_open: 0.68, lip_wide: 0.50, lip_round: 0.05, lip_press: 0.0 }, // ay
        12 => Viseme { jaw_open: 0.40, lip_wide: 0.20, lip_round: 0.05, lip_press: 0.0 }, // h
        13 => Viseme { jaw_open: 0.25, lip_wide: 0.15, lip_round: 0.50, lip_press: 0.0 }, // r
        14 => Viseme { jaw_open: 0.32, lip_wide: 0.30, lip_round: 0.0, lip_press: 0.0 },  // l
        15 => Viseme { jaw_open: 0.14, lip_wide: 0.70, lip_round: 0.0, lip_press: 0.12 }, // s, z
        16 => Viseme { jaw_open: 0.22, lip_wide: 0.15, lip_round: 0.65, lip_press: 0.08 }, // sh, ch, jh, zh
        17 => Viseme { jaw_open: 0.20, lip_wide: 0.35, lip_round: 0.0, lip_press: 0.25 }, // th, dh
        18 => Viseme { jaw_open: 0.14, lip_wide: 0.25, lip_round: 0.0, lip_press: 0.78 }, // f, v
        19 => Viseme { jaw_open: 0.22, lip_wide: 0.30, lip_round: 0.05, lip_press: 0.08 }, // d, t, n
        20 => Viseme { jaw_open: 0.30, lip_wide: 0.20, lip_round: 0.12, lip_press: 0.0 }, // k, g, ng
        21 => Viseme { jaw_open: 0.03, lip_wide: 0.0, lip_round: 0.0, lip_press: 0.96 },  // p, b, m
        _ => Viseme::REST,
    }
}

/// Parses comma-separated `<ms>:<viseme_id>` pairs emitted by SAPI `VisemeReached`.
pub fn parse_sapi_visemes(spec: &str, audio_duration_secs: f32) -> VisemeTimeline {
    let mut keyframes = Vec::new();
    for token in spec.split(',') {
        let token = token.trim();
        if token.is_empty() {
            continue;
        }
        let Some((ms_str, id_str)) = token.split_once(':') else {
            continue;
        };
        let Ok(ms) = ms_str.trim().parse::<f32>() else {
            continue;
        };
        let Ok(id) = id_str.trim().parse::<u32>() else {
            continue;
        };
        if !ms.is_finite() || ms < 0.0 {
            continue;
        }
        keyframes.push(VisemeKeyframe {
            time_secs: ms / 1000.0,
            viseme: sapi_viseme_to_viseme(id),
        });
    }
    keyframes.sort_by(|a, b| a.time_secs.total_cmp(&b.time_secs));
    if keyframes.first().is_none_or(|k| k.time_secs > 0.001) {
        keyframes.insert(
            0,
            VisemeKeyframe {
                time_secs: 0.0,
                viseme: Viseme::REST,
            },
        );
    }
    let last_t = keyframes.last().map(|k| k.time_secs).unwrap_or(0.0);
    let duration_secs = audio_duration_secs.max(last_t + 0.08);
    keyframes.push(VisemeKeyframe {
        time_secs: duration_secs,
        viseme: Viseme::REST,
    });
    VisemeTimeline {
        keyframes,
        duration_secs,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct WavEnvelope {
    pub sample_rate_hz: u32,
    pub channels: u16,
    pub bits_per_sample: u16,
    pub frame_hz: f32,
    pub duration_secs: f32,
    pub amplitudes: Vec<f32>,
}

impl WavEnvelope {
    pub fn sample_viseme(&self, time_secs: f32) -> Viseme {
        if self.amplitudes.is_empty() || time_secs < 0.0 || time_secs >= self.duration_secs {
            return Viseme::REST;
        }
        let pos = time_secs * self.frame_hz;
        let idx = pos.floor() as usize;
        if idx >= self.amplitudes.len() {
            return Viseme::REST;
        }
        let a = self.amplitudes[idx];
        let b = self.amplitudes.get(idx + 1).copied().unwrap_or(a);
        let frac = pos - idx as f32;
        let amp = (a + (b - a) * frac).clamp(0.0, 1.0);
        Viseme {
            jaw_open: (amp * 0.95).clamp(0.0, 1.0),
            lip_wide: (amp * 0.35).clamp(0.0, 1.0),
            lip_round: ((amp - 0.5).max(0.0) * 0.7).clamp(0.0, 1.0),
            lip_press: (1.0 - (amp * 4.0)).clamp(0.0, 0.3),
        }
    }
}

fn read_u16_le(bytes: &[u8], off: usize) -> Option<u16> {
    let slice = bytes.get(off..off + 2)?;
    Some(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    let slice = bytes.get(off..off + 4)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Bounded pure-Rust parser for uncompressed 8-bit or 16-bit PCM WAV files.
pub fn load_wav_envelope(bytes: &[u8]) -> Result<WavEnvelope, String> {
    if bytes.len() > MAX_WAV_BYTES {
        return Err(format!("WAV file exceeds {MAX_WAV_BYTES} bytes"));
    }
    if bytes.len() < 44 {
        return Err("WAV file is too short".to_string());
    }
    if &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("file is not a RIFF/WAVE header".to_string());
    }

    let mut off = 12usize;
    let mut audio_format: Option<u16> = None;
    let mut channels: Option<u16> = None;
    let mut sample_rate: Option<u32> = None;
    let mut bits_per_sample: Option<u16> = None;
    let mut data_slice: Option<&[u8]> = None;

    while off + 8 <= bytes.len() {
        let chunk_id = &bytes[off..off + 4];
        let chunk_size = read_u32_le(bytes, off + 4).ok_or("truncated chunk size")? as usize;
        let payload_start = off + 8;
        let payload_end = payload_start
            .checked_add(chunk_size)
            .ok_or("chunk size overflow")?;
        if payload_end > bytes.len() {
            return Err("truncated WAV chunk payload".to_string());
        }
        let payload = &bytes[payload_start..payload_end];

        match chunk_id {
            b"fmt " => {
                if payload.len() < 16 {
                    return Err("truncated fmt chunk".to_string());
                }
                audio_format = read_u16_le(payload, 0);
                channels = read_u16_le(payload, 2);
                sample_rate = read_u32_le(payload, 4);
                bits_per_sample = read_u16_le(payload, 14);
            }
            b"data" => {
                data_slice = Some(payload);
            }
            _ => {}
        }

        // RIFF chunks are padded to even byte boundaries.
        off = payload_end + (chunk_size & 1);
    }

    let fmt = audio_format.ok_or("missing fmt chunk")?;
    if fmt != 1 {
        return Err(format!("unsupported WAV audio format {fmt} (PCM=1 only)"));
    }
    let ch = channels.ok_or("missing channel count")?;
    if ch == 0 || ch > 8 {
        return Err(format!("unsupported channel count {ch}"));
    }
    let sr = sample_rate.ok_or("missing sample rate")?;
    if sr == 0 || sr > 192_000 {
        return Err(format!("unsupported sample rate {sr}"));
    }
    let bps = bits_per_sample.ok_or("missing bits per sample")?;
    if bps != 8 && bps != 16 {
        return Err(format!(
            "unsupported bits_per_sample {bps} (only 8-bit and 16-bit PCM supported)"
        ));
    }
    let data = data_slice.ok_or("missing data chunk")?;
    if data.is_empty() {
        return Err("WAV data chunk is empty".to_string());
    }

    let bytes_per_sample = (bps / 8) as usize;
    let frame_bytes = bytes_per_sample * ch as usize;
    let total_frames = data.len() / frame_bytes;
    if total_frames == 0 {
        return Err("WAV contains zero complete audio frames".to_string());
    }

    let duration_secs = total_frames as f32 / sr as f32;
    let target_hz = 30.0f32;
    let raw_bins = (duration_secs * target_hz).ceil().max(1.0) as usize;
    let bins = raw_bins.min(MAX_ENVELOPE_SAMPLES);
    let frame_hz = bins as f32 / duration_secs.max(1e-4);
    let frames_per_bin = (total_frames as f32 / bins as f32).max(1.0);

    let mut amplitudes = Vec::with_capacity(bins);
    let mut peak = 1e-4f32;
    for bin in 0..bins {
        let start = (bin as f32 * frames_per_bin) as usize;
        let end = (((bin + 1) as f32 * frames_per_bin) as usize)
            .min(total_frames)
            .max(start + 1);
        let mut sum_sq = 0.0f32;
        let mut count = 0usize;
        for f in start..end {
            let base = f * frame_bytes;
            let mut frame_val = 0.0f32;
            for c in 0..ch as usize {
                let s_off = base + c * bytes_per_sample;
                let norm = if bps == 8 {
                    (data[s_off] as f32 - 128.0) / 128.0
                } else {
                    let s = i16::from_le_bytes([data[s_off], data[s_off + 1]]);
                    s as f32 / 32768.0
                };
                frame_val += norm;
            }
            let mono = frame_val / ch as f32;
            sum_sq += mono * mono;
            count += 1;
        }
        let rms = if count > 0 {
            (sum_sq / count as f32).sqrt()
        } else {
            0.0
        };
        if rms > peak {
            peak = rms;
        }
        amplitudes.push(rms);
    }

    for a in &mut amplitudes {
        *a = (*a / peak).clamp(0.0, 1.0);
    }

    Ok(WavEnvelope {
        sample_rate_hz: sr,
        channels: ch,
        bits_per_sample: bps,
        frame_hz,
        duration_secs,
        amplitudes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_pcm16_wav(sample_rate: u32, samples: &[i16]) -> Vec<u8> {
        let data_len = (samples.len() * 2) as u32;
        let riff_len = 36 + data_len;
        let mut buf = Vec::with_capacity(44 + data_len as usize);
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&riff_len.to_le_bytes());
        buf.extend_from_slice(b"WAVE");
        buf.extend_from_slice(b"fmt ");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
        buf.extend_from_slice(&1u16.to_le_bytes()); // mono
        buf.extend_from_slice(&sample_rate.to_le_bytes());
        buf.extend_from_slice(&(sample_rate * 2).to_le_bytes());
        buf.extend_from_slice(&2u16.to_le_bytes());
        buf.extend_from_slice(&16u16.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_len.to_le_bytes());
        for s in samples {
            buf.extend_from_slice(&s.to_le_bytes());
        }
        buf
    }

    #[test]
    fn text_viseme_timeline_is_bounded_and_returns_to_rest() {
        let tl = build_viseme_timeline("Hello world! Foo bar.", 1.0);
        assert!(tl.duration_secs > 0.5);
        assert_eq!(tl.sample(-1.0), Viseme::REST);
        assert_eq!(tl.sample(tl.duration_secs + 1.0), Viseme::REST);
        for i in 0..50 {
            let t = tl.duration_secs * (i as f32 / 50.0);
            assert!(tl.sample(t).is_valid());
        }
    }

    #[test]
    fn sapi_viseme_mapping_covers_all_22_ids() {
        for id in 0..=21u32 {
            assert!(sapi_viseme_to_viseme(id).is_valid());
        }
        assert_eq!(sapi_viseme_to_viseme(0), Viseme::REST);
        assert_eq!(sapi_viseme_to_viseme(99), Viseme::REST);
        assert!(sapi_viseme_to_viseme(21).lip_press > 0.9);
        assert!(sapi_viseme_to_viseme(2).jaw_open > 0.8);
    }

    #[test]
    fn parse_sapi_visemes_handles_valid_empty_and_malformed() {
        let tl = parse_sapi_visemes("0:0, 120.5:12, bad, 250:2, -5:1, 420:21", 0.6);
        assert_eq!(tl.duration_secs, 0.6);
        assert!(tl.sample(0.25).jaw_open > 0.7);
        assert!(tl.sample(0.42).lip_press > 0.8);
        assert_eq!(tl.sample(0.65), Viseme::REST);

        let empty = parse_sapi_visemes("", 0.5);
        assert_eq!(empty.duration_secs, 0.5);
        assert_eq!(empty.sample(0.2), Viseme::REST);
    }

    #[test]
    fn wav_envelope_parses_valid_pcm16_and_rejects_corrupt() {
        let sr = 8000u32;
        let mut samples = Vec::with_capacity(sr as usize);
        for i in 0..sr {
            let env = if i < sr / 2 { 0.2 } else { 1.0 };
            let v = (i as f32 * 440.0 * std::f32::consts::TAU / sr as f32).sin() * env * 20000.0;
            samples.push(v as i16);
        }
        let wav = make_pcm16_wav(sr, &samples);
        let env = load_wav_envelope(&wav).unwrap();
        assert_eq!(env.sample_rate_hz, sr);
        assert_eq!(env.channels, 1);
        assert_eq!(env.bits_per_sample, 16);
        assert!((env.duration_secs - 1.0).abs() < 0.01);
        assert!(env.sample_viseme(0.75).jaw_open > env.sample_viseme(0.25).jaw_open);

        // Corrupt / truncated inputs rejected cleanly
        assert!(load_wav_envelope(b"").is_err());
        assert!(load_wav_envelope(b"NOT_A_WAV_FILE_AT_ALL_1234567890_1234567890_1234").is_err());
        assert!(load_wav_envelope(&wav[..30]).is_err());
        assert!(load_wav_envelope(&wav[..wav.len() - 10]).is_err());
    }

    #[test]
    fn queued_viseme_timeline_chains_segments_gaplessly() {
        let mut q = QueuedVisemeTimeline::new();
        assert!(q.is_empty());
        assert_eq!(q.sample(0.0), None);

        let tl1 = parse_sapi_visemes("0:2, 200:2", 0.4);
        let tl2 = parse_sapi_visemes("0:21, 200:21", 0.4);
        q.enqueue(tl1);
        q.enqueue(tl2);
        assert!(!q.is_empty());
        assert!((q.total_duration_secs - 0.8).abs() < 1e-5);
        assert!(q.sample(0.2).unwrap().jaw_open > 0.7);
        assert!(q.sample(0.6).unwrap().lip_press > 0.8);
        assert_eq!(q.sample(0.85), None);

        q.clear();
        assert!(q.is_empty());
        assert_eq!(q.total_duration_secs, 0.0);
    }

    #[test]
    fn phoneme_alignment_maps_ipa_and_arpabet_to_22_visemes() {
        assert_eq!(phoneme_to_sapi_viseme_id("m"), 21);
        assert_eq!(phoneme_to_sapi_viseme_id("P"), 21);
        assert_eq!(phoneme_to_sapi_viseme_id("f"), 18);
        assert_eq!(phoneme_to_sapi_viseme_id("V"), 18);
        assert_eq!(phoneme_to_sapi_viseme_id("AA1"), 2);
        assert_eq!(phoneme_to_sapi_viseme_id("ˈɑː"), 2);
        assert_eq!(phoneme_to_sapi_viseme_id("oʊ"), 8);
        assert_eq!(phoneme_to_sapi_viseme_id("sil"), 0);

        let tl = build_viseme_timeline_from_phonemes(
            &[
                TimedPhoneme { start_secs: 0.0, duration_secs: 0.12, phoneme: "m".to_string() },
                TimedPhoneme { start_secs: 0.12, duration_secs: 0.18, phoneme: "AA1".to_string() },
                TimedPhoneme { start_secs: 0.30, duration_secs: 0.15, phoneme: "p".to_string() },
            ],
            0.5,
        );
        assert!((tl.duration_secs - 0.5).abs() < 1e-5);
        assert!(tl.sample(0.05).lip_press > 0.7);
        assert!(tl.sample(0.20).jaw_open > 0.7);
        assert!(tl.sample(0.37).lip_press > 0.7);
        assert_eq!(tl.sample(0.55), Viseme::REST);
    }
}
