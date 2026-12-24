//! ScriptDirector Choreography Engine (`MIT OR Apache-2.0`).
//!
//! Pure-safe-Rust (`unsafe_code = "forbid"`). Converts plain or inline-tagged
//! scripts (`[mood:happy]`, `[gaze:up_left]`, `[nod]`, `[shake]`, `[pause:250ms]`,
//! `[rate:1.1]`) into synchronized `DirectedBeat`s and smooth LivePortrait
//! `NeuralFrameParams` timelines for `--render-video --direct-script`.

use crate::lipsync::{Viseme, VisemeTimeline, build_viseme_timeline};
use crate::model::{MoodParams, MoodPreset};
use crate::neural_video::NeuralFrameParams;
use oas_plugin_sdk::{ActingDirective, GazeFocusIntent, GazeMoodHint, StreamingDirectiveParser};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DirectedBeat {
    pub text: String,
    pub mood: MoodPreset,
    pub gaze_offset: [f32; 2],
    pub nod_amount: f32,
    pub shake_amount: f32,
    pub speech_rate: f32,
    pub pause_after_secs: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DirectedPerformance {
    pub beats: Vec<DirectedBeat>,
    pub clean_full_script: String,
}

fn gaze_hint_to_mood(hint: GazeMoodHint) -> MoodPreset {
    match hint {
        GazeMoodHint::Neutral => MoodPreset::Neutral,
        GazeMoodHint::Happy => MoodPreset::Happy,
        GazeMoodHint::Sad => MoodPreset::Sad,
        GazeMoodHint::Angry => MoodPreset::Angry,
        GazeMoodHint::Surprised => MoodPreset::Surprised,
        GazeMoodHint::Skeptical => MoodPreset::Skeptical,
        GazeMoodHint::Wink => MoodPreset::Wink,
    }
}

fn gaze_intent_to_offset(intent: GazeFocusIntent) -> [f32; 2] {
    match intent {
        GazeFocusIntent::Autonomous | GazeFocusIntent::UserEyes => [0.0, 0.0],
        GazeFocusIntent::CognitiveAversionUpLeft => [-0.45, 0.30],
        GazeFocusIntent::CognitiveAversionUpRight => [0.45, 0.30],
        GazeFocusIntent::ReflectiveDown => [0.0, -0.30],
        GazeFocusIntent::ViewportPoint(pt) => [pt[0].clamp(-1.0, 1.0), pt[1].clamp(-1.0, 1.0)],
    }
}

/// Parses an inline-directed script into timed performance beats and clean TTS prose.
/// If no tags are present, injects a subtle natural 3-beat choreography across sentences.
pub fn parse_directed_script(input: &str, base_mood: MoodPreset, base_rate: f32) -> DirectedPerformance {
    let mut parser = StreamingDirectiveParser::default();
    let (clean_body, _all_dirs) = parser.push(input);
    let _ = parser.flush();

    // Re-scan token-by-token so directives remain accurately aligned to each beat.
    let mut has_any_tag = false;
    let mut scanner = StreamingDirectiveParser::default();
    let mut cur_mood = base_mood;
    let mut cur_gaze = [0.0f32, 0.0f32];
    let mut cur_rate = base_rate.clamp(0.5, 2.0);
    let mut cur_nod = 0.0f32;
    let mut cur_shake = 0.0f32;
    let mut cur_text = String::new();
    let mut beats: Vec<DirectedBeat> = Vec::new();

    let push_beat = |beats: &mut Vec<DirectedBeat>,
                     text: &mut String,
                     mood: MoodPreset,
                     gaze: [f32; 2],
                     nod: &mut f32,
                     shake: &mut f32,
                     rate: f32,
                     pause_secs: f32| {
        let trimmed = text.trim().to_string();
        text.clear();
        if !trimmed.is_empty() {
            beats.push(DirectedBeat {
                text: trimmed,
                mood,
                gaze_offset: gaze,
                nod_amount: *nod,
                shake_amount: *shake,
                speech_rate: rate,
                pause_after_secs: pause_secs.clamp(0.0, 2.0),
            });
            *nod = 0.0;
            *shake = 0.0;
        } else if pause_secs > 0.0
            && let Some(prev) = beats.last_mut()
        {
            prev.pause_after_secs = (prev.pause_after_secs + pause_secs).clamp(0.0, 2.0);
        }
    };

    for tok in input.split_inclusive(|c: char| c.is_whitespace() || c == ']') {
        let (clean, dirs) = scanner.push(tok);
        if !clean.is_empty() {
            cur_text.push_str(&clean);
        }
        if !dirs.is_empty() {
            has_any_tag = true;
            // Flush prior prose before applying a mood/gaze shift so cues land on the new clause.
            let shifts_beat = dirs.iter().any(|d| {
                matches!(
                    d,
                    ActingDirective::Mood(_)
                        | ActingDirective::Gaze(_)
                        | ActingDirective::PauseMs(_)
                        | ActingDirective::SpeechRate(_)
                )
            });
            let mut consumed_pause = false;
            if shifts_beat && !cur_text.trim().is_empty() {
                let pause = dirs
                    .iter()
                    .find_map(|d| match d {
                        ActingDirective::PauseMs(ms) => {
                            consumed_pause = true;
                            Some(*ms as f32 / 1000.0)
                        }
                        _ => None,
                    })
                    .unwrap_or(0.0);
                push_beat(
                    &mut beats,
                    &mut cur_text,
                    cur_mood,
                    cur_gaze,
                    &mut cur_nod,
                    &mut cur_shake,
                    cur_rate,
                    pause,
                );
            }
            for d in dirs {
                match d {
                    ActingDirective::Mood(m) => cur_mood = gaze_hint_to_mood(m),
                    ActingDirective::Gaze(g) => cur_gaze = gaze_intent_to_offset(g),
                    ActingDirective::Nod => cur_nod = 0.9,
                    ActingDirective::Shake => cur_shake = 0.85,
                    ActingDirective::SpeechRate(r) => cur_rate = r.clamp(0.5, 2.0),
                    ActingDirective::PauseMs(ms) => {
                        if !consumed_pause
                            && let Some(prev) = beats.last_mut()
                            && cur_text.trim().is_empty()
                        {
                            prev.pause_after_secs =
                                (prev.pause_after_secs + ms as f32 / 1000.0).clamp(0.0, 2.0);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    let tail = scanner.flush();
    if !tail.is_empty() {
        cur_text.push_str(&tail);
    }
    push_beat(
        &mut beats,
        &mut cur_text,
        cur_mood,
        cur_gaze,
        &mut cur_nod,
        &mut cur_shake,
        cur_rate,
        0.0,
    );

    // Default organic 3-beat choreography if the caller supplied plain untagged text.
    if !has_any_tag && !clean_body.trim().is_empty() {
        let sentences: Vec<&str> = clean_body
            .split_inclusive(['.', '!', '?'])
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if sentences.len() >= 2 {
            beats.clear();
            let last_idx = sentences.len() - 1;
            for (i, s) in sentences.iter().enumerate() {
                let (mood, gaze, nod) = if i == 0 {
                    (MoodPreset::Happy, [0.0, 0.0], 0.45)
                } else if i == last_idx {
                    (base_mood, [0.0, 0.0], 0.35)
                } else {
                    (MoodPreset::Neutral, [-0.28, 0.18], 0.2)
                };
                beats.push(DirectedBeat {
                    text: (*s).to_string(),
                    mood,
                    gaze_offset: gaze,
                    nod_amount: nod,
                    shake_amount: 0.0,
                    speech_rate: base_rate.clamp(0.5, 2.0),
                    pause_after_secs: if i < last_idx { 0.12 } else { 0.0 },
                });
            }
        }
    }

    let clean_full_script = beats
        .iter()
        .map(|b| b.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");

    DirectedPerformance {
        beats,
        clean_full_script,
    }
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Converts a `DirectedPerformance` into a smooth, bounded LivePortrait frame timeline.
pub fn build_directed_neural_timeline(
    perf: &DirectedPerformance,
    base_mood: &MoodParams,
    fps: f32,
    enable_prosody: bool,
    total_audio_secs: Option<f32>,
) -> Vec<NeuralFrameParams> {
    let fps = fps.clamp(10.0, 60.0);
    if perf.beats.is_empty() {
        let dur = total_audio_secs.unwrap_or(1.0).max(0.2);
        let n = (dur * fps).round().max(1.0) as usize;
        return (0..n)
            .map(|i| {
                NeuralFrameParams::from_state(
                    base_mood,
                    Viseme::REST,
                    i as f32 / fps,
                    false,
                    0.0,
                    [0.0, 0.0],
                    enable_prosody,
                )
            })
            .collect();
    }

    let mut raw_segments: Vec<(f32, f32, &DirectedBeat, VisemeTimeline)> = Vec::new();
    let mut est_total = 0.0f32;
    for beat in &perf.beats {
        let tl = build_viseme_timeline(&beat.text, beat.speech_rate);
        let dur = tl.duration_secs.max(0.2) + beat.pause_after_secs.max(0.0);
        raw_segments.push((est_total, dur, beat, tl));
        est_total += dur;
    }
    let scale = match total_audio_secs {
        Some(target) if target > 0.1 && est_total > 0.1 => target / est_total,
        _ => 1.0,
    };
    let final_total = (est_total * scale).max(0.2);
    let total_frames = (final_total * fps).round().max(1.0) as usize;

    let mut frames = Vec::with_capacity(total_frames);
    let mut prev_mood = base_mood.clone();
    let mut prev_beat_idx = 0usize;

    for i in 0..total_frames {
        let t = i as f32 / fps;
        let raw_t = t / scale;

        let (beat_idx, seg_start, seg_dur, beat, tl) = raw_segments
            .iter()
            .enumerate()
            .find(|(_, (s, d, _, _))| raw_t >= *s && raw_t < *s + *d)
            .or_else(|| raw_segments.last().map(|last| (raw_segments.len() - 1, last)))
            .map(|(idx, (s, d, b, tl))| (idx, *s, *d, *b, tl))
            .unwrap();

        if beat_idx != prev_beat_idx {
            let mut m = base_mood.clone();
            m.apply_preset(raw_segments[prev_beat_idx].2.mood);
            prev_mood = m;
            prev_beat_idx = beat_idx;
        }

        let mut target_mood = base_mood.clone();
        target_mood.apply_preset(beat.mood);
        let local_t = (raw_t - seg_start) * scale;
        let blend = (local_t / 0.15).clamp(0.0, 1.0);
        let ease = blend * blend * (3.0 - 2.0 * blend);

        let mut blended = target_mood.clone();
        blended.smile = lerp(prev_mood.smile, target_mood.smile, ease);
        blended.frown = lerp(prev_mood.frown, target_mood.frown, ease);
        blended.brow_raise = lerp(prev_mood.brow_raise, target_mood.brow_raise, ease);
        blended.brow_furrow = lerp(prev_mood.brow_furrow, target_mood.brow_furrow, ease);

        let local_viseme_t = (raw_t - seg_start).clamp(0.0, seg_dur);
        let speaking = local_viseme_t < tl.duration_secs;
        let viseme = if speaking {
            tl.sample(local_viseme_t)
        } else {
            Viseme::REST
        };
        let blink = if (t % 4.0) > 3.74 {
            let u = ((t % 4.0) - 3.74) / 0.26;
            (u * std::f32::consts::PI).sin().clamp(0.0, 1.0)
        } else {
            0.0
        };

        let mut fp = NeuralFrameParams::from_state(
            &blended,
            viseme,
            t,
            speaking,
            blink,
            beat.gaze_offset,
            enable_prosody,
        );
        // Transient nod/shake accents near the start of each beat.
        let impulse_env = (-local_t * 3.5).exp();
        fp.pitch_deg = (fp.pitch_deg + beat.nod_amount * 7.5 * (local_t * 9.0).sin().abs() * impulse_env)
            .clamp(-45.0, 45.0);
        fp.yaw_deg = (fp.yaw_deg + beat.shake_amount * 8.0 * (local_t * 13.0).sin() * impulse_env)
            .clamp(-45.0, 45.0);
        frames.push(fp);
    }
    frames
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_directed_script_beats_and_builds_bounded_timeline() {
        let perf = parse_directed_script(
            "[mood:happy] Hello Kirk! [nod] [pause:250ms] [mood:skeptical gaze:up_left] Checking VRAM now.",
            MoodPreset::Neutral,
            1.0,
        );
        assert!(perf.beats.len() >= 2);
        assert!(!perf.clean_full_script.contains('['));
        assert_eq!(perf.beats[0].mood, MoodPreset::Happy);
        let last = perf.beats.last().unwrap();
        assert_eq!(last.mood, MoodPreset::Skeptical);
        assert!(last.gaze_offset[0] < -0.2);

        let frames = build_directed_neural_timeline(&perf, &MoodParams::default(), 25.0, true, Some(4.0));
        assert_eq!(frames.len(), 100);
        for f in &frames {
            assert!(f.pitch_deg.is_finite() && f.yaw_deg.is_finite() && f.gaze_x.is_finite());
            assert!((-45.0..=45.0).contains(&f.pitch_deg));
            assert!((-1.0..=1.0).contains(&f.gaze_x));
        }
        assert!(frames[95].gaze_x < frames[5].gaze_x);
    }
}
