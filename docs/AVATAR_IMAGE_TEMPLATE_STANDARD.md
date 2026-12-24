# OpenAvatarStudio Universal Avatar Image-Generation Template Standard

> **Reference Persona:** `KristaNexus` (`app/assets/personas/krista_nexus_studio.jpg` + `krista_nexus_bank/`)
> **Total Canonical Set:** **1 Master Hero Portrait + 10 Borderless 3×3 Grids = 91 Poses**
> **Strict Rule:** **ZERO TEXT ON ANY IMAGE.** No captions, labels, titles, watermarks, numbers, or thick borders.

---

## 1. Compliance Status — `KristaNexus_Standard_91` (100% Complete)

> **STATUS: 100% COMPLIANT (2026-12-24)** — All **11 Masters** (`00` Hero `1536×2048` + `01`–`10` Nine-Grids `1792×2400`) and all **91 individual full-size pose PNGs** (`768×1024`) are generated, corner-cleaned, visually verified **100% text-free**, SHA-256 indexed in `manifest.json`, and stored locally at `app/assets/nexusassistant/KristaNexus_Standard_91/` (gitignored; live 12-state studio pack bundled in `app/assets/personas/`).

- **Identity Anchors (Earliest Canonical `KristaNexus`):** `Nexus_53_Female_Silverhair_field_jacket_and_buckle.png` (`2026-02-03`), `2_nine_grid_image_agentic_03.png` (`2026-02-23`), and `3_nine_grid_image_ai_choice_05.png` (`2026-02-23`).
- **Generated & Replaced Cleanly (Zero Text):**
  - `00_Hero_Master_Portrait.png` (Master anchor, `1536×2048`)
  - `01_Calibration_3D_Angles.png` (9 angles: `0°`, `±15°`, `±30°`, `±45°` yaw, `±15°` pitch)
  - `02_Calibration_Speech_Visemes_And_Blink.png` (8 phonetic speech visemes + `0°` pure neutral blink — live `viseme_ah`, `viseme_ee`, `viseme_oo`, and `closed` also wired into `app/assets/personas/krista_nexus_bank/`)
  - `03_HCEP_Gaze_And_Active_Listening.png` (9 oculomotor gaze & active-listening states)
  - `04_Core_Emotions_FACS.png` (High-res text-free recreation of original low-res Grid 1)
  - `07_Supportive_Empathy_And_Rapport.png` (Text-free replacement for captioned Grid 8)
  - `08_Agentic_Work_And_Presenter.png` (Text-free replacement for Grid 2 + captioned Grid 11)
  - `09_Security_Boundaries_And_Governance.png` (Text-free replacement for captioned Grids 9 & 12)
- **Preserved Clean Early Masters (`1792×2400`, corner-cleaned, zero text):**
  - `05_Conversational_Nuance.png` (from `3_nine_grid_image_ai_choice.png`)
  - `06_Dyadic_Turn_Taking_And_Reactions.png` (from `4_nine_grid_image_ai_choice_extended.png`)
  - `10_High_Dynamic_Extremes.png` (from `5_nine_grid_image_ai_choice_extreme_spectrum.png`)

---

## 2. Global Image-Generator Rules & Copy-Paste Master Header

Prepend this **exact header** to every generation prompt (replacing `[SUBJECT_DESCRIPTION]` and `[WARDROBE]` for each new avatar persona):

```text
MASTER STYLE & CONSISTENCY LOCK:
Photorealistic editorial studio portrait of [SUBJECT_DESCRIPTION — e.g., a 53-year-old woman with shoulder-length wavy silver-grey hair, blue-grey eyes, natural age lines and skin pores, warm composed presence].
Wearing identical [WARDROBE — e.g., crisp off-white collared linen button-down shirt].
Shot on 85mm prime portrait lens, f/2.8, eye-level camera locked straight ahead, consistent head size and shoulder height across every cell, generous margin around hair and shoulders.
Lighting: soft diffused natural daylight window key from camera-left, subtle gentle fill, soft hair rim light, crisp corneal eye catchlights.
Background: clean, smooth, softly blurred bright daylight studio room (neutral warm-grey/ivory bokeh, no busy objects).
Layout: seamless borderless 3x3 photographic grid (or individual 1024x1280 frames) with crisp natural resolution (minimum 2048x2730 total).

NEGATIVE / STRICT EXCLUSIONS:
STRICTLY NO TEXT, NO LETTERS, NO WORDS, NO CAPTIONS, NO TITLES, NO LABELS, NO NUMBERS, NO SUBTITLES, NO LOGOS, NO WATERMARKS, NO CORNER STARS, NO GRAPHIC OVERLAYS, NO UI ELEMENTS, NO SPEECH BUBBLES, NO THICK DIVIDERS OR FRAMES, NO CARTOON OR AIRBRUSHED PLASTIC SKIN.
```

---

## 3. Complete Standard Template List (1 Hero + 10 Nine-Grids = 91 Poses)

### `00_Hero_Master_Portrait` (1 Single Full-Size Frame — `1536×2048` or `2048×2048`)
- Single centered chest-up neutral-warm reference anchor (direct camera eye contact, relaxed slight closed-lip smile, hands out of frame, hair completely inside frame, identical wardrobe & studio lighting). Feed this exact image as the **character identity reference** for Grids 01–10.

### `01_Calibration_3D_Angles` (9 Cells — 3×3 Grid, Neutral Expression, Closed Lips)
1. **Row 1, Col 1:** `0° Front Straight` — head level, eyes directly on camera
2. **Row 1, Col 2:** `+15° Yaw Right` — gentle 3/4 turn, eyes still forward or natural follow
3. **Row 1, Col 3:** `-15° Yaw Left` — gentle 3/4 turn, symmetrical to cell 2
4. **Row 2, Col 1:** `+30° Yaw Right` — clear cheek/ear contour visible
5. **Row 2, Col 2:** `-30° Yaw Left` — symmetrical to cell 4
6. **Row 2, Col 3:** `+45° Yaw Right` — near-profile jawline and ear clearly lit
7. **Row 3, Col 1:** `-45° Yaw Left` — symmetrical to cell 6
8. **Row 3, Col 2:** `+15° Pitch Up` — chin slightly raised, underside of nose/jaw visible
9. **Row 3, Col 3:** `-15° Pitch Down` — chin slightly tucked, forehead/crown visible

### `02_Calibration_Speech_Visemes_And_Blink` (9 Cells — `0°` Head, Neutral Emotion)
1. **Row 1, Col 1:** `Rest / Bilabial (M, B, P)` — lips gently closed, relaxed jaw
2. **Row 1, Col 2:** `Pre-Speech Inhale Part` — lips softly parted ~4 mm, attentive eyes
3. **Row 1, Col 3:** `Open Vowel (AH)` — jaw dropped naturally, upper & lower teeth softly visible
4. **Row 2, Col 1:** `Wide Vowel (EE)` — lips stretched laterally, neat upper teeth edge visible
5. **Row 2, Col 2:** `Rounded Vowel (OO)` — tight forward lip pucker, narrow dark opening
6. **Row 2, Col 3:** `Open-Round Vowel (OH)` — oval rounded mouth opening, dropped jaw
7. **Row 3, Col 1:** `Labiodental (F, V)` — upper front teeth lightly resting on lower lip
8. **Row 3, Col 2:** `Coronal / Dental (TH, L, S)` — lips slightly open, tongue tip just behind teeth
9. **Row 3, Col 3:** `Pure Neutral Blink` — both eyelids completely and naturally closed, lashes resting, relaxed neutral lips

### `03_HCEP_Gaze_And_Active_Listening` (9 Cells — `0°` Head, Direct Studio Framing)
1. **Row 1, Col 1:** `Direct Social Eye Contact` — centered irises, relaxed warm focus
2. **Row 1, Col 2:** `Gaze Up-Left (Memory / UKS Recall)` — eyes shifted up-left, head level, thoughtful brow
3. **Row 1, Col 3:** `Gaze Up-Right (Visual Synthesis)` — eyes shifted up-right, head level, creative focus
4. **Row 2, Col 1:** `Gaze Down (Reflective Empathy)` — eyes softly lowered, gentle composed face
5. **Row 2, Col 2:** `Gaze Hard Left` — eyes tracking left edge while head stays centered
6. **Row 2, Col 3:** `Gaze Hard Right` — eyes tracking right edge while head stays centered
7. **Row 3, Col 1:** `Active-Listening Warm Micro-Smile` — soft attentive chin drop, gentle eyes
8. **Row 3, Col 2:** `Analytical Micro-Squint` — subtle lower-lid tighten, focused "tell me more" interest
9. **Row 3, Col 3:** `Polite Yield / Barge-In Pause` — subtle attentive brow lift, lips softly parted ready to listen

### `04_Core_Emotions_FACS` (9 Cells — Re-Generate at High Resolution, Text-Free)
1. **Row 1, Col 1:** `Joyful / Laughing` — wide Duchenne smile, crinkled eye corners, visible teeth
2. **Row 1, Col 2:** `Sympathetic / Sad` — inner brows raised, gentle downturned lip corners, soft wet eyes
3. **Row 1, Col 3:** `Angry / Stern` — lowered furrowed brows, firm pressed lips, intense gaze
4. **Row 2, Col 1:** `Shocked / Surprised` — high arched brows, wide open eyes, open "O" mouth
5. **Row 2, Col 2:** `Thoughtful / Pondering` — slight upward gaze, gentle chin rest on fingers
6. **Row 2, Col 3:** `Confident / Smirking` — poised asymmetric half-smile, steady gaze
7. **Row 3, Col 1:** `Concerned / Worried` — furrowed knitted inner brows, slightly parted tense lips
8. **Row 3, Col 2:** `Warm / Content` — authentic closed-lip gentle conversational smile (studio anchor!)
9. **Row 3, Col 3:** `Peaceful / Serene` — relaxed forehead, gentle breath, calm pleasant closed-lip expression

### `05_Conversational_Nuance` (9 Cells — Keep Clean Reference Structure, Text-Free)
1. **Row 1, Col 1:** `Wistful` — soft nostalgic half-smile, slightly distant gentle gaze
2. **Row 1, Col 2:** `Skeptical` — head slightly tilted, one brow lifted, lips pursed sideways
3. **Row 1, Col 3:** `Relieved` — eyes softly closing on exhale, shoulders dropping, peaceful mouth
4. **Row 2, Col 1:** `Determined` — firm set jaw, focused level gaze, subtle forward energy
5. **Row 2, Col 2:** `Amused` — sparkling eyes, suppressed knowing smile
6. **Row 2, Col 3:** `Overwhelmed / Brief Reset` — gentle hands near cheeks or temples, momentary pause
7. **Row 3, Col 1:** `Encouraging` — open bright smile with slight brow lift
8. **Row 3, Col 2:** `Curious` — raised brows, attentive head tilt, engaged bright eyes
9. **Row 3, Col 3:** `Calm Neutral Focus` — poised closed-lip listening rest (neutral anchor!)

### `06_Dyadic_Turn_Taking_And_Reactions` (9 Cells — Text-Free)
1. **Row 1, Col 1:** `Stressed / Processing Load` — fingertips lightly resting on temples, eyes closed
2. **Row 1, Col 2:** `Explaining / Open Palm` — one hand raised palm-up in clear conversation gesture
3. **Row 1, Col 3:** `Doubtful / Questioning Tilt` — pronounced head tilt, raised eyebrow, slight lip part
4. **Row 2, Col 1:** `Looking Aside / Checking Context` — poised glance off-axis as if reading a side window
5. **Row 2, Col 2:** `Waiting / Patient Idle` — chin resting calmly on hand, attentive patient expression
6. **Row 2, Col 3:** `Playful Wink` — crisp asymmetric right-eye wink with warm knowing smile
7. **Row 3, Col 1:** `Realization ("Aha!")` — lifted brows, bright widened eyes, lips softly opening
8. **Row 3, Col 2:** `Welcoming / Greeting` — warm open smile, hand extending gently forward
9. **Row 3, Col 3:** `Quiet Success / Confirmation` — beaming smile, subtle reassuring fist or nod

### `07_Supportive_Empathy_And_Rapport` (9 Cells — Re-Generate 100% TEXT-FREE)
1. **Row 1, Col 1:** `Deep Empathy (Hand Over Heart)` — gentle palm over sternum, compassionate soft smile
2. **Row 1, Col 2:** `Reassuring Lean-In` — warm composed eye contact, slight supportive head tilt
3. **Row 1, Col 3:** `Focused Open-Hand Explaining` — both palms gently framed forward at chest height
4. **Row 2, Col 1:** `Encouraging Bright Nod` — warm beaming smile, uplifted brows
5. **Row 2, Col 2:** `Questioning Curiosity` — tilted head, open attentive eyebrows
6. **Row 2, Col 3:** `Celebrating (Subtle Thumbs Up)` — joyful authentic smile, natural thumbs-up gesture
7. **Row 3, Col 1:** `Recognizing a Trusted Friend` — playful knowing half-wink and soft smile
8. **Row 3, Col 2:** `Confidential Whisper Cue` — hand cupped lightly beside mouth, conspiratorial warmth
9. **Row 3, Col 3:** `Quiet Alignment / Knowing Nod` — calm steady eyes, poised subtle closed-lip smile

### `08_Agentic_Work_And_Presenter` (9 Cells — Re-Generate 100% TEXT-FREE)
1. **Row 1, Col 1:** `Working at Laptop` — eyes focused downward, hands lightly on keyboard edge
2. **Row 1, Col 2:** `Error Caught / Caution` — fingers gently near lips, alert concerned gaze
3. **Row 1, Col 3:** `Reading Logs / Deep Focus` — calm serious brow, steady direct eye focus
4. **Row 2, Col 1:** `Analyzing / Hand on Chin` — thumb/forefinger lightly under chin, upward contemplative gaze
5. **Row 2, Col 2:** `Presenting Side Data` — gesturing gracefully outward with one open hand to camera-right
6. **Row 2, Col 3:** `Guiding Step-by-Step` — clean pointing gesture toward side space with warm smile
7. **Row 3, Col 1:** `Open Transparency Gesture` — both open palms presented outward symmetrically
8. **Row 3, Col 2:** `Welcoming Group / Wide Open Arms` — broad warm welcoming smile, open posture
9. **Row 3, Col 3:** `Announcing Result / Light Applause` — bright smile, hands gently clapping/meeting

### `09_Security_Boundaries_And_Governance` (9 Cells — Re-Generate 100% TEXT-FREE)
1. **Row 1, Col 1:** `Stop / Boundary Hand` — calm firm palm raised forward, composed neutral expression
2. **Row 1, Col 2:** `Privacy Mode / Arms Crossed` — poised guarded posture, eyes looking slightly aside
3. **Row 1, Col 3:** `Secure Focus / Hands Clasped` — elbows settled, fingertips bridged, unwavering gaze
4. **Row 2, Col 1:** `Discretion / Finger to Lips` — calm index finger gently against lips, serene serious eyes
5. **Row 2, Col 2:** `Firm Polite Refusal` — subtly pressed lips, composed steady head upright
6. **Row 2, Col 3:** `System Offline / Disengaging` — peaceful lowered eyelids, withdrawn calm stillness
7. **Row 3, Col 1:** `Authoritative Guidance` — measured pointing gesture forward, poised confident brows
8. **Row 3, Col 2:** `Stewardship / Truthfulness` — open palm placed calmly over heart, clear transparent gaze
9. **Row 3, Col 3:** `Long-Term Vision / Horizon Gaze` — warm lifted head, hand gesturing gently upward/outward

### `10_High_Dynamic_Extremes` (9 Cells — Optional Dramatic Range, Text-Free)
1. **Row 1, Col 1:** `Overjoyed / Deep Gratitude` — both hands gently over chest, radiant open smile
2. **Row 1, Col 2:** `Frustrated / Tense Clench` — raised clenched hands, taut brows, bared grit
3. **Row 1, Col 3:** `Total Panic / Meltdown` — both hands pulling lightly near sides of head, wide shout
4. **Row 2, Col 1:** `Manic / Playful Glitch` — eccentric wide grin, lifted playful clawed hands
5. **Row 2, Col 2:** `Absolute Serenity / Nirvana` — eyes peacefully closed, open upward palms, subtle smile
6. **Row 2, Col 3:** `Hard Reject / Push Away` — one palm pushing outward, forehead creased, averted grimace
7. **Row 3, Col 1:** `Mind-Blown / Astonished` — both hands framing cheeks, jaw dropped in awe
8. **Row 3, Col 2:** `Exhausted / Powering Down` — head softly tilted, heavy tired eyelids, quiet sigh
9. **Row 3, Col 3:** `Victory / Double Peace Sign` — massive bright grin, both hands flashing peace signs

---

## 4. Recommended Export & File Naming Convention

For seamless automatic ingestion by OpenAvatarStudio (`app/src/photoreal_portrait.rs` + `build_krista_nexus_pack.py`):
- **Preferred:** Export **master grid PNGs** at `>= 2048×2730` (or individual PNGs at `1024×1280`+).
- **Naming:** `<persona_id>_grid_01_angles.png` … `<persona_id>_grid_10_extremes.png` (and `<persona_id>_hero_00.png`).
- **Keep cell borders seamless/minimal** (no thick white gutters) and **strictly zero text overlays**.
