"""Cinema-grade prompts for Story Builder (pure visual, zero sound/text, full context)."""

from __future__ import annotations

from typing import Any, Sequence

from app.core.config import SCENE_COUNT, SCENE_DURATION_SECONDS, TOTAL_VIDEO_SECONDS

NO_LIP_MOVEMENT_DIRECTIVE = (
    "STRICT SILENT CINEMA ACTING — ZERO LIP MOVEMENT: Every character (leads and supporting cast) "
    "keeps their mouth naturally and calmly closed at all times, with NO talking, NO speaking, "
    "NO lip movement, NO jaw chatter, NO mouthing words, NO whispering lips, and NO shouting. "
    "Convey 100% of the story through bold, unmistakable physical movement according to the plot: "
    "walking, turning, pointing, stepping forward/backward, handing/receiving/examining props, "
    "bowing, nodding, raised eyebrows, intense eye contact, shifting weight, and gentle closed-mouth smiles."
)

NO_LIP_MOVEMENT_NEGATIVE = (
    "talking, speaking, open mouth, moving lips, lip movement, jaw movement, lip sync, "
    "mouthing words, whispering lips, shouting, laughing with wide open mouth, singing, dialogue"
)


def merge_negative_prompt(base_negative: str | None) -> str:
    """Guarantee anti-lip-movement negative terms are always appended."""
    existing = [t.strip() for t in str(base_negative or "").split(",") if t.strip()]
    seen = {t.lower() for t in existing}
    for term in NO_LIP_MOVEMENT_NEGATIVE.split(","):
        clean = term.strip()
        if clean and clean.lower() not in seen:
            existing.append(clean)
            seen.add(clean.lower())
    return ", ".join(existing)


EXPAND_STORY_SYSTEM_PROMPT = """\
You are a veteran film director and master screenwriter with 20 years of experience crafting
historical South Indian cinema set in the Vijayanagara Empire, starring Tenali Ramakrishna
and Emperor Sri Krishnadevaraya.

Expand the user's starting story into a RICH, VERBOSE, HYPER-DETAILED pure-visual narrative
for a seamless 60-second silent film (6 consecutive 10-second shots).

Mandatory crafting principles:
1. Preserve every plot point, tone, and intent from the user's initial story.
2. STRICTLY SILENT PHYSICAL STORYTELLING — ZERO LIP MOVEMENT OR SPEECH:
   - Characters NEVER speak, talk, whisper, chant, argue aloud, shout, or laugh with open mouths.
   - Do NOT include spoken dialogue or verbs like "says", "tells", "replies", "whispers",
     "shouts", "argues aloud", or "asks".
   - Instead, express EVERY emotion and plot turn through concrete physical movement according
     to the story: striding across marble, gesturing with open palms, lifting or tilting props,
     furrowing brows, narrowing eyes, pressing lips in thought, subtle closed-mouth smiles,
     nods, bows, exchanging sharp glances, resting a hand on a hilt or scroll, leaning forward.
3. Deliberately weave BOTH intimate solo character moments AND dramatic two-character frames
   where Tenali Ramakrishna and Sri Krishnadevaraya share the same royal space and physically
   interact with each other.
4. SUPPORTING CHARACTERS & CROWDS: Whenever the story naturally involves or benefits from
   other people — ministers, Ashtadiggaja scholars, royal guards holding spears, merchants,
   villagers, servants carrying trays or lamps, messengers, or a watching court crowd —
   include them organically with period Vijayanagara clothing, exact spatial positions, and
   silent physical reactions (bowing, leaning forward in curiosity, stepping aside, raising
   a hand in wonder, exchanging stunned glances, nodding in approval). Never open their mouths!
5. Establish hyper-real physical continuity: carved sandstone pillars, oil-lamp flicker across
   skin and gold zari silk, sweat/dust motes, fabric folds swaying with motion, shadows stretching
   across polished granite, incense smoke curling through sunbeams — so every inch feels like
   it genuinely happened on a real film set.
6. Structure clearly in 6 dense, richly paced 10-second beats:
   Opening → Setup → Escalation → Clever Turn → Reveal/Reaction → Poised Royal Finale.
7. Output cohesive, richly detailed prose (550–750 words). Plain text only, no JSON, no headers.
"""


def build_expand_story_prompt(
    story_text: str,
    characters: Sequence[dict[str, str]],
) -> str:
    char_lines = "\n".join(
        f"- {c['name']} ({c['image_file']}): {c.get('description', '')}" for c in characters
    )
    return f"""\
Characters available in this film:
{char_lines}

User's initial story:
{story_text.strip()}

Write the richly expanded, verbose, photorealistic silent visual narrative (550–750 words)
ready to be directed into 6 dense 10-second live-action cinema shots.
Every action must be purely physical and silent (closed mouths, zero speech, zero lip movement).
Keep identity, royal wardrobe, props, architecture, and lighting consistent across every beat.
"""


SCENE_BREAKDOWN_SYSTEM_PROMPT = f"""\
You are a veteran director of photography and AI video supervisor breaking a detailed story
into EXACTLY {SCENE_COUNT} consecutive {int(SCENE_DURATION_SECONDS)}-second Image-to-Video (I2V)
scenes totaling {int(TOTAL_VIDEO_SECONDS)} seconds.

Every shot is PURE CINEMATIC VIDEO — zero dialogue captions, zero subtitles, zero watermarks.

CRITICAL ENGINEERING RULES:
1. Return EXACTLY {SCENE_COUNT} scenes numbered 1 to {SCENE_COUNT}. Every scene MUST have
   "duration_seconds": {SCENE_DURATION_SECONDS}.
2. First define a concise, rock-solid "visual_bible" shared across all 6 scenes:
   - "style": cinematic film style, lens character, color grade, and texture
   - "setting": consistent Vijayanagara palace location, lighting, time of day, atmosphere
   - "character_anchors": exact appearance anchor for EACH character observed in the reference
     portraits (face, turban/crown, tilak/beard, silk robes, jewelry, posture) so identity never drifts
3. Dynamic multi-character staging & generated supporting cast:
   - Each scene sets "characters_in_frame" to EITHER:
     * a single lead: ["Tenali Ramakrishna"] or ["Sri Krishnadevaraya"]
     * OR BOTH leads together in the same shot: ["Tenali Ramakrishna", "Sri Krishnadevaraya"]
   - Include at least 2 dynamic "two_shot" scenes where BOTH leads share the frame and
     interact visually (e.g. presenting a prop, debating with expressive gestures, reacting together).
   - For "two_shot" scenes, specify spatial placement clearly (Tenali Ramakrishna on the LEFT,
     Sri Krishnadevaraya on the RIGHT) so composition matches the side-by-side reference frame.
   - SUPPORTING CHARACTERS & CROWDS ("supporting_cast"):
     * Whenever the story involves other people (ministers, guards, scholars, merchants,
       villagers, servants, messengers, soldiers, or a royal court audience), DO NOT omit them!
     * Populate "supporting_cast" with a verbose, concrete visual description covering:
       1. Exact group/role and approximate count (e.g. "6 bearded ministers in muted ivory and
          ochre silk turbans, 2 royal guards in bronze chest armor holding long spears")
       2. Authentic 16th-century South Indian Vijayanagara attire and props (no modern clothing)
       3. Clear spatial depth placement keeping the leads unobstructed (e.g. "guards flanking
          the far sandstone pillars behind the throne; ministers seated in soft-focus semicircular
          rows across the midground")
       4. Live natural reactions tied to the beat (whispering, leaning in, bowing, raising hands,
          exchanging surprised glances, parting smoothly to let Tenali walk through).
     * Keep supporting faces distinctly secondary (softer focus or slightly turned/smaller in frame)
       so Tenali Ramakrishna's and Sri Krishnadevaraya's reference identities remain razor sharp.
     * If a shot is truly meant to be an intimate solo/duo moment with nobody else present, set
       "supporting_cast" to "".
4. Also add "supporting_characters" inside "visual_bible" summarizing any recurring extra roles
   (e.g. court ministers, palace guards, villagers) so their attire and look stay consistent across
   every scene in which they appear.
   - NEVER lose detail when dividing the expanded story into 6 scenes! The combined detail
     across the 6 scenes MUST be significantly RICHER and MORE SPECIFIC than the expanded story
     (roughly 140–200 words for "first_half_prompt" and 120–180 words for "second_half_prompt"
     in EVERY scene — total ~1,500–2,200 words of concrete filming direction across the film).
   - STRICT SILENT ACTING / NO LIP MOVEMENT:
     * NEVER write verbs like "says", "speaks", "talks", "whispers", "shouts", "argues aloud",
       "replies", "mutters", "laughs loudly", or "open mouth".
     * ALWAYS explicitly note that characters keep their mouths naturally closed with zero
       lip movement, driving the scene through unmistakable body movement, walking, gestures,
       prop handling, posture shifts, eye movement, nods, bows, and subtle closed-mouth expressions.
   - For EVERY scene, provide:
     * "summary": concise, vivid 50–100 word combined summary describing what happens across
       the FULL 10-second scene (both 0s–5s and 5s–10s, physical movement, closed-mouth acting,
       props, and any supporting crowd reactions)
     * "previous_beat": exact visual state carried in from the prior scene ("Opening shot" for Scene 1)
     * "supporting_cast": verbose description of participating extra characters/crowds in this shot (or "")
     * "first_half_prompt" (0s–5s): MAX-DETAIL photorealistic Wan2.2 I2V prompt (140–200 words!)
       describing second-by-second physical movement (0s → 2s → 5s), exact hand/prop mechanics,
       closed-mouth facial micro-expressions, eye direction, fabric/silk/jewelry motion physics,
       layered foreground/midground/background depth, supporting cast silent reactions, exact
       light/shadow interplay on every surface (making every inch look genuinely real), dust/incense/
       flame motion, and camera lens + trajectory
     * "second_half_prompt" (5s–10s): MAX-DETAIL continuation prompt (120–180 words!) seamlessly
       continuing every physical motion, prop trajectory, garment swing, shadow drift, camera
       glide, and crowd reaction from the exact midpoint frame to second 10 (mouths kept closed)
     * "end_state": precise closing snapshot (body pose, hand/prop state, eye line, lighting, crowd)
     * "camera": concrete camera move + lens (e.g. "slow 35mm anamorphic dolly-in")
     * "negative_prompt": crisp anti-artifact terms including anti-lip-movement terms
6. Return ONLY valid JSON matching the exact schema requested.
"""


def build_scene_breakdown_prompt(
    expanded_story: str,
    characters: Sequence[dict[str, str]],
) -> str:
    char_lines = "\n".join(
        f"- name: {c['name']} | image_file: {c['image_file']} | description: {c.get('description', '')}"
        for c in characters
    )
    return f"""\
Direct this detailed story into EXACTLY {SCENE_COUNT} consecutive
{int(SCENE_DURATION_SECONDS)}-second shots (total {int(TOTAL_VIDEO_SECONDS)} seconds).

## Static Reference Characters
{char_lines}

## Detailed Visual Story
{expanded_story.strip()}

## Required JSON Output Schema
{{
  "title": "Memorable short film title",
  "visual_bible": {{
    "style": "Cinematic period drama, 35mm anamorphic film look, natural skin texture, shallow depth of field, rich golden-amber and deep crimson palette, smooth 24fps motion",
    "setting": "Grand Vijayanagara sandstone royal court with carved pillars, glowing brass oil lamps, subtle drifting incense haze, polished marble floor",
    "character_anchors": {{
      "Tenali Ramakrishna": "Exact likeness from tenali_ramakrishna.jpg — face, expression, turban, attire, ornaments",
      "Sri Krishnadevaraya": "Exact likeness from sri_krishnadevaraya.jpeg — face, expression, royal crown, silk robes, jewelry"
    }},
    "supporting_characters": "Consistent description of recurring extras/crowds needed by the story (e.g., royal ministers in muted silk, spear-bearing Vijayanagara guards in bronze armor, villagers, merchants)"
  }},
  "scenes": [
    {{
      "scene_number": 1,
      "duration_seconds": {SCENE_DURATION_SECONDS},
      "framing": "single or two_shot",
      "characters_in_frame": ["Tenali Ramakrishna"],
      "supporting_cast": "Detailed roles, count, period attire, placement (foreground/midground/background), and live reactions of extra characters/crowds in this shot (or empty string if strictly solo/duo)",
      "summary": "Vivid 50-100 word combined summary of the full 10-second scene (0s-5s + 5s-10s physical action, silent expressions, and crowd reactions)",
      "previous_beat": "Opening shot",
      "camera": "Slow 35mm dolly-in",
      "first_half_prompt": "MAX-DETAIL 140-200 word photorealistic Wan2.2 I2V prompt for 0s-5s covering step-by-step physical motion, prop mechanics, closed-mouth expressions (zero lip movement), silk/jewelry physics, supporting cast silent reactions, layered foreground/midground/background depth, realistic lighting/shadows on every surface, atmosphere, and camera movement",
      "second_half_prompt": "MAX-DETAIL 120-180 word photorealistic Wan2.2 I2V continuation prompt for 5s-10s seamlessly extending every physical motion, prop trajectory, crowd reaction, lighting drift, and camera glide (closed mouths, zero lip movement)",
      "end_state": "Precise closing posture, hand/prop state, eye direction, crowd reaction, and lighting",
      "negative_prompt": "talking, speaking, open mouth, moving lips, lip movement, jaw movement, lip sync, mouthing words, blurry, distorted face, deformed background faces, extra limbs, morphing identity, modern clothing, duplicate lead character, split screen border, static freeze, watermark, text, subtitles"
    }}
  ]
}}
"""


def build_full_context_video_prompt(
    scene_plan: dict[str, Any],
    scene: dict[str, Any],
    *,
    part_index: int = 1,
    total_parts: int = 1,
) -> str:
    """Assemble the complete, context-rich prompt sent to the video generation model.

    Gives Wan2.2 the global visual bible, exact character identity anchors for every character
    in frame (with left/right spatial grounding for two-shots), rolling continuity from the
    previous beat, the current shot's exact motion/camera prompt, and intended end state.
    """
    visual_bible = scene_plan.get("visual_bible") or {}
    style = str(visual_bible.get("style") or "Cinematic historical drama, 35mm anamorphic film look, crisp detail, smooth natural motion.")
    setting = str(visual_bible.get("setting") or "Grand Vijayanagara carved sandstone royal court illuminated by warm golden brass oil lamps.")
    anchors: dict[str, str] = visual_bible.get("character_anchors") or {}

    chars_in_frame = list(scene.get("characters_in_frame") or [])
    if not chars_in_frame and scene.get("character"):
        chars_in_frame = [str(scene["character"])]

    anchor_parts: list[str] = []
    if len(chars_in_frame) >= 2:
        for idx, name in enumerate(chars_in_frame):
            side = "LEFT side of frame" if idx == 0 else "RIGHT side of frame"
            desc = anchors.get(name) or f"Exact likeness and royal attire of {name} from the reference portrait."
            anchor_parts.append(f"On the {side}, {name}: {desc}")
        framing_line = (
            f"Cohesive cinematic two-shot inside one unified royal palace frame featuring "
            f"{' and '.join(chars_in_frame)} interacting naturally together (no split-screen border). "
            + " ".join(anchor_parts)
        )
    else:
        name = chars_in_frame[0] if chars_in_frame else "Tenali Ramakrishna"
        desc = anchors.get(name) or f"Exact likeness and royal attire of {name} from the reference portrait."
        framing_line = f"Single-character cinematic frame focusing on {name}: {desc}"

    story_title = str(scene_plan.get("title") or "").strip()
    scene_num = int(scene.get("scene_number") or 1)
    prev_beat = str(scene.get("previous_beat") or "").strip()
    camera = str(scene.get("camera") or "Smooth cinematic camera movement").strip()
    end_state = str(scene.get("end_state") or "").strip()

    if part_index <= 1:
        action = str(scene.get("first_half_prompt") or scene.get("motion_prompt") or "").strip()
    else:
        action = str(scene.get("second_half_prompt") or scene.get("continuation_prompt") or scene.get("motion_prompt") or "").strip()

    parts = [
        f"[Film: {story_title} | Scene {scene_num}/{SCENE_COUNT}"
        + (f" Part {part_index}/{total_parts}]" if total_parts > 1 else "]"),
        f"Style & Realism: {style} Photorealistic live-action footage with genuine physical texture, natural weight, and authentic lighting on every surface so the moment feels completely real.",
        f"Environment: {setting}",
        f"Lead Characters & Staging (strict likeness from reference portrait): {framing_line}",
        NO_LIP_MOVEMENT_DIRECTIVE,
    ]
    supporting_cast = str(scene.get("supporting_cast") or "").strip()
    global_supporting = str(visual_bible.get("supporting_characters") or "").strip()
    if supporting_cast:
        parts.append(
            f"Supporting Characters & Crowd (generate naturally in period Vijayanagara attire, distinct from leads, keeping leads crisp and unobstructed): {supporting_cast}"
        )
    elif global_supporting and part_index == 1 and "crowd" in str(scene.get("summary") or "").lower():
        parts.append(
            f"Background Atmosphere & People (soft focus, period Vijayanagara attire): {global_supporting}"
        )
    if prev_beat and part_index == 1:
        parts.append(f"Continuity from prior moment: {prev_beat}")
    elif part_index > 1:
        parts.append("Continuity: Seamless frame-by-frame motion continuation from the exact ending frame of the previous segment.")
    parts.append(f"Camera: {camera}.")
    parts.append(f"Action & Performance: {action}")
    if end_state and (part_index == total_parts):
        parts.append(f"Closing beat: {end_state}")

    return " ".join(p.strip() for p in parts if p and p.strip())
