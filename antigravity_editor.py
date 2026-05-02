#!/usr/bin/env python3
"""
Antigravity Stage 2 — Clip Editor
==================================
Reads the Stage 1 manifest.json and transforms each raw 75s clip into a
viral-ready vertical video with 4 editing algorithms:

  1. Hook-First Sequencing  (3s scroll-stopper + cross-dissolve)
  2. Dynamic Zoom           (1.0x → 1.15x linear, center-cropped 9:16)
  3. Kinetic Captioning     (.ass subtitles, keyword color-shifting)
  4. Visual Pop             (+12% saturation, S-curve contrast)

Usage:
    python antigravity_editor.py
    python antigravity_editor.py --manifest staging/raw_clips/manifest.json
"""

import os
import sys
import json
import subprocess
import logging
import re
import argparse
from pathlib import Path

import config

# ─── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-7s │ %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("antigravity.editor")


# ═══════════════════════════════════════════════════════════════════════════════
#  Utilities
# ═══════════════════════════════════════════════════════════════════════════════

def probe_video(filepath: str) -> dict:
    """Probe video for duration, width, height, fps via ffprobe."""
    cmd = [
        config.FFPROBE_CMD, "-v", "quiet",
        "-print_format", "json",
        "-show_streams", "-show_format",
        filepath,
    ]
    result = subprocess.run(cmd, capture_output=True, check=True)
    data = json.loads(result.stdout)

    vs = next((s for s in data.get("streams", []) if s["codec_type"] == "video"), {})
    duration = float(data.get("format", {}).get("duration", 0))
    width = int(vs.get("width", 1920))
    height = int(vs.get("height", 1080))

    fps_str = vs.get("r_frame_rate", "30/1")
    num, den = map(int, fps_str.split("/"))
    fps = round(num / den, 3) if den else 30.0

    return {"duration": duration, "width": width, "height": height, "fps": fps}


def fmt_ass_time(seconds: float) -> str:
    """Format seconds to ASS timestamp H:MM:SS.cc."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    cs = int((seconds % 1) * 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


# ═══════════════════════════════════════════════════════════════════════════════
#  Algorithm 1 — Hook-First Sequencing (Scroll-Stopper)
# ═══════════════════════════════════════════════════════════════════════════════

def build_linear_sequence(input_path: str, output_path: str):
    """
    Apply uniform speed adjustment to the clip.
    Outputs a near-lossless intermediate for further processing.
    """
    speed = getattr(config, "SPEED_CONTEXT", 1.5)

    vf = f"[0:v]setpts=PTS/{speed},fps=30[vout]"
    af = f"[0:a]asetrate=48000*{speed},aresample=48000[aout]"

    cmd = [
        config.FFMPEG_CMD, "-y", "-i", input_path,
        "-filter_complex", f"{vf};{af}",
        "-map", "[vout]", "-map", "[aout]",
        "-c:v", "libx264", "-crf", "10", "-preset", "fast",
        "-c:a", "aac", "-b:a", "192k",
        output_path,
    ]
    log.info("    ① Applying uniform speed …")
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        log.error(f"    ✗ Speed adjustment failed:\n{result.stderr.decode()[-500:]}")
        raise RuntimeError("Speed adjustment failed")
    log.info("    ✓ Applied uniform speed")


# ═══════════════════════════════════════════════════════════════════════════════
#  Algorithm 3 — Kinetic Captioning Engine
# ═══════════════════════════════════════════════════════════════════════════════

def transcribe_audio(filepath: str) -> list[dict]:
    """Transcribe audio with faster-whisper, returning word-level timestamps."""
    from faster_whisper import WhisperModel

    log.info("    ③ Transcribing audio (whisper medium) …")
    model = WhisperModel("medium", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(
        filepath, 
        word_timestamps=True,
        beam_size=5,
        condition_on_previous_text=False
    )

    words = []
    for seg in segments:
        if seg.words:
            for w in seg.words:
                words.append({"word": w.word.strip(), "start": w.start, "end": w.end})

    log.info(f"    ✓ Transcribed {len(words)} words")
    return words


def generate_ass(words: list[dict], duration: float, output_path: str):
    """
    Generate .ass subtitle file with kinetic captioning:
    - 1-2 words per event
    - Keywords color-shifted to yellow
    - Heavy sans-serif, white fill, black outline, center-screen
    """
    import pysubs2

    subs = pysubs2.SSAFile()
    subs.info["PlayResX"] = str(config.OUTPUT_WIDTH)
    subs.info["PlayResY"] = str(config.OUTPUT_HEIGHT)

    # Default style — white text, black outline, center
    default_style = pysubs2.SSAStyle(
        fontname=config.CAPTION_FONT,
        fontsize=config.CAPTION_FONTSIZE,
        primarycolor=pysubs2.Color(255, 255, 255, 0),   # White fill
        outlinecolor=pysubs2.Color(0, 0, 0, 0),         # Black outline
        backcolor=pysubs2.Color(0, 0, 0, 128),
        outline=config.CAPTION_OUTLINE_PX,
        shadow=0,
        alignment=5,  # Center-screen
        bold=True,
        marginl=40, marginr=40,
    )
    subs.styles["Default"] = default_style

    keywords = set(config.CAPTION_KEYWORDS)
    # ASS keyword color override tag (BGR format)
    keyword_tag = r"{\c" + config.CAPTION_KEYWORD_COLOR + "}"
    white_tag = r"{\c" + config.CAPTION_DEFAULT_COLOR + "}"

    # Group words into 1-2 word chunks
    max_words = config.CAPTION_WORDS_PER_EVENT
    chunks = []
    i = 0
    while i < len(words):
        end_idx = min(i + max_words, len(words))
        chunk_words = words[i:end_idx]
        chunks.append(chunk_words)
        i = end_idx

    for chunk in chunks:
        start_ms = int(chunk[0]["start"] * 1000)
        end_ms = int(chunk[-1]["end"] * 1000)

        # Build text with keyword color-shifting and emoji injection
        parts = []
        for w in chunk:
            clean = re.sub(r'[^\w]', '', w["word"]).lower()
            word_str = w['word'].upper()
            
            # Inject emoji if keyword matches
            if clean in getattr(config, "EMOJI_MAP", {}):
                emoji = config.EMOJI_MAP[clean]
                word_str = f"{word_str} {emoji}"
                
            if clean in keywords:
                parts.append(f"{keyword_tag}{word_str}{white_tag}")
            else:
                parts.append(word_str)

        text = " ".join(parts)
        anim_tag = r"{\fscx0\fscy0\t(0,50,\fscx110\fscy110)\t(50,100,\fscx100\fscy100)}"
        text = f"{anim_tag}{text}"
        event = pysubs2.SSAEvent(
            start=start_ms, end=end_ms, text=text, style="Default"
        )
        subs.events.append(event)

    subs.save(output_path)
    log.info(f"    ✓ Generated .ass with {len(subs.events)} caption events")
    return output_path


# ═══════════════════════════════════════════════════════════════════════════════
#  Algorithms 2 & 4 — Dynamic Zoom + Visual Pop (Single FFmpeg Pass)
# ═══════════════════════════════════════════════════════════════════════════════

def apply_zoom_color_subs(input_path: str, ass_path: str | None,
                          output_path: str, probe: dict):
    """
    Single ffmpeg pass applying:
      - Dynamic zoom 1.0x → 1.15x (center-cropped to 9:16)
      - +12% saturation boost
      - S-curve contrast
      - .ass subtitle burn-in
    """
    dur = probe["duration"]
    w, h = probe["width"], probe["height"]
    ow, oh = config.OUTPUT_WIDTH, config.OUTPUT_HEIGHT
    z_start = config.ZOOM_START
    z_end = config.ZOOM_END
    sat = config.SATURATION_BOOST

    # Compute base center-crop dimensions for 9:16 from source
    # For 16:9 source → 9:16: crop width = height * 9/16
    target_aspect = ow / oh  # 0.5625
    src_aspect = w / h

    if src_aspect > target_aspect:
        # Source is wider — crop width, keep height
        base_crop_h = h
        base_crop_w = int(h * target_aspect)
    else:
        # Source is taller — crop height, keep width
        base_crop_w = w
        base_crop_h = int(w / target_aspect)

    # Dynamic zoom using static crop + zoompan filter
    # FFmpeg 'crop' cannot accept time variables in its w/h expressions.
    static_crop = f"crop={base_crop_w}:{base_crop_h}:(iw-{base_crop_w})/2:(ih-{base_crop_h})/2"
    
    out_fps = min(probe["fps"], 30)
    zoompan_filter = (
        f"zoompan=z='{z_start}+({z_end}-{z_start})*(time/{dur})'"
        f":d=1:x='iw/2-(iw/zoom)/2':y='ih/2-(ih/zoom)/2'"
        f":s={ow}x{oh}:fps={out_fps},"
        f"setpts=N/FRAME_RATE/TB"
    )

    # Build filter chain
    filters = [
        static_crop,
        f"fps={out_fps}",
        zoompan_filter,
        f"eq=saturation={sat}",
        f"curves=preset={config.SCURVE_PRESET}",
    ]
    if ass_path and os.path.exists(ass_path):
        # For the ass/subtitles filter, escape special FFmpeg filter chars:
        #   ' → '\''   : → \:   \ → \\   [ → \[   ] → \]   ; → \;   , → \,
        escaped = ass_path
        for ch in ("\\", "'", ":", ";", ",", "[", "]"):
            escaped = escaped.replace(ch, f"\\{ch}")
        filters.append(f"subtitles=filename={escaped}")

    vf = ",".join(filters)

    cmd = [
        config.FFMPEG_CMD, "-y", "-i", input_path,
        "-vf", vf,
        "-c:v", "libx264", "-crf", "18", "-preset", "medium",
        "-c:a", "aac", "-b:a", "192k",
        "-r", str(min(probe["fps"], 30)),
        output_path,
    ]

    log.info("    ②④ Applying dynamic zoom + visual pop + subtitles …")
    log.debug(f"    FFmpeg -vf: {vf}")
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        stderr_text = result.stderr.decode()
        log.error(f"    ✗ FFmpeg failed:\n{stderr_text[-800:]}")
        raise RuntimeError("Zoom/color/subtitle pass failed")
    log.info("    ✓ Final render complete")


# ═══════════════════════════════════════════════════════════════════════════════
#  Pipeline — Process One Clip
# ═══════════════════════════════════════════════════════════════════════════════

def process_clip(clip: dict, raw_dir: str, output_dir: str, work_dir: str, manual_hook: float = None) -> dict:
    """Full Stage 2 pipeline for a single clip."""
    idx = clip["clip_index"]
    raw_path = os.path.join(raw_dir, clip["filename"])

    if not os.path.exists(raw_path):
        log.error(f"  ✗ Raw clip not found: {raw_path}")
        return {**clip, "edit_status": "missing_source"}

    log.info(f"  ┌─ Clip {idx}: {clip['filename']} "
             f"(peak at {clip['peak_timestamp_human']})")

    # Intermediate and output paths
    hooked_path = os.path.join(work_dir, f"hooked_{idx}.mp4")
    ass_path = os.path.join(work_dir, f"captions_{idx}.ass")
    final_name = f"edited_moment_{idx}.mp4"
    final_path = os.path.join(output_dir, final_name)

    try:
        # Step 1: Linear sequencing (speed up)
        build_linear_sequence(raw_path, hooked_path)

        # Step 2: Probe the hooked clip
        hooked_probe = probe_video(hooked_path)

        # Step 3: Transcribe and generate .ass captions
        try:
            words = transcribe_audio(hooked_path)
            if words:
                generate_ass(words, hooked_probe["duration"], ass_path)
            else:
                log.warning("    ⚠ No words transcribed — skipping captions")
                ass_path = None
        except Exception as e:
            log.warning(f"    ⚠ Transcription failed ({e}) — skipping captions")
            ass_path = None

        # Step 4: Dynamic zoom + visual pop + subtitle burn-in
        apply_zoom_color_subs(hooked_path, ass_path, final_path, hooked_probe)

        log.info(f"  └─ ✓ Saved: {final_path}")
        return {
            **clip,
            "edited_filename": final_name,
            "edited_filepath": os.path.abspath(final_path),
            "edit_status": "success",
            "has_captions": ass_path is not None,
        }

    except Exception as e:
        log.error(f"  └─ ✗ Failed: {e}")
        return {**clip, "edit_status": f"failed: {e}"}

    finally:
        # Clean up intermediate
        for f in (hooked_path,):
            if os.path.exists(f):
                os.remove(f)


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Antigravity Stage 2 — Edit raw clips into viral-ready vertical videos.",
    )
    parser.add_argument(
        "--manifest", default=os.path.join(config.OUTPUT_DIR, "manifest.json"),
        help="Path to Stage 1 manifest.json",
    )
    parser.add_argument(
        "--manual-hook", type=float, default=None,
        help="Manually override the hook start time (in seconds). For example, 52 to start the 3s hook at 0:52 of the raw clip.",
    )
    parser.add_argument(
        "--target-clip", type=int, default=None,
        help="Only process the clip with this index. Useful when overriding hooks.",
    )
    args = parser.parse_args()

    log.info("┌──────────────────────────────────────────────────────────┐")
    log.info("│    ANTIGRAVITY STAGE 2 — CLIP EDITOR                    │")
    log.info("│    Hook · Zoom · Captions · Color Pop                   │")
    log.info("└──────────────────────────────────────────────────────────┘")
    log.info("")

    # ── Preflight ──
    if not os.path.exists(args.manifest):
        log.error(f"Manifest not found: {args.manifest}")
        log.error("Run Stage 1 first: python antigravity_extractor.py <VOD_URL>")
        sys.exit(1)

    with open(args.manifest) as f:
        manifest = json.load(f)

    clips = manifest.get("clips", [])
    raw_dir = os.path.dirname(os.path.abspath(args.manifest))
    output_dir = os.path.abspath(config.EDITED_DIR)
    os.makedirs(output_dir, exist_ok=True)

    # Working directory for intermediates (inside staging)
    work_dir = os.path.join(os.path.dirname(output_dir), "work_tmp")
    os.makedirs(work_dir, exist_ok=True)

    log.info(f"  Manifest:  {args.manifest}")
    log.info(f"  Raw clips: {raw_dir}")
    log.info(f"  Output:    {output_dir}")
    log.info(f"  Clips:     {len(clips)}")
    log.info("")

    # ── Process each clip ──
    results = []
    for clip in clips:
        if args.target_clip is not None and clip["clip_index"] != args.target_clip:
            log.info(f"  Skipping clip {clip['clip_index']} (target is {args.target_clip})")
            results.append(clip)
            continue
            
        result = process_clip(clip, raw_dir, output_dir, work_dir, manual_hook=args.manual_hook)
        results.append(result)
        log.info("")

    # ── Write edited manifest ──
    edited_manifest = {
        "source_manifest": os.path.abspath(args.manifest),
        "vod_url": manifest.get("vod_url", ""),
        "editing_config": {
            "hook_duration": config.HOOK_DURATION_SECONDS,
            "crossdissolve": config.HOOK_CROSSDISSOLVE_SECONDS,
            "zoom_range": f"{config.ZOOM_START}x → {config.ZOOM_END}x",
            "output_resolution": f"{config.OUTPUT_WIDTH}x{config.OUTPUT_HEIGHT}",
            "saturation_boost": config.SATURATION_BOOST,
            "contrast_curve": config.SCURVE_PRESET,
        },
        "clips": results,
    }

    manifest_path = os.path.join(output_dir, "edited_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(edited_manifest, f, indent=2)

    # ── Cleanup work dir ──
    try:
        os.rmdir(work_dir)
    except OSError:
        pass

    # ── Summary ──
    success = sum(1 for r in results if r["edit_status"] == "success")
    log.info("┌──────────────────────────────────────────────────────────┐")
    log.info("│    STAGE 2 COMPLETE                                     │")
    log.info("└──────────────────────────────────────────────────────────┘")
    log.info(f"  Edited: {success}/{len(results)} clips")
    log.info(f"  Output: {output_dir}")
    log.info(f"  Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
