#!/usr/bin/env python3
"""
Antigravity Twitch VOD Clip Extractor
======================================
Identifies the top 5 high-retention moments in a Twitch VOD by analyzing
chat velocity spikes, optionally validates them with a vision model, and
extracts 75-second lossless clips using yt-dlp + ffmpeg.

Usage:
    python antigravity_extractor.py <TWITCH_VOD_URL>
    python antigravity_extractor.py <TWITCH_VOD_URL> --dry-run
    python antigravity_extractor.py <TWITCH_VOD_URL> --skip-vision

Environment:
    GEMINI_API_KEY  — (optional) Google Gemini API key for vision validation
"""

import os
import sys
import json
import argparse
import subprocess
import tempfile
import logging
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

import config

# ─── Logging Setup ────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-7s │ %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("antigravity")


# ─── Utility Helpers ──────────────────────────────────────────────────────────

def fmt_time(seconds: float) -> str:
    """Format seconds into HH:MM:SS for human-readable output."""
    return str(timedelta(seconds=int(seconds)))


def check_tool(name: str) -> bool:
    """Check if an external CLI tool is available on PATH."""
    for flag in ("-version", "--version"):
        try:
            subprocess.run(
                [name, flag],
                capture_output=True,
                timeout=10,
            )
            return True  # Binary found (exit code doesn't matter)
        except FileNotFoundError:
            return False
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            continue
    return False


# ═══════════════════════════════════════════════════════════════════════════════
#  STAGE 1 — Chat Harvesting
# ═══════════════════════════════════════════════════════════════════════════════

def _patch_twitch_chat_downloader():
    """
    Monkey-patch chat_downloader's TwitchChatDownloader to work around a stale
    VideoMetadata persisted-query hash (Twitch rotates these periodically).

    The fix: replace `get_chat_by_vod_id` so it fetches VOD metadata via a raw
    GQL query (no sha256 hash needed) instead of the broken persisted query.
    """
    from chat_downloader.sites.twitch import TwitchChatDownloader
    from chat_downloader.utils.core import multi_get

    _original_get_chat_messages = TwitchChatDownloader._get_chat_messages_by_vod_id

    def _patched_get_chat_by_vod_id(self, vod_id, params):
        # Use a raw GQL query — no persisted hash required
        raw_query = {
            'query': (
                '{ video(id: "%s") {'
                '  title lengthSeconds'
                '  owner { id login displayName }'
                '} }' % vod_id
            ),
        }
        response = self._download_base_gql(raw_query)
        video = (response.get('data') or {}).get('video')

        if not video:
            from chat_downloader.errors import VideoUnavailable
            raise VideoUnavailable(
                "Sorry. Unless you've got a time machine, that content is unavailable."
            )

        title = video.get('title')
        duration = video.get('lengthSeconds')
        channel_name = multi_get(video, 'owner', 'login')
        self._update_badge_info(channel_name)

        from chat_downloader.sites.common import Chat
        return Chat(
            _original_get_chat_messages(self, vod_id, params, duration),
            title=title,
            duration=duration,
            status='past',
            video_type='video',
            id=vod_id,
        )

    TwitchChatDownloader.get_chat_by_vod_id = _patched_get_chat_by_vod_id
    log.info("  ✓ Patched TwitchChatDownloader (stale VideoMetadata hash workaround)")


def harvest_chat(vod_url: str) -> pd.DataFrame:
    """
    Download all chat messages for the VOD and return a DataFrame with
    columns: [time_in_seconds, message].

    Uses the `chat_downloader` library which supports Twitch VODs without
    authentication.
    """
    from chat_downloader import ChatDownloader

    log.info("╔══════════════════════════════════════════════════════════╗")
    log.info("║  STAGE 1 — Chat Harvesting                             ║")
    log.info("╚══════════════════════════════════════════════════════════╝")
    log.info(f"Downloading chat for: {vod_url}")

    _patch_twitch_chat_downloader()

    downloader = ChatDownloader()
    chat = downloader.get_chat(vod_url)

    messages = []
    count = 0
    for msg in chat:
        t = msg.get("time_in_seconds")
        text = msg.get("message", "")
        if t is not None:
            messages.append({"time_in_seconds": float(t), "message": text})
            count += 1
            if count % 5000 == 0:
                log.info(f"  … collected {count:,} messages ({fmt_time(t)} into VOD)")

    log.info(f"  ✓ Total messages collected: {count:,}")

    if not messages:
        log.error("No chat messages found. The VOD may have chat replay disabled.")
        sys.exit(1)

    df = pd.DataFrame(messages)
    df.sort_values("time_in_seconds", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


# ═══════════════════════════════════════════════════════════════════════════════
#  STAGE 2 — Peak Detection via Chat Velocity
# ═══════════════════════════════════════════════════════════════════════════════

def compute_velocity(df: pd.DataFrame) -> pd.DataFrame:
    """
    Bucket messages into 1-second bins and compute messages-per-second (MPS).
    Returns a DataFrame indexed by second with columns: [mps, rolling_avg].
    """
    # Floor timestamps to integer seconds
    df["second"] = df["time_in_seconds"].astype(int)

    # Count messages per second
    mps = df.groupby("second").size().reset_index(name="mps")

    # Create a complete timeline (fill gaps with 0)
    full_range = pd.DataFrame(
        {"second": range(int(mps["second"].min()), int(mps["second"].max()) + 1)}
    )
    mps = full_range.merge(mps, on="second", how="left").fillna(0)
    mps["mps"] = mps["mps"].astype(int)

    # Rolling average
    window = config.ROLLING_WINDOW_SECONDS
    mps["rolling_avg"] = mps["mps"].rolling(window=window, min_periods=1, center=True).mean()

    return mps


def detect_peaks(velocity_df: pd.DataFrame) -> list[dict]:
    """
    Find timestamps where chat velocity exceeds the rolling average by the
    configured spike threshold. Returns the top N peaks sorted by prominence.
    """
    log.info("╔══════════════════════════════════════════════════════════╗")
    log.info("║  STAGE 2 — Peak Detection (Chat Velocity)              ║")
    log.info("╚══════════════════════════════════════════════════════════╝")

    threshold = config.SPIKE_THRESHOLD_MULTIPLIER
    min_dist = config.MIN_PEAK_DISTANCE_SECONDS
    num_clips = config.NUM_CLIPS

    mps_values = velocity_df["mps"].values
    rolling_values = velocity_df["rolling_avg"].values

    # Compute spike ratio: how many times above rolling average
    with np.errstate(divide="ignore", invalid="ignore"):
        spike_ratio = np.where(rolling_values > 0, mps_values / rolling_values, 0)

    # Find peaks in the spike ratio signal
    peak_indices, properties = find_peaks(
        spike_ratio,
        height=threshold,         # Must exceed 3× rolling avg
        distance=min_dist,        # At least 120s apart
        prominence=0.5,           # Minimum prominence to filter noise
    )

    if len(peak_indices) == 0:
        log.warning("No peaks found above threshold. Falling back to top MPS values.")
        # Fallback: just pick the top N seconds by raw MPS
        top_seconds = velocity_df.nlargest(num_clips * 3, "mps")
        # Enforce minimum distance
        selected = []
        for _, row in top_seconds.iterrows():
            sec = int(row["second"])
            if all(abs(sec - s) >= min_dist for s in selected):
                selected.append(sec)
            if len(selected) >= num_clips:
                break
        peak_indices = [velocity_df[velocity_df["second"] == s].index[0] for s in selected]

    # Sort by spike ratio (descending) and take top N
    peak_data = []
    for idx in peak_indices:
        row = velocity_df.iloc[idx]
        peak_data.append({
            "second": int(row["second"]),
            "mps": int(row["mps"]),
            "rolling_avg": round(float(row["rolling_avg"]), 2),
            "spike_ratio": round(float(spike_ratio[idx]), 2),
        })

    # Sort by spike_ratio descending, take top N
    peak_data.sort(key=lambda x: x["spike_ratio"], reverse=True)
    peak_data = peak_data[:num_clips]

    # Sort chronologically for extraction
    peak_data.sort(key=lambda x: x["second"])

    log.info(f"  Detected {len(peak_data)} peaks:")
    for i, p in enumerate(peak_data):
        log.info(
            f"    Peak {i}: T={fmt_time(p['second'])} │ "
            f"MPS={p['mps']} │ Rolling Avg={p['rolling_avg']} │ "
            f"Spike={p['spike_ratio']}×"
        )

    return peak_data


# ═══════════════════════════════════════════════════════════════════════════════
#  STAGE 3 — Vision Validation (Optional)
# ═══════════════════════════════════════════════════════════════════════════════

def extract_preview(vod_url: str, peak_second: int, tmp_dir: str) -> str | None:
    """
    Extract a 5-second low-res preview clip around the peak timestamp.
    Returns the path to the preview file, or None on failure.
    """
    preview_start = max(0, peak_second - config.PREVIEW_DURATION_SECONDS // 2)
    preview_path = os.path.join(tmp_dir, f"preview_{peak_second}.mp4")

    try:
        # Get stream URL
        stream_url = subprocess.check_output(
            ["yt-dlp", "-g", vod_url],
            stderr=subprocess.DEVNULL,
        ).decode("utf-8").strip().split("\n")[0]

        # Extract low-res preview
        cmd = [
            "ffmpeg", "-y",
            "-ss", str(preview_start),
            "-t", str(config.PREVIEW_DURATION_SECONDS),
            "-i", stream_url,
            "-vf", f"scale={config.PREVIEW_RESOLUTION}",
            "-r", str(config.PREVIEW_FPS),
            "-an",  # No audio for preview
            preview_path,
        ]
        subprocess.run(cmd, capture_output=True, check=True)
        return preview_path
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        log.warning(f"  Failed to extract preview at T={peak_second}s: {e}")
        return None


def validate_with_vision(
    peaks: list[dict],
    all_peak_data: list[dict],
    vod_url: str,
) -> list[dict]:
    """
    Send preview frames to Gemini Vision for validation. If a peak is
    discarded, replace it with the next-highest unvalidated chat spike.

    Returns the final list of validated peaks.
    """
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        log.warning("  GEMINI_API_KEY not set — skipping vision validation.")
        return peaks

    log.info("╔══════════════════════════════════════════════════════════╗")
    log.info("║  STAGE 3 — Vision Validation (Gemini)                  ║")
    log.info("╚══════════════════════════════════════════════════════════╝")

    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-2.0-flash")
    except Exception as e:
        log.warning(f"  Failed to initialize Gemini: {e}. Skipping vision.")
        return peaks

    validated = []
    discarded_seconds = set()
    candidate_pool = list(all_peak_data)  # All detected peaks for fallback

    with tempfile.TemporaryDirectory() as tmp_dir:
        for peak in peaks:
            sec = peak["second"]
            log.info(f"  Validating peak at T={fmt_time(sec)} …")

            preview_path = extract_preview(vod_url, sec, tmp_dir)
            if preview_path is None:
                log.info(f"    → Preview extraction failed. Keeping peak (benefit of doubt).")
                peak["vision_status"] = "preview_failed"
                validated.append(peak)
                continue

            # Upload and validate with Gemini
            try:
                video_file = genai.upload_file(preview_path)
                response = model.generate_content(
                    [video_file, config.VISION_VALIDATION_PROMPT]
                )
                answer = response.text.strip().upper()

                if "DISCARD" in answer:
                    log.info(f"    → DISCARDED by vision model.")
                    discarded_seconds.add(sec)
                    peak["vision_status"] = "discarded"
                else:
                    log.info(f"    → CONFIRMED by vision model.")
                    peak["vision_status"] = "confirmed"
                    validated.append(peak)
            except Exception as e:
                log.warning(f"    → Vision API error: {e}. Keeping peak.")
                peak["vision_status"] = "api_error"
                validated.append(peak)

        # Backfill discarded peaks from candidate pool
        if len(validated) < config.NUM_CLIPS:
            log.info(f"  Backfilling {config.NUM_CLIPS - len(validated)} discarded slot(s)…")
            used_seconds = {p["second"] for p in validated} | discarded_seconds
            for candidate in candidate_pool:
                if candidate["second"] not in used_seconds:
                    min_dist = config.MIN_PEAK_DISTANCE_SECONDS
                    if all(abs(candidate["second"] - p["second"]) >= min_dist for p in validated):
                        candidate["vision_status"] = "backfill"
                        validated.append(candidate)
                        log.info(f"    → Backfilled: T={fmt_time(candidate['second'])}")
                if len(validated) >= config.NUM_CLIPS:
                    break

    validated.sort(key=lambda x: x["second"])
    return validated


# ═══════════════════════════════════════════════════════════════════════════════
#  STAGE 4 — Clip Extraction
# ═══════════════════════════════════════════════════════════════════════════════

def extract_clips(vod_url: str, peaks: list[dict], output_dir: str, dry_run: bool = False) -> list[dict]:
    """
    Extract 75-second lossless clips for each confirmed peak.
    Returns manifest entries for each clip.
    """
    log.info("╔══════════════════════════════════════════════════════════╗")
    log.info("║  STAGE 4 — Clip Extraction (yt-dlp + ffmpeg)           ║")
    log.info("╚══════════════════════════════════════════════════════════╝")

    os.makedirs(output_dir, exist_ok=True)
    manifest = []

    if dry_run:
        log.info("  DRY RUN — skipping actual extraction.")
        for i, peak in enumerate(peaks):
            start = max(0, peak["second"] - config.LEAD_IN_SECONDS)
            end = start + config.CLIP_DURATION_SECONDS
            entry = {
                "clip_index": i,
                "filename": f"raw_moment_{i}.mp4",
                "peak_timestamp_seconds": peak["second"],
                "peak_timestamp_human": fmt_time(peak["second"]),
                "clip_start_seconds": start,
                "clip_end_seconds": end,
                "clip_duration_seconds": config.CLIP_DURATION_SECONDS,
                "mps_at_peak": peak["mps"],
                "rolling_avg_at_peak": peak["rolling_avg"],
                "spike_ratio": peak["spike_ratio"],
                "vision_status": peak.get("vision_status", "not_checked"),
                "extraction_status": "dry_run",
            }
            manifest.append(entry)
            log.info(
                f"  [DRY RUN] Clip {i}: {fmt_time(start)} → {fmt_time(end)} "
                f"(peak at {fmt_time(peak['second'])})"
            )
        return manifest

    # Resolve stream URL once
    log.info("  Resolving stream URL via yt-dlp …")
    try:
        result = subprocess.check_output(
            ["yt-dlp", "-g", vod_url],
            stderr=subprocess.DEVNULL,
        ).decode("utf-8").strip()
        # yt-dlp may return multiple URLs (video + audio); take the first
        stream_url = result.split("\n")[0]
        log.info(f"  ✓ Stream URL resolved.")
    except subprocess.CalledProcessError as e:
        log.error(f"  ✗ Failed to resolve stream URL: {e}")
        log.error("  Make sure yt-dlp is installed and updated: pip install -U yt-dlp")
        sys.exit(1)

    for i, peak in enumerate(peaks):
        start = max(0, peak["second"] - config.LEAD_IN_SECONDS)
        end = start + config.CLIP_DURATION_SECONDS
        output_path = os.path.join(output_dir, f"raw_moment_{i}.mp4")

        log.info(
            f"  Extracting clip {i}/{len(peaks) - 1}: "
            f"{fmt_time(start)} → {fmt_time(end)} "
            f"(peak at {fmt_time(peak['second'])})"
        )

        ffmpeg_cmd = [
            "ffmpeg",
            "-ss", str(start),
            "-t", str(config.CLIP_DURATION_SECONDS),
            "-i", stream_url,
            "-c", "copy",
            "-avoid_negative_ts", "make_zero",
            "-y",
            output_path,
        ]

        try:
            subprocess.run(ffmpeg_cmd, capture_output=True, check=True)
            status = "success"
            log.info(f"    ✓ Saved: {output_path}")
        except subprocess.CalledProcessError as e:
            status = "failed"
            log.error(f"    ✗ FFmpeg failed: {e.stderr.decode('utf-8', errors='replace')[-200:]}")

        entry = {
            "clip_index": i,
            "filename": f"raw_moment_{i}.mp4",
            "filepath": os.path.abspath(output_path),
            "peak_timestamp_seconds": peak["second"],
            "peak_timestamp_human": fmt_time(peak["second"]),
            "clip_start_seconds": start,
            "clip_end_seconds": end,
            "clip_duration_seconds": config.CLIP_DURATION_SECONDS,
            "mps_at_peak": peak["mps"],
            "rolling_avg_at_peak": peak["rolling_avg"],
            "spike_ratio": peak["spike_ratio"],
            "vision_status": peak.get("vision_status", "not_checked"),
            "extraction_status": status,
        }
        manifest.append(entry)

    return manifest


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN — Pipeline Orchestration
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Antigravity Twitch VOD Clip Extractor — "
                    "Find and extract the top 5 viral moments from a Twitch VOD.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python antigravity_extractor.py https://www.twitch.tv/videos/123456789\n"
            "  python antigravity_extractor.py https://www.twitch.tv/videos/123456789 --dry-run\n"
            "  python antigravity_extractor.py https://www.twitch.tv/videos/123456789 --skip-vision\n"
        ),
    )
    parser.add_argument("vod_url", help="Full Twitch VOD URL")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run analysis only — skip video extraction",
    )
    parser.add_argument(
        "--skip-vision",
        action="store_true",
        help="Skip Gemini vision validation even if API key is set",
    )
    parser.add_argument(
        "--output-dir",
        default=config.OUTPUT_DIR,
        help=f"Output directory for clips (default: {config.OUTPUT_DIR})",
    )
    args = parser.parse_args()

    log.info("┌──────────────────────────────────────────────────────────┐")
    log.info("│    ANTIGRAVITY TWITCH VOD CLIP EXTRACTOR                │")
    log.info("│    Identifying top 5 high-retention moments …           │")
    log.info("└──────────────────────────────────────────────────────────┘")
    log.info("")

    # ── Preflight checks ──
    for tool in ("yt-dlp", "ffmpeg"):
        if not check_tool(tool):
            log.error(f"Required tool '{tool}' not found on PATH. Please install it.")
            sys.exit(1)

    # ── Stage 1: Chat Harvesting ──
    chat_df = harvest_chat(args.vod_url)
    log.info("")

    # ── Stage 2: Peak Detection ──
    velocity_df = compute_velocity(chat_df)
    peaks = detect_peaks(velocity_df)

    if not peaks:
        log.error("No peaks detected. Cannot proceed.")
        sys.exit(1)
    log.info("")

    # ── Stage 3: Vision Validation (optional) ──
    if args.skip_vision:
        log.info("  Vision validation skipped (--skip-vision flag).")
        for p in peaks:
            p["vision_status"] = "skipped"
    else:
        # Collect all candidate peaks for backfill
        all_candidates = detect_peaks(velocity_df)  # Re-detect with no limit for backfill pool
        peaks = validate_with_vision(peaks, all_candidates, args.vod_url)
    log.info("")

    # ── Stage 4: Clip Extraction ──
    manifest = extract_clips(args.vod_url, peaks, args.output_dir, dry_run=args.dry_run)

    # ── Write Manifest ──
    manifest_path = os.path.join(args.output_dir, "manifest.json")
    os.makedirs(args.output_dir, exist_ok=True)
    with open(manifest_path, "w") as f:
        json.dump(
            {
                "vod_url": args.vod_url,
                "num_clips": len(manifest),
                "config": {
                    "rolling_window_seconds": config.ROLLING_WINDOW_SECONDS,
                    "spike_threshold_multiplier": config.SPIKE_THRESHOLD_MULTIPLIER,
                    "min_peak_distance_seconds": config.MIN_PEAK_DISTANCE_SECONDS,
                    "lead_in_seconds": config.LEAD_IN_SECONDS,
                    "clip_duration_seconds": config.CLIP_DURATION_SECONDS,
                },
                "clips": manifest,
            },
            f,
            indent=2,
        )
    log.info(f"  ✓ Manifest written: {manifest_path}")
    log.info("")

    # ── Summary ──
    log.info("┌──────────────────────────────────────────────────────────┐")
    log.info("│    PIPELINE COMPLETE                                    │")
    log.info("└──────────────────────────────────────────────────────────┘")
    successful = sum(1 for c in manifest if c["extraction_status"] in ("success", "dry_run"))
    log.info(f"  Clips extracted: {successful}/{len(manifest)}")
    log.info(f"  Output folder:   {os.path.abspath(args.output_dir)}")
    log.info(f"  Manifest:        {os.path.abspath(manifest_path)}")
    log.info("")
    log.info("  These clips are prepped for Phase 2: The Editing Algorithm")
    log.info("  (Dynamic Zoom, Captions, and Color Pop)")


if __name__ == "__main__":
    main()
