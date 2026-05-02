"""
Configuration constants for the Antigravity Twitch Clip Extractor pipeline.
Adjust these values to tune peak detection sensitivity and clip parameters.
"""

# ─── Chat Velocity Analysis ──────────────────────────────────────────────────
ROLLING_WINDOW_SECONDS = 60        # Window size for rolling average (seconds)
SPIKE_THRESHOLD_MULTIPLIER = 3.0   # Peak must exceed rolling avg by this factor (3.0 = 300%)
MIN_PEAK_DISTANCE_SECONDS = 120    # Minimum gap between detected peaks (seconds)
NUM_CLIPS = 5                      # Number of clips to extract

# ─── Clip Extraction ─────────────────────────────────────────────────────────
LEAD_IN_SECONDS = 30               # Seconds before peak to start clip (context/hook)
CLIP_DURATION_SECONDS = 120        # Total clip duration in seconds
OUTPUT_DIR = "staging/raw_clips"   # Output directory for extracted clips

# ─── Vision Validation (Optional) ────────────────────────────────────────────
PREVIEW_RESOLUTION = "320x180"     # Low-res preview for vision model
PREVIEW_FPS = 10                   # Preview framerate
PREVIEW_DURATION_SECONDS = 5       # Seconds of preview around peak

# ─── Vision Model Prompt ─────────────────────────────────────────────────────
VISION_VALIDATION_PROMPT = (
    "Analyze this clip. Is there a visual 'peak' "
    "(e.g., a screen-wipe, a player reaction, or high-intensity movement)? "
    "If yes, confirm the timestamp. If no, respond with DISCARD."
)

# ═══════════════════════════════════════════════════════════════════════════════
#  STAGE 2 — Editing Algorithm Configuration
# ═══════════════════════════════════════════════════════════════════════════════

# ─── Output ──────────────────────────────────────────────────────────────────
EDITED_DIR = "staging/edited_clips"      # Output directory for edited clips

# ─── Hook-First Sequencing & Dynamic Speed ─────────────────────────────────────
HOOK_DURATION_SECONDS = 3                # Duration of the hook segment
HOOK_CROSSDISSOLVE_SECONDS = 0.2         # Cross-dissolve transition length
SPEED_CONTEXT = 1.5                      # Fast speed for context/outro
SPEED_PEAK = 1.5                         # Fast speed for punchline/hook

# ─── Dynamic Zoom ────────────────────────────────────────────────────────────
ZOOM_START = 1.0                         # Starting zoom level
ZOOM_END = 1.15                          # Ending zoom level (linear ramp)
OUTPUT_WIDTH = 1080                      # 9:16 vertical frame width
OUTPUT_HEIGHT = 1920                     # 9:16 vertical frame height

# ─── Kinetic Captions ────────────────────────────────────────────────────────
CAPTION_FONT = "Montserrat ExtraBold"    # Heavy sans-serif font
CAPTION_FONTSIZE = 76                    # Font size for captions
CAPTION_OUTLINE_PX = 5                   # Black outline thickness
CAPTION_WORDS_PER_EVENT = 2              # Max words per subtitle event
CAPTION_KEYWORD_COLOR = "&H0000FF&"      # Red (BGR in ASS format)
CAPTION_DEFAULT_COLOR = "&HFFFFFF&"      # White fill
CAPTION_OUTLINE_COLOR = "&H000000&"      # Black outline
CAPTION_KEYWORDS = [                     # Keywords to color-shift
    "win", "epic", "insane", "clutch", "crazy", "omg", "wow",
    "lets go", "goat", "god", "ace", "gg", "pog", "hype",
    "kill", "shot", "play", "fire", "clean", "sick", "nuts",
]

EMOJI_MAP = {
    "hype": "🔥",
    "fire": "🔥",
    "insane": "🤯",
    "crazy": "🤯",
    "goat": "🐐",
    "omg": "😱",
    "wow": "😲",
    "win": "🏆",
    "gg": "🤝",
    "clutch": "🥶",
    "god": "👼",
    "sick": "🤒",
    "nuts": "🥜",
    "laugh": "😂",
    "lol": "😂",
    "lmao": "🤣",
    "dead": "💀"
}

# ─── Visual Pop ──────────────────────────────────────────────────────────────
SATURATION_BOOST = 1.05                  # +5% saturation multiplier
SCURVE_PRESET = "medium_contrast"        # S-curve contrast preset

# ─── Tool Paths ──────────────────────────────────────────────────────────────
import os
FFMPEG_CMD = "/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg" if os.path.exists("/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg") else "ffmpeg"
FFPROBE_CMD = "/opt/homebrew/opt/ffmpeg-full/bin/ffprobe" if os.path.exists("/opt/homebrew/opt/ffmpeg-full/bin/ffprobe") else "ffprobe"
