# Antigravity Twitch VOD Clip Pipeline

Automated Twitch-to-TikTok content pipeline. Identifies the top 5 viral moments in a Twitch VOD via chat velocity analysis, extracts 75-second clips, then transforms them into viral-ready 9:16 vertical videos with hook sequencing, dynamic zoom, kinetic captions, and color pop.

## Pipeline Overview

```
Twitch VOD URL
    │
    ▼
╔═══════════════════════════════════════════════════════════════╗
║  STAGE 1 — antigravity_extractor.py                         ║
╠═══════════════════════════════════════════════════════════════╣
║  Chat Harvesting → Peak Detection → Vision Check → Extract  ║
╚════════════════════════════┬══════════════════════════════════╝
                             ▼
              staging/raw_clips/manifest.json
              staging/raw_clips/raw_moment_*.mp4
                             │
                             ▼
╔═══════════════════════════════════════════════════════════════╗
║  STAGE 2 — antigravity_editor.py                            ║
╠═══════════════════════════════════════════════════════════════╣
║  ① Hook-First Sequencing   (3s scroll-stopper + dissolve)   ║
║  ② Dynamic Zoom            (1.0x → 1.15x center-crop 9:16) ║
║  ③ Kinetic Captioning      (.ass subs, keyword color-shift) ║
║  ④ Visual Pop              (+12% sat, S-curve contrast)     ║
╚════════════════════════════┬══════════════════════════════════╝
                             ▼
              staging/edited_clips/edited_manifest.json
              staging/edited_clips/edited_moment_*.mp4
```

## Prerequisites

### System Tools
```bash
pip install yt-dlp

# macOS
brew install ffmpeg

# Ubuntu/Debian
sudo apt install ffmpeg
```

### Python Dependencies
```bash
pip install -r requirements.txt
```

### (Optional) Gemini Vision API
```bash
export GEMINI_API_KEY="your-key-here"
```

## Usage

### Stage 1 — Extract raw clips
```bash
python3 antigravity_extractor.py https://www.twitch.tv/videos/123456789
python3 antigravity_extractor.py https://www.twitch.tv/videos/123456789 --dry-run
python3 antigravity_extractor.py https://www.twitch.tv/videos/123456789 --skip-vision
```

### Stage 2 — Edit clips into viral-ready videos
```bash
python3 antigravity_editor.py
python3 antigravity_editor.py --manifest staging/raw_clips/manifest.json
```

## Stage 2 — Editing Algorithms

### ① Hook-First Sequencing (Scroll-Stopper)
Scans each 75s clip for the peak moment, slices the 3 seconds surrounding it, and prepends it to the start of the video with a 0.2s cross-dissolve. Delivers the "win" immediately to maximize 3-second retention.

### ② Dynamic Zoom
Applies a linear zoom from 1.0x → 1.15x over the clip duration, center-cropped to 1080×1920 (9:16 vertical). Eliminates static visual fatigue and mimics a camera operator following the action.

### ③ Kinetic Captioning Engine
Transcribes audio with `faster-whisper`, generates `.ass` subtitles with:
- Heavy sans-serif font (Montserrat ExtraBold)
- 1–2 word limit per subtitle event
- Keywords ("Win", "Epic", "Insane", etc.) auto color-shifted to yellow

### ④ Visual Pop & Anti-Flagging
- **+12% saturation boost** for vibrant colors
- **S-curve contrast** for punchy high-energy visuals
- Pixel differentiation helps bypass "Unoriginal Content" flags

## Configuration

All parameters in `config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| **Stage 1** | | |
| `ROLLING_WINDOW_SECONDS` | 60 | Rolling average window |
| `SPIKE_THRESHOLD_MULTIPLIER` | 3.0 | Peak must exceed avg by this factor |
| `MIN_PEAK_DISTANCE_SECONDS` | 120 | Minimum gap between peaks |
| `NUM_CLIPS` | 5 | Number of clips to extract |
| `LEAD_IN_SECONDS` | 15 | Seconds before peak to start clip |
| `CLIP_DURATION_SECONDS` | 75 | Total raw clip duration |
| **Stage 2** | | |
| `HOOK_DURATION_SECONDS` | 3 | Hook segment length |
| `HOOK_CROSSDISSOLVE_SECONDS` | 0.2 | Cross-dissolve transition |
| `ZOOM_START` / `ZOOM_END` | 1.0 / 1.15 | Dynamic zoom range |
| `OUTPUT_WIDTH` / `OUTPUT_HEIGHT` | 1080 / 1920 | 9:16 output resolution |
| `SATURATION_BOOST` | 1.12 | Saturation multiplier |
| `CAPTION_FONT` | Montserrat ExtraBold | Caption font |
| `CAPTION_KEYWORDS` | (list) | Words to color-shift to yellow |
