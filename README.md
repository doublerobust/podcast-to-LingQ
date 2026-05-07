# Podcast to LingQ Automation

This project automates the process of discovering, downloading, transcribing, and uploading podcast episodes to LingQ. It is specifically designed to facilitate language learning (currently configured for French) by turning audio content into interactive lessons.

You can also run run_podcasts.bat as scheduled task as setup in Windows task scheduler for daily silent update of LingQ lessons.

# Legal & Ethical Considerations
Educational and Personal Use Only This project is designed strictly as a personal tool for language acquisition and educational research. It is intended to help language learners engage with audio content through the LingQ platform.

No Public Distribution: This software is not intended for, nor does it facilitate, the unauthorized distribution or sharing of copyrighted content. All transcribed text and processed audio are intended to remain within the user's private LingQ account for individual study.

Content Ownership: Users are responsible for ensuring they have the right to access the podcast feeds they process with this tool. This project does not bypass digital rights management (DRM) or subscription paywalls.

Audio Pre-processing: The AI-powered trimming feature is provided for accessibility and pedagogical focus, allowing learners to concentrate on target-language content. This functionality is technically similar to browser-based accessibility tools or ad-blocking software used for personal focus.

Compliance: This project is not affiliated with, endorsed by, or sponsored by LingQ, Apple Podcasts, or any podcast publishers. Use of this tool must comply with the Terms of Service of all third-party platforms involved.

## Features

- **Automated Feed Discovery**: Monitors a Dropbox folder for new podcast links (shared from a phone). Supports `.url` and `.txt` files.
- **Apple Podcasts Support**: Automatically resolves Apple Podcast links to their native RSS feed URLs.
- **High-Quality Transcription**: Uses `faster-whisper` (`large-v3-turbo`) on GPU for fast and accurate transcription.
- **AI-Powered content isolation**: Integrates with local LLMs (via LM Studio) to isolate target language content.
- **Audio Optimization**: Automatically compresses and transcodes audio using FFmpeg to ensure compatibility and stay within LingQ's file size limits.
- **Direct LingQ Upload**: Uploads the transcribed text and optimized audio directly to your LingQ account as private lessons.
- **Series Bulk Import**: Includes a dedicated script to import entire series or multiple episodes from a specific feed based on keywords.

## Prerequisites

- **Python 3.10+**
- **FFmpeg**: Must be installed and available in your system PATH.
- **NVIDIA GPU**: Required for `faster-whisper` GPU acceleration (CUDA).
- **LM Studio**: Required for the experimental target language isolation feature (running a local model like `gemma-4-e4b` or similar).
- **Dropbox**: Optional, used for the phone-to-PC workflow.

### Dependencies
The following Python packages are required:
- `requests`
- `feedparser`
- `faster-whisper`
- `ffmpeg-python` (optional, for some ffmpeg wrappers, though this project uses `subprocess` directly)

## Configuration

The project is configured via constants at the top of `main.py`:

- `DROPBOX_INBOX`: Path to your Dropbox folder where links are shared.
- `LINGQ_API_TOKEN`: Your LingQ API token.
- `WHISPER_MODEL_SIZE`: The Whisper model to use (default: `large-v3-turbo`).
- `LM_STUDIO_URL`: The local URL for your LM Studio server.

## Usage

### Daily Automation
Run `main.py` to sync your inbox, check for new episodes in your subscribed feeds, transcribe them, and upload them to LingQ.

```bash
python main.py
```

On Windows, you can also use the provided batch file:
```bash
run_podcasts.bat
```

### Bulk Import Series
To import a specific series from an RSS feed, use `import_series.py`. You can modify the `RSS_URL` and `SERIES_KEYWORD` in the script.

```bash
python import_series.py
```

## How it Works

1.  **Sync**: `sync_inbox()` checks the `DROPBOX_INBOX` for new link files.
2.  **Resolve**: `rss_extractor.py` converts Apple Podcast links to RSS feeds.
3.  **Download**: The latest episode is downloaded from each RSS feed.
4.  **Compress**: FFmpeg reduces the audio bitrate and converts it to mono.
5.  **Transcribe**: `faster-whisper` generates a transcript and timestamps.
6.  **Trim**: `isolate_language_content()` sends transcript segments to LM Studio to trim to target language content only, which are then trimmed using FFmpeg.
7.  **Upload**: The final transcript and audio are uploaded to LingQ via their API.

## File Structure

- `main.py`: The main entry point and core logic.
- `rss_extractor.py`: Utility for resolving RSS feeds from various sources.
- `import_series.py`: Script for bulk importing specific podcast series.
- `run_podcasts.bat`: Convenience batch script for Windows.
- `feeds.txt`: A list of your subscribed RSS feed URLs.
- `downloads/`: Temporary storage for downloaded audio.
- `transcripts/`: Storage for generated transcripts.
