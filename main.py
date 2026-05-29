import os
import requests
import feedparser
from faster_whisper import WhisperModel
import sys
import subprocess
import re
import json
import rss_extractor
import lm_studio

# --- CONFIGURATION ---
def load_config():
    """Loads configuration from a private file in the .venv directory."""
    config = {}
    config_path = os.path.join(".venv", "personal.txt")
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            for line in f:
                if "=" in line and not line.startswith("#"):
                    key, value = line.split("=", 1)
                    config[key.strip()] = value.strip().strip('"').strip("'")
    return config

_config = load_config()

# Path to the folder where you forward Apple Podcasts from your phone
DROPBOX_INBOX = _config.get("DROPBOX_INBOX", os.path.expanduser(os.path.join("~", "Dropbox", "Podcasts")))
# Permanent list of your subscribed RSS feeds
FEEDS_FILE = "feeds.txt"
LINGQ_API_TOKEN = _config.get("LINGQ_API_TOKEN", "your_token_here")
WHISPER_MODEL_SIZE = "large-v3-turbo"  # options: tiny, base, small, medium, large-v3
AUDIO_DIR = "downloads"
TRANSCRIPT_DIR = "transcripts"
DEVICE = "cuda"
COMPUTE_TYPE = "float16"

# LM Studio Configuration
LM_STUDIO_URL = "http://localhost:1234/v1"
LM_STUDIO_MODEL_DEFAULT = "google/gemma-4-e4b"

# Ensure directories exist
os.makedirs(AUDIO_DIR, exist_ok=True)
os.makedirs(TRANSCRIPT_DIR, exist_ok=True)
os.makedirs(DROPBOX_INBOX, exist_ok=True)
# 1. Initialize the model ONCE at the top to save VRAM and time
print(f"Loading Whisper model ({WHISPER_MODEL_SIZE}) onto GPU...")
whisper_model = WhisperModel(WHISPER_MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)

def sync_inbox():
    print("Checking Dropbox inbox...")
    if not os.path.exists(FEEDS_FILE):
        with open(FEEDS_FILE, "w") as f: f.write("")
    
    with open(FEEDS_FILE, "r") as f:
        current_feeds = [line.strip() for line in f.readlines() if line.strip()]

    new_found = False
    for filename in os.listdir(DROPBOX_INBOX):
        if filename.lower().endswith((".url", ".txt")):
            file_path = os.path.join(DROPBOX_INBOX, filename)
            rss_url = rss_extractor.get_rss_from_file(file_path)
            
            if rss_url and rss_url not in current_feeds:
                print(f"  -> New podcast discovered: {rss_url}")
                current_feeds.append(rss_url)
                new_found = True
            os.remove(file_path)

    if new_found:
        with open(FEEDS_FILE, "w") as f:
            f.write("\n".join(current_feeds))
    return current_feeds

def clean_filename(title):
    """Safely strips out invalid Windows filename characters."""
    return re.sub(r'[\\/*?:"<>|]', "", title.strip())


def compress_audio(input_path, target_bitrate="64k"):
    """Compresses the audio file using FFmpeg to reduce file size."""
    print(f"Compressing audio to {target_bitrate} to bypass LingQ size limits...")
    compressed_path = input_path.replace(".mp3", "_compressed.mp3")
    
    command = [
        "ffmpeg", "-y", "-i", input_path,
        "-b:a", target_bitrate, 
        "-ac", "1", # Convert to mono to save even more space
        compressed_path
    ]
    
    try:
        # Run FFmpeg silently
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
        # Replace the original large file with the compressed one
        os.replace(compressed_path, input_path)
        print("Compression successful!")
        return True
    except FileNotFoundError:
        print("FFmpeg is not installed or not in your system PATH. Skipping compression.")
        return False
    except subprocess.CalledProcessError as e:
        print(f"FFmpeg failed to compress the file: {e}")
        return False
    
def download_latest_episode(feed_entry):
    title = feed_entry.title
    audio_url = feed_entry.enclosures[0].url
    
    print(f"Downloading episode: {title}")
    
    # Use the unified cleaner
    safe_title = clean_filename(title)
    audio_filename = f"{safe_title}.mp3"
    audio_path = os.path.join(AUDIO_DIR, audio_filename)
    
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }
    
    response = requests.get(audio_url, headers=headers)
    response.raise_for_status() 
    
    with open(audio_path, "wb") as f:
        f.write(response.content)
        
    # FORCE compression on all files. This guarantees the file is small
    # AND guarantees it is transcoded to a true MP3 if the source was M4A.
    compress_audio(audio_path)
    
    return title, audio_path

def transcribe_audio(model, audio_path):
    """Runs high-speed transcription using the passed model."""
    print(f"Transcribing {audio_path} on GPU (Forcing French)...")
    
    # Force language="fr" to prevent accidental translations
    segments_gen, info = model.transcribe(
        audio_path, 
        beam_size=5, 
        vad_filter=True, 
        language="fr" 
    )
    
    # Convert generator to list to allow multiple passes
    segments = []
    for segment in segments_gen:
        segments.append({
            "start": segment.start,
            "end": segment.end,
            "text": segment.text
        })
    
    full_text = " ".join([s["text"] for s in segments])
    
    transcript_path = os.path.join(TRANSCRIPT_DIR, os.path.basename(audio_path).replace(".mp3", ".txt"))
    with open(transcript_path, "w", encoding="utf-8") as f:
        f.write(full_text)
    return full_text, segments

def isolate_language_content(model, audio_path, segments):
    """Uses local AI via LM Studio to isolate target language content by detecting and removing foreign segments."""
    print("Analyzing transcript for language content isolation (decoupled indexing)...")

    # Dynamically resolve the model to use
    active_model = lm_studio.ensure_model_ready(LM_STUDIO_URL, LM_STUDIO_MODEL_DEFAULT)
    
    if not active_model:
        print(f"  [LM Studio] No model available. Falling back to heuristic-based ad detection...")
        return _heuristic_ad_detection(model, audio_path, segments)
    
    total_duration = segments[-1]["end"]
    
    # Re-transcribe first/last 120s WITHOUT language forcing for accurate ad detection
    # This ensures English ads show up as English, not garbled French.
    def get_buffer_segments(start_time, end_time):
        temp_audio = f"temp_buffer_{int(start_time)}.mp3"
        try:
            # Use re-encoding instead of -c copy for frame-accurate seeking.
            # -ss before -i with -c copy can skip to nearest keyframe (several seconds off),
            # causing the buffer to grab wrong audio content and miss English ads.
            cmd = ["ffmpeg", "-y", "-ss", str(start_time), "-i", audio_path, "-t", str(end_time - start_time), "-c:a", "libmp3lame", "-q:a", "2", temp_audio]
            result = subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            
            # Validate the extracted buffer has content (not empty/corrupt)
            file_size = os.path.getsize(temp_audio) if os.path.exists(temp_audio) else 0
            if file_size < 100:
                print(f"    -> Buffer extraction warning: temp file too small ({file_size} bytes), retrying...")
                cmd = ["ffmpeg", "-y", "-ss", str(start_time), "-i", audio_path, "-t", str(end_time - start_time), "-c:a", "aac", "-b:a", "64k", temp_audio]
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            
            # Transcribe without language="fr" to get natural language detection
            gen, info = model.transcribe(temp_audio, beam_size=5, vad_filter=True)
            whisper_segments = list(gen)  # Convert generator to list for multiple passes
            
            if not whisper_segments:
                print(f"    -> Buffer re-transcription returned empty segments")
            
            # Build dict list from Whisper objects (separate variable to avoid self-contamination bug)
            buf_segs = []
            for s in whisper_segments:
                buf_segs.append({"start": start_time + s.start, "end": start_time + s.end, "text": s.text})
            return buf_segs if buf_segs else None
        finally:
            if os.path.exists(temp_audio): os.remove(temp_audio)

    print("  -> Re-transcribing buffers for ad detection (natural language detection)...")
    start_buffer = get_buffer_segments(0, 120)
    end_buffer = get_buffer_segments(max(0, total_duration - 120), total_duration)

    # If re-transcription failed for some reason, fallback to original segments
    if not start_buffer: 
        print("    -> Start buffer empty, falling back to forced-French segments")
        start_buffer = [s for s in segments if s["start"] < 120]
    if not end_buffer: 
        print("    -> End buffer empty, falling back to forced-French segments")
        end_buffer = [s for s in segments if s["end"] > total_duration - 120]
    
    # Use absolute timestamps (in seconds) instead of relative indices — simpler for the model
    start_text = "\n".join([f"[{i}] {s['text']}" for i, s in enumerate(start_buffer)])
    end_text = "\n".join([f"[{i}] {s['text']}" for i, s in enumerate(end_buffer)])
    
    # Calculate actual buffer boundaries for the model to use as reference
    start_max_time = min(120.0, start_buffer[-1]["end"] if start_buffer else 120.0)
    end_min_time = max(0.0, total_duration - 120.0)
    
    prompt = f"""Analyze these two separate blocks of transcript segments from a French podcast.
Identify if there are OBVIOUS ENGLISH ADS that should be removed.

BLOCK 1: START OF PODCAST (time range: 0s to {start_max_time:.1f}s, indices [0] to [{len(start_buffer)-1}])
{start_text}

BLOCK 2: END OF PODCAST (time range: {end_min_time:.1f}s to {total_duration:.1f}s, indices [0] to [{len(end_buffer)-1}])
{end_text}

TASK:
Return the ABSOLUTE TIMESTAMP in seconds where the actual French content STARTS at the beginning.
- If it starts in French immediately, return 0.0 for start_time.
- If there is an English ad at the start, return the timestamp of the first French segment (e.g., 15.3).

Also return the ABSOLUTE TIMESTAMP in seconds where the actual French content ENDS at the end.
- If it ends in French, return {total_duration:.1f} for end_time.
- If there is an English ad at the very end, return the timestamp of the last French segment (e.g., 1780.5).

RULES:
- ONLY cut clear English ads (text that reads like advertising/sponsorship).
- The main podcast is in FRENCH. Keep "Bonjour", "Bienvenue", "Le Monde", etc.
- If unsure about a block, use 0.0 for start_time or {total_duration:.1f} for end_time.

Return ONLY a JSON object with ABSOLUTE timestamps (use real numbers like 0.0, 15.3, 1780.5):
{{"start_time": 0.0, "end_time": {total_duration:.1f}}}"""

    try:
        response = requests.post(
            f"{LM_STUDIO_URL}/chat/completions",
            json={
                "model": active_model,
                "messages": [
                    {"role": "system", "content": "You are a helpful assistant that returns only JSON."},
                    {"role": "user", "content": prompt}
                ],
                "temperature": 0.1
            },
            timeout=60
        )
        response.raise_for_status()
        res_json = response.json()
        content = res_json['choices'][0]['message']['content']
        
        # Extract JSON from potential markdown blocks or plain text
        match = re.search(r'\{.*\}', content, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group())
            except json.JSONDecodeError as je:
                print(f"    -> JSON parse error (raw={match.group()}): {je}")
                # Robust fallback: extract numbers near start_time/end_time keys using regex
                def extract_number(text, key):
                    pattern = rf'"{key}"\s*[:=:]\s*"?([0-9]+\.?[0-9]*)'
                    m = re.search(pattern, text)
                    if m:
                        return float(m.group(1))
                    # Handle case where model returns literal placeholder like X.XX or Y.YY
                    pattern2 = rf'"{key}"\s*[:=:]\s*"([A-Za-z]+\.[0-9]+)"'
                    m2 = re.search(pattern2, text)
                    if m2:
                        return None  # Unknown format, let caller handle
                    return None
                
                start_time_val = extract_number(match.group(), "start_time")
                end_time_val = extract_number(match.group(), "end_time")
                
                if start_time_val is not None and end_time_val is not None:
                    print(f"  -> Content isolation successful! Trimming from {start_time_val:.2f}s to {end_time_val:.2f}s (robust parse)")
                    return start_time_val, end_time_val
            
            # Model returned absolute timestamps directly
            if data and data.get("start_time") is not None and data.get("end_time") is not None:
                st = float(data["start_time"])
                et = float(data["end_time"])
                print(f"  -> Content isolation successful! Trimming from {st:.2f}s to {et:.2f}s")
                return st, et
            
            # Fallback: try relative indices if model returned those instead
            if data:
                rel_start = int(data.get("relative_start_index", 0))
                rel_end = int(data.get("relative_end_index", len(end_buffer) - 1))
                
                start_idx = max(0, min(rel_start, len(start_buffer) - 1))
                end_idx = max(0, min(rel_end, len(end_buffer) - 1))
                
                start_time = start_buffer[start_idx]["start"]
                end_time = end_buffer[end_idx]["end"]
                
                print(f"  -> Content isolation successful! Trimming from {start_time:.2f}s to {end_time:.2f}s")
                return start_time, end_time
    except Exception as e:
        print(f"  -> Content isolation failed: {e}")
    
    return 0, segments[-1]["end"]

def _heuristic_ad_detection(model, audio_path, segments):
    """Heuristic-based English ad detection when LLM is unavailable.
    
    Uses simple language heuristics on the re-transcribed buffer segments:
    - High ASCII ratio (English text is pure ASCII)
    - Presence of common English words/phrases in ads
    - Length and continuity patterns typical of ad content
    
    Returns (start_time, end_time) for trimming.
    """
    total_duration = segments[-1]["end"]
    
    def get_buffer_segments(start_time, end_time):
        temp_audio = f"temp_buffer_heuristic_{int(start_time)}.mp3"
        try:
            # Use re-encoding for frame-accurate seeking (same fix as AI path)
            cmd = ["ffmpeg", "-y", "-ss", str(start_time), "-i", audio_path, "-t", str(end_time - start_time), "-c:a", "libmp3lame", "-q:a", "2", temp_audio]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            
            gen, info = model.transcribe(temp_audio, beam_size=5, vad_filter=True)
            whisper_segments = list(gen)  # Convert to list for multiple passes
            
            if not whisper_segments:
                print("    -> Heuristic buffer re-transcription returned empty segments")
                return None
            
            # Build dict list from Whisper objects (separate variable to avoid self-contamination bug)
            buf_segs = []
            for s in whisper_segments:
                buf_segs.append({"start": start_time + s.start, "end": start_time + s.end, "text": s.text})
            return buf_segs if buf_segs else None
        finally:
            if os.path.exists(temp_audio): os.remove(temp_audio)

    print("  -> Running heuristic-based ad detection (no LLM available)...")
    
    start_buffer = get_buffer_segments(0, 120)
    end_buffer = get_buffer_segments(max(0, total_duration - 120), total_duration)
    
    if not start_buffer or not end_buffer:
        print("  -> Buffer re-transcription failed. Skipping ad detection.")
        return 0, segments[-1]["end"]

    # English detection heuristics — improved with block-based analysis
    
    def english_probability(text):
        """Estimate probability that text is English (not French)."""
        if not text.strip():
            return 0.0
        
        # Rule 1: Pure ASCII ratio (French text almost always has accented chars)
        ascii_ratio = sum(1 for c in text if ord(c) < 128) / max(len(text), 1)
        
        # Rule 2: Common French words presence — if found, likely French
        french_words = {"le", "la", "les", "de", "du", "des", "un", "une", 
                       "est", "sont", "pour", "avec", "dans", "ce", "que",
                       "qui", "il", "elle", "nous", "vous", "leur", "ses",
                       "mon", "ton", "son", "ma", "ta", "sa", "mes", "tes"}
        text_lower = text.lower()
        french_word_count = sum(1 for w in french_words if f" {w} " in f" {text_lower} ")
        
        # Rule 3: Common English words (broader detection, not just ad-specific)
        english_words = {"the", "and", "for", "this", "with", "that", "from", 
                        "are", "was", "were", "be", "been", "have", "has",
                        "had", "but", "not", "all", "will", "can", "their",
                        "your", "an", "or", "so", "if", "it", "to"}
        english_word_count = sum(1 for w in english_words if f" {w} " in f" {text_lower} ")
        
        # Rule 4: Common English ad phrases
        english_ad_phrases = [
            "free", "download", "start for free", "visit", "learn more",
            "healthcare", "optum", "monday.com", "express scripts",
            "pharmacy", "medication", "side effects", "interactions",
            "shipping", "refills", "mobile app", "get started",
            "close your eyes", "focus", "relax", "breathe",
            "open your eyes", "hello", "hi, thanks for calling",
            "sponsor", "sponsored", "ad", "episode"
        ]
        english_ad_count = sum(1 for p in english_ad_phrases if p.lower() in text_lower)
        
        # Calculate probability — lowered thresholds to be more sensitive
        prob = 0.0
        
        # High ASCII + no French words = suspicious (likely English)
        if ascii_ratio > 0.95 and french_word_count == 0:
            prob += 0.4  # Was 0.6, now lower so short segments can still trigger
        
        # Has common English words — strong signal even without ad phrases
        if english_word_count >= 2:
            prob += min(english_word_count * 0.15, 0.3)
        
        # Has English ad phrases
        if english_ad_count > 0:
            prob += min(english_ad_count * 0.15, 0.4)
        
        # Short text with high ASCII is more likely to be an ad snippet
        word_count = len(text.split())
        if word_count <= 8 and ascii_ratio > 0.9 and french_word_count == 0:
            prob += 0.15
        
        return min(prob, 1.0)

    # Detect continuous blocks of English at start
    # Lowered threshold from 3 to 2 consecutive segments for better sensitivity
    english_block_length = 0
    first_french_idx = 0
    
    for i, seg in enumerate(start_buffer):
        prob = english_probability(seg["text"])
        if prob > 0.4:  # Was 0.5 — lower threshold catches more English content
            english_block_length += 1
        else:
            # If we had a significant English block before this French segment, mark it
            if english_block_length >= 2:  # Was 3 — now requires only 2 consecutive
                first_french_idx = i
                break
            english_block_length = 0
    
    # Detect continuous blocks of English at end (reverse)
    last_french_idx = len(end_buffer) - 1
    english_block_length = 0
    
    for i in range(len(end_buffer) - 1, -1, -1):
        prob = english_probability(end_buffer[i]["text"])
        if prob > 0.4:  # Was 0.5 — lower threshold catches more English content
            english_block_length += 1
        else:
            if english_block_length >= 2:  # Was 3
                last_french_idx = i
                break
            english_block_length = 0

    start_time = start_buffer[first_french_idx]["start"]
    end_time = end_buffer[last_french_idx]["end"]
    
    print(f"  -> Heuristic detection: trimming from {start_time:.2f}s to {end_time:.2f}s")
    return start_time, end_time


def trim_audio(input_path, start_time, end_time):
    """Trims the audio file using FFmpeg."""
    print(f"Trimming audio: {start_time:.2f}s to {end_time:.2f}s...")
    trimmed_path = input_path.replace(".mp3", "_trimmed.mp3")
    
    # Use -ss before -i for faster seeking, but it might be less precise. 
    # For podcast ads, precision within a second is usually fine.
    duration = end_time - start_time
    command = [
        "ffmpeg", "-y",
        "-ss", str(start_time),
        "-i", input_path,
        "-t", str(duration),
        "-c", "copy", # Fast trim without re-encoding
        trimmed_path
    ]
    
    try:
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os.replace(trimmed_path, input_path)
        print("Trimming successful!")
        return True
    except Exception as e:
        print(f"Trimming failed: {e}")
        return False

def upload_to_lingq(title, audio_path, raw_text):
    print(f"Uploading to LingQ: {title}...")
    
    lesson_url = "https://www.lingq.com/api/v3/fr/lessons/"
    headers = {"Authorization": f"Token {LINGQ_API_TOKEN}"}
    
    def request_with_retry(method, url, **kwargs):
        for attempt in range(3):
            try:
                # CRITICAL FIX: Reset the file pointer to the beginning for retries.
                # If attempt 1 fails, attempt 2 will upload 0 bytes without this.
                if 'files' in kwargs and 'audio' in kwargs['files']:
                    file_obj = kwargs['files']['audio'][1]
                    if hasattr(file_obj, 'seek'):
                        file_obj.seek(0)
                        
                response = requests.request(method, url, **kwargs)
                response.raise_for_status()
                return response
            except requests.exceptions.RequestException as e:
                print(f"  [Attempt {attempt+1}/3] Request failed: {e}")
                if e.response is not None:
                    print(f"  API Response: {e.response.text}")
                if attempt == 2: raise e
        return None

    try:
        # Use "rb" and pass the file object directly, DO NOT use .read()
        with open(audio_path, "rb") as audio_file:
            data_payload = {
                "title": title,
                "text": raw_text,
                "save": "true",       
                "status": "private",  
                "language": "fr",
                "level": "1"
            }
            
            # Use a static ASCII filename to prevent LingQ extension-dropping bugs
            files_payload = {
                "audio": ("podcast_episode.mp3", audio_file, "audio/mpeg")
            }
            
            lesson_res = request_with_retry(
                "POST", 
                lesson_url, 
                headers=headers, 
                data=data_payload, 
                files=files_payload, 
                timeout=120
            )
            
        print(f"Successfully imported to LingQ: {title}")
        return True
        
    except requests.exceptions.RequestException as e:
        print(f"Upload failed. {e}")
        return False

if __name__ == "__main__":
    rss_feeds = sync_inbox()
    for url in rss_feeds:
        try:
            feed = feedparser.parse(url)
            if not feed.entries: continue
            
            latest = feed.entries[0]
            safe_title = clean_filename(latest.title)
            transcript_path = os.path.join(TRANSCRIPT_DIR, f"{safe_title}.txt")

            # Check if lesson is already processed
            if os.path.exists(transcript_path):
                print(f"Skipping {latest.title} (already imported).")
                continue

            # Download and Process
            title, audio_path = download_latest_episode(latest) # Assumes standard downloader
            # FIXED: We pass the pre-loaded model and use the full returned string
            final_text, segments = transcribe_audio(whisper_model, audio_path)
            
            # --- EXPERIMENTAL: Language Content Isolation ---
            trim_start, trim_end = isolate_language_content(whisper_model, audio_path, segments)
            
            # Validation: Ensure the resulting duration is not suspiciously short
            original_duration = segments[-1]["end"]
            trimmed_duration = trim_end - trim_start
            
            # If the trimmed version is less than 50% of the original, it's likely a mistake
            if trimmed_duration < (original_duration * 0.5):
                print(f"  -> Trimming rejected! Resulting duration ({trimmed_duration:.2f}s) is too short compared to original ({original_duration:.2f}s).")
                trim_start = 0
                trim_end = original_duration

            if trim_start > 0 or trim_end < segments[-1]["end"]:
                if trim_audio(audio_path, trim_start, trim_end):
                    # Update final_text to match trimmed audio
                    trimmed_segments = [s for s in segments if s["start"] >= trim_start and s["end"] <= trim_end]
                    final_text = " ".join([s["text"] for s in trimmed_segments])
                    
                    # Update transcript file
                    with open(transcript_path, "w", encoding="utf-8") as f:
                        f.write(final_text)
            # ----------------------------------------
            
            if upload_to_lingq(title, audio_path, final_text):
                print(f"Workflow successful for {title}!")
                
        except Exception as e:
            print(f"Error on {url}: {e}")
