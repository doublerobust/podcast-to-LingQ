import os
import requests
import feedparser
from faster_whisper import WhisperModel
import sys
import subprocess
import re
import rss_extractor

# --- CONFIGURATION ---
# Path to the folder where you forward Apple Podcasts from your phone
DROPBOX_INBOX = r"C:\Users\shent\Dropbox\Podcasts"
# Permanent list of your subscribed RSS feeds
FEEDS_FILE = "feeds.txt"
LINGQ_API_TOKEN = "f47fb765f267357b2b94cdc693f6497dd31f454e"
WHISPER_MODEL_SIZE = "large-v3-turbo"  # options: tiny, base, small, medium, large-v3
AUDIO_DIR = "downloads"
TRANSCRIPT_DIR = "transcripts"
DEVICE = "cuda"
COMPUTE_TYPE = "float16"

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

def strip_timestamps(text):
    # This regex removes things like [12.45s -> 15.00s]
    return re.sub(r'\[\d+\.\d+s -> \d+\.\d+s\]\s*', '', text)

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
    segments, info = model.transcribe(
        audio_path, 
        beam_size=5, 
        vad_filter=True, 
        language="fr" 
    )
    
    # segments are joined without timestamps here
    full_text = " ".join([segment.text for segment in segments])
    
    transcript_path = os.path.join(TRANSCRIPT_DIR, os.path.basename(audio_path).replace(".mp3", ".txt"))
    with open(transcript_path, "w", encoding="utf-8") as f:
        f.write(full_text)
    return full_text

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
            final_text = transcribe_audio(whisper_model, audio_path)
            
            if upload_to_lingq(title, audio_path, final_text):
                print(f"Workflow successful for {title}!")
                
        except Exception as e:
            print(f"Error on {url}: {e}")
