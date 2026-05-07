import os
import feedparser
import requests
import unicodedata

# L'importation magique : on réutilise toutes vos fonctions optimisées !
from main import (
    clean_filename, 
    download_latest_episode, 
    transcribe_audio, 
    upload_to_lingq, 
    whisper_model, 
    TRANSCRIPT_DIR,
    load_config
)

# Load dynamic configuration from private file
_config = load_config()
RSS_URL = _config.get("IMPORT_RSS_URL", "your_rss_url_here")
SERIES_KEYWORD = _config.get("IMPORT_SERIES_KEYWORD", "your_keyword_here")

def normalize_text(text):
    """Removes accents, normalizes whitespace, and converts to lowercase."""
    text = "".join(
        c for c in unicodedata.normalize('NFD', text)
        if unicodedata.category(c) != 'Mn'
    )
    return " ".join(text.split()).lower()

def import_specific_series():
    print(f"Recherche de la série '{SERIES_KEYWORD}' dans le flux...")
    
    # Fetch feed explicitly with UTF-8 to avoid encoding issues
    response = requests.get(RSS_URL)
    response.encoding = 'utf-8'
    feed = feedparser.parse(response.text)
    
    # Isoler tous les épisodes correspondants au mot-clé (normalized)
    episodes = [
        entry for entry in feed.entries 
        if normalize_text(SERIES_KEYWORD) in normalize_text(entry.title)
    ]
    
    # Inverser la liste pour commencer chronologiquement par l'épisode 1/5
    episodes.reverse()
    
    if not episodes:
        print("Aucun épisode trouvé. Vérifiez le mot-clé ou le flux RSS.")
        return
        
    print(f"{len(episodes)} épisodes trouvés ! Début du traitement massif sur le GPU...\n")

    for entry in episodes:
        safe_title = clean_filename(entry.title)
        transcript_path = os.path.join(TRANSCRIPT_DIR, f"{safe_title}.txt")
        
        # Sécurité pour ne pas refaire le travail
        if os.path.exists(transcript_path):
            print(f"Ignoré : '{entry.title}' (déjà transcrit)")
            continue
            
        try:
            print(f"--- Traitement de : {entry.title} ---")
            
            # Le workflow est exactement le même que votre automatisation quotidienne
            title, audio_path = download_latest_episode(entry)
            final_text = transcribe_audio(whisper_model, audio_path)
            
            if upload_to_lingq(title, audio_path, final_text):
                print(f"✅ Succès pour : {title}\n")
                
        except Exception as e:
            print(f"❌ Erreur sur {entry.title} : {e}\n")

if __name__ == "__main__":
    import_specific_series()