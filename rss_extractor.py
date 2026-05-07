import os
import requests
import re
import json

def resolve_apple_to_rss(apple_url):
    """
    Converts an Apple Podcasts URL to a raw RSS Feed URL using the iTunes API.
    """
    print(f"Resolving Apple Podcast link: {apple_url}")
    try:
        # Extract the ID from the URL (e.g., id1704984604)
        match = re.search(r"id(\+?\d+)", apple_url)
        if not match:
            print("  Error: Could not find a valid Podcast ID in the URL.")
            return None
            
        podcast_id = match.group(1)
        
        # Query iTunes Search API for the metadata
        api_url = f"https://itunes.apple.com/lookup?id={podcast_id}&entity=podcast"
        response = requests.get(api_url, timeout=10)
        data = response.json()
        
        if data["resultCount"] > 0:
            rss_url = data["results"][0].get("feedUrl")
            print(f"  Success! Found RSS: {rss_url}")
            return rss_url
        else:
            print("  Error: iTunes API returned no results for this ID.")
    except Exception as e:
        print(f"  Error resolving Apple link: {e}")
    return None

def extract_url_from_file(file_path):
    """
    Reads .url files (Windows/Dropbox shortcuts) to find the hidden link.
    """
    ext = os.path.splitext(file_path)[1].lower()
    try:
        # Using 'ignore' errors for potential encoding issues in .url files
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
            
            if ext == ".url":
                # Search for the line starting with 'URL='
                for line in content.splitlines():
                    if line.strip().startswith("URL="):
                        return line.replace("URL=", "").strip()
            else:
                return content.strip()
    except Exception as e:
        print(f"Error reading file {file_path}: {e}")
    return None

def get_rss_from_file(file_path):
    """
    The main wrapper function to test the full extraction path.
    """
    raw_link = extract_url_from_file(file_path)
    if not raw_link:
        print("No link found in file.")
        return None
        
    if "podcasts.apple.com" in raw_link:
        return resolve_apple_to_rss(raw_link)
    
    return raw_link
