import requests
import time

# Models known to support chat completions (not embeddings).
# Ordered by priority — try these first when no model is loaded.
CHAT_MODELS = [
    "qwen/qwen3.6-27b",
    "google/gemma-4-e4b",
    "google/gemma-4-31b",
]

def get_loaded_models(base_url):
    """
    Checks what models are currently loaded in LM Studio.
    Returns a list of loaded model IDs.
    """
    try:
        response = requests.get(f"{base_url}/models", timeout=5)
        response.raise_for_status()
        data = response.json()
        
        # In LM Studio v1 API, the 'data' field contains the list of models.
        # If a model is loaded, it will appear here. 
        # Usually, LM Studio only shows loaded models in /v1/models.
        return [m["id"] for m in data.get("data", [])]
    except Exception as e:
        print(f"  [LM Studio] Error checking loaded models: {e}")
        return []

def load_model(base_url, model_id):
    """
    Requests LM Studio to load a specific model.
    """
    print(f"  [LM Studio] Attempting to load model: {model_id}...")
    try:
        # LM Studio specific endpoint for loading models
        # Note: Some versions use /v1/models/load, others might behave differently.
        # This is the standard way to trigger a load in recent LM Studio versions.
        response = requests.post(
            f"{base_url}/models/load",
            json={"model": model_id},
            timeout=120 # Loading can take time
        )
        response.raise_for_status()
        print(f"  [LM Studio] Model load request sent successfully.")
        
        # Give it a few seconds to actually initialize
        time.sleep(2)
        return True
    except Exception as e:
        print(f"  [LM Studio] Error loading model: {e}")
        return False

def ensure_model_ready(base_url, default_model):
    """
    Ensures a chat-capable model is ready for use.
    
    If any chat-capable model is already loaded, returns that model's ID.
    If no model is loaded, tries to load a known chat-capable model in priority order.
    Returns None if no model can be made available.
    """
    loaded_models = get_loaded_models(base_url)
    
    # Filter loaded models to only chat-capable ones (skip embeddings/other types)
    chat_loaded = [m for m in loaded_models if not _is_embedding_model(m)]
    
    if chat_loaded:
        active_model = chat_loaded[0]
        print(f"  [LM Studio] Found loaded model: {active_model}. Using it.")
        return active_model
    
    # Also check if any loaded model is a known chat model (even if not in CHAT_MODELS)
    non_embedding_loaded = [m for m in loaded_models 
                           if not m.startswith("text-embedding") 
                           and "embeddings" not in m.lower()]
    
    if non_embedding_loaded:
        active_model = non_embedding_loaded[0]
        print(f"  [LM Studio] Found loaded model (non-embedding): {active_model}. Using it.")
        return active_model
    
    # No suitable model loaded — try loading chat-capable models in priority order
    print(f"  [LM Studio] No chat-capable models loaded. Attempting to load from CHAT_MODELS list...")
    
    for candidate in CHAT_MODELS:
        print(f"  [LM Studio] Trying to load: {candidate}")
        if load_model(base_url, candidate):
            # Wait and verify the model is actually loaded (up to 30 seconds)
            for i in range(15):
                time.sleep(2)
                loaded_models = get_loaded_models(base_url)
                chat_loaded = [m for m in loaded_models if not _is_embedding_model(m)]
                if chat_loaded:
                    print(f"  [LM Studio] Model {chat_loaded[0]} is now ready.")
                    return chat_loaded[0]
            
            # If still not visible, try a test request to see if it works anyway
            print(f"  [LM Studio] Model not in /models list yet. Testing chat endpoint...")
            try:
                resp = requests.post(
                    f"{base_url}/chat/completions",
                    json={
                        "model": candidate,
                        "messages": [{"role": "user", "content": "test"}],
                        "max_tokens": 1
                    },
                    timeout=30
                )
                if resp.status_code == 200:
                    print(f"  [LM Studio] Model {candidate} works via chat endpoint.")
                    return candidate
            except Exception as test_err:
                print(f"  [LM Studio] Test request failed for {candidate}: {test_err}")
    
    # Loading completely failed — try the default_model as a last resort
    if default_model not in CHAT_MODELS:
        print(f"  [LM Studio] Trying default model: {default_model}...")
        if load_model(base_url, default_model):
            for i in range(15):
                time.sleep(2)
                loaded_models = get_loaded_models(base_url)
                chat_loaded = [m for m in loaded_models if not _is_embedding_model(m)]
                if chat_loaded:
                    print(f"  [LM Studio] Model {chat_loaded[0]} is now ready.")
                    return chat_loaded[0]
    
    # Loading completely failed - return None to signal the caller
    print(f"  [LM Studio] WARNING: Could not load any chat-capable model. Ad detection will be skipped.")
    return None


def _is_embedding_model(model_id):
    """Check if a model ID looks like an embedding model (not suitable for chat)."""
    lower = model_id.lower()
    embedding_indicators = [
        "embeddings", 
        "embedding",
        "text-embedding",
        "nomic-embed-text"
    ]
    return any(ind in lower for ind in embedding_indicators)
