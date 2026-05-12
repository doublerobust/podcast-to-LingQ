import requests
import time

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
    Ensures a model is ready for use.
    If any model is already loaded, returns that model's ID.
    If no model is loaded, attempts to load the default_model.
    Returns None if no model can be made available.
    """
    loaded_models = get_loaded_models(base_url)
    
    if loaded_models:
        active_model = loaded_models[0]
        print(f"  [LM Studio] Found loaded model: {active_model}. Using it.")
        return active_model
    
    print(f"  [LM Studio] No models loaded. Attempting to load default...")
    if load_model(base_url, default_model):
        # Wait and verify the model is actually loaded (up to 30 seconds)
        for i in range(15):
            time.sleep(2)
            loaded_models = get_loaded_models(base_url)
            if loaded_models:
                print(f"  [LM Studio] Model {loaded_models[0]} is now ready.")
                return loaded_models[0]
        
        # If still not in list after waiting, try a test request to see if it works anyway
        print(f"  [LM Studio] Model not in /models list yet. Testing chat endpoint...")
        try:
            resp = requests.post(
                f"{base_url}/chat/completions",
                json={
                    "model": default_model,
                    "messages": [{"role": "user", "content": "test"}],
                    "max_tokens": 1
                },
                timeout=30
            )
            if resp.status_code == 200:
                print(f"  [LM Studio] Model {default_model} works via chat endpoint.")
                return default_model
        except Exception as test_err:
            print(f"  [LM Studio] Test request failed: {test_err}")
    
    # Loading completely failed - return None to signal the caller
    print(f"  [LM Studio] WARNING: Could not load any model. Ad detection will be skipped.")
    return None
