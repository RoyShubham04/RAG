import os 
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

API_KEYS = [
    os.getenv("GEMINI_API_KEY_1"),
    os.getenv("GEMINI_API_KEY_2"),
    os.getenv("GEMINI_API_KEY_3")
]

API_KEYS = [key for key in API_KEYS if key]
if not API_KEYS:
    raise ValueError("No API Keys found in .env")
#print(f"{len(API_KEYS)} API Keys loaded successfully.")

#Three LLM clients
llm_clients = [
    ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite", temperature=0, google_api_key=key)
        for key in API_KEYS
]
active_llm_index = 0

#Automatic failover mechanism
def is_quota_error(error):
    """Identify quota and rate-limit errors."""
    message = str(error).lower()
    status_code = (
        getattr(error, "status_code", None)
        or getattr(getattr(error, "response", None), "status_code", None)
    )

    return (
        status_code == 429
        or "resource_exhausted" in message
        or "quota" in message
        or "rate limit" in message
        or "too many requests" in message
    )

def invoke_with_fallback(prompt):
    global active_llm_index
    total_keys = len(llm_clients)
    for attempt in range(total_keys):
        current_index = (active_llm_index + attempt) % total_keys
        try:
            print(f"Using Gemini API Key {current_index + 1}")
            response = llm_clients[current_index].invoke(prompt)
            active_llm_index = current_index
            return response
        except Exception as e:
            if is_quota_error(e):
                print(
                    f"API Key {current_index + 1} exhausted. "
                    "Switching to backup..."
                )
                continue
            # Don't hide unrelated errors
            raise e

    raise RuntimeError(
        "All Gemini API keys have exhausted their quota."
    )

