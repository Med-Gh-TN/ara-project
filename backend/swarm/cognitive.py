import os
import json
import httpx
import logging

# Set up clean logging for our agent diagnostics
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Cognitive_Analyst")

# We strictly use Environment Variables for secrets. Never hardcode this in production.
GEMMA_API_KEY = os.getenv('GEMMA_API_KEY', '')

async def analyze_cognition(user_message: str) -> dict:
    """
    Agent 1: Cognitive Analyst.
    Determines intent, emotion, pacing, and if a factual check is required.
    Runs asynchronously to prevent blocking the main FastAPI thread.
    """
    system_prompt = f"""You are the Cognitive Analyst of an AI Swarm.
    Analyze the following user message: "{user_message}"

    You must return a raw JSON object with exactly these keys:
    "intent": (string) A brief description of what the user is trying to do.
    "emotional_state": (string) The perceived emotion of the user.
    "requires_factual_check": (boolean) Set to true ONLY if the user is asking for a verifiable fact, coding help, or real-world data. Set to false for casual chat or emotional support.
    "recommended_pacing": (string) "short", "medium", or "deep_dive".

    Return ONLY valid JSON. Do not include markdown formatting like ```json."""

    # Default fallback state to prevent server crashes if the LLM API timeouts
    default_state = {
        "intent": "general chat",
        "emotional_state": "neutral",
        "requires_factual_check": False,
        "recommended_pacing": "medium"
    }

    if not GEMMA_API_KEY:
        logger.warning("⚠️ GEMMA_API_KEY is missing. Using default cognitive state.")
        return default_state

    # THE FIX: Explicitly ensuring the https:// protocol is untouched
    url = f"[https://generativelanguage.googleapis.com/v1beta/models/gemma-3-27b-it:generateContent?key=](https://generativelanguage.googleapis.com/v1beta/models/gemma-3-27b-it:generateContent?key=){GEMMA_API_KEY}"
    payload = {
        "contents": [{"parts": [{"text": system_prompt}]}],
        "generationConfig": {"temperature": 0.1}
    }

    try:
        logger.info("🧠 Tokenizing input and analyzing intent...")
        async with httpx.AsyncClient() as client:
            response = await client.post(
                url,
                json=payload,
                headers={'Content-Type': 'application/json'},
                timeout=10.0 # Strict timeout to keep the UI snappy
            )
            response.raise_for_status()
            data = response.json()
            
            # Navigate the JSON tree safely
            res_text = data['candidates'][0]['content']['parts'][0]['text'].strip()
            
            # Bulletproof JSON extraction
            clean_json = res_text.replace("```json", "").replace("```", "").strip()
            analysis = json.loads(clean_json)
            
            logger.info(f"✅ Analysis complete: Fact Check [{analysis.get('requires_factual_check')}] | Emotion [{analysis.get('emotional_state')}]")
            return analysis

    except Exception as e:
        logger.error(f"❌ Failed cognitive parsing: {str(e)}. Defaulting to safe state.")
        return default_state