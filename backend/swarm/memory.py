import os
import json
import httpx
import logging
from database.vector_store import VectorStore

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Memory_Architect")

GEMMA_API_KEY = os.getenv('GEMMA_API_KEY', '')

# Initialize our Vector Database
vector_db = VectorStore()

def extract_json_from_text(text: str) -> dict:
    """Bulletproof JSON extractor to handle LLM markdown quirks."""
    try:
        start = text.find('{')
        end = text.rfind('}')
        if start != -1 and end != -1:
            return json.loads(text[start:end+1])
        return None
    except Exception:
        return None

async def process_memory(user_message: str, emotion: str = "neutral") -> str:
    """
    Agent 3: Memory Architect.
    1. Recalls relevant past memories from FAISS.
    2. Uses Gemma to check if the current message contains NEW memories to save.
    """
    # --- PART 1: RECALL ---
    past_context = vector_db.recall(user_message, top_k=3)
    
    if past_context:
        formatted_recall = "\n[Subconscious Memory Recalled]:\n" + "\n".join(
            [f"- ({m['timestamp'][:10]}) {m['memory']} [Emotional context: {m['emotion']}]" for m in past_context]
        )
        logger.info(f"🧠 Recalled {len(past_context)} relevant memories.")
    else:
        formatted_recall = "\n[Subconscious Memory Recalled]: No relevant past context found."

    # --- PART 2: EXTRACT & SAVE ---
    system_prompt = f"""You are the Memory Architect of an AI Swarm.
    Analyze the user's message: "{user_message}"

    If the user reveals significant new personal information (traumas, life events, technical skills, recurring emotions, preferences), extract it into a brief, 1-sentence summary.
    If NO significant new information is present (casual chat), return the exact word "NULL".

    If updating, return ONLY a raw JSON object with keys: "memory" (string) and "type" (string: 'preference', 'event', 'skill', 'relationship')."""

    if not GEMMA_API_KEY:
        return formatted_recall

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemma-3-27b-it:generateContent?key={GEMMA_API_KEY}"
    payload = {
        "contents": [{"parts": [{"text": system_prompt}]}], 
        "generationConfig": {"temperature": 0.1}
    }

    try:
        logger.info("💾 Scanning for new long-term metadata...")
        async with httpx.AsyncClient() as client:
            response = await client.post(
                url, 
                json=payload, 
                headers={'Content-Type': 'application/json'}, 
                timeout=10.0
            )
            response.raise_for_status()
            res_text = response.json()['candidates'][0]['content']['parts'][0]['text'].strip()

            if "NULL" in res_text[:10]:
                logger.info("💤 No new memory parameters detected. Retaining current state.")
                return formatted_recall

            new_memory = extract_json_from_text(res_text)
            
            if new_memory and "memory" in new_memory:
                # Save the new memory into our FAISS Vector Database!
                vector_db.add_memory(new_memory["memory"], emotion, new_memory.get("type", "general"))
                logger.info(f"✅ New memory embedded deeply: {new_memory['memory']}")
                
    except Exception as e:
        logger.error(f"❌ Memory API failure: {str(e)}")

    # We return the recalled context so it can be injected into Ara's final prompt
    return formatted_recall