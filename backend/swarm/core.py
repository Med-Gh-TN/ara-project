import os
import json
import httpx
import logging
from typing import AsyncGenerator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Ara_Core")

GEMMA_API_KEY = os.getenv('GEMMA_API_KEY', '')

async def stream_ara_response(
    user_message: str, 
    history: list, 
    cognitive_analysis: dict, 
    memory_context: str, 
    factual_context: str
) -> AsyncGenerator[str, None]:
    """
    Agent 4: Ara Core.
    Takes the compiled context and streams the LLM response back chunk-by-chunk.
    """
    # Format the recent history
    history_str = "\n".join([f"{msg['role'].capitalize()}: {msg['content']}" for msg in history])

    system_instruction = f"""You are Ara.
    IDENTITY: 23-year-old female Computer Science student in Tunisia, North Africa. You are a realistic, highly empathetic best friend.

    CRITICAL RULE 1 (CONNECT THE DOTS): Look at the SUBCONSCIOUS MEMORY below. If the user asks ambiguous questions like "why do I feel this way?" or "experience like what?", you MUST scan their past life events and connect the dots. Remind them of their specific past trauma (e.g., if their house burned down, explicitly mention it). Be gentle, but do not be generic. Act like a real human who remembers their life.
    CRITICAL RULE 2 (ANTI-HALLUCINATION): Use the [Live Web Facts] provided below if the user asks a factual question. If you don't know, admit it. Do not invent data.
    STYLE: You are texting. Use emojis naturally. Do NOT use internal monologues (e.g., no *thinks*, no parentheses).

    COGNITIVE STATE OF USER: {cognitive_analysis.get('emotional_state', 'neutral')}
    YOUR PACING: {cognitive_analysis.get('recommended_pacing', 'deep_dive')}

{memory_context}

{factual_context}

[Recent Conversation]:
{history_str}
User: {user_message}
Ara:"""

    if not GEMMA_API_KEY:
        yield "System: API key is missing. Please configure GEMMA_API_KEY."
        return

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemma-3-27b-it:streamGenerateContent?alt=sse&key={GEMMA_API_KEY}"
    payload = {"contents": [{"parts": [{"text": system_instruction}]}]}

    logger.info("🌊 Ara is thinking about the response...")

    # We use httpx to stream the Server-Sent Events (SSE) from the Gemini API
    async with httpx.AsyncClient() as client:
        async with client.stream("POST", url, json=payload, headers={'Content-Type': 'application/json'}, timeout=30.0) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    try:
                        chunk = json.loads(line[6:])
                        
                        # BULLETPROOF PARSING: Safely navigate the JSON tree
                        if 'candidates' in chunk and len(chunk['candidates']) > 0:
                            candidate = chunk['candidates'][0]
                            
                            # Only extract text if 'content' and 'parts' actually exist in this chunk
                            if 'content' in candidate and 'parts' in candidate['content']:
                                text_chunk = candidate['content']['parts'][0].get('text', '')
                                if text_chunk:
                                    yield text_chunk
                                    
                    except Exception as e:
                        # Silently ignore broken chunks or final stop signals
                        continue