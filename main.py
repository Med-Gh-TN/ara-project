import sys
import os

# --- SILICON VALLEY PATH HACK ---
# This forces Python to look at the current folder for our 'backend' package
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import asyncio
import json
import logging
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

# Absolute imports from the backend package
from backend.database.sqlite_client import init_db, SQLiteClient
from backend.swarm.cognitive import analyze_cognition
from backend.swarm.search import check_facts
from backend.swarm.memory import process_memory
from backend.swarm.core import stream_ara_response

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("FastAPI_Gateway")

app = FastAPI(title="Project Ara: Swarm API", version="5.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

db_client = SQLiteClient()

@app.on_event("startup")
async def startup_event():
    logger.info("🚀 Ara is waking up...")
    await init_db()

class ChatRequest(BaseModel):
    session_id: str
    message: str

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    user_message = request.message
    session_id = request.session_id

    await db_client.save_message(session_id, "user", user_message)
    history = await db_client.get_chat_history(session_id, limit=6)

    async def event_generator():
        yield "data: {\"status\": \"analyzing_intent\"}\n\n"
        analysis = await analyze_cognition(user_message)
        emotion = analysis.get("emotional_state", "neutral")
        requires_check = analysis.get("requires_factual_check", False)

        yield "data: {\"status\": \"gathering_context\"}\n\n"
        memory_task = process_memory(user_message, emotion)
        search_task = check_facts(user_message, requires_check)
        
        memory_context, factual_context = await asyncio.gather(memory_task, search_task)

        yield "data: {\"status\": \"streaming_response\"}\n\n"
        full_response = ""
        
        async for text_chunk in stream_ara_response(user_message, history, analysis, memory_context, factual_context):
            full_response += text_chunk
            chunk_data = json.dumps({"chunk": text_chunk})
            yield f"data: {chunk_data}\n\n"

        await db_client.save_message(session_id, "assistant", full_response)
        yield "data: {\"status\": \"done\"}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
