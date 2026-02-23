import aiosqlite
import os
import json
from datetime import datetime
from typing import List, Dict

# We use an environment variable for the DB path so it can be easily swapped in production
DB_PATH = os.getenv("SQLITE_DB_PATH", "ara_core.db")

async def init_db():
    """
    Initialize the relational database schema.
    This creates the necessary tables if they don't already exist.
    """
    async with aiosqlite.connect(DB_PATH) as db:
        # We might want to store user-specific metadata later
        await db.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                preferences TEXT
            )
        ''')
        
        # Core chat history table
        await db.execute('''
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                timestamp TEXT NOT NULL
            )
        ''')
        await db.commit()
        print("✅ Database schema initialized successfully.")

class SQLiteClient:
    """
    A strictly typed, async client for handling Ara's short-term relational memory.
    """
    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path

    async def save_message(self, session_id: str, role: str, content: str) -> None:
        """Save a single chat message to the history."""
        timestamp = datetime.utcnow().isoformat()
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
                (session_id, role, content, timestamp)
            )
            await db.commit()

    async def get_chat_history(self, session_id: str, limit: int = 10) -> List[Dict[str, str]]:
        """
        Retrieve the most recent chat history for context.
        Returns a list of dictionaries formatted for standard LLM ingestion.
        """
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            # We order by timestamp DESC to get the latest, then reverse in Python to maintain chronological order
            async with db.execute(
                "SELECT role, content FROM messages WHERE session_id = ? ORDER BY timestamp DESC LIMIT ?",
                (session_id, limit)
            ) as cursor:
                rows = await cursor.fetchall()
                
                # Format and reverse to chronological order (oldest to newest for the context window)
                history = [{"role": row["role"], "content": row["content"]} for row in rows]
                return history[::-1]