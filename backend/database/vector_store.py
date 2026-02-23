import os
import uuid
from datetime import datetime
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
import logging

logger = logging.getLogger("Vector_Store")

# Fetch credentials from .env
QDRANT_URL = os.getenv("QDRANT_URL", "")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")
COLLECTION_NAME = "ara_memories"

class VectorStore:
    """
    Ara's Long-Term Semantic Brain (Cloud Edition).
    Handles embedding generation locally, but stores and searches vectors in Qdrant Cloud.
    """
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        logger.info(f"🧠 Loading Embedding Model: {model_name}...")
        self.encoder = SentenceTransformer(model_name)
        # all-MiniLM-L6-v2 outputs vectors with exactly 384 dimensions
        self.dimension = self.encoder.get_sentence_embedding_dimension()
        
        # Connect to Qdrant Cloud
        if not QDRANT_URL or not QDRANT_API_KEY:
            logger.warning("⚠️ Qdrant credentials missing. Falling back to local IN-MEMORY mode (will wipe on restart).")
            self.client = QdrantClient(":memory:")
        else:
            logger.info("☁️ Connecting to Qdrant Cloud...")
            self.client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

        # Initialize the collection if it doesn't exist yet
        if not self.client.collection_exists(COLLECTION_NAME):
            logger.info(f"✨ Creating new Qdrant collection: {COLLECTION_NAME}")
            self.client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(size=self.dimension, distance=Distance.COSINE),
            )
        else:
            logger.info(f"✅ Successfully linked to existing Qdrant collection: {COLLECTION_NAME}")

    def add_memory(self, text: str, emotion: str = "neutral", context_type: str = "user_disclosure") -> str:
        """Embed and save a new memory to the Qdrant Cloud vector store."""
        if not text.strip():
            return ""

        # 1. Generate the vector embedding
        vector = self.encoder.encode(text).tolist()
        
        # 2. Qdrant requires unique IDs for points
        point_id = str(uuid.uuid4())
        
        # 3. Create the payload (metadata)
        payload = {
            "text": text,
            "emotion": emotion,
            "type": context_type,
            "timestamp": datetime.utcnow().isoformat()
        }

        # 4. Upsert to Cloud
        self.client.upsert(
            collection_name=COLLECTION_NAME,
            points=[PointStruct(id=point_id, vector=vector, payload=payload)]
        )
        
        logger.info(f"☁️💾 Memory saved to Qdrant Cloud: '{text[:30]}...'")
        return point_id

    def recall(self, query: str, top_k: int = 3) -> list:
        """Search Qdrant Cloud for semantically relevant memories."""
        # 1. Embed the search query
        query_vector = self.encoder.encode(query).tolist()
        
        # 2. Perform the similarity search in the cloud
        try:
            search_result = self.client.search(
                collection_name=COLLECTION_NAME,
                query_vector=query_vector,
                limit=top_k
            )

            # 3. Format exactly how Agent 3 (Memory) expects it
            results = []
            for hit in search_result:
                results.append({
                    "score": hit.score, # Cosine similarity score (1.0 is a perfect match)
                    "memory": hit.payload.get("text", ""),
                    "emotion": hit.payload.get("emotion", "neutral"),
                    "timestamp": hit.payload.get("timestamp", "")
                })
            
            return results
        except Exception as e:
            logger.error(f"❌ Qdrant recall failed: {e}")
            return []