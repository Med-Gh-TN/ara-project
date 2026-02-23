import logging
import asyncio
from duckduckgo_search import DDGS

# Set up clean logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Fact_Checker")

def _sync_search(query: str) -> list:
    """Synchronous search function to be offloaded to a background thread."""
    with DDGS() as ddgs:
        return list(ddgs.text(query, max_results=2))

async def check_facts(user_message: str, requires_check: bool) -> str:
    """
    Agent 2: Fact Checker.
    Uses DuckDuckGo to pull live context ONLY if Agent 1 flagged it as necessary.
    Offloads to a background thread to prevent blocking the FastAPI event loop.
    """
    if not requires_check:
        logger.info("💤 Casual chat detected. Web search bypassed to save latency.")
        return ""

    logger.info("🔍 Accessing live internet via DuckDuckGo...")
    try:
        # We offload the blocking search to a worker thread so the server remains blazing fast
        results = await asyncio.to_thread(_sync_search, user_message)

        if results:
            facts = "\n".join([f"- {r['title']}: {r['body']}" for r in results])
            logger.info("✅ Live data fetched successfully.")
            return f"\n[Live Web Facts for Context]:\n{facts}"

        logger.warning("⚠️ No search results found.")
        return ""
        
    except Exception as e:
        logger.error(f"❌ Search engine offline or error: {str(e)}")
        return ""