from datetime import datetime, timezone
from typing import Literal

from langchain_core.tools import tool

MemoryCategory = Literal["preferences", "goals", "commitments"]


def build_memory_tools(store, user_id):
    def memory_namespace(category: MemoryCategory) -> tuple[str, ...]:
        """Return the namespace for the current user and memory category."""
        return ("prosper_ai", user_id, category)

    @tool
    async def save_memory(category: MemoryCategory, key: str, information: str) -> dict:
        """Save or update a confirmed, lasting financial fact about the user."""
        key = key.strip()
        information = information.strip()

        if not key or not information:
            return {
                "status": "error",
                "message": "A nonempty key and information are required.",
            }

        await store.aput(
            memory_namespace(category),
            key,
            {
                "name": information,
                "source": "user",
                "updated_at": datetime.now(timezone.utc).isoformat(),
            },
        )

        return {"status": "saved", "category": category, "key": key}

    @tool
    async def get_memory(category: MemoryCategory, key: str) -> dict:
        """Retrieve one memory using its exact category and key."""
        item = await store.aget(memory_namespace(category), key.strip())

        if item is None:
            return {"status": "not_found", "category": category, "key": key}

        return {
            "status": "found",
            "category": category,
            "key": item.key,
            "memory": item.value,
        }

    @tool
    async def search_memories(query: str) -> list[dict]:
        """Find up to three relevant memories for the current user."""
        query = query.strip()

        if not query:
            return []

        results = await store.asearch(("prosper_ai", user_id), query=query, limit=3)

        return [
            {
                "category": item.namespace[-1],
                "key": item.key,
                "memory": item.value,
                "score": item.score,
            }
            for item in results
        ]

    return [save_memory, get_memory, search_memories]
