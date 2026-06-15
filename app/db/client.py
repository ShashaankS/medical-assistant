import os
from supabase._async.client import AsyncClient, create_client

_client: AsyncClient | None = None


async def get_client() -> AsyncClient:
    global _client
    if _client is None:
        url = os.environ["SUPABASE_URL"]
        key = os.environ["SUPABASE_SERVICE_KEY"]
        _client = await create_client(url, key)
    return _client


async def close_client() -> None:
    global _client
    if _client is not None:
        if hasattr(_client, "aclose"):
            await _client.aclose()
        _client = None
