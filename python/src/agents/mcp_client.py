"""
MCP Client for Agents

This lightweight client allows PydanticAI agents to call knowledge base
operations via the server's HTTP API endpoints.
"""

import json
import logging
import os
from typing import Any

import httpx

logger = logging.getLogger(__name__)


class MCPClient:
    """Client for calling knowledge base operations via server HTTP API."""

    def __init__(self, server_url: str = None):
        """
        Initialize client for server API calls.

        Args:
            server_url: Server URL (defaults to service discovery)
        """
        if server_url:
            self.server_url = server_url
        else:
            # Get server URL from environment
            server_port = os.getenv("ARCHON_SERVER_PORT", "8181")
            # In Docker, use container name; locally use localhost
            if os.getenv("SERVICE_DISCOVERY_MODE") == "docker_compose":
                self.server_url = f"http://archon-server:{server_port}"
            else:
                self.server_url = f"http://localhost:{server_port}"

        self.client = httpx.AsyncClient(timeout=60.0)
        logger.info(f"MCP Client initialized with server URL: {self.server_url}")

    async def __aenter__(self):
        """Async context manager entry."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.close()

    async def close(self):
        """Close the HTTP client."""
        await self.client.aclose()

    async def perform_rag_query(self, query: str, source: str = None, match_count: int = 5) -> str:
        """Perform a RAG query through the server API."""
        try:
            response = await self.client.post(
                f"{self.server_url}/api/rag/query",
                json={"query": query, "source": source, "match_count": match_count},
                headers={"Content-Type": "application/json"},
            )
            response.raise_for_status()
            result = response.json()
            return json.dumps(result)
        except httpx.HTTPError as e:
            logger.error(f"HTTP error performing RAG query: {e}")
            return json.dumps({"success": False, "error": f"Failed to perform RAG query: {str(e)}"})
        except Exception as e:
            logger.error(f"Error performing RAG query: {e}")
            return json.dumps({"success": False, "error": str(e)})

    async def get_available_sources(self) -> str:
        """Get available sources through the server API."""
        try:
            response = await self.client.get(
                f"{self.server_url}/api/rag/sources",
                headers={"Content-Type": "application/json"},
            )
            response.raise_for_status()
            result = response.json()
            return json.dumps(result)
        except httpx.HTTPError as e:
            logger.error(f"HTTP error getting sources: {e}")
            return json.dumps({"success": False, "error": f"Failed to get sources: {str(e)}"})
        except Exception as e:
            logger.error(f"Error getting sources: {e}")
            return json.dumps({"success": False, "error": str(e)})

    async def search_code_examples(
        self, query: str, source_id: str = None, match_count: int = 5
    ) -> str:
        """Search code examples through the server API."""
        try:
            response = await self.client.post(
                f"{self.server_url}/api/rag/code-examples",
                json={"query": query, "source": source_id, "match_count": match_count},
                headers={"Content-Type": "application/json"},
            )
            response.raise_for_status()
            result = response.json()
            return json.dumps(result)
        except httpx.HTTPError as e:
            logger.error(f"HTTP error searching code examples: {e}")
            return json.dumps({"success": False, "error": f"Failed to search code examples: {str(e)}"})
        except Exception as e:
            logger.error(f"Error searching code examples: {e}")
            return json.dumps({"success": False, "error": str(e)})


# Global MCP client instance (created on first use)
_mcp_client: MCPClient | None = None


async def get_mcp_client() -> MCPClient:
    """
    Get or create the global MCP client instance.

    Returns:
        MCPClient instance
    """
    global _mcp_client

    if _mcp_client is None:
        _mcp_client = MCPClient()

    return _mcp_client
