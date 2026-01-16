"""
Agent Chat API - Polling-based chat with SSE proxy to AI agents
"""

import asyncio
import logging
import os
import uuid
from datetime import datetime, timezone

import httpx
from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel

logger = logging.getLogger(__name__)

# Create router
router = APIRouter(prefix="/api/agent-chat", tags=["agent-chat"])

# Simple in-memory session storage
sessions: dict[str, dict] = {}

# Agents service configuration
AGENTS_ENABLED = os.getenv("AGENTS_ENABLED", "false").lower() == "true"
AGENTS_PORT = os.getenv("ARCHON_AGENTS_PORT", "8052")
AGENTS_URL = f"http://archon-agents:{AGENTS_PORT}"


# Request/Response models
class CreateSessionRequest(BaseModel):
    project_id: str | None = None
    agent_type: str = "rag"


class ChatMessage(BaseModel):
    id: str
    content: str
    sender: str
    timestamp: datetime
    agent_type: str | None = None


async def call_agent(session_id: str, user_message: str, context: dict | None = None):
    """Call the agents service to get a response."""
    session = sessions.get(session_id)
    if not session:
        logger.error(f"Session {session_id} not found for agent call")
        return

    agent_type = session.get("agent_type", "rag")

    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            # Call the agents service
            response = await client.post(
                f"{AGENTS_URL}/agents/run",
                json={
                    "agent_type": agent_type,
                    "prompt": user_message,
                    "context": context or {},
                    "options": {},
                },
            )
            response.raise_for_status()
            result = response.json()

            if result.get("success"):
                agent_response = result.get("result", "I couldn't generate a response.")
            else:
                agent_response = f"Error: {result.get('error', 'Unknown error')}"

    except httpx.TimeoutException:
        agent_response = "The request timed out. Please try again with a simpler query."
        logger.error(f"Agent call timed out for session {session_id}")
    except httpx.HTTPStatusError as e:
        agent_response = f"Agent service error: {e.response.status_code}"
        logger.error(f"Agent HTTP error: {e}")
    except Exception as e:
        agent_response = f"Failed to get response: {str(e)}"
        logger.error(f"Agent call failed: {e}")

    # Store agent response
    agent_msg = {
        "id": str(uuid.uuid4()),
        "content": agent_response,
        "sender": "agent",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "agent_type": agent_type,
    }
    sessions[session_id]["messages"].append(agent_msg)
    logger.info(f"Added agent response to session {session_id}")


# REST Endpoints (minimal for frontend compatibility)
@router.post("/sessions")
async def create_session(request: CreateSessionRequest):
    """Create a new chat session."""
    session_id = str(uuid.uuid4())
    sessions[session_id] = {
        "id": session_id,
        "session_id": session_id,  # Frontend expects this
        "project_id": request.project_id,
        "agent_type": request.agent_type,
        "messages": [],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    logger.info(f"Created chat session {session_id} with agent_type: {request.agent_type}")
    return {"session_id": session_id}


@router.get("/sessions/{session_id}")
async def get_session(session_id: str):
    """Get session information."""
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    return sessions[session_id]


@router.get("/sessions/{session_id}/messages")
async def get_messages(session_id: str):
    """Get messages for a session (for polling)."""
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    return sessions[session_id].get("messages", [])


@router.post("/sessions/{session_id}/messages")
async def send_message(session_id: str, request: dict, background_tasks: BackgroundTasks):
    """REST endpoint for sending messages."""
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")

    # Store user message
    user_msg = {
        "id": str(uuid.uuid4()),
        "content": request.get("message", ""),
        "sender": "user",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    sessions[session_id]["messages"].append(user_msg)

    # Call agent in background if enabled
    if AGENTS_ENABLED:
        context = request.get("context", {})
        background_tasks.add_task(call_agent, session_id, request.get("message", ""), context)
    else:
        # Add a placeholder message if agents are disabled
        placeholder_msg = {
            "id": str(uuid.uuid4()),
            "content": "Agent service is not enabled. Set AGENTS_ENABLED=true in your .env file and restart with --profile agents.",
            "sender": "agent",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "agent_type": "system",
        }
        sessions[session_id]["messages"].append(placeholder_msg)

    return {"status": "sent"}
