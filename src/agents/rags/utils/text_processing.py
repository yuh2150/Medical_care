import hashlib
from typing import List
from langchain_core.messages import BaseMessage, ToolMessage


def deduplicate_chunks(chunks: List[str]) -> List[str]:
    """Deduplicate chunks by content hash."""
    seen = set()
    unique_chunks = []
    for chunk in chunks:
        chunk_hash = hashlib.md5(chunk.encode("utf-8")).hexdigest()
        if chunk_hash not in seen:
            seen.add(chunk_hash)
            unique_chunks.append(chunk)
    return unique_chunks

def build_context(messages: List[BaseMessage]) -> str:
    tool_chunks = []
    for m in messages:
        if isinstance(m, ToolMessage):
            tool_chunks.append(str(m.content))
    
    unique_chunks = deduplicate_chunks(tool_chunks)
    context_str = "\n\n--- Retrieved Documents ---\n\n".join(unique_chunks)
    return context_str


def is_guardrails_error(response) -> bool:
    """Check if response contains guardrails error/blocking"""

    # If response is a dictionary (use for restapi)
    if isinstance(response, dict):
        # Check for direct error key
        if "error" in response:
            return True

    # If response is a string (use for sse)
    response_str = str(response)
    error_indicators = [
        "guardrails_violation",
        "Blocked by self check output rails",
        "content_blocked",
        "I'm sorry, I can't respond to that",
        '"error":',
        "blocked by guardrails",
    ]

    return any(
        indicator.lower() in response_str.lower() for indicator in error_indicators
    )
