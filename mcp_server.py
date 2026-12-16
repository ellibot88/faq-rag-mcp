"""MCP server: one tool, ask_faq, over stdio.

The official Python SDK renamed FastMCP to MCPServer in mcp 2.x. This file
uses that current class. stdout is reserved for protocol frames, so logs go
to stderr and a missing API key exits before the server starts.
"""

from __future__ import annotations

import os
import sys
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

if not os.getenv("OPENAI_API_KEY", "").strip():
    print("OPENAI_API_KEY is not set", file=sys.stderr)
    raise SystemExit(1)

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from rag_core import FaqError, ask_faq_core, configure_logging

configure_logging()

TOOL_DESCRIPTION = (
    "Answer an employee or IT FAQ question about password reset, SSO, PTO, or "
    "equity vesting, using only the company FAQ files. Returns a grounded answer "
    "and the filenames it actually used. Call this for those policies. If nothing "
    "in the FAQ is relevant, the answer is a refusal and sources is empty."
)

mcp = MCPServer(
    "faq-rag",
    instructions=(
        "This server answers from a small company FAQ. Use ask_faq for password "
        "reset, SSO, PTO, and equity questions. It will refuse questions the FAQ "
        "does not cover."
    ),
    version="0.1.0",
)


class FaqResult(BaseModel):
    """Exactly the two keys the exercise requires. Extra fields are rejected."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(description="Grounded answer, or a refusal if the FAQ does not cover the question.")
    sources: list[str] = Field(
        description="FAQ filenames used, most relevant first. Empty when the tool refuses."
    )


@mcp.tool(description=TOOL_DESCRIPTION)
def ask_faq(
    question: Annotated[
        str,
        Field(min_length=1, description="Natural-language question about the company FAQ."),
    ],
    top_k: Annotated[
        int,
        Field(
            ge=1,
            le=10,
            description="How many chunks to retrieve before the similarity cutoff. Default 4. Integers 1 through 10.",
        ),
    ] = 4,
) -> FaqResult:
    try:
        result = ask_faq_core(question, top_k=top_k)
    except FaqError as exc:
        # ToolError is what the SDK shows the client. Any other exception is
        # rewritten to a generic "Error executing tool ask_faq" with the detail
        # kept only in the server log.
        raise ToolError(str(exc)) from exc
    return FaqResult(answer=str(result["answer"]), sources=list(result["sources"]))


if __name__ == "__main__":
    mcp.run(transport="stdio")
