"""MCP server: one tool, ask_faq, over stdio.

The official Python SDK renamed FastMCP to MCPServer in mcp 2.x. This file
uses that current class. stdout is reserved for protocol frames, so logs go
to stderr and a missing API key exits before the server starts.

Settings come from the environment, then from .env next to this file. MCP
clients launch the server from any working directory, so the path is pinned
to this file, not the cwd. A variable already in the environment (the shell,
or a client config's "env" block) wins over .env.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

load_dotenv(Path(__file__).resolve().parent / ".env")

if not os.getenv("OPENAI_API_KEY", "").strip():
    print("OPENAI_API_KEY is not set (environment or .env)", file=sys.stderr)
    raise SystemExit(1)

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from rag_core import FaqError, ask_faq_core, configure_logging

configure_logging()

TOOL_DESCRIPTION = (
    "Answer an employee question about TechFlow's policies and processes, using "
    "only the company FAQ files. Covers HR (time off, holidays, leave, payroll, "
    "benefits and 401(k), onboarding, offboarding, reviews, compensation, hiring), "
    "IT and security (passwords, SSO, MFA, equipment, software and access requests, "
    "incidents, AI tools), finance (expenses, travel, corporate cards, purchasing, "
    "vendors, budgets, customer billing), legal and conduct (contracts, NDAs, "
    "records, privacy, conflicts of interest, gifts, reporting concerns) and the "
    "workplace (office, remote work, safety, communication, sales and support "
    "escalations). Retrieves the top 4 FAQ chunks and returns a grounded answer and "
    "its source filenames, at least two when those chunks span two or more files. "
    "If the FAQ does not cover the question, the answer is a refusal and sources is empty."
)

mcp = MCPServer(
    "faq-rag",
    instructions=(
        "This server answers from TechFlow's company FAQ: about 50 files of HR, IT, "
        "finance, legal and workplace processes. Use ask_faq for any question about "
        "how things work at TechFlow. It will refuse questions the FAQ does not cover."
    ),
    version="0.1.0",
)


class FaqResult(BaseModel):
    """Exactly the two keys the exercise requires. Extra fields are rejected."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(description="Grounded answer, or a refusal if the FAQ does not cover the question.")
    sources: list[str] = Field(
        description=(
            "FAQ filenames, cited ones first. At least two when the retrieved chunks "
            "came from two or more files. Empty when the tool refuses."
        )
    )


# No top_k input: retrieval is fixed at the top 4 chunks (rag_core.TOP_K), so a
# client cannot widen it.
@mcp.tool(description=TOOL_DESCRIPTION)
def ask_faq(
    question: Annotated[
        str,
        Field(min_length=1, description="Natural-language question about the company FAQ."),
    ],
) -> FaqResult:
    try:
        result = ask_faq_core(question)
    except FaqError as exc:
        # ToolError is what the SDK shows the client. Any other exception is
        # rewritten to a generic "Error executing tool ask_faq" with the detail
        # kept only in the server log.
        raise ToolError(str(exc)) from exc
    return FaqResult(answer=str(result["answer"]), sources=list(result["sources"]))


if __name__ == "__main__":
    mcp.run(transport="stdio")
