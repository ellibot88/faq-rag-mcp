"""Optional local HTTP wrapper around the same core.

The exercise's primary interface is the MCP tool. This exists so the same
retrieval can be curled. Bad input returns 400 from this function, not 422
from a Pydantic model: the starter API did the opposite, and the write-up
asks for 400.

Bind to 127.0.0.1 only. This is not a public service.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request

# Same rule as mcp_server.py: .env next to this file, environment wins.
load_dotenv(Path(__file__).resolve().parent / ".env")

if not os.getenv("OPENAI_API_KEY", "").strip():
    print("OPENAI_API_KEY is not set (environment or .env)", file=sys.stderr)
    raise SystemExit(1)

from rag_core import TOP_K, UpstreamError, ValidationError, ask_faq_core, configure_logging, log

configure_logging()

app = FastAPI(title="FAQ RAG API", version="0.1.0")


def parse_ask_body(body: object) -> str:
    if not isinstance(body, dict):
        raise ValidationError("Request body must be a JSON object")
    question = body.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValidationError("question is required")
    # Retrieval is fixed at the top 4 chunks. Accept an explicit 4 so old
    # clients keep working; reject anything else instead of ignoring it.
    top_k = body.get("top_k")
    if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k != TOP_K):
        raise ValidationError(f"top_k is fixed at {TOP_K}")
    return question.strip()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask")
async def ask(request: Request) -> dict[str, object]:
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Request body must be JSON") from None
    try:
        question = parse_ask_body(payload)
        result = ask_faq_core(question)
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except UpstreamError as exc:
        log.error("upstream failure: %s", exc)
        raise HTTPException(status_code=500, detail="Upstream model request failed") from exc
    except Exception:
        log.exception("ask failed")
        raise HTTPException(status_code=500, detail="Internal error") from None
    return {"answer": result["answer"], "sources": result["sources"]}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("PORT", "8000")))
