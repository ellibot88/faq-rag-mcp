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

from fastapi import FastAPI, HTTPException, Request

if not os.getenv("OPENAI_API_KEY", "").strip():
    print("OPENAI_API_KEY is not set", file=sys.stderr)
    raise SystemExit(1)

from rag_core import UpstreamError, ValidationError, ask_faq_core, configure_logging, log

configure_logging()

app = FastAPI(title="FAQ RAG API", version="0.1.0")


def parse_ask_body(body: object) -> tuple[str, int]:
    if not isinstance(body, dict):
        raise ValidationError("Request body must be a JSON object")
    question = body.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValidationError("question is required")
    if "top_k" not in body or body["top_k"] is None:
        top_k = 4
    else:
        top_k = body["top_k"]
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 10:
            raise ValidationError("top_k must be an integer from 1 to 10")
    return question.strip(), top_k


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
        question, top_k = parse_ask_body(payload)
        result = ask_faq_core(question, top_k=top_k)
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
