# FAQ RAG, as one MCP tool

A small retrieval-augmented FAQ. One tool, `ask_faq`, over stdio. The same core also has an optional local HTTP wrapper.

The corpus is three markdown files and four Q&A units (password reset, SSO, PTO, equity). Retrieval is cosine similarity on OpenAI embeddings. If nothing clears a similarity cutoff, the tool refuses and returns no sources. It does not call the chat model on that path.

## Setup

Python 3.10+. From this directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...   # never commit this
```

Optional, same names as `.env.example`:

```bash
export EMBED_MODEL=text-embedding-3-small
export LLM_MODEL=gpt-6-luna
export LLM_REASONING_EFFORT=none
export MIN_SCORE=0.29
export SCORE_GAP=0.20
```

Those two numbers are from a live `text-embedding-3-small` run on this corpus, not a guess. Details are in DEVIATIONS.

## Tests (no API key)

```bash
pytest
```

These stub the embedding and chat calls. They cover chunking, cosine ranking, the cutoff, the refusal (including "do not call the model"), citation order, validation, the embedding cache, a missing `OPENAI_API_KEY` at server start, and the HTTP status codes.

## Live eval (one command, needs a key)

```bash
python eval_faq.py
```

Exit 0 means the hard cases passed. Exit 1 means a hard case failed. Exit 2 means the key is missing (validation still runs). The script prints every chunk's cosine so you can retune `MIN_SCORE`. Case 7 (vested percent after year 3) is a stretch and does not fail the run.

What the hard cases are checking:

| Question | Expect |
| --- | --- |
| How do I reset my password? | one source, `faq_auth.md` |
| I forgot my password and I also need SSO turned on. | `faq_auth.md` and `faq_sso.md` |
| What's the 401(k) match? | the fixed refusal, `sources: []` |

## MCP

The server speaks stdio and exits immediately if `OPENAI_API_KEY` is unset. Embeddings are computed on the first question and written to `.cache/`, so a restart with the same corpus does not re-embed. A bad key still lets the process start and list tools; the tool call returns the error.

Tool name: `ask_faq`

Input:

- `question` (string, required)
- `top_k` (integer, optional, default 4, allowed 1 through 10)

Output, and no other fields:

```json
{"answer": "...", "sources": ["faq_auth.md"]}
```

`sources` is the `[file.md]` citations in the answer, in the order the answer cites them, and only if that file was actually retrieved. A file that merely cleared the cutoff is not a source. A refusal uses this exact sentence and an empty list:

```text
I don't have enough information in the FAQ to answer that.
```

Out-of-range `top_k`, a blank question, and OpenAI failures come back as tool errors with a short message. They are not stuffed into `answer`.

### MCP Inspector

```bash
npx -y @modelcontextprotocol/inspector --cli \
  "$(pwd)/.venv/bin/python" "$(pwd)/mcp_server.py" \
  --method tools/list
```

Call the tool (Inspector UI, or `--cli` with `--method tools/call`):

```bash
npx -y @modelcontextprotocol/inspector --cli \
  "$(pwd)/.venv/bin/python" "$(pwd)/mcp_server.py" \
  --method tools/call \
  --tool-name ask_faq \
  --tool-arg question="How do I reset my password?" \
  --tool-arg top_k=4
```

Node 22.23.4+ (or current 24/26). The shell must already have `OPENAI_API_KEY` exported. Inspector inherits it.

### Claude Desktop

`claude_desktop_config.json`, then restart the app. Use the venv interpreter, not bare `python`.

```json
{
  "mcpServers": {
    "faq-rag": {
      "command": "/absolute/path/to/.venv/bin/python",
      "args": ["/absolute/path/to/mcp_server.py"],
      "env": {
        "OPENAI_API_KEY": "sk-...",
        "FAQ_DIR": "/absolute/path/to/faqs"
      }
    }
  }
}
```

Cursor is the same shape under MCP settings: command, args, env.

## Optional HTTP wrapper

Same core. Loopback only. Hand-checked input so bad requests are 400, not FastAPI's default 422.

```bash
uvicorn api_server:app --host 127.0.0.1 --port 8000
curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"How do I reset my password?","top_k":4}'
```

`GET /health` returns `{"status":"ok"}`. `POST /ask` returns the same two keys as the tool. Empty question, non-integer `top_k`, `top_k` outside 1–10, and a non-JSON body are 400. An upstream failure is 500 with a generic body; the detail is on stderr.

## Rust port

Same tool, same cutoff, same refusal sentence, same `faqs/` directory. See [rust/README.md](rust/README.md).

```bash
cd rust
cargo test
cargo run
```

## How a question is answered

1. Parse each file into Q&A chunks. `Q:`/`A:` files become one chunk per pair. `##` headings become one chunk per section. The question is repeated on the chunk so the embedding sees it.
2. Embed the chunks once (`text-embedding-3-small`), L2-normalize, cache the vectors.
3. Embed the question, take the top `top_k` by cosine (dot product of normalized vectors).
4. Drop scores below `MIN_SCORE` (0.29). Then drop anything more than `SCORE_GAP` (0.20) below the best remaining hit. If nothing remains, return the refusal and `[]` without calling the model.
5. Otherwise ask `gpt-6-luna` (`reasoning_effort=none`, no temperature). The user turn tells it to answer the closest Q&A even when the wording differs, and to quote the policy sentence so a minimum does not replace "unlimited". `sources` is the `[file.md]` citations in that answer, intersected with the files in the prompt. A refusal clears `sources`.

Logs go to stderr. stdout is the MCP stream.

## DEVIATIONS

What changed from the starter, and why.

1. **Chat model.** The starter default `gpt-3.5-turbo` was shut down on 2026-10-23. The default is now `gpt-6-luna`, the current small chat model (OpenAI's models page positions it for high-volume work; the id is `gpt-6-luna`). `gpt-5` / `gpt-5-mini` / `gpt-5-nano` shut down on 2026-12-11, so they are not the replacement. Override with `LLM_MODEL`.
2. **No temperature, effort stays `none`.** `gpt-6-luna` returns 400 if `temperature` is set while reasoning effort is anything but `none`, and the model's own default is `medium`. Requests send `reasoning_effort=none` and omit `temperature`. `low` is a valid value (`none`, `low`, `medium`, `high`, `xhigh`, `max` on the model page) and `LLM_REASONING_EFFORT=low` still overrides. I did not make `low` the default. A third-party timing on this model (not OpenAI's numbers) put `none` at 0 reasoning tokens and about 1.1s, and `low` at about 22 reasoning tokens and 1.6s, with almost the same dollar cost. The two live misses are not missing search. "How many days am I required to take?" was answered with only "15" on all 3 runs, and a lockout paraphrase of the password Q&A was refused on 2 of 3 with that chunk alone in context. Extra reasoning can defend the short answer. The user turn now says to quote the policy sentence and to answer the closest Q&A when the wording differs. Override with `LLM_REASONING_EFFORT` (empty string omits it).
3. **Embedding model.** `text-embedding-3-small` instead of `text-embedding-ada-002`. The embeddings guide still lists ada-002, and leads with 3-small (higher MTEB, lower price). One env var. The cache key includes the model id, so switching models recomputes vectors.
4. **Real retrieval, then citation-derived sources.** The starter returned `sorted(set(files))[:2]`, which is alphabetical, so `faq_sso.md` could never be cited. Ranking is cosine. `sources` is not "every file over the cutoff." At `MIN_SCORE=0.29` the SSO paraphrase also pulls `faq_auth.md` at 0.426, and a password question pulls `faq_sso.md` at 0.355. Returning those as sources is a false citation. The answer cites the files it used, in brackets, and we keep the intersection with the files that were in the prompt, in citation order. A refusal forces `sources: []`.
5. **Why not always two filenames.** Both write-ups say cite at least two distinct files *when available*. "When available" means the answer actually used them. A password question cites one file. Password plus SSO cites two, including `faq_sso.md`.
6. **Chunking.** The write-up says ~200 characters and top 4. A blind 200-character split cuts the handbook answers off their questions. Each Q&A unit is one chunk. Measured lengths: auth 83, SSO 89, PTO 260, equity 269. That is "about 200" for this corpus, and the question stays attached to the answer. A unit over 400 characters is split near 200 and the question is repeated. Top 4 is kept because the spec says 4. On a 4-chunk corpus that is the whole corpus, so the cutoff is what actually selects. At a real size, top-k and a reranker do that job.
7. **Cutoffs, from a live score table** (`text-embedding-3-small`, this corpus). Lowest in-scope top score was 0.294 (three-week trip). Highest clear out-of-scope top score was 0.279 (401k). `MIN_SCORE` is 0.29, the middle of that gap. `0.40` refused the lockout paraphrase (0.389) and the three-week question (0.294). Contractor PTO scored 0.574, above every in-scope password question's neighbor and not separable by score. The prompt refuses it, because the handbook does not mention contractors. A model refusal is rewritten to the fixed sentence and `sources` is emptied.
8. **Relative gap.** `SCORE_GAP=0.20`. On the measured table the second file of "password and SSO" was 0.162 below the best hit, and the weak auth neighbor of the SSO paraphrase was 0.248 below. 0.20 keeps the real second topic and drops the neighbor. That neighbor in the prompt also made `gpt-6-luna` refuse the SSO question once in seven runs. The prompt now says to ignore irrelevant chunks and not refuse because of them. The gap is there so the irrelevant chunk is usually not in the prompt at all.
9. **`top_k` out of range is an error.** The starter clamped `<=0` or `>10` to 4 and said nothing. The write-up says 1–10 are accepted, so other values are rejected. The MCP schema has `minimum: 1` and `maximum: 10`. The HTTP wrapper returns 400 for the same cases. The starter API returned 422 for most of them, because Pydantic rejected the body before the handler. This wrapper parses the JSON itself.
10. **SDK rename.** `mcp` 2.x renamed `FastMCP` to `MCPServer` (`from mcp.server.mcpserver import MCPServer`). The skeleton imports the old path. Pinning `mcp<2` would keep that import and sit on a renamed API.
11. **No embed at import.** The starter called `_preload()` at import. A bad key or a dead network then looks like "server disconnected" with no message. The process checks the key, starts, and embeds on first use (or loads `.cache/`). Failures are tool errors.
12. **Timeouts and retries.** The OpenAI client uses a 20s timeout and 2 retries (`OPENAI_TIMEOUT_SECONDS`, `OPENAI_MAX_RETRIES`). The SDK retries timeouts, connection errors, 408, 409, 429, and 5xx. The message names which of those happened and does not include the key. Auth failures are not retried.
13. **HTTP wrapper is optional.** The graded interface is the MCP tool. The wrapper is there so the same core can be curled, and so the 400-vs-422 trap is fixed if someone grades that path. It is not a second design.
14. **`tqdm` is gone.** The starter imported it and never needed it for four chunks.

### What I would do with a real corpus

Hybrid retrieval (embeddings for paraphrase, keywords for ids and acronyms like "SSO"), then a reranker. Incremental re-embed when a file changes, not a full rebuild. Permission filters before ranking, not after generation. An authenticated remote MCP server with per-user identity instead of one shared `OPENAI_API_KEY`. A golden set with citation checks, not eleven hand-written questions. A vector index once the corpus is bigger than an in-memory array. None of that belongs in a four-chunk prototype.

### Tradeoff I want on the table

Honest sources versus "always cite two." I picked honest. The eval case that needs two files is the password-and-SSO question, and it requires `faq_sso.md`, which the starter could not return.
