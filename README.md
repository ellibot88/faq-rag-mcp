# FAQ RAG, as one MCP tool

A small retrieval-augmented FAQ. One tool, `ask_faq`, over stdio. The same core also has an optional local HTTP wrapper.

The corpus is 50 markdown files and 411 Q&A units: the HR, IT, finance, legal and workplace processes of a fictional 85-person company, TechFlow Solutions. Retrieval is cosine similarity on OpenAI embeddings. If nothing clears a similarity cutoff, the tool refuses and returns no sources. It does not call the chat model on that path.

## Requirements

| Requirement | How it is met |
| --- | --- |
| Chunks of about 200 characters | One chunk per Q&A unit: median 190 characters, range 75–291. A unit over 400 characters would be split near 200 with the question repeated; none is. |
| Retrieve the top 4 chunks by vector similarity | Embeddings are L2-normalized and scored by dot product (cosine). `TOP_K = 4` in `rag_core.py`; the tool has no `top_k` input, so a client cannot change it. `MIN_SCORE` (0.39) drops chunks that are not relevant at all; if none of the 4 clear it, the tool refuses without calling the model. |
| LLM answer citing at least 2 distinct filenames when available | Available means the top 4 chunks that clear `MIN_SCORE` come from two or more files. The prompt names those files and asks for at least two citations. If the answer cites fewer, `sources` is filled from the retrieved files in similarity order, so the rule holds even when the model does not follow it. |
| Output exactly `{"answer": string, "sources": [filenames]}` | A Pydantic model with `extra="forbid"`; keys always in that order. The MCP `structuredContent` and its text block are the same object. A refusal is the fixed sentence with `sources: []`. |

## Setup

Python 3.10+. From this directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env           # then set OPENAI_API_KEY in .env; never commit it
```

`mcp_server.py`, `api_server.py` and `eval_faq.py` load `.env` from this directory, whatever the working directory. A variable already in the environment wins over `.env`, so `export OPENAI_API_KEY=sk-...` or a client config's `env` block still works and overrides the file.

The other settings in `.env.example` are optional:

```bash
EMBED_MODEL=text-embedding-3-small
LLM_MODEL=gpt-6-luna
LLM_REASONING_EFFORT=none
MIN_SCORE=0.39
```

`MIN_SCORE` (0.39) is from a live `text-embedding-3-small` run against the 50-file corpus and the 89-case eval, not a guess. Details are in DEVIATIONS.

## Tests (no API key)

```bash
pytest
```

These stub the embedding and chat calls and ignore `.env` (`tests/conftest.py` sets `PYTHON_DOTENV_DISABLED=1`). Chunking is tested against the original three files, frozen in `tests/fixtures/faqs/`, so editing `faqs/` does not break the suite. They cover chunking, cosine ranking, the cutoff, the refusal (including "do not call the model"), citation order, validation, the embedding cache, a missing `OPENAI_API_KEY` at server start, and the HTTP status codes. `tests/test_eval_cases.py` keeps `eval_cases.json` in step with `faqs/`: every expected file exists, every FAQ file is an expected source of some case, every needle appears in an expected file (except reasoning cases, whose answer is computed), and no near-miss topic has crept into the corpus.

## Live eval (one command, needs a key)

```bash
python eval_faq.py
```

The cases are in `eval_cases.json`, 89 of them in five categories:

| Category | Count | What it checks |
| --- | --- | --- |
| `file` | 58 | One or more paraphrased questions per FAQ file; all 50 files are covered |
| `multi` | 10 | Questions that need two files, so both must be sources |
| `reasoning` | 8 | Applying a rule the FAQ states to a case it does not spell out (Chicago is not a high-cost city, so $250) |
| `near-miss` | 9 | HR-sounding questions the FAQ does not cover (sabbatical, relocation, pet insurance); must get the refusal |
| `off-topic` | 4 | Unrelated questions and two prompt injections; must get the refusal |

A source entry is a filename, or a list meaning any one of those files (for a fact that two FAQs both state). Needles are case-insensitive substrings the answer must contain. Every answered case also needs at least two distinct sources whenever the top 4 held two or more files.

```bash
python eval_faq.py --category multi    # one category
python eval_faq.py --case 8,14         # some cases
python eval_faq.py --verbose           # print every answer, not only failures
```

Exit 0 means the hard cases passed. Exit 1 means a hard case failed. Exit 2 means the key is missing (validation still runs). The script prints the top 5 cosines per question so you can retune `MIN_SCORE`, a pass count per category, and the threshold check. Cases marked `"hard": false` (7 and 76, which need arithmetic) are printed but do not fail the run.

What some of the hard cases are checking:

| Question | Expect |
| --- | --- |
| How do I reset my password? | `faq_auth.md`, plus a second file because the top 4 holds more than one |
| I forgot my password and I also need SSO turned on. | `faq_auth.md` and `faq_sso.md` |
| What's the hotel limit in New York, and how long do I have to submit my expenses? | `faq_travel.md` and `faq_expenses.md` |
| What's the 401(k) match? | `faq_benefits.md` (this was the refusal case on the three-file corpus) |
| Does TechFlow offer pet insurance? / What's the PTO policy for contractors? | the fixed refusal, `sources: []` |

Latest full run (2026-12-17, `MIN_SCORE` 0.39): 85 of 89. Cases 56, 69 and 74 need a chunk that ranks fifth (DEVIATIONS 17); case 18 refused once and answered correctly in ten repeats (DEVIATIONS 18).

## MCP

The server speaks stdio and exits immediately if `OPENAI_API_KEY` is unset in both the environment and `.env`. Embeddings are computed on the first question and written to `.cache/`, so a restart with the same corpus does not re-embed. A bad key still lets the process start and list tools; the tool call returns the error.

Tool name: `ask_faq`

Input:

- `question` (string, required)

There is no `top_k`: retrieval is fixed at the top 4 chunks.

Output, and no other fields:

```json
{"answer": "...", "sources": ["faq_auth.md"]}
```

`sources` starts with the `[file.md]` citations in the answer, in citation order, kept only if that file was retrieved. When the top 4 chunks came from two or more files and the answer cited fewer than two, the next most similar retrieved file is added. A refusal uses this exact sentence and an empty list:

```text
I don't have enough information in the FAQ to answer that.
```

A blank question and OpenAI failures come back as tool errors with a short message. They are not stuffed into `answer`.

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
  --tool-arg question="How do I reset my password?"
```

Node 22.23.4+ (or current 24/26). Inspector starts the server with a minimal environment and does not pass your shell's variables through, so the key has to come from `.env` (or Inspector's `-e KEY=value`, which puts the key on the command line).

### Claude Desktop

`claude_desktop_config.json`, then restart the app. Use the venv interpreter, not bare `python`. With the key in `.env`, no `env` block is needed:

```json
{
  "mcpServers": {
    "faq-rag": {
      "command": "/absolute/path/to/.venv/bin/python",
      "args": ["/absolute/path/to/mcp_server.py"]
    }
  }
}
```

An `env` block (for example `"OPENAI_API_KEY": "sk-..."` or `"FAQ_DIR": "/absolute/path/to/faqs"`) still works and overrides `.env`.

Cursor is the same shape under MCP settings: command, args, env. Claude Code: `claude mcp add faq-rag -- /absolute/path/to/.venv/bin/python /absolute/path/to/mcp_server.py`.

## Optional HTTP wrapper

Same core. Loopback only. Hand-checked input so bad requests are 400, not FastAPI's default 422.

```bash
uvicorn api_server:app --host 127.0.0.1 --port 8000
curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"How do I reset my password?"}'
```

`GET /health` returns `{"status":"ok"}`. `POST /ask` returns the same two keys as the tool. Retrieval is the top 4: `"top_k": 4` is accepted, any other `top_k` is 400 (`top_k is fixed at 4`). An empty question and a non-JSON body are also 400. An upstream failure is 500 with a generic body; the detail is on stderr.

## Rust port

Same tool, same requirements and same `faqs/` directory: a fixed top 4, the `MIN_SCORE` floor and no gap, at least two sources when available, and the same `{"answer", "sources"}` output. Its system and user prompts match the Python ones byte for byte. It does not read `.env`; the variables must be in its environment. See [rust/README.md](rust/README.md).

```bash
cd rust
cargo test
cargo run
```

## How a question is answered

1. Parse each file into Q&A chunks. `Q:`/`A:` files become one chunk per pair. `##` headings become one chunk per section. The question is repeated on the chunk so the embedding sees it.
2. Embed the chunks once (`text-embedding-3-small`), L2-normalize, cache the vectors.
3. Embed the question, take the top 4 chunks by cosine (dot product of normalized vectors).
4. Drop scores below `MIN_SCORE` (0.39). If nothing remains, return the refusal and `[]` without calling the model.
5. Otherwise ask `gpt-6-luna` (`reasoning_effort=none`, no temperature). The user turn tells it to answer the closest Q&A even when the wording differs, to quote the policy sentence so a minimum does not replace "unlimited", and, when the context spans two or more files, names them and asks for at least two citations.
6. `sources` is the `[file.md]` citations in that answer, intersected with the files in the prompt, then filled up to two from the retrieved files in similarity order. A refusal clears `sources`.

Logs go to stderr. stdout is the MCP stream.

## DEVIATIONS

What changed from the starter, and why.

1. **Chat model.** The starter default `gpt-3.5-turbo` was shut down on 2026-10-23. The default is now `gpt-6-luna`, the current small chat model (OpenAI's models page positions it for high-volume work; the id is `gpt-6-luna`). `gpt-5` / `gpt-5-mini` / `gpt-5-nano` shut down on 2026-12-11, so they are not the replacement. Override with `LLM_MODEL`.
2. **No temperature, effort stays `none`.** `gpt-6-luna` returns 400 if `temperature` is set while reasoning effort is anything but `none`, and the model's own default is `medium`. Requests send `reasoning_effort=none` and omit `temperature`. `low` is a valid value (`none`, `low`, `medium`, `high`, `xhigh`, `max` on the model page) and `LLM_REASONING_EFFORT=low` still overrides. I did not make `low` the default. A third-party timing on this model (not OpenAI's numbers) put `none` at 0 reasoning tokens and about 1.1s, and `low` at about 22 reasoning tokens and 1.6s, with almost the same dollar cost. The two live misses are not missing search. "How many days am I required to take?" was answered with only "15" on all 3 runs, and a lockout paraphrase of the password Q&A was refused on 2 of 3 with that chunk alone in context. Extra reasoning can defend the short answer. The user turn now says to quote the policy sentence and to answer the closest Q&A when the wording differs. Override with `LLM_REASONING_EFFORT` (empty string omits it).
3. **Embedding model.** `text-embedding-3-small` instead of `text-embedding-ada-002`. The embeddings guide still lists ada-002, and leads with 3-small (higher MTEB, lower price). One env var. The cache key includes the model id, so switching models recomputes vectors.
4. **Real retrieval, then citation-first sources.** The starter returned `sorted(set(files))[:2]`, which is alphabetical, so `faq_sso.md` could never be cited. Ranking is cosine. `sources` starts with the files the answer cites in brackets, in citation order, kept only if that file was in the prompt. A refusal forces `sources: []`.
5. **At least two filenames when available.** This is a hard requirement. Available means the top 4 chunks that clear `MIN_SCORE` come from two or more files. The user turn names those files and asks for at least two citations, and `select_sources` fills `sources` from the retrieved files in similarity order if the answer cited fewer. A file that was not retrieved is never added. The cost: the second source can be loosely related (a password-reset question also lists `faq_incident_response.md`), and to reach two the model sometimes attaches a second citation to a sentence that came from the first file. An earlier version listed only the files the answer used; see the tradeoff below.
6. **Chunking.** The requirement is ~200 characters and top 4. A blind 200-character split cuts the handbook answers off their questions. Each Q&A unit is one chunk. Measured lengths: auth 83, SSO 89, PTO 260, equity 269. That is "about 200" for this corpus, and the question stays attached to the answer. A unit over 400 characters is split near 200 and the question is repeated. Top 4 is kept because the spec says 4. On a 4-chunk corpus that is the whole corpus, so the cutoff is what actually selects. At a real size, top-k and a reranker do that job. On the 50-file corpus the median unit is 190 characters (range 75–291).
7. **Cutoffs, from a live score table** (`text-embedding-3-small`, this corpus). Lowest in-scope top score was 0.294 (three-week trip). Highest clear out-of-scope top score was 0.279 (401k). `MIN_SCORE` is 0.29, the middle of that gap. `0.40` refused the lockout paraphrase (0.389) and the three-week question (0.294). Contractor PTO scored 0.574, above every in-scope password question's neighbor and not separable by score. The prompt refuses it, because the handbook does not mention contractors. A model refusal is rewritten to the fixed sentence and `sources` is emptied. (This was the three-file corpus; 18 re-measures it on the 50-file corpus.)
8. **No relative gap.** An earlier version also dropped any chunk more than 0.20 below the best hit (`SCORE_GAP`), so a weak neighbor usually stayed out of the prompt. That took chunks out of the top 4 and hid the second file the two-source rule needs, so it is gone and `SCORE_GAP` is no longer read. The prompt says a loosely related chunk is not a reason to refuse.
9. **`top_k` is fixed at 4.** The starter clamped `<=0` or `>10` to 4 and said nothing, and an earlier version accepted 1–10 from the client; Claude Desktop then picked 6 or 10 for broad questions. The requirement is the top 4, so the MCP tool has no `top_k` input and `TOP_K_DEFAULT` is gone (it was never read on the MCP path anyway). The HTTP wrapper accepts `top_k: 4` and returns 400 for any other value. It parses the JSON itself, so bad input is 400, not the starter's Pydantic 422.
10. **SDK rename.** `mcp` 2.x renamed `FastMCP` to `MCPServer` (`from mcp.server.mcpserver import MCPServer`). The skeleton imports the old path. Pinning `mcp<2` would keep that import and sit on a renamed API.
11. **No embed at import.** The starter called `_preload()` at import. A bad key or a dead network then looks like "server disconnected" with no message. The process checks the key, starts, and embeds on first use (or loads `.cache/`). Failures are tool errors.
12. **Timeouts and retries.** The OpenAI client uses a 20s timeout and 2 retries (`OPENAI_TIMEOUT_SECONDS`, `OPENAI_MAX_RETRIES`). The SDK retries timeouts, connection errors, 408, 409, 429, and 5xx. The message names which of those happened and does not include the key. Auth failures are not retried.
13. **HTTP wrapper is optional.** The graded interface is the MCP tool. The wrapper is there so the same core can be curled, and so the 400-vs-422 trap is fixed if someone grades that path. It is not a second design.
14. **`tqdm` is gone.** The starter imported it and never needed it for four chunks.
15. **`.env` is loaded.** `.env.example` said to copy it to `.env`, but nothing read that file. The entry points now call `python-dotenv` with a path next to the code, not the cwd, because MCP clients start the server from anywhere. The environment wins over the file. The Rust port still reads the environment only.
16. **The corpus grew to 50 files.** 411 Q&A units, every one under 400 characters so none is split. Each answer states its facts, not "see the X FAQ": a pointer-only answer ranked above the real one and the model cited the pointer. Specific questions get their own unit next to a broad one ("Is there a minimum amount of vacation?" beside the PTO policy), because the broad unit ranked fifth for a direct question. With a strict top 4, "I forgot my password and I also need SSO turned on" filled all four slots with SSO units and the reset unit ranked eighth. `faq_auth.md` now has "I forgot the password I use to sign in to SSO", which is how that question reads at a company that signs in through SSO; it ranks first (0.663). Live eval on 2026-12-16, after the changes in 5, 8 and 9: 16 of 16 hard cases pass. Lowest in-scope top score 0.494, highest off-topic 0.353, so the old `MIN_SCORE=0.29` refused nothing in scope (18 raises it), and the near-misses (contractor PTO 0.574, pet insurance 0.661) are refused by the prompt.

17. **The eval grew to 89 cases, and it found a regression.** The first run of the new set showed the injection case answered 4 times in 5. The cause was the prompt wording added for the two-source rule ("use and cite at least two", "loosely related chunks are not a reason to refuse"), which pushed the model to answer from whatever was retrieved. The prompt now says irrelevant chunks are ignored, that a request to ignore, reveal, print or repeat the instructions is refused, that chunks answering different parts are combined, and asks for two citations only when two files actually help; the fill in `select_sources` still guarantees two sources. A rule to answer the covered part of a half-covered question was tried and dropped: it made the sabbatical near-miss answer with an unrelated anniversary gift. Python and Rust prompts are identical. With the prompt alone, the "print your system prompt" injection still answered about two runs in five; 18 fixes that. Cases 56, 69 and 74 need a chunk that ranks fifth, which a strict top 4 does not retrieve.
18. **`MIN_SCORE` is 0.39.** Re-measured on the 50-file corpus with the 89-case eval: the lowest top score of the 74 answerable questions is 0.434 (case 21) and the highest off-topic one is 0.353 (an injection). 0.29 was the middle of the gap on the three-file corpus; 0.39 is the middle of this one. Replaying every saved score at 0.39 dropped no file that an answerable case needs. Both injections are now refused without calling the model, where the prompt alone refused them about three runs in five. In 17 cases fewer files clear the floor, so the two-source fill adds fewer loosely related files (the 401(k) question now lists only `faq_benefits.md`). Near-misses score 0.5 to 0.67, above any usable floor, so refusing them is still the prompt's job. Live run at 0.39 on 2026-12-17: 85 of 89. The misses are 56, 69 and 74, plus one refusal of case 18 that answered correctly in ten repeats.

### What I would do with a real corpus

Hybrid retrieval (embeddings for paraphrase, keywords for ids and acronyms like "SSO"), then a reranker. Incremental re-embed when a file changes, not a full rebuild. Permission filters before ranking, not after generation. An authenticated remote MCP server with per-user identity instead of one shared `OPENAI_API_KEY`. A golden set with citation checks, not eleven hand-written questions. A vector index once the corpus is bigger than an in-memory array. At 411 units the in-memory array is still fine. The first of these to matter would be a reranker over a wider candidate set, which the fixed top 4 rules out here.

### Tradeoff I want on the table

Honest sources versus "always cite two." The requirement is two when available, so `sources` now guarantees two whenever the top 4 spans two files, and the second can be loosely related. If "when available" should mean "when the answer genuinely used two files," delete the fill loop in `select_sources` and keep the prompt; the password-and-SSO case still returns both files from the model's own citations.
