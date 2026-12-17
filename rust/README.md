# FAQ RAG MCP tool (Rust)

Same tool as the Python server: `ask_faq` over stdio, same input (`question` only) and output (`{"answer", "sources"}`), same refusal sentence, the same fixed top 4 chunks above `MIN_SCORE` (0.39), and the same rule of at least two sources when the top 4 span two or more files. The system and user prompts match the Python ones byte for byte. It reads the Python tree's `faqs/` directory and `OPENAI_API_KEY` from its environment; it does not read `.env`.

This is the official Rust SDK, crate `rmcp` (github.com/modelcontextprotocol/rust-sdk), not a hand-rolled JSON-RPC loop.

## Run

From this directory. Stable Rust (the crate's MSRV is 1.88; `rust-toolchain.toml` asks for stable).

```bash
cargo test          # no API key
export OPENAI_API_KEY=sk-...
cargo run           # stdio server, blocks until a client disconnects
```

`cargo test` covers chunking (the four FAQ units match the Python texts), cosine order, the fixed top 4, the floor, citation-first sources filled up to two, "do not call the model" on a refusal, validation, the embedding-cache roundtrip, and the process exiting when `OPENAI_API_KEY` is missing.

Inspector, from the repo root, after `cargo build --manifest-path rust/Cargo.toml`. Inspector starts the server with a minimal environment and does not pass your shell's variables through, so this wraps the binary in `sh -c` that loads the repo's `.env` first; the key stays off the command line:

```bash
npx -y @modelcontextprotocol/inspector --cli \
  sh -c "set -a; . '$(pwd)/.env'; set +a; exec '$(pwd)/rust/target/debug/faq-rag-mcp'" \
  --method tools/call --tool-name ask_faq \
  --tool-arg question="How do I reset my password?"
```

The binary looks for `faqs/faq_auth.md` in `FAQ_DIR`, then `./faqs`, `../faqs`, a path next to the executable, and finally the `faqs/` directory beside this crate. Set `FAQ_DIR` in the client config so a desktop app does not depend on the working directory.

Claude Desktop:

```json
{
  "mcpServers": {
    "faq-rag": {
      "command": "/absolute/path/to/rust/target/debug/faq-rag-mcp",
      "env": {
        "OPENAI_API_KEY": "sk-...",
        "FAQ_DIR": "/absolute/path/to/faqs"
      }
    }
  }
}
```

## How it maps to the Python

| Python | Rust |
| --- | --- |
| `rag_core.py` | `src/lib.rs` |
| `mcp_server.py` | `src/main.rs` |
| `ask_faq_core` | `select_context` + `openai::generate` |
| `TOP_K` (4), `MIN_SOURCES` (2), `select_sources` | same constants and the same `select_sources` |
| `MIN_SCORE`, `EMBED_MODEL`, `LLM_MODEL`, `LLM_REASONING_EFFORT` | same env vars |
| `.cache/embeddings-*.json` | `rust/.cache/embeddings-*.json` (separate file; the hash differs, the vectors do not have to be shared) |
| `MCPServer` tool error | `Err(String)` on the tool, which the SDK returns as `isError` with that text |
| `text-embedding-3-small`, `gpt-6-luna`, `reasoning_effort=none`, no temperature, same user-turn instructions | same request body |

Chunking is the same rule: one chunk per `Q:`/`A:` pair or `##` heading, question repeated on the text. The Rust tests lock the four chunk strings to the Python ones.

Retries: up to `OPENAI_MAX_RETRIES` (default 2) extra attempts on timeout, connect failure, 408, 409, 429, and 5xx. Timeout is `OPENAI_TIMEOUT_SECONDS` (default 20). 401 and 400 are not retried. Messages do not include the key.

Logs from this process go to stderr. `RUST_LOG=info` turns on the SDK's own logs; the default filter is `warn` so those stay off the console. Retrieval scores are printed to stderr on each call.
