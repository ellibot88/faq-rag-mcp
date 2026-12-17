# FAQ RAG MCP tool (Rust)

Same tool as the Python server: `ask_faq` over stdio, same input and output, same refusal sentence, same `MIN_SCORE` (0.29) and `SCORE_GAP` (0.20). It reads the Python tree's `faqs/` directory and `OPENAI_API_KEY`.

This is the official Rust SDK, crate `rmcp` (github.com/modelcontextprotocol/rust-sdk), not a hand-rolled JSON-RPC loop.

## Run

From this directory. Stable Rust (the crate's MSRV is 1.88; `rust-toolchain.toml` asks for stable).

```bash
cargo test          # no API key
export OPENAI_API_KEY=sk-...
cargo run           # stdio server, blocks until a client disconnects
```

`cargo test` covers chunking (the four FAQ units match the Python texts), cosine order, both cutoffs, citation-derived sources, "do not call the model" on a refusal, validation, the embedding-cache roundtrip, and the process exiting when `OPENAI_API_KEY` is missing.

Inspector, from the repo root, after `cargo build --manifest-path rust/Cargo.toml`:

```bash
npx -y @modelcontextprotocol/inspector --cli \
  "$(pwd)/rust/target/debug/faq-rag-mcp" \
  --method tools/list
```

The binary looks for `faqs/faq_auth.md` in `FAQ_DIR`, then `./faqs`, `../faqs`, a path next to the executable, and finally the `faqs/` directory beside this crate. Set `FAQ_DIR` in the client config so a desktop app does not depend on the working directory.

Cursor and Grok Build load this server from `../.cursor/mcp.json`. The entry is `faq-rag`, stdio, command `${workspaceFolder}/rust/faq-rag-mcp.sh`. That script execs `target/release/faq-rag-mcp`, builds it when the binary is missing or older than `src/` or `Cargo.toml`, and fills any empty variable from `../.env` (an already-set variable wins). `FAQ_DIR` in the config is this repo's `faqs/`. The key is not written into `mcp.json`. The tool is `ask_faq`.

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
| `MIN_SCORE`, `SCORE_GAP`, `EMBED_MODEL`, `LLM_MODEL`, `LLM_REASONING_EFFORT` | same env vars, same citation-derived `sources` |
| `.cache/embeddings-*.json` | `rust/.cache/embeddings-*.json` (separate file; the hash differs, the vectors do not have to be shared) |
| `MCPServer` tool error | `Err(String)` on the tool, which the SDK returns as `isError` with that text |
| `text-embedding-3-small`, `gpt-6-luna`, `reasoning_effort=none`, no temperature, same user-turn instructions | same request body |

Chunking is the same rule: one chunk per `Q:`/`A:` pair or `##` heading, question repeated on the text. The Rust tests lock the four chunk strings to the Python ones.

Retries: up to `OPENAI_MAX_RETRIES` (default 2) extra attempts on timeout, connect failure, 408, 409, 429, and 5xx. Timeout is `OPENAI_TIMEOUT_SECONDS` (default 20). 401 and 400 are not retried. Messages do not include the key.

Logs from this process go to stderr. `RUST_LOG=info` turns on the SDK's own logs; the default filter is `warn` so those stay off the console. Retrieval scores are printed to stderr on each call.
