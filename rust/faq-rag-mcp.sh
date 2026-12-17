#!/bin/sh
# stdio launcher for the Rust FAQ MCP server.
# stdout is the protocol stream. Build logs go to stderr.
set -eu
HERE=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
ROOT=$(CDPATH= cd -- "$HERE/.." && pwd)
BIN="$HERE/target/release/faq-rag-mcp"

# Fill variables the environment left empty. Does not override a value the
# client already set, and does not print the file (it holds the API key).
if [ -f "$ROOT/.env" ]; then
  while IFS= read -r line || [ -n "$line" ]; do
    case $line in
      ''|\#*) continue ;;
    esac
    line=${line#export }
    key=${line%%=*}
    val=${line#*=}
    case $val in
      \"*\") val=${val#\"}; val=${val%\"} ;;
      \'*\') val=${val#\'}; val=${val%\'} ;;
    esac
    case $key in
      ''|*[!A-Za-z0-9_]*) continue ;;
    esac
    eval "current=\${$key-}"
    if [ -z "$current" ]; then
      export "$key=$val"
    fi
  done < "$ROOT/.env"
fi

needs_build=0
if [ ! -x "$BIN" ]; then
  needs_build=1
elif [ -n "$(find "$HERE/src" "$HERE/Cargo.toml" "$HERE/Cargo.lock" -newer "$BIN" -print -quit 2>/dev/null)" ]; then
  needs_build=1
fi
if [ "$needs_build" -eq 1 ]; then
  # rust-toolchain.toml is picked up from the cwd, not from --manifest-path.
  (cd "$HERE" && cargo build --release >&2)
fi
export FAQ_DIR="${FAQ_DIR:-$ROOT/faqs}"
exec "$BIN"
