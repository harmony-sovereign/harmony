# `@harmony-sovereign/mcp-server`

Official Model Context Protocol (MCP v2) server connecting Claude Desktop, Cursor, Windsurf, Cline, and VS Code Copilot to a **Harmony Sovereign** gateway over `stdio` or Streamable HTTP (`/mcp`).

## Exposed Tools

- `swarm_search_knowledge`: Peer-to-peer LSH federated RAG search (`query`: string, `top_k`: integer `1..=32`, default `5`).
- `swarm_deep_research`: Distributed Starlark recursive research (`question`: string, `max_iterations`: integer `1..=5`, default `3`).

Recoverable gateway failures are surfaced cleanly as `{ isError: true }` tool results so the calling model can adapt without crashing the MCP session.

## Configuration

- `HARMONY_GATEWAY_URL`: Gateway base URL (default: `http://127.0.0.1:8000`)
- `HARMONY_API_KEY` / `HARMONY_API_KEY_FILE` (`--api-key-file <PATH>`): Optional Bearer API key (prefer `--api-key-file` or `HARMONY_API_KEY_FILE` over `--api-key` to avoid OS process-table exposure)
- `MCP_TRANSPORT`: `stdio` (default) or `http`
- `MCP_HTTP_HOST` / `MCP_HTTP_PORT`: Bind host/port for Streamable HTTP mode (default: `127.0.0.1:3333`)
- `MCP_HTTP_BEARER_TOKEN` (`--mcp-auth-token`): Bearer token required on `/mcp` (mandatory when binding a non-loopback `--host` unless `--allow-unauthenticated-http` is explicitly passed)
- `MCP_ALLOWED_ORIGINS` (`--allowed-origins`): Comma-separated browser `Origin` allowlist (default: empty, rejecting all cross-origin browser requests with `403`)
- `MCP_ALLOWED_HOSTS` (`--allowed-hosts`): Optional comma-separated additional `Host` allowlist entries
- `MCP_MAX_BODY_BYTES` (`--max-body-bytes`): Maximum `/mcp` request body size in bytes (default: `16777216` / 16 MiB)

```bash
# Stdio (IDE / desktop clients)
npx @harmony-sovereign/mcp-server

# Streamable HTTP (/mcp + /healthz) on loopback
npx @harmony-sovereign/mcp-server --transport http --host 127.0.0.1 --port 3333

# Streamable HTTP on non-loopback interface (requires Bearer auth token)
MCP_HTTP_BEARER_TOKEN="replace-with-strong-token" \
  npx @harmony-sovereign/mcp-server --transport http --host 0.0.0.0 --port 3333
```

### Claude Desktop / Cursor / VS Code MCP Snippet

```json
{
  "mcpServers": {
    "harmony": {
      "command": "npx",
      "args": ["-y", "@harmony-sovereign/mcp-server"],
      "env": {
        "HARMONY_GATEWAY_URL": "http://127.0.0.1:8000"
      }
    }
  }
}
```

Licensed under **Apache-2.0** (see [`../LICENSE-APACHE`](../LICENSE-APACHE)).
