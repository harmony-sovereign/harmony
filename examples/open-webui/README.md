# Open WebUI Integration for Harmony Sovereign

Launch a multi-user ChatGPT-style workspace over your local or office Harmony Sovereign cluster:

```bash
docker compose -f docker-compose.yml -f examples/open-webui/docker-compose.override.yml up -d
```

Then open `http://localhost:8080`. Open WebUI automatically discovers models advertised by `http://gateway:8000/v1/models`.
