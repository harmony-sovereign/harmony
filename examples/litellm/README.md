# LiteLLM Proxy Routing for Harmony Sovereign

Routes `harmony/*` requests to `http://gateway:8000/v1` with automatic retry and optional cloud fallback when local swarm capacity is saturated.

```bash
litellm --config examples/litellm/config.yaml --port 4000
```
