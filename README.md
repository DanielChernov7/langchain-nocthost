# langchain-nocthost

LangChain tool for querying public [NoctHost](https://nocthost.com/gpu-vps) GPU configurations and hourly USD prices by city.

NoctHost aggregates hourly-billed GPU servers across Hetzner, Vultr, DigitalOcean, Linode, OVHcloud, and Cherry Servers under one prepaid balance. `langchain-nocthost` exposes the public unauthenticated GPU catalog (`https://api.nocthost.com/public/v1/gpus`) as a structured LangChain `@tool` so an agent can compare GPU sizes, VRAM, clouds, and regional hourly prices before provisioning.

## Installation

```bash
pip install langchain-nocthost
```

Requires Python 3.11+, `langchain-core`, and `pydantic`.

## Quick start

```python
from langchain_nocthost import list_nocthost_gpu_offers

result = list_nocthost_gpu_offers.invoke(
    {"gpu_model": "L4", "min_total_vram_gb": 24, "limit": 3}
)
print(result)
```

Example output shape:

```json
{
  "source": "https://api.nocthost.com/public/v1/gpus",
  "generated_at": "2026-12-19T16:20:34.143Z",
  "offers": [
    {
      "offer_id": "l4-90",
      "cloud": "OVHcloud",
      "gpu_model": "L4",
      "gpu_count": 1,
      "vram_gb_per_gpu": 24,
      "vram_gb_total": 24,
      "fractional": false,
      "city": "Paris",
      "price_per_hour_usd": 1.1575
    }
  ]
}
```

## Parameters and filters

- `gpu_model` (`str`, default `""`): Case-insensitive exact match on the GPU model name (for example `"L4"`, `"H100"`, `"RTX 4000 Ada"`, `"A100"`). When empty, all GPU models are included.
- `min_total_vram_gb` (`float`, default `0`, `>= 0`): Minimum total VRAM across the instance in GiB (`vram_gb_total`). Offers below this threshold (or with unknown total VRAM) are excluded.
- `limit` (`int`, default `10`, `1..50`): Maximum number of city-level rows returned. Results expand regional prices across cities and sort ascending by `(price_per_hour_usd, offer_id, city)`.

## Important notes on VRAM and live availability

- **Total VRAM vs. per-device VRAM:** `vram_gb_total` reflects total GPU memory on the configuration and can span multiple GPUs (`gpu_count > 1`). Both `gpu_count` and `vram_gb_per_gpu` are preserved directly from the catalog, including `null` when an upstream cloud reports slice or total VRAM without a device split. When sizing a single model replica, check `vram_gb_per_gpu` and verify that your inference runtime supports tensor or pipeline parallelism across multiple GPUs.
- **Catalog snapshot vs. live stock:** `https://api.nocthost.com/public/v1/gpus` returns public configurations and hourly USD pricing by city. It does not reserve capacity or guarantee real-time stock at the moment of deployment.
- **Error handling:** Network timeouts, HTTP errors, or malformed JSON responses raise `langchain_core.tools.ToolException` (`"The NoctHost GPU catalog could not be read."`) so LangChain tool runners and agents can handle failures gracefully.

## Links

- Public GPU catalog endpoint: https://api.nocthost.com/public/v1/gpus
- GPU VPS page: https://nocthost.com/gpu-vps
- REST API documentation: https://nocthost.com/docs/api
- Hosted MCP server (for authenticated provisioning): https://nocthost.com/docs/mcp

## License

MIT
