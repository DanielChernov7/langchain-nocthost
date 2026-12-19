# Changelog

## 0.1.0 - 2026-12-19

- Initial release of `langchain-nocthost`.
- Added `list_nocthost_gpu_offers` LangChain `@tool` querying `https://api.nocthost.com/public/v1/gpus` with regional price expansion, case-insensitive `gpu_model` filtering, `min_total_vram_gb` filtering, deterministic price sorting, and `ToolException` error handling.
