"""LangChain tool for querying the public NoctHost GPU catalog."""

import json
from typing import Annotated, Any
from urllib.request import Request, urlopen

from langchain_core.tools import ToolException, tool
from pydantic import Field

from ._version import __version__

OFFERS_URL = "https://api.nocthost.com/public/v1/gpus"


@tool
def list_nocthost_gpu_offers(
    gpu_model: Annotated[str, Field(description="Exact GPU model, e.g. L4.")] = "",
    min_total_vram_gb: Annotated[
        float,
        Field(ge=0, allow_inf_nan=False, description="Minimum total VRAM in GiB."),
    ] = 0,
    limit: Annotated[
        int,
        Field(ge=1, le=50, description="Maximum number of city-level offers to return."),
    ] = 10,
) -> dict[str, Any]:
    """List public NoctHost GPU configurations and hourly USD prices by city.

    Total VRAM can span multiple devices. The catalog does not check live stock.
    """
    request = Request(
        OFFERS_URL,
        headers={
            "Accept": "application/json",
            "User-Agent": f"langchain-nocthost/{__version__}",
        },
    )
    try:
        with urlopen(request, timeout=10) as response:
            catalog = json.load(response)
        if not isinstance(catalog, dict) or not isinstance(catalog.get("offers"), list):
            raise ValueError("Invalid NoctHost GPU catalog payload.")
        generated_at = catalog["generated_at"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ToolException("The NoctHost GPU catalog could not be read.") from exc

    requested_model = gpu_model.strip().casefold()
    rows: list[dict[str, Any]] = []
    try:
        for offer in catalog["offers"]:
            if requested_model and offer["gpu_model"].casefold() != requested_model:
                continue

            total_vram = offer.get("vram_gb_total")
            if min_total_vram_gb and (total_vram is None or total_vram < min_total_vram_gb):
                continue

            for region in offer["regions"]:
                price = region.get("price_per_hour_usd")
                if price is None:
                    continue
                rows.append(
                    {
                        "offer_id": offer["id"],
                        "cloud": offer["cloud"],
                        "gpu_model": offer["gpu_model"],
                        "gpu_count": offer.get("gpu_count"),
                        "vram_gb_per_gpu": offer.get("vram_gb_per_gpu"),
                        "vram_gb_total": total_vram,
                        "fractional": offer["fractional"],
                        "city": region["city"],
                        "price_per_hour_usd": price,
                    }
                )
    except (KeyError, TypeError, AttributeError) as exc:
        raise ToolException("The NoctHost GPU catalog could not be read.") from exc

    rows.sort(key=lambda row: (row["price_per_hour_usd"], row["offer_id"], row["city"]))
    return {
        "source": OFFERS_URL,
        "generated_at": generated_at,
        "offers": rows[:limit],
    }
