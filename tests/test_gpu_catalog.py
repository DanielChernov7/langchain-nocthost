"""Contract and live smoke tests for langchain_nocthost."""

from __future__ import annotations

import io
import json
import os
from typing import Any
from unittest.mock import patch

import pytest
from langchain_core.tools import ToolException
from pydantic import ValidationError

from langchain_nocthost import OFFERS_URL, __version__, list_nocthost_gpu_offers

SAMPLE_CATALOG: dict[str, Any] = {
    "generated_at": "2026-12-19T12:00:00.000Z",
    "offers": [
        {
            "id": "ovh-l4-360",
            "cloud": "OVHcloud",
            "gpu_model": "L4",
            "gpu_count": 4,
            "fractional": False,
            "vram_gb_per_gpu": 24,
            "vram_gb_total": 96,
            "regions": [
                {"id": "bhs", "city": "Beauharnois", "price_per_hour_usd": 3.25},
                {"id": "gra", "city": "Gravelines", "price_per_hour_usd": 3.10},
            ],
        },
        {
            "id": "ovh-l4-90",
            "cloud": "OVHcloud",
            "gpu_model": "L4",
            "gpu_count": 1,
            "fractional": False,
            "vram_gb_per_gpu": 24,
            "vram_gb_total": 24,
            "regions": [
                {"id": "sbg", "city": "Strasbourg", "price_per_hour_usd": 1.05},
                {"id": "gra", "city": "Gravelines", "price_per_hour_usd": 0.99},
                {"id": "unpriced", "city": "TestCity", "price_per_hour_usd": None},
            ],
        },
        {
            "id": "vcg-a16-slice",
            "cloud": "Vultr",
            "gpu_model": "A16",
            "gpu_count": None,
            "fractional": True,
            "vram_gb_per_gpu": None,
            "vram_gb_total": 8,
            "regions": [
                {"id": "fra", "city": "Frankfurt", "price_per_hour_usd": 0.35},
            ],
        },
        {
            "id": "do-l40s-1",
            "cloud": "DigitalOcean",
            "gpu_model": "L40S",
            "gpu_count": 1,
            "fractional": False,
            "vram_gb_per_gpu": 48,
            "vram_gb_total": 48,
            "regions": [
                {"id": "nyc", "city": "New York", "price_per_hour_usd": 1.89},
            ],
        },
    ],
}


def _mock_urlopen(payload: dict[str, Any] | str):
    raw = payload.encode("utf-8") if isinstance(payload, str) else json.dumps(payload).encode("utf-8")

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    return _Resp(raw)


def test_package_exports() -> None:
    assert __version__ == "0.1.0"
    assert OFFERS_URL == "https://api.nocthost.com/public/v1/gpus"


def test_regional_prices_sorting_and_null_vram_preserved() -> None:
    with patch(
        "langchain_nocthost.gpu_catalog.urlopen",
        return_value=_mock_urlopen(SAMPLE_CATALOG),
    ):
        result = list_nocthost_gpu_offers.invoke({"limit": 10})

    assert result["source"] == OFFERS_URL
    assert result["generated_at"] == "2026-12-19T12:00:00.000Z"
    offers = result["offers"]
    # Unpriced region is skipped -> 6 priced city offers total.
    assert len(offers) == 6
    prices = [row["price_per_hour_usd"] for row in offers]
    assert prices == sorted(prices)

    # First row is the cheapest Vultr A16 slice with null gpu_count & vram_gb_per_gpu preserved.
    first = offers[0]
    assert first == {
        "offer_id": "vcg-a16-slice",
        "cloud": "Vultr",
        "gpu_model": "A16",
        "gpu_count": None,
        "vram_gb_per_gpu": None,
        "vram_gb_total": 8,
        "fractional": True,
        "city": "Frankfurt",
        "price_per_hour_usd": 0.35,
    }


def test_case_insensitive_exact_model_and_min_vram_filters() -> None:
    with patch(
        "langchain_nocthost.gpu_catalog.urlopen",
        return_value=_mock_urlopen(SAMPLE_CATALOG),
    ):
        # "l4" matches "L4" exactly (not "L40S"), and min_total_vram_gb=48 keeps only 4x L4 (96 GiB).
        result = list_nocthost_gpu_offers.invoke(
            {"gpu_model": "  l4 ", "min_total_vram_gb": 48, "limit": 3}
        )

    assert [row["city"] for row in result["offers"]] == ["Gravelines", "Beauharnois"]
    assert all(row["offer_id"] == "ovh-l4-360" for row in result["offers"])
    assert all(row["gpu_count"] == 4 and row["vram_gb_per_gpu"] == 24 for row in result["offers"])


def test_empty_catalog_and_no_matches() -> None:
    empty_catalog = {"generated_at": "2026-12-19T12:00:00.000Z", "offers": []}
    with patch(
        "langchain_nocthost.gpu_catalog.urlopen",
        return_value=_mock_urlopen(empty_catalog),
    ):
        result = list_nocthost_gpu_offers.invoke({"gpu_model": "H200"})

    assert result == {
        "source": OFFERS_URL,
        "generated_at": "2026-12-19T12:00:00.000Z",
        "offers": [],
    }


def test_network_and_json_errors_raise_tool_exception() -> None:
    with patch(
        "langchain_nocthost.gpu_catalog.urlopen",
        side_effect=OSError("connection refused"),
    ):
        with pytest.raises(ToolException, match="could not be read"):
            list_nocthost_gpu_offers.invoke({})

    with patch(
        "langchain_nocthost.gpu_catalog.urlopen",
        return_value=_mock_urlopen("{not-json"),
    ):
        with pytest.raises(ToolException, match="could not be read"):
            list_nocthost_gpu_offers.invoke({})


def test_input_validation() -> None:
    with pytest.raises(ValidationError):
        list_nocthost_gpu_offers.invoke({"limit": 0})
    with pytest.raises(ValidationError):
        list_nocthost_gpu_offers.invoke({"limit": 51})
    with pytest.raises(ValidationError):
        list_nocthost_gpu_offers.invoke({"min_total_vram_gb": -1})


@pytest.mark.skipif(
    os.environ.get("SKIP_LIVE_NOCTHOST_TEST") == "1",
    reason="Live NoctHost API smoke test skipped via environment variable.",
)
def test_live_public_gpu_catalog_smoke() -> None:
    result = list_nocthost_gpu_offers.invoke({"limit": 3})
    assert result["source"] == OFFERS_URL
    assert isinstance(result["generated_at"], str) and result["generated_at"]
    assert 1 <= len(result["offers"]) <= 3
    first = result["offers"][0]
    assert isinstance(first["offer_id"], str) and first["offer_id"]
    assert isinstance(first["gpu_model"], str) and first["gpu_model"]
    assert isinstance(first["city"], str) and first["city"]
    assert isinstance(first["price_per_hour_usd"], (int, float)) and first["price_per_hour_usd"] > 0
