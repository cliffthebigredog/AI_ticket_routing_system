"""HTTP adapters for the Homework 7 router and retrieval services."""

from __future__ import annotations

import os
from typing import Any

import requests


ROUTER_URL = os.getenv(
    "ROUTER_URL",
    "http://homework7-router:8000/route",
)
RETRIEVAL_URL = os.getenv(
    "RETRIEVAL_URL",
    "http://homework7-retrieval:8000/search",
)
SERVICE_TIMEOUT_SECONDS = float(
    os.getenv("SERVICE_TIMEOUT_SECONDS", "60")
)


class RoutingServiceClient:
    """Expose the same method interface as the local routing service."""

    def __init__(
        self,
        url: str = ROUTER_URL,
        timeout: float = SERVICE_TIMEOUT_SECONDS,
    ) -> None:
        self.url = url
        self.timeout = timeout

    def route_ticket(self, ticket_body: str) -> dict[str, Any]:
        try:
            response = requests.post(
                self.url,
                json={"ticket_body": ticket_body},
                timeout=self.timeout,
            )
            response.raise_for_status()
            payload = response.json()
        except requests.RequestException as exc:
            raise RuntimeError("Router service request failed.") from exc
        except ValueError as exc:
            raise ValueError("Router returned invalid JSON.") from exc

        if not isinstance(payload, dict):
            raise ValueError("Router response must be a JSON object.")

        # The router API also returns ticket_body. The workflow's internal
        # routing contract intentionally contains only these two fields.
        if not {"recommended_department", "class_scores"}.issubset(payload):
            raise ValueError("Router response is missing required fields.")

        return {
            "recommended_department": payload["recommended_department"],
            "class_scores": payload["class_scores"],
        }


class RetrievalServiceClient:
    """Expose the same method interface as the local retrieval service."""

    def __init__(
        self,
        top_k: int = 5,
        url: str = RETRIEVAL_URL,
        timeout: float = SERVICE_TIMEOUT_SECONDS,
    ) -> None:
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise TypeError("top_k must be an integer.")
        if top_k <= 0:
            raise ValueError("top_k must be more than 0.")

        self.top_k = top_k
        self.url = url
        self.timeout = timeout

    def retrieve_evidence(self, ticket_body: str) -> list[dict[str, Any]]:
        try:
            response = requests.post(
                self.url,
                json={"ticket_body": ticket_body},
                timeout=self.timeout,
            )
            response.raise_for_status()
            payload = response.json()
        except requests.RequestException as exc:
            raise RuntimeError("Retrieval service request failed.") from exc
        except ValueError as exc:
            raise ValueError("Retrieval service returned invalid JSON.") from exc

        if not isinstance(payload, dict):
            raise ValueError("Retrieval response must be a JSON object.")

        results = payload.get("results")
        if not isinstance(results, list):
            raise ValueError("Retrieval response must contain a results list.")

        return results
