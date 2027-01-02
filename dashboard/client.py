from __future__ import annotations

import os
from typing import Any

import httpx

DEFAULT_API_URL = "http://localhost:8000"
DEFAULT_TIMEOUT = 10.0


class ApiError(RuntimeError):
    """Base error raised when calling the FinGuard API."""


class ApiUnavailableError(ApiError):
    """Raised when the API cannot be reached or times out."""


class ApiHttpError(ApiError):
    """Raised when the API responds with a 4xx/5xx status code."""

    def __init__(self, status_code: int, detail: str) -> None:
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"HTTP {status_code}: {detail}")


class FinGuardClient:
    """Thin HTTP client for the FinGuard serving API."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        resolved = base_url or os.environ.get("FINGUARD_API_URL") or DEFAULT_API_URL
        self.base_url = resolved.rstrip("/")
        self.timeout = timeout
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=timeout,
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> FinGuardClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        try:
            response = self._client.request(method, path, params=params, json=json)
        except httpx.RequestError as exc:
            raise ApiUnavailableError(
                f"Không thể kết nối tới FinGuard API tại {self.base_url}: {exc}"
            ) from exc

        if response.status_code >= 400:
            detail = response.text
            try:
                payload = response.json()
                if isinstance(payload, dict) and "detail" in payload:
                    detail = str(payload["detail"])
            except ValueError:
                pass
            raise ApiHttpError(response.status_code, detail)

        try:
            data = response.json()
        except ValueError as exc:
            raise ApiError(f"Phản hồi từ {path} không phải JSON hợp lệ.") from exc

        if not isinstance(data, dict):
            raise ApiError(f"Phản hồi từ {path} không đúng cấu trúc đối tượng JSON.")
        return data

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def models(self) -> dict[str, Any]:
        return self._request("GET", "/models")

    def transaction(self, tx_id: int) -> dict[str, Any]:
        return self._request("GET", f"/transactions/{tx_id}")

    def transaction_risk(self, tx_id: int) -> dict[str, Any]:
        return self._request("GET", f"/transactions/{tx_id}/risk")

    def transaction_graph(
        self, tx_id: int, hops: int = 1, limit: int = 100
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            f"/transactions/{tx_id}/graph",
            params={"hops": hops, "limit": limit},
        )

    def snapshot(self, step: int) -> dict[str, Any]:
        return self._request("GET", f"/snapshots/{step}")

    def snapshot_alerts(
        self, step: int, limit: int = 50, offset: int = 0
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            f"/snapshots/{step}/alerts",
            params={"limit": limit, "offset": offset},
        )

    def evaluation(self) -> dict[str, Any]:
        return self._request("GET", "/evaluation")

    def drift(self) -> dict[str, Any]:
        return self._request("GET", "/drift")

    def live_queue(
        self, day: int, k: int = 100, per_account: int | None = None
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"day": day, "k": k}
        if per_account is not None:
            params["per_account"] = per_account
        return self._request("GET", "/v2/queue", params=params)

    def live_transaction(self, tx_id: int) -> dict[str, Any]:
        return self._request("GET", f"/v2/transactions/{tx_id}")

    def record_decision(
        self, tx_id: int, decision: str, note: str = ""
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/v2/transactions/{tx_id}/decisions",
            json={"decision": decision, "note": note},
        )
