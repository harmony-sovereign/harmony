from __future__ import annotations


class HarmonySovereignError(Exception):
    """Base exception for all Harmony Sovereign Python SDK errors."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code


class AuthenticationError(HarmonySovereignError):
    """Raised when the gateway rejects missing or invalid Bearer credentials (HTTP 401/403)."""

    def __init__(
        self,
        message: str = "Authentication failed",
        *,
        status_code: int = 401,
        code: str = "invalid_api_key",
    ) -> None:
        super().__init__(message, status_code=status_code, code=code)


class RateLimitError(HarmonySovereignError):
    """Raised when per-client sliding-window RPM limits are exceeded (HTTP 429)."""

    def __init__(
        self,
        message: str = "Rate limit exceeded",
        *,
        status_code: int = 429,
        code: str = "rate_limit_exceeded",
    ) -> None:
        super().__init__(message, status_code=status_code, code=code)


class GatewayUnavailableError(HarmonySovereignError):
    """Raised when the gateway is unreachable, times out, or returns 5xx after retries."""


class ReceiptVerificationError(HarmonySovereignError):
    """Raised when an Ed25519 WorkReceipt JSONL line is invalid, tampered, or untrusted."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="receipt_verification_failed")
