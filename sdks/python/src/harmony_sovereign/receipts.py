from __future__ import annotations

import base64
import binascii
import json
import struct
from collections.abc import Iterable
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from .errors import ReceiptVerificationError
from .models import ReceiptVerificationSummary, VerifiedWorkReceipt


def _decode_hex(value: str, field_name: str) -> bytes:
    clean = value.strip()
    if not clean or len(clean) % 2 != 0:
        raise ReceiptVerificationError(f"Invalid hex length for {field_name}")
    try:
        return bytes.fromhex(clean)
    except ValueError as exc:
        raise ReceiptVerificationError(f"Invalid hex characters in {field_name}") from exc


def _normalize_public_key(public_key: str | bytes) -> bytes:
    if isinstance(public_key, bytes):
        if len(public_key) != 32:
            raise ReceiptVerificationError(
                f"Ed25519 public key must be 32 bytes, got {len(public_key)}"
            )
        return public_key

    trimmed = public_key.strip()
    if len(trimmed) == 64:
        try:
            raw = bytes.fromhex(trimmed)
            if len(raw) == 32:
                return raw
        except ValueError:
            pass
    try:
        raw = base64.b64decode(trimmed, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ReceiptVerificationError("Invalid Ed25519 public key encoding") from exc
    if len(raw) != 32:
        raise ReceiptVerificationError(
            f"Ed25519 public key must decode to 32 bytes, got {len(raw)}"
        )
    return raw


def build_work_receipt_signing_payload(
    *,
    peer_id: str,
    session_id: int,
    layer_start: int,
    layer_end: int,
    verified_tokens: int,
    timestamp_ms: int,
) -> bytes:
    """Reconstruct the exact binary payload signed by `protocol::WorkReceipt::signing_payload()`."""
    peer_bytes = peer_id.encode("utf-8")
    try:
        return (
            struct.pack("<I", len(peer_bytes))
            + peer_bytes
            + struct.pack(
                "<QHHIQ",
                session_id,
                layer_start,
                layer_end,
                verified_tokens,
                timestamp_ms,
            )
        )
    except struct.error as exc:
        raise ReceiptVerificationError("Numeric field out of bounds for WorkReceipt") from exc


def _require_non_bool_int(obj: dict[str, object], key: str) -> int:
    val = obj.get(key)
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ReceiptVerificationError(f"Missing or invalid integer field '{key}'")
    return val


class ReceiptsResource:
    """Offline Ed25519 verifier and usage aggregator for `work_receipts.jsonl`."""

    def verify_line(self, jsonl_line: str, public_key: str | bytes) -> VerifiedWorkReceipt:
        trimmed = jsonl_line.strip()
        if not trimmed:
            raise ReceiptVerificationError("Receipt JSONL line is empty")

        try:
            parsed = json.loads(trimmed)
        except json.JSONDecodeError as exc:
            raise ReceiptVerificationError("Failed to parse receipt JSONL line") from exc

        if not isinstance(parsed, dict):
            raise ReceiptVerificationError("Receipt JSONL line must be a JSON object")

        peer_id = parsed.get("peer_id")
        sig_hex = parsed.get("signature_hex")
        vk_hex = parsed.get("verifying_key_hex")
        if not isinstance(peer_id, str) or not peer_id:
            raise ReceiptVerificationError("Missing or invalid peer_id")
        if not isinstance(sig_hex, str):
            raise ReceiptVerificationError("Missing signature_hex")
        if not isinstance(vk_hex, str):
            raise ReceiptVerificationError("Missing verifying_key_hex")

        session_id = _require_non_bool_int(parsed, "session_id")
        layer_start = _require_non_bool_int(parsed, "layer_start")
        layer_end = _require_non_bool_int(parsed, "layer_end")
        verified_tokens = _require_non_bool_int(parsed, "verified_tokens")
        timestamp_ms = _require_non_bool_int(parsed, "timestamp_ms")

        key_bytes = _normalize_public_key(public_key)
        line_key_bytes = _decode_hex(vk_hex, "verifying_key_hex")
        if line_key_bytes != key_bytes:
            raise ReceiptVerificationError(
                "Receipt verifying_key_hex does not match expected signer public key"
            )

        sig_bytes = _decode_hex(sig_hex, "signature_hex")
        if len(sig_bytes) != 64:
            raise ReceiptVerificationError(
                f"Ed25519 signature must be 64 bytes, got {len(sig_bytes)}"
            )

        payload = build_work_receipt_signing_payload(
            peer_id=peer_id,
            session_id=session_id,
            layer_start=layer_start,
            layer_end=layer_end,
            verified_tokens=verified_tokens,
            timestamp_ms=timestamp_ms,
        )

        try:
            verifier = Ed25519PublicKey.from_public_bytes(key_bytes)
            verifier.verify(sig_bytes, payload)
        except (InvalidSignature, ValueError) as exc:
            raise ReceiptVerificationError(
                "Ed25519 signature verification failed for WorkReceipt"
            ) from exc

        return VerifiedWorkReceipt(
            peer_id=peer_id,
            session_id=session_id,
            layer_start=layer_start,
            layer_end=layer_end,
            verified_tokens=verified_tokens,
            timestamp_ms=timestamp_ms,
            signature_hex=sig_hex.lower(),
            verifying_key_hex=key_bytes.hex(),
        )

    def verify_lines(
        self, lines: Iterable[str], public_key: str | bytes
    ) -> ReceiptVerificationSummary:
        receipts: list[VerifiedWorkReceipt] = []
        tokens_by_peer: dict[str, int] = {}
        receipt_count_by_peer: dict[str, int] = {}
        total_tokens = 0

        for raw in lines:
            if not raw.strip():
                continue
            verified = self.verify_line(raw, public_key)
            receipts.append(verified)
            total_tokens += verified.verified_tokens
            tokens_by_peer[verified.peer_id] = (
                tokens_by_peer.get(verified.peer_id, 0) + verified.verified_tokens
            )
            receipt_count_by_peer[verified.peer_id] = (
                receipt_count_by_peer.get(verified.peer_id, 0) + 1
            )

        return ReceiptVerificationSummary(
            receipts=receipts,
            total_verified_tokens=total_tokens,
            tokens_by_peer=tokens_by_peer,
            receipt_count_by_peer=receipt_count_by_peer,
        )

    def verify_file(
        self, path: str | Path, public_key: str | bytes
    ) -> ReceiptVerificationSummary:
        file_path = Path(path)
        with file_path.open("r", encoding="utf-8") as handle:
            return self.verify_lines(handle, public_key)
