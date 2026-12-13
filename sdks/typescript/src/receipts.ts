import { ReceiptVerificationError } from "./errors.js";
import type { ReceiptStreamSummary, VerifiedWorkReceipt } from "./types.js";

function decodeHex(hex: string, fieldName: string): Uint8Array {
  const clean = hex.trim();
  if (clean.length === 0 || clean.length % 2 !== 0 || !/^[0-9a-fA-F]+$/.test(clean)) {
    throw new ReceiptVerificationError(`Invalid hex encoding for ${fieldName}`);
  }
  const out = new Uint8Array(clean.length / 2);
  for (let i = 0; i < out.length; i += 1) {
    out[i] = Number.parseInt(clean.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}

function encodeHex(bytes: Uint8Array): string {
  let out = "";
  for (const b of bytes) {
    out += b.toString(16).padStart(2, "0");
  }
  return out;
}

function decodeBase64(b64: string): Uint8Array {
  if (typeof globalThis.atob === "function") {
    try {
      const binary = globalThis.atob(b64.trim());
      const out = new Uint8Array(binary.length);
      for (let i = 0; i < binary.length; i += 1) {
        out[i] = binary.charCodeAt(i);
      }
      return out;
    } catch (cause) {
      throw new ReceiptVerificationError("Invalid base64 public key", { cause });
    }
  }
  throw new ReceiptVerificationError("Base64 decoding is unavailable in this runtime");
}

function normalizePublicKey(publicKey: string | Uint8Array): Uint8Array {
  if (publicKey instanceof Uint8Array) {
    if (publicKey.byteLength !== 32) {
      throw new ReceiptVerificationError(
        `Ed25519 public key must be 32 bytes, got ${publicKey.byteLength}`,
      );
    }
    return publicKey;
  }
  const trimmed = publicKey.trim();
  const bytes =
    trimmed.length === 64 && /^[0-9a-fA-F]+$/.test(trimmed)
      ? decodeHex(trimmed, "publicKey")
      : decodeBase64(trimmed);
  if (bytes.byteLength !== 32) {
    throw new ReceiptVerificationError(
      `Ed25519 public key must decode to 32 bytes, got ${bytes.byteLength}`,
    );
  }
  return bytes;
}

function extractUint64Field(rawJson: string, field: string, fallback: unknown): bigint {
  const match = new RegExp(`"${field}"\\s*:\\s*(\\d+)`).exec(rawJson);
  if (match?.[1] !== undefined) {
    const value = BigInt(match[1]);
    if (value < 0n || value > 0xffff_ffff_ffff_ffffn) {
      throw new ReceiptVerificationError(`${field} overflows u64`);
    }
    return value;
  }
  if (typeof fallback === "number" && Number.isInteger(fallback) && fallback >= 0) {
    return BigInt(fallback);
  }
  throw new ReceiptVerificationError(`Missing or non-integer u64 field '${field}'`);
}

/**
 * Reconstruct the exact binary payload signed by `protocol::WorkReceipt::signing_payload()`.
 */
export function buildWorkReceiptSigningPayload(params: {
  peerId: string;
  sessionId: bigint;
  layerStart: number;
  layerEnd: number;
  verifiedTokens: number;
  timestampMs: bigint;
}): Uint8Array {
  const peerBytes = new TextEncoder().encode(params.peerId);
  const totalLen = 4 + peerBytes.byteLength + 8 + 2 + 2 + 4 + 8;
  const buf = new ArrayBuffer(totalLen);
  const view = new DataView(buf);
  const out = new Uint8Array(buf);

  let offset = 0;
  view.setUint32(offset, peerBytes.byteLength, true);
  offset += 4;
  out.set(peerBytes, offset);
  offset += peerBytes.byteLength;
  view.setBigUint64(offset, params.sessionId, true);
  offset += 8;
  view.setUint16(offset, params.layerStart, true);
  offset += 2;
  view.setUint16(offset, params.layerEnd, true);
  offset += 2;
  view.setUint32(offset, params.verifiedTokens, true);
  offset += 4;
  view.setBigUint64(offset, params.timestampMs, true);

  return out;
}

function toArrayBuffer(bytes: Uint8Array): ArrayBuffer {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  return copy.buffer;
}

export class ReceiptsResource {
  /**
   * Cryptographically verify a single `work_receipts.jsonl` line against an Ed25519 public key
   * (hex, base64, or raw 32-byte `Uint8Array`) using the standard Web Crypto API.
   */
  public async verifyLine(
    jsonlLine: string,
    publicKey: string | Uint8Array,
  ): Promise<VerifiedWorkReceipt> {
    const trimmed = jsonlLine.trim();
    if (!trimmed) {
      throw new ReceiptVerificationError("Receipt JSONL line is empty");
    }

    let parsed: Record<string, unknown>;
    try {
      const candidate: unknown = JSON.parse(trimmed);
      if (!candidate || typeof candidate !== "object" || Array.isArray(candidate)) {
        throw new ReceiptVerificationError("Receipt JSONL line must be a JSON object");
      }
      parsed = candidate as Record<string, unknown>;
    } catch (cause) {
      if (cause instanceof ReceiptVerificationError) {
        throw cause;
      }
      throw new ReceiptVerificationError("Failed to parse receipt JSONL line", { cause });
    }

    const peerId = parsed["peer_id"];
    const layerStart = parsed["layer_start"];
    const layerEnd = parsed["layer_end"];
    const verifiedTokens = parsed["verified_tokens"];
    const signatureHex = parsed["signature_hex"];
    const verifyingKeyHex = parsed["verifying_key_hex"];

    if (typeof peerId !== "string" || peerId.length === 0) {
      throw new ReceiptVerificationError("Missing or invalid peer_id");
    }
    if (
      typeof layerStart !== "number" ||
      !Number.isInteger(layerStart) ||
      layerStart < 0 ||
      layerStart > 0xffff
    ) {
      throw new ReceiptVerificationError("Invalid layer_start");
    }
    if (
      typeof layerEnd !== "number" ||
      !Number.isInteger(layerEnd) ||
      layerEnd < 0 ||
      layerEnd > 0xffff
    ) {
      throw new ReceiptVerificationError("Invalid layer_end");
    }
    if (
      typeof verifiedTokens !== "number" ||
      !Number.isInteger(verifiedTokens) ||
      verifiedTokens < 0 ||
      verifiedTokens > 0xffff_ffff
    ) {
      throw new ReceiptVerificationError("Invalid verified_tokens");
    }
    if (typeof signatureHex !== "string") {
      throw new ReceiptVerificationError("Missing signature_hex");
    }
    if (typeof verifyingKeyHex !== "string") {
      throw new ReceiptVerificationError("Missing verifying_key_hex");
    }

    const sessionId = extractUint64Field(trimmed, "session_id", parsed["session_id"]);
    const timestampMs = extractUint64Field(trimmed, "timestamp_ms", parsed["timestamp_ms"]);

    const keyBytes = normalizePublicKey(publicKey);
    const expectedKeyHex = encodeHex(keyBytes);
    const lineKeyBytes = decodeHex(verifyingKeyHex, "verifying_key_hex");
    if (lineKeyBytes.byteLength !== 32 || encodeHex(lineKeyBytes) !== expectedKeyHex) {
      throw new ReceiptVerificationError(
        "Receipt verifying_key_hex does not match expected signer public key",
      );
    }

    const sigBytes = decodeHex(signatureHex, "signature_hex");
    if (sigBytes.byteLength !== 64) {
      throw new ReceiptVerificationError(
        `Ed25519 signature must be 64 bytes, got ${sigBytes.byteLength}`,
      );
    }

    const payloadBytes = buildWorkReceiptSigningPayload({
      peerId,
      sessionId,
      layerStart,
      layerEnd,
      verifiedTokens,
      timestampMs,
    });

    const subtle = globalThis.crypto?.subtle;
    if (!subtle) {
      throw new ReceiptVerificationError("Web Crypto API (crypto.subtle) is unavailable");
    }

    let isValid = false;
    try {
      const cryptoKey = await subtle.importKey(
        "raw",
        toArrayBuffer(keyBytes),
        { name: "Ed25519" },
        false,
        ["verify"],
      );
      isValid = await subtle.verify(
        { name: "Ed25519" },
        cryptoKey,
        toArrayBuffer(sigBytes),
        toArrayBuffer(payloadBytes),
      );
    } catch (cause) {
      throw new ReceiptVerificationError("Ed25519 Web Crypto verification failed", { cause });
    }

    if (!isValid) {
      throw new ReceiptVerificationError("Ed25519 signature verification failed for WorkReceipt");
    }

    return {
      peerId,
      sessionId,
      layerStart,
      layerEnd,
      verifiedTokens,
      timestampMs,
      signatureHex: signatureHex.toLowerCase(),
      verifyingKeyHex: expectedKeyHex,
    };
  }

  /**
   * Verify an async stream of JSONL lines or chunks and aggregate auditable verified token totals per peer.
   */
  public async verifyStream(
    lines: AsyncIterable<string> | Iterable<string>,
    publicKey: string | Uint8Array,
  ): Promise<ReceiptStreamSummary> {
    const receipts: VerifiedWorkReceipt[] = [];
    const tokensByPeer: Record<string, number> = {};
    const receiptCountByPeer: Record<string, number> = {};
    let totalVerifiedTokens = 0;

    for await (const raw of lines) {
      for (const line of raw.split(/\r?\n/)) {
        if (line.trim().length === 0) {
          continue;
        }
        const verified = await this.verifyLine(line, publicKey);
        receipts.push(verified);
        totalVerifiedTokens += verified.verifiedTokens;
        tokensByPeer[verified.peerId] =
          (tokensByPeer[verified.peerId] ?? 0) + verified.verifiedTokens;
        receiptCountByPeer[verified.peerId] = (receiptCountByPeer[verified.peerId] ?? 0) + 1;
      }
    }

    return {
      receipts,
      totalVerifiedTokens,
      tokensByPeer,
      receiptCountByPeer,
    };
  }
}
