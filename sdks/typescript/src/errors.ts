/**
 * Base error class for all `@harmony-sovereign/sdk` failures.
 */
export class HarmonySovereignError extends Error {
  public readonly statusCode?: number;
  public readonly code?: string;

  constructor(message: string, options?: { statusCode?: number; code?: string; cause?: unknown }) {
    super(message, options?.cause !== undefined ? { cause: options.cause } : undefined);
    this.name = new.target.name;
    this.statusCode = options?.statusCode;
    this.code = options?.code;
    Object.setPrototypeOf(this, new.target.prototype);
  }
}

/**
 * Raised when the gateway rejects missing or invalid Bearer credentials (HTTP 401/403).
 */
export class AuthenticationError extends HarmonySovereignError {
  constructor(message = "Authentication failed", options?: { statusCode?: number; code?: string }) {
    super(message, { statusCode: options?.statusCode ?? 401, code: options?.code ?? "invalid_api_key" });
  }
}

/**
 * Raised when per-client sliding-window RPM limits are exceeded (HTTP 429).
 */
export class RateLimitError extends HarmonySovereignError {
  constructor(message = "Rate limit exceeded", options?: { statusCode?: number; code?: string }) {
    super(message, { statusCode: options?.statusCode ?? 429, code: options?.code ?? "rate_limit_exceeded" });
  }
}

/**
 * Raised when the gateway cannot be reached, times out, or returns 5xx errors after retries.
 */
export class GatewayUnavailableError extends HarmonySovereignError {
  constructor(message: string, options?: { statusCode?: number; code?: string; cause?: unknown }) {
    super(message, options);
  }
}

/**
 * Raised when an Ed25519 `WorkReceipt` JSONL line is malformed, tampered, or signed by an unexpected key.
 */
export class ReceiptVerificationError extends HarmonySovereignError {
  constructor(message: string, options?: { cause?: unknown }) {
    super(message, { code: "receipt_verification_failed", cause: options?.cause });
  }
}
