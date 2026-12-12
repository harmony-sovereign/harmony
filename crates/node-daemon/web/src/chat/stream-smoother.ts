export interface StreamTextSmootherOptions {
  /** Minimum lead-in duration (ms) before releasing text from the thinking loader (default: 1200). */
  leadInMs?: number;
  /** Minimum initial character count before releasing text from the thinking loader (default: 75). */
  minInitialChars?: number;
  /** Baseline playback rate in characters/sec when buffer depth is small (default: 34). */
  baselineCharsPerSec?: number;
  /** Called once when transitioning from the thinking loader to live playback. */
  onRelease?: () => void;
  /** Called on every drained frame and on final flush (`streaming = false` when finalized). */
  onRender: (visibleText: string, streaming: boolean) => void;
  /** Called when the stream finishes cleanly via `finish()`. */
  onComplete?: (fullText: string) => void;
}

export class StreamTextSmoother {
  private readonly leadInMs: number;
  private readonly minInitialChars: number;
  private readonly baselineCharsPerSec: number;
  private readonly onRelease?: () => void;
  private readonly onRender: (visibleText: string, streaming: boolean) => void;
  private readonly onComplete?: (fullText: string) => void;

  private readonly startedAtMs: number;
  private fullText = "";
  private renderedLen = 0;
  private released = false;
  private stopped = false;
  private streamEnded = false;
  private leadInTimer: ReturnType<typeof setTimeout> | null = null;
  private rafId: number | null = null;
  private lastTickMs: number | null = null;
  private charAccumulator = 0;

  constructor(options: StreamTextSmootherOptions) {
    this.leadInMs = Math.max(0, options.leadInMs ?? 1200);
    this.minInitialChars = Math.max(0, options.minInitialChars ?? 75);
    this.baselineCharsPerSec = Math.max(20, options.baselineCharsPerSec ?? 34);
    this.onRelease = options.onRelease;
    this.onRender = options.onRender;
    this.onComplete = options.onComplete;
    this.startedAtMs = Date.now();
    this.armLeadInTimer();
  }

  public getFullText(): string {
    return this.fullText;
  }

  public getVisibleText(): string {
    return this.fullText.slice(0, this.renderedLen);
  }

  public isReleased(): boolean {
    return this.released;
  }

  public pushDelta(delta: string): void {
    if (this.stopped || !delta) return;
    this.fullText += delta;
    this.maybeRelease();
    if (this.released && this.rafId === null) {
      this.scheduleFrame();
    }
  }

  public finish(): string {
    if (this.stopped) return this.fullText;
    this.streamEnded = true;
    this.clearTimers();
    if (!this.released) {
      this.released = true;
      this.onRelease?.();
    }
    this.renderedLen = this.fullText.length;
    this.stopped = true;
    this.onRender(this.fullText, false);
    this.onComplete?.(this.fullText);
    return this.fullText;
  }

  public flushAndStop(): string {
    if (this.stopped) return this.fullText;
    this.stopped = true;
    this.clearTimers();
    if (!this.released && this.fullText.length > 0) {
      this.released = true;
      this.onRelease?.();
    }
    this.renderedLen = this.fullText.length;
    if (this.fullText.length > 0) {
      this.onRender(this.fullText, false);
    }
    return this.fullText;
  }

  private prefersReducedMotion(): boolean {
    try {
      return typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches;
    } catch {
      return false;
    }
  }

  private armLeadInTimer(): void {
    if (this.leadInMs <= 0) return;
    this.leadInTimer = setTimeout(() => {
      this.leadInTimer = null;
      this.maybeRelease();
    }, this.leadInMs);
  }

  private clearTimers(): void {
    if (this.leadInTimer !== null) {
      clearTimeout(this.leadInTimer);
      this.leadInTimer = null;
    }
    if (this.rafId !== null && typeof cancelAnimationFrame === "function") {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  private maybeRelease(): void {
    if (this.released || this.stopped) return;
    const elapsed = Date.now() - this.startedAtMs;
    if (elapsed >= this.leadInMs && this.fullText.length >= this.minInitialChars) {
      this.released = true;
      if (this.leadInTimer !== null) {
        clearTimeout(this.leadInTimer);
        this.leadInTimer = null;
      }
      this.onRelease?.();
      this.scheduleFrame();
    }
  }

  private scheduleFrame(): void {
    if (this.stopped || this.rafId !== null) return;
    if (typeof requestAnimationFrame !== "function") {
      this.renderedLen = this.fullText.length;
      this.onRender(this.fullText, !this.streamEnded);
      return;
    }
    this.rafId = requestAnimationFrame((nowMs) => {
      this.rafId = null;
      this.onFrame(nowMs);
    });
  }

  private onFrame(nowMs: number): void {
    if (this.stopped) return;
    const remaining = this.fullText.length - this.renderedLen;
    if (remaining <= 0) {
      this.lastTickMs = nowMs;
      return;
    }

    if (this.prefersReducedMotion()) {
      this.renderedLen = this.fullText.length;
      this.lastTickMs = nowMs;
      this.onRender(this.fullText, !this.streamEnded);
      return;
    }

    const dtSec = this.lastTickMs === null ? 1 / 60 : Math.min(0.1, Math.max(0.004, (nowMs - this.lastTickMs) / 1000));
    this.lastTickMs = nowMs;

    // Adaptive cadence: smooth baseline (34 chars/sec) on low depth, scaling up with backlog.
    const adaptiveRate = Math.max(this.baselineCharsPerSec, remaining * 4.5);
    this.charAccumulator += adaptiveRate * dtSec;
    const step = Math.min(remaining, Math.max(1, Math.floor(this.charAccumulator)));
    this.charAccumulator = Math.max(0, this.charAccumulator - step);
    this.renderedLen += step;

    this.onRender(this.fullText.slice(0, this.renderedLen), !this.streamEnded);

    if (this.renderedLen < this.fullText.length) {
      this.scheduleFrame();
    }
  }
}
