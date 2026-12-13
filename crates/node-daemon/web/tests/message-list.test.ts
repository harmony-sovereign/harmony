import { afterEach, describe, expect, it, vi } from "vitest";
import {
  bindCodeCopyHandler,
  escapeHtml,
  highlightCode,
  renderMarkdown,
  renderStreamingMarkdown,
} from "../src/chat/message-list.js";

describe("message-list code formatting, streaming fences, XSS safety & Copy (HARM-SEC-026)", () => {
  afterEach(() => {
    document.body.innerHTML = "";
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it("escapes all 5 HTML metacharacters including single quotes", () => {
    expect(escapeHtml(`& < > " '`)).toBe("&amp; &lt; &gt; &quot; &#39;");
  });

  it("does not corrupt DOM spans when single quotes span comments or keywords/numbers/types appear inside comments/strings", () => {
    const code = [
      "// don't break <span> tags with 42 or fn or String",
      "const msg: String = 'hello // not a comment';",
      "# python's comment with 'unclosed quote and 99",
      'let escaped = "a < b & c > d \\"quoted\\" 123 if Vec";',
      "fn run(items: Vec<u64>) -> Result<bool, Error> { return true; }",
    ].join("\n");

    const html = highlightCode(code);
    const doc = new DOMParser().parseFromString(`<pre><code>${html}</code></pre>`, "text/html");
    const codeEl = doc.querySelector("code");
    expect(codeEl).not.toBeNull();
    expect(codeEl?.textContent).toBe(code);

    const spans = Array.from(codeEl?.querySelectorAll("span") ?? []);
    expect(spans.length).toBeGreaterThan(0);
    for (const span of spans) {
      expect(span.querySelector("span")).toBeNull();
      expect(["tok-cmt", "tok-str", "tok-num", "tok-kw", "tok-type"]).toContain(span.className);
    }

    const comments = Array.from(codeEl?.querySelectorAll(".tok-cmt") ?? []).map((el) => el.textContent);
    expect(comments).toEqual([
      "// don't break <span> tags with 42 or fn or String",
      "# python's comment with 'unclosed quote and 99",
    ]);

    const strings = Array.from(codeEl?.querySelectorAll(".tok-str") ?? []).map((el) => el.textContent);
    expect(strings).toEqual([
      "'hello // not a comment'",
      '"a < b & c > d \\"quoted\\" 123 if Vec"',
    ]);

    const types = Array.from(codeEl?.querySelectorAll(".tok-type") ?? []).map((el) => el.textContent);
    expect(types).toEqual(["String", "Vec", "u64", "Result", "bool", "Error"]);
  });

  it("handles don't outside strings/comments without splitting HTML entity numbers", () => {
    const html = highlightCode("don't break 42");
    expect(html).not.toContain("&#<span");
    const doc = new DOMParser().parseFromString(`<pre><code>${html}</code></pre>`, "text/html");
    expect(doc.querySelector("code")?.textContent).toBe("don't break 42");
    expect(Array.from(doc.querySelectorAll(".tok-num")).map((n) => n.textContent)).toEqual(["42"]);
  });

  it("renders complete and in-progress unclosed streaming fenced code blocks safely", () => {
    const completeMd = [
      "Intro **bold** and `const x = *1*`:",
      "",
      "```rust",
      "// it's safe <script>alert('xss')</script>",
      "let payload: String = '<img src=x onerror=alert(1)>';",
      "```",
    ].join("\n");

    const renderedComplete = renderMarkdown(completeMd);
    const docComplete = new DOMParser().parseFromString(renderedComplete, "text/html");
    expect(docComplete.querySelector("script")).toBeNull();
    expect(docComplete.querySelector("img")).toBeNull();
    expect(docComplete.querySelector("code.inline-code")?.textContent).toBe("const x = *1*");
    expect(docComplete.querySelector("code.inline-code em")).toBeNull();

    const blockComplete = docComplete.querySelector(".code-block");
    expect(blockComplete).not.toBeNull();
    expect(blockComplete?.classList.contains("is-streaming")).toBe(false);
    expect(blockComplete?.querySelector(".code-header .code-lang")?.textContent).toBe("rust");
    expect(blockComplete?.querySelector("pre code")?.textContent).toBe(
      "// it's safe <script>alert('xss')</script>\nlet payload: String = '<img src=x onerror=alert(1)>';",
    );

    const streamingEl = document.createElement("div");
    const partialMd = [
      "Streaming Python:",
      "```python",
      "def greet(name: str):",
      "    print('hi')",
    ].join("\n");
    renderStreamingMarkdown(streamingEl, partialMd, true);

    const streamBlock = streamingEl.querySelector(".code-block");
    expect(streamBlock).not.toBeNull();
    expect(streamBlock?.classList.contains("is-streaming")).toBe(true);
    expect(streamBlock?.querySelector(".code-header .code-lang")?.textContent).toBe("python");
    expect(streamBlock?.querySelector("pre code")?.textContent).toBe(
      "def greet(name: str):\n    print('hi')",
    );
    expect(streamingEl.querySelector(".stream-caret")).not.toBeNull();
  });

  it("blocks XSS payloads in inline code and prose", () => {
    const xss = "Inline `<script>alert(1)</script>` and <img src=x onerror='alert(2)'>";
    const doc = new DOMParser().parseFromString(renderMarkdown(xss), "text/html");
    expect(doc.querySelector("script")).toBeNull();
    expect(doc.querySelector("img")).toBeNull();
    expect(doc.querySelector("code.inline-code")?.textContent).toBe("<script>alert(1)</script>");
  });

  it("copies codeEl.textContent on Copy button click and shows temporary Copied feedback", async () => {
    vi.useFakeTimers();
    const writeText = vi.fn(async () => {});
    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: { writeText },
    });

    const host = document.createElement("div");
    bindCodeCopyHandler(host);
    host.innerHTML = renderMarkdown('```bash\necho "hello" && ls -la\n```');

    const btn = host.querySelector<HTMLButtonElement>(".copy-code-btn");
    expect(btn).not.toBeNull();
    expect(btn?.textContent).toBe("Copy");

    btn?.click();
    await vi.waitFor(() => expect(writeText).toHaveBeenCalledTimes(1));
    expect(writeText).toHaveBeenCalledWith('echo "hello" && ls -la');
    expect(btn?.textContent).toBe("Copied");
    expect(btn?.classList.contains("copied")).toBe(true);

    vi.advanceTimersByTime(1250);
    expect(btn?.textContent).toBe("Copy");
    expect(btn?.classList.contains("copied")).toBe(false);
  });
});
