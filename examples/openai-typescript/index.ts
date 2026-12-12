import OpenAI from "openai";
import { HarmonySovereignClient } from "@harmony-sovereign/sdk";

const env = (globalThis as typeof globalThis & {
  process?: { env?: Record<string, string | undefined> };
}).process?.env ?? {};

async function main(): Promise<void> {
  const { existsSync, readFileSync } = (await new Function(
    "return import('node:fs')",
  )()) as {
    existsSync(path: string): boolean;
    readFileSync(path: string, encoding: string): string;
  };
  const gatewayUrl = env["HARMONY_GATEWAY_URL"] ?? "http://localhost:8000";
  const apiKey = env["HARMONY_API_KEY"] ?? "not-required-in-dev";

  // 1. Standard OpenAI Node/TypeScript SDK pointed at http://localhost:8000/v1
  const openai = new OpenAI({
    baseURL:
      gatewayUrl === "http://localhost:8000"
        ? "http://localhost:8000/v1"
        : `${gatewayUrl.replace(/\/+$/, "")}/v1`,
    apiKey,
  });

  const swarm = new HarmonySovereignClient({
    baseUrl: gatewayUrl,
    apiKey: env["HARMONY_API_KEY"],
  });

  await swarm.cluster.waitUntilReady({ minLayerCoveragePct: 100 });
  const completion = await openai.chat.completions.create({
    model: "swarm-auto",
    messages: [{ role: "user", content: "Explain block-scaled INT8 activation compression." }],
    max_tokens: 48,
  });
  console.log("[openai] Assistant:", completion.choices[0]?.message.content);

  // 2. Cryptographic Ed25519 WorkReceipt verification via `@harmony-sovereign/sdk`
  const receiptsPath =
    env["HARMONY_RECEIPTS_PATH"] ?? "./data/receipts/work_receipts.jsonl";
  const trustedPublicKey = env["HARMONY_SIGNER_PUBKEY"];
  if (existsSync(receiptsPath) && trustedPublicKey) {
    const lines = readFileSync(receiptsPath, "utf-8")
      .split(/\r?\n/)
      .filter((line) => line.trim().length > 0);
    for (const line of lines) {
      const receipt = await swarm.receipts.verifyLine(line, trustedPublicKey);
      console.log(
        `[receipt] Verified ${receipt.verifiedTokens} tokens for peer=${receipt.peerId} ` +
          `layers=${receipt.layerStart}-${receipt.layerEnd}`,
      );
    }
  }
}

void main();
