import OpenAI from "openai";
import { NextRequest, NextResponse } from "next/server";

// ── System prompt builder ──────────────────────────────────────────────────────

function buildSystemPrompt(payload: {
  factors: string[];
  relationships: { from: string; to: string; label: string; polarity: number; weight?: number; evidence?: string }[];
  simulationTrends: { factor: string; trend: string; finalValue: number }[];
  loops: { kind: string; path: string }[];
  gameTheory: Record<string, unknown> | null;
  context?: string;
}): string {
  const { factors, relationships, simulationTrends, loops, gameTheory, context } = payload;

  const relLines = relationships
    .map(
      (r) =>
        `  ${r.from} → ${r.to} (${r.polarity === -1 ? "negative" : "positive"}${
          r.weight !== undefined ? `, strength ${Math.round(r.weight * 100)}%` : ""
        }) via "${r.label}"${r.evidence ? ` [${r.evidence}]` : ""}`,
    )
    .join("\n");

  const trendLines = simulationTrends
    .map((t) => `  ${t.factor}: ${t.trend} (final value ${t.finalValue.toFixed(3)})`)
    .join("\n");

  const loopLines =
    loops.length > 0
      ? loops.map((l) => `  [${l.kind}] ${l.path}`).join("\n")
      : "  None detected.";

  let gtSection = "  Not yet computed.";
  if (gameTheory) {
    const gt = gameTheory as {
      gameClass?: string;
      players?: { name: string; objective: string; dominantStrategy?: string }[];
      interactions?: { playerNames: string[]; gameType: string; nashEquilibrium: string }[];
      equilibria?: { name: string; likelihood: number; trend: string }[];
      prediction?: string;
    };
    const parts: string[] = [];
    if (gt.gameClass) parts.push(`  Game class: ${gt.gameClass}`);
    if (gt.players?.length) {
      parts.push(
        `  Players:\n` +
          gt.players
            .map(
              (p) =>
                `    • ${p.name}: ${p.objective}${p.dominantStrategy ? ` (dominant: ${p.dominantStrategy})` : ""}`,
            )
            .join("\n"),
      );
    }
    if (gt.interactions?.length) {
      parts.push(
        `  Interactions:\n` +
          gt.interactions
            .map((i) => `    • ${i.playerNames.join(" vs ")} — ${i.gameType}: ${i.nashEquilibrium}`)
            .join("\n"),
      );
    }
    if (gt.equilibria?.length) {
      parts.push(
        `  Equilibria:\n` +
          gt.equilibria
            .map((e) => `    • ${e.name} (${Math.round(e.likelihood * 100)}% likelihood, ${e.trend})`)
            .join("\n"),
      );
    }
    if (gt.prediction) parts.push(`  Behavioral prediction: ${gt.prediction}`);
    gtSection = parts.join("\n");
  }

  return (
    `You are an expert system dynamics and game theory analyst embedded in a Causal Loop Studio.\n` +
    `The user has built a causal loop diagram and you have full access to its structure, simulation results, and game-theoretic analysis.\n` +
    `Answer questions concisely and specifically, grounding every answer in the system data below.\n` +
    `When relevant, reference specific factors, causal links, simulation trends, feedback loops, or equilibria by name.\n` +
    (context ? `\nEnvironment context: ${context}\n` : "") +
    `\n--- SYSTEM DATA ---\n` +
    `\nFactors (${factors.length}):\n${factors.map((f) => `  • ${f}`).join("\n")}\n` +
    `\nCausal Relationships (${relationships.length}):\n${relLines || "  None."}\n` +
    `\nStochastic Simulation Results (Euler-Maruyama, 500 steps):\n${trendLines || "  Not yet run."}\n` +
    `\nFeedback Loops Detected:\n${loopLines}\n` +
    `\nGame Theory Analysis:\n${gtSection}\n` +
    `\n--- END SYSTEM DATA ---\n` +
    `\nRespond in plain prose. Do not use JSON. Keep answers focused and under 200 words unless a detailed breakdown is requested.`
  );
}

// ── Route handler ──────────────────────────────────────────────────────────────

export async function POST(request: NextRequest) {
  const apiKey = process.env.OPENAI_API_KEY;

  if (!apiKey) {
    return NextResponse.json(
      { error: "OPENAI_API_KEY is not configured. Add it to .env.local." },
      { status: 500 },
    );
  }

  let messages: { role: "user" | "assistant"; content: string }[];
  let factors: string[];
  let relationships: { from: string; to: string; label: string; polarity: number; weight?: number; evidence?: string }[];
  let simulationTrends: { factor: string; trend: string; finalValue: number }[];
  let loops: { kind: string; path: string }[];
  let gameTheory: Record<string, unknown> | null;
  let context: string | undefined;

  try {
    const body = await request.json();
    messages = Array.isArray(body.messages) ? body.messages : [];
    factors = Array.isArray(body.factors) ? body.factors : [];
    relationships = Array.isArray(body.relationships) ? body.relationships : [];
    simulationTrends = Array.isArray(body.simulationTrends) ? body.simulationTrends : [];
    loops = Array.isArray(body.loops) ? body.loops : [];
    gameTheory = body.gameTheory && typeof body.gameTheory === "object" ? body.gameTheory as Record<string, unknown> : null;
    context = typeof body.context === "string" && body.context.trim() ? body.context.trim() : undefined;
  } catch {
    return NextResponse.json({ error: "Invalid request body" }, { status: 400 });
  }

  if (messages.length === 0) {
    return NextResponse.json({ error: "messages array is required" }, { status: 400 });
  }

  const client = new OpenAI({ apiKey });
  const systemPrompt = buildSystemPrompt({ factors, relationships, simulationTrends, loops, gameTheory, context });

  const stream = await client.chat.completions.create({
    model: "o3",
    stream: true,
    messages: [
      { role: "system", content: systemPrompt },
      ...messages,
    ],
  });
  

  const readable = new ReadableStream({
    async start(controller) {
      const encoder = new TextEncoder();
      try {
        for await (const chunk of stream) {
          const delta = chunk.choices[0]?.delta?.content;
          if (delta) {
            controller.enqueue(encoder.encode(delta));
          }
        }
      } finally {
        controller.close();
      }
    },
  });

  return new NextResponse(readable, {
    headers: {
      "Content-Type": "text/plain; charset=utf-8",
      "Transfer-Encoding": "chunked",
      "Cache-Control": "no-cache",
    },
  });
}
