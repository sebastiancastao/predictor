import OpenAI from "openai";
import { NextRequest, NextResponse } from "next/server";

// ── JSON schema returned by the model ─────────────────────────────────────────

const JSON_SCHEMA = `{
  "gameClass": "Overall game classification e.g. 'Multi-player Coordination Problem'",
  "players": [
    {
      "id": "P1",
      "name": "Descriptive player name",
      "factorLabels": ["Factor A", "Factor B"],
      "objective": "What this player maximises or minimises",
      "strategies": ["Strategy one", "Strategy two"],
      "dominantStrategy": "Strategy one (omit this field if no dominant strategy exists)"
    }
  ],
  "interactions": [
    {
      "id": "I1",
      "playerNames": ["Player Name A", "Player Name B"],
      "gameType": "Prisoner's Dilemma",
      "description": "Why this interaction maps to that game type",
      "nashEquilibrium": "Concrete description of the Nash equilibrium outcome",
      "isPareto": false
    }
  ],
  "equilibria": [
    {
      "id": "EQ1",
      "name": "Equilibrium name",
      "description": "What this equilibrium looks like in the real system",
      "likelihood": 0.7,
      "trend": "stable",
      "affectedFactors": ["Factor A", "Factor B"]
    }
  ],
  "prediction": "Specific behavioral prediction for where this system is heading and why, referencing the simulation trends"
}`;

const SYSTEM_PROMPT = `You are a game theory expert specialising in system dynamics and strategic analysis.
Given a causal loop diagram — its factors, causal relationships, stochastic simulation trends, and
optionally an environment context (historical period, political system, technological era, social setting) —
identify the strategic structure of the system.

IMPORTANT: If an environment context is provided, ALL players, strategies, game archetypes,
equilibria, and the behavioral prediction MUST be grounded in that specific context.
Do not produce generic or timeless analysis — anchor everything to the described environment.

Return ONLY valid JSON — no markdown, no explanation:
${JSON_SCHEMA}

Rules:
- Identify 2–5 players. Each player is a meaningful agent (firm, government, consumer class, etc.)
  that controls or is primarily driven by a cluster of the listed factors.
- Map each pairwise interaction to a named game archetype:
  Prisoner's Dilemma, Coordination Game, Stag Hunt, Battle of the Sexes, Hawk-Dove,
  Public Goods Game, Tragedy of the Commons, Assurance Game, etc.
- isPareto: true only if the Nash equilibrium is also Pareto optimal.
- likelihood is a float 0.0–1.0 for each equilibrium. trend must be "stable" | "unstable" | "metastable".
- dominantStrategy: include ONLY when a strategy is strictly dominant; omit the field otherwise.
- The prediction MUST be specific, reference at least two simulation trends (growing/stable/decaying),
  and name the expected equilibrium the system will converge toward.
- Respond with ONLY the JSON object.`;

// ── Research helper ────────────────────────────────────────────────────────────

async function researchGameTheory(
  client: OpenAI,
  systemSummary: string,
  environmentContext?: string,
): Promise<string> {
  try {
    const envClause = environmentContext
      ? `The system exists in this environment: ${environmentContext}. ` +
        `Focus especially on strategic dynamics documented within that era, region, or institutional setting. `
      : "";
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const response = await (client as any).responses.create({
      model: "gpt-4o",
      tools: [{ type: "web_search_preview" }],
      input:
        `${envClause}Find empirical examples of game-theoretic dynamics for: ${systemSummary}. ` +
        `Look for: documented strategic interactions between agents, known equilibrium outcomes, ` +
        `coordination failures or successes, and behavioral economics findings. ` +
        `Summarise with specific examples and outcomes.`,
    });

    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const output: any[] = response?.output ?? [];
    return output
      .filter((item: any) => item.type === "message")
      .flatMap((item: any) => (item.content as any[]) ?? [])
      .filter((c: any) => c.type === "output_text")
      .map((c: any) => String(c.text ?? ""))
      .join("\n")
      .trim();
  } catch {
    return "";
  }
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

  let factors: string[];
  let relationships: { from: string; to: string; label: string; polarity: number; weight?: number }[];
  let simulationTrends: { factor: string; trend: string; finalValue: number }[];
  let context: string | undefined;

  try {
    const body = await request.json();
    factors = Array.isArray(body.factors) ? body.factors : [];
    relationships = Array.isArray(body.relationships) ? body.relationships : [];
    simulationTrends = Array.isArray(body.simulationTrends) ? body.simulationTrends : [];
    context = typeof body.context === "string" && body.context.trim() ? body.context.trim() : undefined;
  } catch {
    return NextResponse.json({ error: "Invalid request body" }, { status: 400 });
  }

  if (factors.length < 2) {
    return NextResponse.json({ error: "At least 2 factors are required" }, { status: 400 });
  }

  const client = new OpenAI({ apiKey });

  // Phase 1 — Research game-theoretic context, scoped to the environment if provided
  const systemSummary = `a system with factors: ${factors.join(", ")}`;
  const researchContext = await researchGameTheory(client, systemSummary, context);

  // Phase 2 — Build the game theory analysis
  const relLines = relationships
    .map(
      (r) =>
        `  ${r.from} -[${r.polarity === -1 ? "negative" : "positive"}${r.weight !== undefined ? `, weight=${r.weight.toFixed(2)}` : ""}]-> ${r.to} (${r.label})`,
    )
    .join("\n");

  const trendLines = simulationTrends
    .map((t) => `  ${t.factor}: ${t.trend} (final value ${t.finalValue.toFixed(3)})`)
    .join("\n");

  const userMessage =
    (context ? `Environment context: ${context}\n\n` : "") +
    `System factors:\n${factors.map((f) => `  - ${f}`).join("\n")}\n\n` +
    `Causal relationships:\n${relLines}\n\n` +
    `Simulation trends (stochastic Euler-Maruyama over 500 steps):\n${trendLines}` +
    (researchContext
      ? `\n\nEmpirical context from current sources:\n${researchContext}`
      : "");

  let content: string;
  try {
    const completion = await client.chat.completions.create({
      model: "gpt-4o",
      temperature: 0.35,
      messages: [
        { role: "system", content: SYSTEM_PROMPT },
        { role: "user", content: userMessage },
      ],
    });
    content = completion.choices[0]?.message?.content ?? "";
  } catch (err) {
    const message = err instanceof Error ? err.message : "OpenAI request failed";
    return NextResponse.json({ error: message }, { status: 502 });
  }

  const cleaned = content.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, "").trim();

  try {
    const data = JSON.parse(cleaned);
    return NextResponse.json(data);
  } catch {
    return NextResponse.json(
      { error: "AI returned malformed JSON for game theory analysis." },
      { status: 500 },
    );
  }
}
