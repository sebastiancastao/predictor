import OpenAI from "openai";
import { NextRequest, NextResponse } from "next/server";

// ── Schema shared by both prompts ─────────────────────────────────────────────

const JSON_SCHEMA = `{
  "factors": [{ "label": "Factor Name" }],
  "relationships": [
    {
      "from": "Factor Name",
      "to": "Other Factor Name",
      "label": "short causal verb",
      "polarity": 1,
      "weight": 0.8,
      "evidence": "Brief data citation supporting this link"
    }
  ]
}`;

const WEIGHT_RULES = `- weight: float 0.0–1.0 representing empirical strength.
  0.85–1.0 = very strong (replicated studies, high correlation / elasticity).
  0.50–0.84 = moderate (some empirical support, directionally clear).
  0.10–0.49 = weak or speculative.
  Base on the research data supplied; fall back to domain knowledge if absent.
- evidence: one specific data point, e.g. "Fed 2023: +1pp rate → −0.3pp GDP" or
  "IPCC AR6: CO₂/temp r = 0.91". Never write vague phrases like "well known" or
  "general consensus".`;

const SPECIFICITY_RULES = `- Factor labels MUST be specific and measurable — never generic.
  Good: "Consumer Credit Demand", "Central Bank Policy Rate", "Atmospheric CO₂ ppm"
  Bad:  "Demand", "Interest", "Emissions", "Growth", "Factor"
- Root every factor in a concrete, observable, real-world quantity.`;

// ── System prompts ────────────────────────────────────────────────────────────

const REPLACE_PROMPT = `You are a system dynamics expert grounding your analysis in empirical data.
Given a topic and research findings, identify key factors and causal relationships for a causal loop diagram.

Return ONLY valid JSON — no markdown, no explanation:
${JSON_SCHEMA}

Rules:
- Identify between 10 and 14 factors.
- Use polarity 1 for positive causal links (A increases → B increases).
- Use polarity -1 for negative causal links (A increases → B decreases).
- Every factor must have at least one connection.
- LOOP REQUIREMENTS — this is the most important constraint:
  * Create at least 3 distinct feedback loops.
  * At least one loop must pass through 5 or more factors (a long causal chain).
  * At least one loop must pass through 7 or more factors (a deep causal chain).
  * Mix reinforcing loops (even number of negative links) and balancing loops (odd number of negative links).
  * Loops must be real closed cycles: factor A → B → C → … → A.
- Add cross-connections between loops to create a richly interconnected structure (factors shared across multiple loops).
- Use short, domain-relevant relationship labels (e.g. "drives", "reduces", "amplifies").
${SPECIFICITY_RULES}
${WEIGHT_RULES}
- Respond with ONLY the JSON object.`;

function buildExtendPrompt(existingFactors: string[]): string {
  return `You are a system dynamics expert grounding your analysis in empirical data.
The diagram already contains: ${existingFactors.join(", ")}.

Extend the diagram using the research findings supplied. Return ONLY valid JSON — no markdown:
${JSON_SCHEMA}

Rules:
- Only list BRAND NEW factors in "factors" — do NOT repeat existing ones.
- "relationships" may reference BOTH new and existing factor names.
- Add between 4 and 8 new factors and meaningful connections.
- Use polarity 1 for positive causal links, -1 for negative.
- Every new factor must connect to existing or new factors.
- LOOP REQUIREMENTS:
  * Create or extend at least 2 feedback loops using the new factors.
  * At least one new loop must pass through 5 or more factors total (existing + new).
  * Connect new factors into existing loops to lengthen them.
${SPECIFICITY_RULES}
${WEIGHT_RULES}
- Respond with ONLY the JSON object.`;
}

// ── Research phase: web search for current data ───────────────────────────────

async function researchWithWebSearch(
  client: OpenAI,
  question: string,
  context?: string,
): Promise<string> {
  try {
    const contextClause = context
      ? `The system is situated in the following environment: ${context}. ` +
        `Prioritise data from that era, region, or institutional setting where applicable. `
      : "";
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const response = await (client as any).responses.create({
      model: "gpt-4o",
      tools: [{ type: "web_search_preview" }],
      input:
        `${contextClause}Find empirical data for a system dynamics analysis of: "${question}". ` +
        `Retrieve: quantitative relationships (elasticities, correlations, effect sizes), ` +
        `statistics or reports relevant to the described context, and authoritative citations. ` +
        `Summarise concisely with specific numbers — avoid vague generalisations.`,
    });

    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const output: any[] = response?.output ?? [];
    const text = output
      .filter((item: any) => item.type === "message")
      .flatMap((item: any) => (item.content as any[]) ?? [])
      .filter((c: any) => c.type === "output_text")
      .map((c: any) => String(c.text ?? ""))
      .join("\n")
      .trim();

    return text;
  } catch {
    // Graceful degradation — diagram generation will proceed on model knowledge alone
    return "";
  }
}

// ── Route handler ─────────────────────────────────────────────────────────────

export async function POST(request: NextRequest) {
  const apiKey = process.env.OPENAI_API_KEY;

  if (!apiKey) {
    return NextResponse.json(
      { error: "OPENAI_API_KEY is not configured. Add it to .env.local." },
      { status: 500 },
    );
  }

  let question: string;
  let context: string | undefined;
  let existingFactors: string[] | undefined;
  try {
    const body = await request.json();
    question = body.question ?? "";
    context = typeof body.context === "string" && body.context.trim() ? body.context.trim() : undefined;
    existingFactors = Array.isArray(body.existingFactors) ? body.existingFactors : undefined;
  } catch {
    return NextResponse.json({ error: "Invalid request body" }, { status: 400 });
  }

  if (!question.trim()) {
    return NextResponse.json({ error: "question is required" }, { status: 400 });
  }

  const client = new OpenAI({ apiKey });

  // Phase 1 — Research: search the web grounded in the provided environment context
  const researchContext = await researchWithWebSearch(client, question, context);

  // Phase 2 — Generation: build the diagram grounded in research
  const contextBlock = context
    ? `\n\nEnvironment context provided by the user:\n${context}\n` +
      `All factors, weights, and evidence MUST reflect this specific historical, political, ` +
      `technological, and social setting.`
    : "";

  const systemPrompt =
    existingFactors && existingFactors.length > 0
      ? buildExtendPrompt(existingFactors) + contextBlock
      : REPLACE_PROMPT + contextBlock;

  const userMessage = researchContext
    ? `Topic: ${question}\n\nResearch findings from current sources:\n${researchContext}\n\nUse these findings to set accurate weights and evidence citations for each relationship.`
    : question;

  let content: string;
  try {
    const completion = await client.chat.completions.create({
      model: "gpt-4o",
      temperature: 0.4, // lower temp for more reliable data-grounded output
      messages: [
        { role: "system", content: systemPrompt },
        { role: "user", content: userMessage },
      ],
    });
    content = completion.choices[0]?.message?.content ?? "";
  } catch (err) {
    const message = err instanceof Error ? err.message : "OpenAI request failed";
    return NextResponse.json({ error: message }, { status: 502 });
  }

  // Strip markdown code fences if the model wrapped the JSON
  const cleaned = content.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, "").trim();

  try {
    const data = JSON.parse(cleaned);
    return NextResponse.json(data);
  } catch {
    return NextResponse.json(
      { error: "AI returned malformed JSON. Try rephrasing your question." },
      { status: 500 },
    );
  }
}
