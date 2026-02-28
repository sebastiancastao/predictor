import OpenAI from "openai";
import { NextRequest, NextResponse } from "next/server";

const JSON_SCHEMA = `{
  "factors": [{ "label": "Factor Name" }],
  "relationships": [{ "from": "Factor Name", "to": "Other Factor Name", "label": "short causal description", "polarity": 1 }]
}`;

const REPLACE_PROMPT = `You are a system dynamics expert. Given a topic or question, identify the key factors and causal relationships that form a causal loop diagram.

Return ONLY valid JSON with this exact structure — no markdown, no explanation:
${JSON_SCHEMA}

Rules:
- Identify between 5 and 9 factors.
- Use polarity 1 for positive causal links (A increases → B increases).
- Use polarity -1 for negative causal links (A increases → B decreases).
- Every factor must have at least one connection.
- Create connections that form at least one feedback loop (reinforcing or balancing).
- Use short, domain-relevant relationship labels (e.g. "drives", "reduces", "amplifies").
- Respond with ONLY the JSON object.`;

function buildExtendPrompt(existingFactors: string[]): string {
  return `You are a system dynamics expert. The causal loop diagram already contains these factors: ${existingFactors.join(", ")}.

Given the new topic or instruction, EXTEND the diagram by adding new factors and causal relationships. You may also add relationships between new factors and EXISTING ones.

Return ONLY valid JSON with this exact structure — no markdown, no explanation:
${JSON_SCHEMA}

Rules:
- Only list BRAND NEW factors in "factors" — do NOT repeat any existing factors.
- "relationships" may reference BOTH new and existing factor names.
- Add between 2 and 6 new factors and meaningful connections.
- Use polarity 1 for positive causal links (A increases → B increases).
- Use polarity -1 for negative causal links (A increases → B decreases).
- Every new factor must have at least one connection to the existing or new factors.
- Aim to create or extend feedback loops.
- Respond with ONLY the JSON object.`;
}

export async function POST(request: NextRequest) {
  const apiKey = process.env.OPENAI_API_KEY;

  if (!apiKey) {
    return NextResponse.json(
      { error: "OPENAI_API_KEY is not configured. Add it to .env.local." },
      { status: 500 },
    );
  }

  let question: string;
  let existingFactors: string[] | undefined;
  try {
    const body = await request.json();
    question = body.question ?? "";
    existingFactors = Array.isArray(body.existingFactors) ? body.existingFactors : undefined;
  } catch {
    return NextResponse.json({ error: "Invalid request body" }, { status: 400 });
  }

  if (!question.trim()) {
    return NextResponse.json({ error: "question is required" }, { status: 400 });
  }

  const systemPrompt =
    existingFactors && existingFactors.length > 0
      ? buildExtendPrompt(existingFactors)
      : REPLACE_PROMPT;

  const client = new OpenAI({ apiKey });

  let content: string;
  try {
    const completion = await client.chat.completions.create({
      model: "gpt-4o",
      temperature: 0.7,
      messages: [
        { role: "system", content: systemPrompt },
        { role: "user", content: question },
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
