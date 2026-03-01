"use client";

import { type MouseEvent, type PointerEvent, useEffect, useMemo, useRef, useState } from "react";

const CANVAS_WIDTH = 1180;
const CANVAS_HEIGHT = 760;
const NODE_RADIUS = 28;
const MAX_LOOP_DEPTH = 12;

type DrawMode = "factor" | "relationship";
type RelationshipPolarity = 1 | -1;

type FactorNode = {
  id: string;
  label: string;
  x: number;
  y: number;
};

type RelationshipEdge = {
  id: string;
  from: string;
  to: string;
  label: string;
  polarity: RelationshipPolarity;
  /** Empirical strength 0–1 returned by the AI (undefined for manually drawn edges) */
  weight?: number;
  /** Data citation returned by the AI */
  evidence?: string;
};

type LoopInsight = {
  id: string;
  nodeIds: string[];
  edgeIds: string[];
  polarity: RelationshipPolarity;
  kind: "Reinforcement" | "Equilibrium";
};

// ── Simulation ────────────────────────────────────────────────────────────────

const PALETTE = [
  "#0f766e", "#c2410c", "#7c3aed", "#b45309", "#0369a1",
  "#be185d", "#15803d", "#dc2626", "#9333ea", "#ca8a04",
];

type SimResult = { nodeId: string; label: string; color: string; values: number[] };

// ── Game Theory ───────────────────────────────────────────────────────────────

type GamePlayer = {
  id: string;
  name: string;
  factorLabels: string[];
  objective: string;
  strategies: string[];
  dominantStrategy?: string;
};

type StrategicInteraction = {
  id: string;
  playerNames: string[];
  gameType: string;
  description: string;
  nashEquilibrium: string;
  isPareto: boolean;
};

type SystemEquilibrium = {
  id: string;
  name: string;
  description: string;
  likelihood: number;
  trend: "stable" | "unstable" | "metastable";
  affectedFactors: string[];
};

type GameTheoryResult = {
  gameClass: string;
  players: GamePlayer[];
  interactions: StrategicInteraction[];
  equilibria: SystemEquilibrium[];
  prediction: string;
};

// ── Chat ──────────────────────────────────────────────────────────────────────

type ChatMessage = {
  role: "user" | "assistant";
  content: string;
};

function gaussianNoise(): number {
  const u = Math.max(Math.random(), 1e-10);
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * Math.random());
}

/**
 * Euler-Maruyama stochastic integration of the causal graph.
 * dX_i = (-decay·X_i + Σ_j polarity_ij·strength·X_j) dt + σ√dt ε_i
 */
function runSimulation(
  nodes: FactorNode[],
  edges: RelationshipEdge[],
  steps: number,
  noiseScale: number,
): SimResult[] {
  const DT = 0.1;
  const STRENGTH = 0.15;
  const DECAY = 0.08;

  const state: Record<string, number> = {};
  for (const node of nodes) state[node.id] = 0.5 + Math.random() * 1.0;

  const history: Record<string, number[]> = {};
  for (const id of Object.keys(state)) history[id] = [state[id]];

  const incoming: Record<string, { from: string; polarity: number; weight: number }[]> = {};
  for (const node of nodes) incoming[node.id] = [];
  for (const edge of edges)
    incoming[edge.to]?.push({ from: edge.from, polarity: edge.polarity, weight: edge.weight ?? 0.7 });

  for (let t = 0; t < steps; t++) {
    const next: Record<string, number> = {};
    for (const id of Object.keys(state)) {
      const drive = (incoming[id] ?? []).reduce(
        (sum, inf) => sum + inf.polarity * STRENGTH * inf.weight * state[inf.from],
        0,
      );
      next[id] =
        state[id] +
        DT * (-DECAY * state[id] + drive) +
        noiseScale * Math.sqrt(DT) * gaussianNoise();
    }
    for (const id of Object.keys(state)) {
      state[id] = next[id];
      history[id].push(state[id]);
    }
  }

  return nodes.map((node, i) => ({
    nodeId: node.id,
    label: node.label,
    color: PALETTE[i % PALETTE.length],
    values: history[node.id] ?? [0],
  }));
}

// ─────────────────────────────────────────────────────────────────────────────

const initialNodes: FactorNode[] = [
  { id: "N1", label: "Demand", x: 220, y: 280 },
  { id: "N2", label: "Inventory", x: 590, y: 200 },
  { id: "N3", label: "Price", x: 920, y: 320 },
  { id: "N4", label: "Production", x: 540, y: 540 },
];

const clamp = (value: number, min: number, max: number) =>
  Math.min(max, Math.max(min, value));

const badgeClassByPolarity: Record<RelationshipPolarity, string> = {
  1: "border-[#0f766e]/35 bg-[#d3ece8] text-[#0a4f4a]",
  [-1]: "border-[#c2410c]/30 bg-[#fae4d9] text-[#8a2f08]",
};

function detectFeedbackLoops(nodes: FactorNode[], edges: RelationshipEdge[]): LoopInsight[] {
  const adjacency = new Map<string, RelationshipEdge[]>();

  for (const edge of edges) {
    const current = adjacency.get(edge.from) ?? [];
    current.push(edge);
    adjacency.set(edge.from, current);
  }

  const loops: LoopInsight[] = [];
  const seen = new Set<string>();

  const walk = (
    startNodeId: string,
    currentNodeId: string,
    visited: Set<string>,
    pathNodes: string[],
    pathEdges: RelationshipEdge[],
  ) => {
    const outgoingEdges = adjacency.get(currentNodeId) ?? [];

    for (const edge of outgoingEdges) {
      const nextNodeId = edge.to;
      const nextPathEdges = [...pathEdges, edge];

      if (nextNodeId === startNodeId) {
        const key = nextPathEdges
          .map((pathEdge) => pathEdge.id)
          .sort()
          .join("|");

        if (seen.has(key)) {
          continue;
        }

        seen.add(key);

        const polarityProduct = nextPathEdges.reduce<number>(
          (product, pathEdge) => product * pathEdge.polarity,
          1,
        );
        const polarity: RelationshipPolarity = polarityProduct >= 0 ? 1 : -1;

        loops.push({
          id: `L-${key}`,
          nodeIds: [...pathNodes, startNodeId],
          edgeIds: nextPathEdges.map((pathEdge) => pathEdge.id),
          polarity,
          kind: polarity === 1 ? "Reinforcement" : "Equilibrium",
        });

        continue;
      }

      if (visited.has(nextNodeId) || pathNodes.length >= MAX_LOOP_DEPTH) {
        continue;
      }

      const nextVisited = new Set(visited);
      nextVisited.add(nextNodeId);
      walk(
        startNodeId,
        nextNodeId,
        nextVisited,
        [...pathNodes, nextNodeId],
        nextPathEdges,
      );
    }
  };

  for (const node of nodes) {
    walk(node.id, node.id, new Set([node.id]), [node.id], []);
  }

  return loops.sort((a, b) => a.nodeIds.length - b.nodeIds.length);
}

export default function Home() {
  const [mode, setMode] = useState<DrawMode>("factor");
  const [nodes, setNodes] = useState<FactorNode[]>(initialNodes);
  const [edges, setEdges] = useState<RelationshipEdge[]>([]);
  const [relationshipLabel, setRelationshipLabel] = useState("");
  const [relationshipPolarity, setRelationshipPolarity] = useState<RelationshipPolarity>(1);
  const [pendingSourceId, setPendingSourceId] = useState<string | null>(null);
  const [draggingNodeId, setDraggingNodeId] = useState<string | null>(null);

  const [aiPrompt, setAiPrompt] = useState("");
  const [aiContext, setAiContext] = useState("");
  const [aiMode, setAiMode] = useState<"replace" | "add">("replace");
  const [aiLoading, setAiLoading] = useState(false);
  const [aiError, setAiError] = useState<string | null>(null);

  const [simResults, setSimResults] = useState<SimResult[]>([]);
  const [simNoise, setSimNoise] = useState(0.05);
  const [simSteps, setSimSteps] = useState(500);

  const [gameTheory, setGameTheory] = useState<GameTheoryResult | null>(null);
  const [gameTheoryLoading, setGameTheoryLoading] = useState(false);
  const [gameTheoryError, setGameTheoryError] = useState<string | null>(null);

  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([]);
  const [chatInput, setChatInput] = useState("");
  const [chatLoading, setChatLoading] = useState(false);
  const [chatError, setChatError] = useState<string | null>(null);
  const chatEndRef = useRef<HTMLDivElement | null>(null);

  const svgRef = useRef<SVGSVGElement | null>(null);
  const dragMovedRef = useRef(false);
  const nextNodeNumber = useRef(5);
  const nextEdgeNumber = useRef(1);

  const nodesById = useMemo(
    () => new Map(nodes.map((node) => [node.id, node] as const)),
    [nodes],
  );

  const loops = useMemo(() => detectFeedbackLoops(nodes, edges), [nodes, edges]);

  const edgeLanes = useMemo(() => {
    const grouped = new Map<string, RelationshipEdge[]>();

    for (const edge of edges) {
      const key = `${edge.from}->${edge.to}`;
      const current = grouped.get(key) ?? [];
      current.push(edge);
      grouped.set(key, current);
    }

    const lanes = new Map<string, { index: number; count: number }>();

    grouped.forEach((group) => {
      group.forEach((edge, index) => {
        lanes.set(edge.id, { index, count: group.length });
      });
    });

    return lanes;
  }, [edges]);

  const simChart = useMemo(() => {
    if (simResults.length === 0) return null;
    const allVals = simResults.flatMap((r) => r.values);
    const rawMin = Math.min(...allVals);
    const rawMax = Math.max(...allVals);
    const pad = Math.max((rawMax - rawMin) * 0.08, 0.2);
    const yLo = rawMin - pad;
    const yHi = rawMax + pad;
    const yRange = Math.max(yHi - yLo, 0.001);
    const stepCount = simResults[0].values.length;
    const VW = 1000, VH = 200, ML = 60, MR = 16, MT = 10, MB = 26;
    const IW = VW - ML - MR;
    const IH = VH - MT - MB;
    const xOf = (t: number) => ML + (t / Math.max(stepCount - 1, 1)) * IW;
    const yOf = (v: number) => MT + (1 - (v - yLo) / yRange) * IH;
    const ranking = [...simResults]
      .map((r) => {
        const last = r.values.at(-1)!;
        const pivot = r.values[Math.floor(r.values.length * 0.75)]!;
        const trend: "growing" | "decaying" | "stable" =
          last > pivot * 1.06 ? "growing" : last < pivot * 0.94 ? "decaying" : "stable";
        return { ...r, finalVal: last, trend };
      })
      .sort((a, b) => b.finalVal - a.finalVal);
    return { yLo, yHi, yRange, stepCount, VW, VH, ML, MR, MT, MB, IW, IH, xOf, yOf, ranking };
  }, [simResults]);

  const reinforcementCount = loops.filter((loop) => loop.kind === "Reinforcement").length;
  const equilibriumCount = loops.length - reinforcementCount;

  const getSvgPoint = (clientX: number, clientY: number) => {
    const svg = svgRef.current;

    if (!svg) {
      return null;
    }

    const rect = svg.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) {
      return null;
    }

    const x = ((clientX - rect.left) / rect.width) * CANVAS_WIDTH;
    const y = ((clientY - rect.top) / rect.height) * CANVAS_HEIGHT;

    return {
      x: clamp(x, NODE_RADIUS + 8, CANVAS_WIDTH - NODE_RADIUS - 8),
      y: clamp(y, NODE_RADIUS + 8, CANVAS_HEIGHT - NODE_RADIUS - 8),
    };
  };

  const handleCanvasClick = (event: MouseEvent<SVGSVGElement>) => {
    if (mode !== "factor") {
      return;
    }

    if (dragMovedRef.current) {
      dragMovedRef.current = false;
      return;
    }

    const point = getSvgPoint(event.clientX, event.clientY);

    if (!point) {
      return;
    }

    const nodeNumber = nextNodeNumber.current;
    nextNodeNumber.current += 1;

    setNodes((current) => [
      ...current,
      {
        id: `N${nodeNumber}`,
        label: `Factor ${nodeNumber}`,
        x: point.x,
        y: point.y,
      },
    ]);
  };

  const handleNodeClick = (event: MouseEvent<SVGGElement>, nodeId: string) => {
    event.stopPropagation();

    if (mode !== "relationship") {
      return;
    }

    if (!pendingSourceId) {
      setPendingSourceId(nodeId);
      return;
    }

    const edgeNumber = nextEdgeNumber.current;
    nextEdgeNumber.current += 1;

    const sourceLabel = nodesById.get(pendingSourceId)?.label ?? pendingSourceId;
    const targetLabel = nodesById.get(nodeId)?.label ?? nodeId;
    const cleanLabel = relationshipLabel.trim();

    setEdges((current) => [
      ...current,
      {
        id: `E${edgeNumber}`,
        from: pendingSourceId,
        to: nodeId,
        label: cleanLabel || `${sourceLabel} -> ${targetLabel}`,
        polarity: relationshipPolarity,
      },
    ]);

    setPendingSourceId(null);
    setRelationshipLabel("");
  };

  const handleNodePointerDown = (event: PointerEvent<SVGGElement>, nodeId: string) => {
    if (mode !== "factor") {
      return;
    }

    event.stopPropagation();
    dragMovedRef.current = false;
    setDraggingNodeId(nodeId);

    const svg = svgRef.current;
    if (svg && !svg.hasPointerCapture(event.pointerId)) {
      svg.setPointerCapture(event.pointerId);
    }
  };

  const handleCanvasPointerMove = (event: PointerEvent<SVGSVGElement>) => {
    if (!draggingNodeId || mode !== "factor") {
      return;
    }

    const point = getSvgPoint(event.clientX, event.clientY);

    if (!point) {
      return;
    }

    dragMovedRef.current = true;

    setNodes((current) =>
      current.map((node) =>
        node.id === draggingNodeId ? { ...node, x: point.x, y: point.y } : node,
      ),
    );
  };

  const handleCanvasPointerUp = (event: PointerEvent<SVGSVGElement>) => {
    const svg = svgRef.current;

    if (svg && svg.hasPointerCapture(event.pointerId)) {
      svg.releasePointerCapture(event.pointerId);
    }

    setDraggingNodeId(null);
  };

  const updateNodeLabel = (nodeId: string, nextLabel: string) => {
    setNodes((current) =>
      current.map((node) => (node.id === nodeId ? { ...node, label: nextLabel } : node)),
    );
  };

  const removeNode = (nodeId: string) => {
    setNodes((current) => current.filter((node) => node.id !== nodeId));
    setEdges((current) =>
      current.filter((edge) => edge.from !== nodeId && edge.to !== nodeId),
    );
    setPendingSourceId((current) => (current === nodeId ? null : current));
    setDraggingNodeId((current) => (current === nodeId ? null : current));
  };

  const removeEdge = (edgeId: string) => {
    setEdges((current) => current.filter((edge) => edge.id !== edgeId));
  };

  const updateEdge = (
    edgeId: string,
    patch: Partial<Pick<RelationshipEdge, "label" | "polarity">>,
  ) => {
    setEdges((current) =>
      current.map((edge) => (edge.id === edgeId ? { ...edge, ...patch } : edge)),
    );
  };

  const clearBoard = () => {
    setNodes([]);
    setEdges([]);
    setPendingSourceId(null);
    setDraggingNodeId(null);
    nextNodeNumber.current = 1;
    nextEdgeNumber.current = 1;
    setSimResults([]);
    setGameTheory(null);
    setGameTheoryError(null);
  };

  const fetchGameTheory = async (
    currentNodes: FactorNode[],
    currentEdges: RelationshipEdge[],
    simRes: SimResult[],
  ) => {
    if (currentNodes.length < 2) return;
    setGameTheoryLoading(true);
    setGameTheoryError(null);

    const simulationTrends = simRes.map((r) => {
      const last = r.values.at(-1) ?? 0;
      const pivot = r.values[Math.floor(r.values.length * 0.75)] ?? 0;
      const trend: "growing" | "stable" | "decaying" =
        last > pivot * 1.06 ? "growing" : last < pivot * 0.94 ? "decaying" : "stable";
      return { factor: r.label, trend, finalValue: last };
    });

    try {
      const response = await fetch("/api/gametheory", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          factors: currentNodes.map((n) => n.label),
          relationships: currentEdges.map((e) => ({
            from: currentNodes.find((n) => n.id === e.from)?.label ?? e.from,
            to: currentNodes.find((n) => n.id === e.to)?.label ?? e.to,
            label: e.label,
            polarity: e.polarity,
            weight: e.weight,
          })),
          simulationTrends,
          context: aiContext.trim() || undefined,
        }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error ?? "Game theory analysis failed");
      setGameTheory(data as GameTheoryResult);
    } catch (err) {
      setGameTheoryError(err instanceof Error ? err.message : "Game theory analysis failed.");
    } finally {
      setGameTheoryLoading(false);
    }
  };

  const handleAiGenerate = async () => {
    if (!aiPrompt.trim() || aiLoading) return;

    setAiLoading(true);
    setAiError(null);

    try {
      const isAdding = aiMode === "add" && nodes.length > 0;
      const existingLabels = isAdding ? nodes.map((n) => n.label) : undefined;

      const response = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: aiPrompt,
          context: aiContext.trim() || undefined,
          existingFactors: existingLabels,
        }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.error ?? "Generation failed");
      }

      const { factors, relationships } = data as {
        factors: { label: string }[];
        relationships: {
          from: string;
          to: string;
          label: string;
          polarity: number;
          weight?: number;
          evidence?: string;
        }[];
      };

      if (!Array.isArray(factors) || !Array.isArray(relationships)) {
        throw new Error("Unexpected response format from AI.");
      }

      const centerX = CANVAS_WIDTH / 2;
      const centerY = CANVAS_HEIGHT / 2;

      if (isAdding) {
        // Build a label→id map that includes all existing nodes
        const labelToId = new Map(nodes.map((n) => [n.label, n.id]));

        // Only create nodes whose label doesn't already exist
        const trulyNew = factors.filter((f) => !labelToId.has(f.label));
        const outerRadius = Math.min(CANVAS_WIDTH, CANVAS_HEIGHT) * 0.40;
        let nodeCounter = nextNodeNumber.current;

        const addedNodes: FactorNode[] = trulyNew.map((factor, index) => {
          const angle = (2 * Math.PI * index) / Math.max(trulyNew.length, 1) - Math.PI / 2 + Math.PI / 6;
          const node: FactorNode = {
            id: `N${nodeCounter}`,
            label: factor.label,
            x: Math.round(centerX + outerRadius * Math.cos(angle)),
            y: Math.round(centerY + outerRadius * Math.sin(angle)),
          };
          labelToId.set(factor.label, node.id);
          nodeCounter++;
          return node;
        });

        let edgeCounter = nextEdgeNumber.current;
        const addedEdges: RelationshipEdge[] = relationships
          .filter((rel) => labelToId.has(rel.from) && labelToId.has(rel.to))
          .map((rel) => {
            const edge: RelationshipEdge = {
              id: `E${edgeCounter}`,
              from: labelToId.get(rel.from)!,
              to: labelToId.get(rel.to)!,
              label: rel.label,
              polarity: (rel.polarity === -1 ? -1 : 1) as RelationshipPolarity,
              weight: typeof rel.weight === "number" ? Math.min(1, Math.max(0, rel.weight)) : undefined,
              evidence: rel.evidence ?? undefined,
            };
            edgeCounter++;
            return edge;
          });

        const mergedNodes = [...nodes, ...addedNodes];
        const mergedEdges = [...edges, ...addedEdges];
        setNodes(mergedNodes);
        setEdges(mergedEdges);
        nextNodeNumber.current = nodeCounter;
        nextEdgeNumber.current = edgeCounter;
        const simResAdd = runSimulation(mergedNodes, mergedEdges, simSteps, simNoise);
        setSimResults(simResAdd);
        void fetchGameTheory(mergedNodes, mergedEdges, simResAdd);
      } else {
        // Replace mode: clear and lay out everything fresh in a circle
        const radius = Math.min(CANVAS_WIDTH, CANVAS_HEIGHT) * 0.32;

        const freshNodes: FactorNode[] = factors.map((factor, index) => {
          const angle = (2 * Math.PI * index) / factors.length - Math.PI / 2;
          return {
            id: `N${index + 1}`,
            label: factor.label,
            x: Math.round(centerX + radius * Math.cos(angle)),
            y: Math.round(centerY + radius * Math.sin(angle)),
          };
        });

        const labelToId = new Map(freshNodes.map((n) => [n.label, n.id]));

        const freshEdges: RelationshipEdge[] = relationships
          .filter((rel) => labelToId.has(rel.from) && labelToId.has(rel.to))
          .map((rel, index) => ({
            id: `E${index + 1}`,
            from: labelToId.get(rel.from)!,
            to: labelToId.get(rel.to)!,
            label: rel.label,
            polarity: (rel.polarity === -1 ? -1 : 1) as RelationshipPolarity,
            weight: typeof rel.weight === "number" ? Math.min(1, Math.max(0, rel.weight)) : undefined,
            evidence: rel.evidence ?? undefined,
          }));

        setNodes(freshNodes);
        setEdges(freshEdges);
        setPendingSourceId(null);
        setDraggingNodeId(null);
        nextNodeNumber.current = freshNodes.length + 1;
        nextEdgeNumber.current = freshEdges.length + 1;
        const simResReplace = runSimulation(freshNodes, freshEdges, simSteps, simNoise);
        setSimResults(simResReplace);
        void fetchGameTheory(freshNodes, freshEdges, simResReplace);
      }

      setMode("factor");
    } catch (error) {
      setAiError(error instanceof Error ? error.message : "Something went wrong.");
    } finally {
      setAiLoading(false);
    }
  };

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [chatMessages]);

  const sendChatMessage = async () => {
    const text = chatInput.trim();
    if (!text || chatLoading) return;

    const userMsg: ChatMessage = { role: "user", content: text };
    const newHistory: ChatMessage[] = [...chatMessages, userMsg];
    setChatMessages(newHistory);
    setChatInput("");
    setChatLoading(true);
    setChatError(null);

    const simulationTrends = simResults.map((r) => {
      const last = r.values.at(-1) ?? 0;
      const pivot = r.values[Math.floor(r.values.length * 0.75)] ?? 0;
      const trend: "growing" | "stable" | "decaying" =
        last > pivot * 1.06 ? "growing" : last < pivot * 0.94 ? "decaying" : "stable";
      return { factor: r.label, trend, finalValue: last };
    });

    const loopPayload = loops.map((l) => ({
      kind: l.kind,
      path: l.nodeIds.map((id) => nodesById.get(id)?.label ?? id).join(" → "),
    }));

    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          messages: newHistory,
          factors: nodes.map((n) => n.label),
          relationships: edges.map((e) => ({
            from: nodesById.get(e.from)?.label ?? e.from,
            to: nodesById.get(e.to)?.label ?? e.to,
            label: e.label,
            polarity: e.polarity,
            weight: e.weight,
            evidence: e.evidence,
          })),
          simulationTrends,
          loops: loopPayload,
          gameTheory: gameTheory ?? null,
          context: aiContext.trim() || undefined,
        }),
      });

      if (!response.ok || !response.body) {
        const errData = await response.json().catch(() => ({}));
        throw new Error((errData as { error?: string }).error ?? "Chat request failed");
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let accumulated = "";

      setChatMessages([...newHistory, { role: "assistant", content: "" }]);

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        accumulated += decoder.decode(value, { stream: true });
        setChatMessages([...newHistory, { role: "assistant", content: accumulated }]);
      }
    } catch (err) {
      setChatError(err instanceof Error ? err.message : "Chat failed.");
      setChatMessages(newHistory);
    } finally {
      setChatLoading(false);
    }
  };

  return (
    <div className="min-h-screen px-4 py-6 sm:px-6 lg:px-10">
      <main className="mx-auto flex w-full max-w-[1480px] flex-col gap-5">
        <header className="rounded-3xl border border-[var(--surface-border)] bg-[var(--surface)]/90 px-6 py-5 shadow-[0_12px_35px_rgba(50,73,66,0.09)] backdrop-blur-sm">
          <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
            <div>
              <p className="font-mono text-xs uppercase tracking-[0.26em] text-[var(--muted)]">
                System Dynamics Workspace
              </p>
              <h1 className="mt-2 text-3xl font-semibold tracking-tight text-[#12251a] sm:text-4xl">
                Causal Loop Studio
              </h1>
              <p className="mt-2 max-w-3xl text-sm text-[var(--muted)] sm:text-base">
                Place factors, draw causal relationships, then inspect automatically detected
                reinforcement and equilibrium feedback loops.
              </p>
            </div>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              <div className="rounded-2xl border border-[#d6ccbd] bg-[#fffaf0] px-4 py-3">
                <p className="font-mono text-[11px] uppercase tracking-[0.15em] text-[#6b756f]">
                  Factors
                </p>
                <p className="mt-1 text-xl font-semibold text-[#152a1d]">{nodes.length}</p>
              </div>
              <div className="rounded-2xl border border-[#d6ccbd] bg-[#fffaf0] px-4 py-3">
                <p className="font-mono text-[11px] uppercase tracking-[0.15em] text-[#6b756f]">
                  Relationships
                </p>
                <p className="mt-1 text-xl font-semibold text-[#152a1d]">{edges.length}</p>
              </div>
              <div className="rounded-2xl border border-[#bdd9d5] bg-[#e8f6f4] px-4 py-3">
                <p className="font-mono text-[11px] uppercase tracking-[0.15em] text-[#427269]">
                  Reinforcing
                </p>
                <p className="mt-1 text-xl font-semibold text-[#0c4d47]">{reinforcementCount}</p>
              </div>
              <div className="rounded-2xl border border-[#e8ccb9] bg-[#fae9df] px-4 py-3">
                <p className="font-mono text-[11px] uppercase tracking-[0.15em] text-[#a6491e]">
                  Equilibrium
                </p>
                <p className="mt-1 text-xl font-semibold text-[#8a2f08]">{equilibriumCount}</p>
              </div>
            </div>
          </div>
        </header>

        <section className="rounded-3xl border border-[var(--surface-border)] bg-[var(--surface)]/90 px-5 py-4 shadow-[0_10px_28px_rgba(50,73,66,0.08)] backdrop-blur-sm">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
            <p className="font-mono text-xs uppercase tracking-[0.22em] text-[var(--muted)]">
              AI Generation
            </p>
            <div className="inline-flex rounded-full border border-[#c2d9d4] bg-[#ebf5f3] p-0.5">
              <button
                type="button"
                onClick={() => setAiMode("replace")}
                className={`rounded-full px-3 py-1 text-xs font-medium transition ${
                  aiMode === "replace"
                    ? "bg-[#0f766e] text-white shadow"
                    : "text-[#1a4f4b] hover:bg-white/70"
                }`}
              >
                Replace Board
              </button>
              <button
                type="button"
                onClick={() => setAiMode("add")}
                disabled={nodes.length === 0}
                className={`rounded-full px-3 py-1 text-xs font-medium transition disabled:cursor-not-allowed disabled:opacity-40 ${
                  aiMode === "add"
                    ? "bg-[#0f766e] text-white shadow"
                    : "text-[#1a4f4b] hover:bg-white/70"
                }`}
              >
                Add to Diagram
              </button>
            </div>
          </div>
          <div className="mb-2">
            <textarea
              rows={2}
              value={aiContext}
              onChange={(e) => setAiContext(e.target.value)}
              disabled={aiLoading}
              placeholder="Environment context (optional) — e.g. 'Post-2008 financial crisis in a developing economy with weak regulatory institutions' or '1970s oil-shock era, OPEC cartel dominant, Bretton Woods recently collapsed'"
              className="w-full resize-none rounded-xl border border-[#d4cab9] bg-[#fffef8] px-4 py-2.5 text-xs text-[#4a5e54] outline-none transition placeholder:text-[#a0aa9e] focus:border-[#0f766e] focus:ring-2 focus:ring-[#0f766e]/20 disabled:opacity-60"
            />
            <p className="mt-1 px-1 font-mono text-[9px] uppercase tracking-[0.18em] text-[#a0aa9e]">
              Historical · Political · Technological · Social — ground the system in a real environment
            </p>
          </div>
          <div className="flex flex-col gap-2 sm:flex-row sm:items-center">
            <input
              type="text"
              value={aiPrompt}
              onChange={(e) => setAiPrompt(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && handleAiGenerate()}
              placeholder={
                aiMode === "add"
                  ? "Add to this diagram — e.g. 'now include financial feedback' or 'add environmental factors'"
                  : "Describe a system — e.g. 'population growth feedback loops' or 'supply chain disruption'"
              }
              disabled={aiLoading}
              className="flex-1 rounded-xl border border-[#d4cab9] bg-[#fffdfa] px-4 py-2.5 text-sm text-[#223329] outline-none transition focus:border-[#0f766e] focus:ring-2 focus:ring-[#0f766e]/20 disabled:opacity-60"
            />
            <button
              type="button"
              onClick={handleAiGenerate}
              disabled={aiLoading || !aiPrompt.trim()}
              className="flex items-center gap-2 rounded-xl bg-[#0f766e] px-6 py-2.5 text-sm font-medium text-white transition hover:bg-[#0d6660] disabled:cursor-not-allowed disabled:opacity-50"
            >
              {aiLoading ? (
                <>
                  <svg
                    className="h-4 w-4 animate-spin"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth={2}
                  >
                    <path d="M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4M4.93 19.07l2.83-2.83M16.24 7.76l2.83-2.83" />
                  </svg>
                  Generating…
                </>
              ) : (
                <>
                  <svg
                    className="h-4 w-4"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth={2}
                  >
                    <path d="M12 2L2 7l10 5 10-5-10-5zM2 17l10 5 10-5M2 12l10 5 10-5" />
                  </svg>
                  Generate
                </>
              )}
            </button>
          </div>
          {aiError && (
            <p className="mt-2 rounded-xl border border-[#f5c6b0] bg-[#fef0ea] px-3 py-2 text-sm text-[#9b3210]">
              {aiError}
            </p>
          )}
        </section>

        <section className="grid gap-5 xl:grid-cols-[minmax(0,1fr)_360px]">
          <article className="rounded-3xl border border-[var(--surface-border)] bg-[var(--surface)] p-4 shadow-[0_12px_30px_rgba(54,76,68,0.08)] sm:p-6">
            <div className="mb-4 flex flex-wrap items-center gap-3">
              <div className="inline-flex rounded-full border border-[#c2d9d4] bg-[#ebf5f3] p-1">
                <button
                  type="button"
                  onClick={() => {
                    setMode("factor");
                    setPendingSourceId(null);
                  }}
                  className={`rounded-full px-4 py-2 text-sm font-medium transition ${
                    mode === "factor"
                      ? "bg-[#0f766e] text-white shadow"
                      : "text-[#1a4f4b] hover:bg-white/70"
                  }`}
                >
                  Place Factors
                </button>
                <button
                  type="button"
                  onClick={() => setMode("relationship")}
                  className={`rounded-full px-4 py-2 text-sm font-medium transition ${
                    mode === "relationship"
                      ? "bg-[#c2410c] text-white shadow"
                      : "text-[#7d2f0c] hover:bg-white/70"
                  }`}
                >
                  Connect Relationships
                </button>
              </div>

              {mode === "relationship" ? (
                <div className="flex flex-1 flex-wrap items-center gap-2">
                  <div className="inline-flex rounded-full border border-[#ddcabf] bg-[#fff5ec] p-1">
                    <button
                      type="button"
                      onClick={() => setRelationshipPolarity(1)}
                      className={`rounded-full px-3 py-1 text-xs font-medium ${
                        relationshipPolarity === 1
                          ? "bg-[#0f766e] text-white"
                          : "text-[#205955] hover:bg-white"
                      }`}
                    >
                      Positive (+)
                    </button>
                    <button
                      type="button"
                      onClick={() => setRelationshipPolarity(-1)}
                      className={`rounded-full px-3 py-1 text-xs font-medium ${
                        relationshipPolarity === -1
                          ? "bg-[#c2410c] text-white"
                          : "text-[#8f330c] hover:bg-white"
                      }`}
                    >
                      Negative (-)
                    </button>
                  </div>
                  <input
                    type="text"
                    value={relationshipLabel}
                    onChange={(event) => setRelationshipLabel(event.target.value)}
                    className="min-w-[220px] flex-1 rounded-xl border border-[#d4cab9] bg-[#fffdfa] px-3 py-2 text-sm text-[#223329] outline-none transition focus:border-[#0f766e] focus:ring-2 focus:ring-[#0f766e]/20"
                    placeholder="Relationship label (optional)"
                  />
                </div>
              ) : (
                <p className="text-sm text-[#4d665b]">
                  Click anywhere in the board to add a factor, or drag a factor to reposition it.
                </p>
              )}

              <button
                type="button"
                onClick={clearBoard}
                className="rounded-full border border-[#d9c9b7] bg-[#fff7ef] px-4 py-2 text-sm font-medium text-[#713112] transition hover:bg-[#ffe8d7]"
              >
                Clear Board
              </button>
            </div>

            {mode === "relationship" && (
              <div className="mb-4 flex flex-wrap items-center gap-2 rounded-2xl border border-[#e6d7c9] bg-[#fff8f1] px-4 py-3 text-sm text-[#6a4f3f]">
                <span className="font-medium">
                  {pendingSourceId
                    ? `Source selected: ${nodesById.get(pendingSourceId)?.label ?? pendingSourceId}`
                    : "Select a source node, then select a target node."}
                </span>
                {pendingSourceId && (
                  <button
                    type="button"
                    onClick={() => setPendingSourceId(null)}
                    className="ml-auto rounded-full border border-[#dcc0ac] px-3 py-1 text-xs font-medium text-[#8f330c] transition hover:bg-[#ffe9db]"
                  >
                    Cancel Source
                  </button>
                )}
              </div>
            )}

            <div className="relative overflow-hidden rounded-2xl border border-[#d7cebd] bg-[#fffdf8]">
              <svg
                ref={svgRef}
                viewBox={`0 0 ${CANVAS_WIDTH} ${CANVAS_HEIGHT}`}
                className="block h-auto w-full touch-none"
                onClick={handleCanvasClick}
                onPointerMove={handleCanvasPointerMove}
                onPointerUp={handleCanvasPointerUp}
              >
                <defs>
                  <pattern id="dot-grid" width="28" height="28" patternUnits="userSpaceOnUse">
                    <circle cx="1.8" cy="1.8" r="1.6" fill="#eadfcd" />
                  </pattern>
                  <marker
                    id="arrow-positive"
                    markerWidth="11"
                    markerHeight="11"
                    refX="9"
                    refY="5.5"
                    orient="auto"
                    markerUnits="strokeWidth"
                  >
                    <path d="M0,0 L0,11 L11,5.5 z" fill="#0f766e" />
                  </marker>
                  <marker
                    id="arrow-negative"
                    markerWidth="11"
                    markerHeight="11"
                    refX="9"
                    refY="5.5"
                    orient="auto"
                    markerUnits="strokeWidth"
                  >
                    <path d="M0,0 L0,11 L11,5.5 z" fill="#c2410c" />
                  </marker>
                </defs>

                <rect width={CANVAS_WIDTH} height={CANVAS_HEIGHT} fill="url(#dot-grid)" />

                {edges.map((edge) => {
                  const from = nodesById.get(edge.from);
                  const to = nodesById.get(edge.to);

                  if (!from || !to) {
                    return null;
                  }

                  const lane = edgeLanes.get(edge.id) ?? { index: 0, count: 1 };
                  const stroke = edge.polarity === 1 ? "#0f766e" : "#c2410c";
                  const markerEnd = edge.polarity === 1 ? "url(#arrow-positive)" : "url(#arrow-negative)";

                  let path = "";
                  let labelX = 0;
                  let labelY = 0;

                  if (edge.from === edge.to) {
                    const spread = NODE_RADIUS + 24 + lane.index * 12;
                    const startX = from.x;
                    const startY = from.y - NODE_RADIUS;
                    const endX = from.x + NODE_RADIUS * 0.35;
                    const endY = from.y + NODE_RADIUS * 0.85;

                    path = `M ${startX} ${startY} C ${from.x + spread} ${from.y - spread}, ${from.x + spread} ${from.y + spread}, ${endX} ${endY}`;
                    labelX = from.x + spread + 8;
                    labelY = from.y - 6;
                  } else {
                    const dx = to.x - from.x;
                    const dy = to.y - from.y;
                    const distance = Math.max(Math.hypot(dx, dy), 1);
                    const nx = dx / distance;
                    const ny = dy / distance;
                    const px = -ny;
                    const py = nx;

                    const startX = from.x + nx * NODE_RADIUS;
                    const startY = from.y + ny * NODE_RADIUS;
                    const endX = to.x - nx * NODE_RADIUS;
                    const endY = to.y - ny * NODE_RADIUS;

                    const laneCenter = lane.index - (lane.count - 1) / 2;
                    const baseDirection = edge.from < edge.to ? 1 : -1;
                    const bendDirection = laneCenter === 0 ? baseDirection : Math.sign(laneCenter);
                    const bendAmount = 28 + Math.abs(laneCenter) * 24;

                    const controlX = (startX + endX) / 2 + px * bendAmount * bendDirection;
                    const controlY = (startY + endY) / 2 + py * bendAmount * bendDirection;

                    path = `M ${startX} ${startY} Q ${controlX} ${controlY} ${endX} ${endY}`;
                    labelX = controlX;
                    labelY = controlY - 10;
                  }

                  return (
                    <g key={edge.id}>
                      <path
                        d={path}
                        stroke={stroke}
                        strokeWidth={1.3 + (edge.weight ?? 0.7) * 2.0}
                        fill="none"
                        markerEnd={markerEnd}
                        opacity={0.4 + (edge.weight ?? 0.7) * 0.58}
                      />
                      <text
                        x={labelX}
                        y={labelY}
                        textAnchor="middle"
                        className="fill-[#213529] text-[12px] font-medium"
                      >
                        {edge.label}
                      </text>
                    </g>
                  );
                })}

                {nodes.map((node) => {
                  const isPending = pendingSourceId === node.id;
                  const isDragging = draggingNodeId === node.id;
                  const ringColor = isPending ? "#c2410c" : "#0f766e";

                  return (
                    <g
                      key={node.id}
                      transform={`translate(${node.x}, ${node.y})`}
                      onClick={(event) => handleNodeClick(event, node.id)}
                      onPointerDown={(event) => handleNodePointerDown(event, node.id)}
                      className={mode === "factor" ? "cursor-grab" : "cursor-pointer"}
                    >
                      <circle
                        r={NODE_RADIUS + 7}
                        fill={isPending ? "#fce8df" : "transparent"}
                        stroke={isPending ? "#f4c0a3" : "transparent"}
                        strokeWidth={2}
                      />
                      <circle
                        r={NODE_RADIUS}
                        fill="#fffdfa"
                        stroke={ringColor}
                        strokeWidth={isDragging ? 3.6 : 2.7}
                      />
                      <text
                        textAnchor="middle"
                        dominantBaseline="middle"
                        className="fill-[#153022] text-[12.5px] font-medium"
                      >
                        {node.label}
                      </text>
                    </g>
                  );
                })}
              </svg>
            </div>
          </article>

          <aside className="space-y-4">
            <section className="rounded-3xl border border-[var(--surface-border)] bg-[var(--surface)] p-4 shadow-[0_10px_26px_rgba(53,74,67,0.07)]">
              <h2 className="text-lg font-semibold text-[#183324]">Factors</h2>
              <p className="mt-1 text-sm text-[#5a7065]">
                Rename any factor. Delete to remove connected relationships automatically.
              </p>
              <div className="mt-3 max-h-[240px] space-y-2 overflow-y-auto pr-1">
                {nodes.length === 0 ? (
                  <p className="rounded-xl border border-dashed border-[#d8cebe] bg-[#f9f5ec] px-3 py-2 text-sm text-[#61776c]">
                    No factors yet. Switch to Place Factors mode and click inside the board.
                  </p>
                ) : (
                  nodes.map((node) => (
                    <div
                      key={node.id}
                      className="rounded-2xl border border-[#e1d8c8] bg-[#fffaf2] p-2"
                    >
                      <div className="mb-2 flex items-center justify-between px-1">
                        <span className="font-mono text-xs uppercase tracking-[0.12em] text-[#6a756f]">
                          {node.id}
                        </span>
                        <button
                          type="button"
                          onClick={() => removeNode(node.id)}
                          className="rounded-full border border-[#e3c5b2] px-2.5 py-1 text-xs font-medium text-[#8c300a] transition hover:bg-[#ffe8db]"
                        >
                          Delete
                        </button>
                      </div>
                      <input
                        type="text"
                        value={node.label}
                        onChange={(event) => updateNodeLabel(node.id, event.target.value)}
                        className="w-full rounded-xl border border-[#d8cfbf] bg-white px-3 py-2 text-sm text-[#203528] outline-none transition focus:border-[#0f766e] focus:ring-2 focus:ring-[#0f766e]/20"
                      />
                    </div>
                  ))
                )}
              </div>
            </section>

            <section className="rounded-3xl border border-[var(--surface-border)] bg-[var(--surface)] p-4 shadow-[0_10px_26px_rgba(53,74,67,0.07)]">
              <h2 className="text-lg font-semibold text-[#183324]">Relationships</h2>
              <p className="mt-1 text-sm text-[#5a7065]">
                Positive links increase together. Negative links move in opposite directions.
              </p>
              <div className="mt-3 max-h-[230px] space-y-2 overflow-y-auto pr-1">
                {edges.length === 0 ? (
                  <p className="rounded-xl border border-dashed border-[#d8cebe] bg-[#f9f5ec] px-3 py-2 text-sm text-[#61776c]">
                    No relationships yet. Switch to Connect Relationships mode and click source then
                    target.
                  </p>
                ) : (
                  edges.map((edge) => {
                    const fromName = nodesById.get(edge.from)?.label ?? edge.from;
                    const toName = nodesById.get(edge.to)?.label ?? edge.to;

                    return (
                      <div
                        key={edge.id}
                        className="rounded-2xl border border-[#e1d8c8] bg-[#fffaf2] p-3"
                      >
                        <div className="flex items-center gap-2">
                          <span className="font-mono text-xs text-[#6b756f]">{edge.id}</span>
                          <button
                            type="button"
                            onClick={() => removeEdge(edge.id)}
                            className="ml-auto rounded-full border border-[#e3c5b2] px-2.5 py-1 text-xs font-medium text-[#8c300a] transition hover:bg-[#ffe8db]"
                          >
                            Remove
                          </button>
                        </div>
                        <p className="mt-1.5 text-sm text-[#1b3023]">
                          {fromName}
                          {" → "}
                          {toName}
                        </p>
                        <div className="mt-2 inline-flex rounded-full border border-[#d8d0c4] bg-[#f5f1ea] p-0.5">
                          <button
                            type="button"
                            onClick={() => updateEdge(edge.id, { polarity: 1 })}
                            className={`rounded-full px-2.5 py-0.5 text-[10px] font-medium transition ${
                              edge.polarity === 1
                                ? "bg-[#0f766e] text-white"
                                : "text-[#205955] hover:bg-white/60"
                            }`}
                          >
                            Positive
                          </button>
                          <button
                            type="button"
                            onClick={() => updateEdge(edge.id, { polarity: -1 })}
                            className={`rounded-full px-2.5 py-0.5 text-[10px] font-medium transition ${
                              edge.polarity === -1
                                ? "bg-[#c2410c] text-white"
                                : "text-[#8f330c] hover:bg-white/60"
                            }`}
                          >
                            Negative
                          </button>
                        </div>
                        <input
                          type="text"
                          value={edge.label}
                          onChange={(event) => updateEdge(edge.id, { label: event.target.value })}
                          className="mt-2 w-full rounded-xl border border-[#d8cfbf] bg-white px-3 py-1.5 text-xs text-[#203528] outline-none transition focus:border-[#0f766e] focus:ring-2 focus:ring-[#0f766e]/20"
                        />
                        {edge.weight !== undefined && (
                          <div className="mt-2 flex items-center gap-2">
                            <span className="font-mono text-[10px] text-[#9aaba4]">Confidence</span>
                            <div
                              className="flex-1 overflow-hidden rounded-full bg-[#e8dfd0]"
                              style={{ height: "5px" }}
                            >
                              <div
                                className="h-full rounded-full bg-[#0f766e] transition-all"
                                style={{ width: `${Math.round(edge.weight * 100)}%` }}
                              />
                            </div>
                            <span className="font-mono text-[10px] text-[#5e7268]">
                              {Math.round(edge.weight * 100)}%
                            </span>
                          </div>
                        )}
                        {edge.evidence && (
                          <p className="mt-1 text-[11px] italic leading-snug text-[#7a8a84]">
                            {edge.evidence}
                          </p>
                        )}
                      </div>
                    );
                  })
                )}
              </div>
            </section>

            <section className="rounded-3xl border border-[var(--surface-border)] bg-[var(--surface)] p-4 shadow-[0_10px_26px_rgba(53,74,67,0.07)]">
              <h2 className="text-lg font-semibold text-[#183324]">Loop Detection</h2>
              <p className="mt-1 text-sm text-[#5a7065]">
                Loops are discovered from closed directed paths up to {MAX_LOOP_DEPTH} steps.
              </p>
              <div className="mt-3 max-h-[260px] space-y-2 overflow-y-auto pr-1">
                {loops.length === 0 ? (
                  <p className="rounded-xl border border-dashed border-[#d8cebe] bg-[#f9f5ec] px-3 py-2 text-sm text-[#61776c]">
                    No feedback loops detected yet.
                  </p>
                ) : (
                  loops.map((loop) => {
                    const path = loop.nodeIds
                      .map((nodeId) => nodesById.get(nodeId)?.label ?? nodeId)
                      .join(" -> ");

                    return (
                      <div
                        key={loop.id}
                        className="rounded-2xl border border-[#e1d8c8] bg-[#fffaf2] p-3"
                      >
                        <div className="flex items-center gap-2">
                          <span
                            className={`rounded-full border px-2.5 py-1 text-xs font-medium ${
                              badgeClassByPolarity[loop.polarity]
                            }`}
                          >
                            {loop.kind}
                          </span>
                          <span className="font-mono text-[11px] text-[#5e7268]">
                            {loop.edgeIds.length} links
                          </span>
                        </div>
                        <p className="mt-2 text-sm leading-relaxed text-[#1b3023]">{path}</p>
                      </div>
                    );
                  })
                )}
              </div>
            </section>
          </aside>
        </section>

        {/* ── Stochastic Simulation ─────────────────────────────────────── */}
        <section className="rounded-3xl border border-[var(--surface-border)] bg-[var(--surface)] p-4 shadow-[0_10px_26px_rgba(53,74,67,0.07)] sm:p-6">
          <div className="mb-4 flex flex-wrap items-start justify-between gap-4">
            <div>
              <h2 className="text-lg font-semibold text-[#183324]">Stochastic Simulation</h2>
              <p className="mt-1 text-sm text-[#5a7065]">
                Euler-Maruyama integration of the causal structure over time. Reveals which factors
                grow, stabilise, or decay — and which behaviours will prevail.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-3">
              <div className="flex items-center gap-2">
                <span className="font-mono text-[11px] uppercase tracking-[0.15em] text-[#6b756f]">
                  Noise
                </span>
                <div className="inline-flex rounded-full border border-[#c2d9d4] bg-[#ebf5f3] p-0.5">
                  {(
                    [
                      ["Low", 0.01],
                      ["Med", 0.05],
                      ["High", 0.14],
                    ] as [string, number][]
                  ).map(([label, val]) => (
                    <button
                      key={label}
                      type="button"
                      onClick={() => setSimNoise(val)}
                      className={`rounded-full px-2.5 py-1 text-xs font-medium transition ${
                        simNoise === val
                          ? "bg-[#0f766e] text-white shadow"
                          : "text-[#1a4f4b] hover:bg-white/70"
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>
              <div className="flex items-center gap-2">
                <span className="font-mono text-[11px] uppercase tracking-[0.15em] text-[#6b756f]">
                  Steps
                </span>
                <div className="inline-flex rounded-full border border-[#c2d9d4] bg-[#ebf5f3] p-0.5">
                  {(
                    [
                      ["100", 100],
                      ["250", 250],
                      ["500", 500],
                      ["1k", 1000],
                    ] as [string, number][]
                  ).map(([label, val]) => (
                    <button
                      key={label}
                      type="button"
                      onClick={() => setSimSteps(val)}
                      className={`rounded-full px-2.5 py-1 text-xs font-medium transition ${
                        simSteps === val
                          ? "bg-[#0f766e] text-white shadow"
                          : "text-[#1a4f4b] hover:bg-white/70"
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>
              <button
                type="button"
                onClick={() => setSimResults(runSimulation(nodes, edges, simSteps, simNoise))}
                disabled={nodes.length === 0}
                className="rounded-xl border border-[#c2d9d4] bg-[#ebf5f3] px-4 py-2 text-sm font-medium text-[#0c4d47] transition hover:bg-[#d6eeeb] disabled:cursor-not-allowed disabled:opacity-40"
              >
                Re-run
              </button>
            </div>
          </div>

          {simChart === null ? (
            <p className="rounded-xl border border-dashed border-[#d8cebe] bg-[#f9f5ec] px-4 py-8 text-center text-sm text-[#61776c]">
              Generate a diagram and the simulation runs automatically — or click Re-run to
              re-simulate the current board.
            </p>
          ) : (
            <div>
              <div className="overflow-hidden rounded-2xl border border-[#e2d8c6] bg-[#fffdf8]">
                <svg
                  viewBox={`0 0 ${simChart.VW} ${simChart.VH}`}
                  className="block h-auto w-full"
                >
                  {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
                    const gy = simChart.MT + frac * simChart.IH;
                    const val = simChart.yHi - frac * simChart.yRange;
                    return (
                      <g key={frac}>
                        <line
                          x1={simChart.ML}
                          y1={gy}
                          x2={simChart.ML + simChart.IW}
                          y2={gy}
                          stroke="#e8dfd0"
                          strokeWidth={0.7}
                        />
                        <text
                          x={simChart.ML - 5}
                          y={gy}
                          textAnchor="end"
                          dominantBaseline="middle"
                          fontSize={9}
                          fill="#9aaba4"
                        >
                          {val.toFixed(2)}
                        </text>
                      </g>
                    );
                  })}
                  <line
                    x1={simChart.ML}
                    y1={simChart.MT + simChart.IH}
                    x2={simChart.ML + simChart.IW}
                    y2={simChart.MT + simChart.IH}
                    stroke="#d4c9b6"
                    strokeWidth={1}
                  />
                  <text
                    x={simChart.ML}
                    y={simChart.VH - 5}
                    textAnchor="middle"
                    fontSize={9}
                    fill="#9aaba4"
                  >
                    0
                  </text>
                  <text
                    x={simChart.ML + simChart.IW / 2}
                    y={simChart.VH - 5}
                    textAnchor="middle"
                    fontSize={9}
                    fill="#9aaba4"
                  >
                    t = {Math.floor(simChart.stepCount / 2)}
                  </text>
                  <text
                    x={simChart.ML + simChart.IW}
                    y={simChart.VH - 5}
                    textAnchor="middle"
                    fontSize={9}
                    fill="#9aaba4"
                  >
                    t = {simChart.stepCount - 1}
                  </text>
                  {simResults.map((result) => (
                    <polyline
                      key={result.nodeId}
                      points={result.values
                        .map((v, t) => `${simChart.xOf(t)},${simChart.yOf(v)}`)
                        .join(" ")}
                      fill="none"
                      stroke={result.color}
                      strokeWidth={1.8}
                      strokeLinejoin="round"
                      opacity={0.9}
                    />
                  ))}
                </svg>
              </div>

              <div className="mt-4 flex flex-wrap gap-6">
                <div className="flex-1">
                  <p className="mb-2 font-mono text-[10px] uppercase tracking-[0.18em] text-[#7a8a84]">
                    Factor Trajectories
                  </p>
                  <div className="flex flex-wrap gap-x-5 gap-y-1.5">
                    {simResults.map((result) => (
                      <div key={result.nodeId} className="flex items-center gap-1.5">
                        <div
                          className="h-2.5 w-5 flex-shrink-0 rounded-full"
                          style={{ backgroundColor: result.color }}
                        />
                        <span className="text-xs text-[#1b3023]">{result.label}</span>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="min-w-[240px]">
                  <p className="mb-2 font-mono text-[10px] uppercase tracking-[0.18em] text-[#7a8a84]">
                    Prevailing Behaviours
                  </p>
                  <div className="space-y-1.5">
                    {simChart.ranking.map((r, i) => (
                      <div key={r.nodeId} className="flex items-center gap-2">
                        <span className="w-3 font-mono text-[10px] text-[#9aaba4]">{i + 1}.</span>
                        <div
                          className="h-2 w-2 flex-shrink-0 rounded-full"
                          style={{ backgroundColor: r.color }}
                        />
                        <span className="flex-1 truncate text-xs font-medium text-[#1b3023]">
                          {r.label}
                        </span>
                        <span
                          className={`rounded-full px-1.5 py-0.5 text-[10px] font-medium ${
                            r.trend === "growing"
                              ? "bg-[#d3ece8] text-[#0a4f4a]"
                              : r.trend === "decaying"
                                ? "bg-[#fae4d9] text-[#8a2f08]"
                                : "bg-[#f0ece3] text-[#5e6b65]"
                          }`}
                        >
                          {r.trend}
                        </span>
                        <span className="w-14 text-right font-mono text-[10px] text-[#5e7268]">
                          {r.finalVal.toFixed(3)}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          )}
        </section>

        {/* ── Game Theory Analysis ──────────────────────────────────────── */}
        <section className="rounded-3xl border border-[var(--surface-border)] bg-[var(--surface)] p-4 shadow-[0_10px_26px_rgba(53,74,67,0.07)] sm:p-6">
          <div className="mb-4 flex flex-wrap items-start justify-between gap-4">
            <div>
              <h2 className="text-lg font-semibold text-[#183324]">Game Theory Analysis</h2>
              <p className="mt-1 text-sm text-[#5a7065]">
                Strategic actors, interactions, equilibria, and a behavioral prediction grounded in
                the system structure and simulation trends.
              </p>
            </div>
            {gameTheoryLoading && (
              <div className="flex items-center gap-2 text-sm text-[#5a7065]">
                <svg
                  className="h-4 w-4 animate-spin"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth={2}
                >
                  <path d="M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4M4.93 19.07l2.83-2.83M16.24 7.76l2.83-2.83" />
                </svg>
                Analysing…
              </div>
            )}
          </div>

          {gameTheoryError && (
            <p className="mb-3 rounded-xl border border-[#f5c6b0] bg-[#fef0ea] px-3 py-2 text-sm text-[#9b3210]">
              {gameTheoryError}
            </p>
          )}

          {gameTheory === null && !gameTheoryLoading ? (
            <p className="rounded-xl border border-dashed border-[#d8cebe] bg-[#f9f5ec] px-4 py-8 text-center text-sm text-[#61776c]">
              Generate a diagram and the game theory analysis runs automatically.
            </p>
          ) : (
            gameTheory !== null && (
              <div className="space-y-6">
                {/* Game Classification */}
                <div className="flex flex-wrap items-center gap-3">
                  <span className="font-mono text-[11px] uppercase tracking-[0.18em] text-[#7a8a84]">
                    Game Class
                  </span>
                  <span className="rounded-full border border-[#bdd9d5] bg-[#e8f6f4] px-3 py-1 text-sm font-medium text-[#0c4d47]">
                    {gameTheory.gameClass}
                  </span>
                </div>

                {/* Players */}
                <div>
                  <p className="mb-3 font-mono text-[10px] uppercase tracking-[0.18em] text-[#7a8a84]">
                    Players
                  </p>
                  <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                    {gameTheory.players.map((player) => (
                      <div
                        key={player.id}
                        className="rounded-2xl border border-[#e1d8c8] bg-[#fffaf2] p-3"
                      >
                        <div className="mb-1.5 flex items-center gap-2">
                          <span className="font-mono text-xs text-[#9aaba4]">{player.id}</span>
                          <span className="text-sm font-semibold text-[#183324]">{player.name}</span>
                        </div>
                        <p className="mb-2 text-xs text-[#5a7065]">{player.objective}</p>
                        <div className="mb-2 flex flex-wrap gap-1">
                          {player.factorLabels.map((f) => (
                            <span
                              key={f}
                              className="rounded-full bg-[#e8dfd0] px-2 py-0.5 text-[10px] text-[#5e6b65]"
                            >
                              {f}
                            </span>
                          ))}
                        </div>
                        <div className="space-y-1">
                          {player.strategies.map((s) => (
                            <div key={s} className="flex items-center gap-1.5">
                              <div
                                className={`h-1.5 w-1.5 flex-shrink-0 rounded-full ${
                                  player.dominantStrategy === s ? "bg-[#0f766e]" : "bg-[#c4bfb6]"
                                }`}
                              />
                              <span
                                className={`flex-1 text-[11px] ${
                                  player.dominantStrategy === s
                                    ? "font-medium text-[#0a4f4a]"
                                    : "text-[#61776c]"
                                }`}
                              >
                                {s}
                              </span>
                              {player.dominantStrategy === s && (
                                <span className="rounded-full bg-[#d3ece8] px-1.5 py-0.5 text-[9px] font-medium text-[#0a4f4a]">
                                  dominant
                                </span>
                              )}
                            </div>
                          ))}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Strategic Interactions */}
                <div>
                  <p className="mb-3 font-mono text-[10px] uppercase tracking-[0.18em] text-[#7a8a84]">
                    Strategic Interactions
                  </p>
                  <div className="grid gap-3 sm:grid-cols-2">
                    {gameTheory.interactions.map((interaction) => (
                      <div
                        key={interaction.id}
                        className="rounded-2xl border border-[#e1d8c8] bg-[#fffaf2] p-3"
                      >
                        <div className="mb-2 flex flex-wrap items-center gap-2">
                          <span className="rounded-full border border-[#bdd9d5] bg-[#e8f6f4] px-2 py-0.5 text-xs font-medium text-[#0c4d47]">
                            {interaction.gameType}
                          </span>
                          {interaction.isPareto && (
                            <span className="rounded-full border border-[#d6ccbd] bg-[#f5f0e6] px-2 py-0.5 text-xs font-medium text-[#5e4a1a]">
                              Pareto Optimal
                            </span>
                          )}
                        </div>
                        <p className="mb-1 text-xs font-medium text-[#1b3023]">
                          {interaction.playerNames.join(" · ")}
                        </p>
                        <p className="mb-2 text-xs text-[#5a7065]">{interaction.description}</p>
                        <p className="text-[11px] text-[#1b3023]">
                          <span className="font-mono text-[#9aaba4]">Nash eq: </span>
                          {interaction.nashEquilibrium}
                        </p>
                      </div>
                    ))}
                  </div>
                </div>

                {/* System Equilibria */}
                <div>
                  <p className="mb-3 font-mono text-[10px] uppercase tracking-[0.18em] text-[#7a8a84]">
                    System Equilibria
                  </p>
                  <div className="space-y-2">
                    {gameTheory.equilibria.map((eq) => (
                      <div
                        key={eq.id}
                        className="rounded-2xl border border-[#e1d8c8] bg-[#fffaf2] p-3"
                      >
                        <div className="mb-1.5 flex items-center gap-2">
                          <span className="text-sm font-semibold text-[#183324]">{eq.name}</span>
                          <span
                            className={`ml-auto rounded-full px-2 py-0.5 text-[10px] font-medium ${
                              eq.trend === "stable"
                                ? "bg-[#d3ece8] text-[#0a4f4a]"
                                : eq.trend === "unstable"
                                  ? "bg-[#fae4d9] text-[#8a2f08]"
                                  : "bg-[#f0ece3] text-[#5e6b65]"
                            }`}
                          >
                            {eq.trend}
                          </span>
                        </div>
                        <p className="mb-2 text-xs text-[#5a7065]">{eq.description}</p>
                        <div className="flex items-center gap-2">
                          <span className="font-mono text-[10px] text-[#9aaba4]">Likelihood</span>
                          <div
                            className="flex-1 overflow-hidden rounded-full bg-[#e8dfd0]"
                            style={{ height: "5px" }}
                          >
                            <div
                              className="h-full rounded-full bg-[#0f766e] transition-all"
                              style={{ width: `${Math.round(eq.likelihood * 100)}%` }}
                            />
                          </div>
                          <span className="font-mono text-[10px] text-[#5e7268]">
                            {Math.round(eq.likelihood * 100)}%
                          </span>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Behavioral Prediction */}
                <div className="rounded-2xl border border-[#bdd9d5] bg-[#e8f6f4] px-4 py-4">
                  <p className="mb-2 font-mono text-[10px] uppercase tracking-[0.18em] text-[#427269]">
                    Behavioral Prediction
                  </p>
                  <p className="text-sm leading-relaxed text-[#0c3d39]">{gameTheory.prediction}</p>
                </div>
              </div>
            )
          )}
        </section>

        {/* ── System Chat ───────────────────────────────────────────────── */}
        <section className="rounded-3xl border border-[var(--surface-border)] bg-[var(--surface)] p-4 shadow-[0_10px_26px_rgba(53,74,67,0.07)] sm:p-6">
          <div className="mb-4">
            <h2 className="text-lg font-semibold text-[#183324]">System Chat</h2>
            <p className="mt-1 text-sm text-[#5a7065]">
              Ask anything about the diagram — factors, dynamics, loops, simulation trends, or strategic equilibria. Answers are grounded in the full system context.
            </p>
          </div>

          {/* Message history */}
          <div className="mb-4 max-h-[420px] overflow-y-auto space-y-3 pr-1">
            {chatMessages.length === 0 ? (
              <p className="rounded-xl border border-dashed border-[#d8cebe] bg-[#f9f5ec] px-4 py-8 text-center text-sm text-[#61776c]">
                No messages yet. Ask a question about the system below.
              </p>
            ) : (
              chatMessages.map((msg, i) => (
                <div
                  key={i}
                  className={`flex ${msg.role === "user" ? "justify-end" : "justify-start"}`}
                >
                  <div
                    className={`max-w-[80%] rounded-2xl px-4 py-3 text-sm leading-relaxed ${
                      msg.role === "user"
                        ? "bg-[#0f766e] text-white"
                        : "border border-[#e1d8c8] bg-[#fffaf2] text-[#1b3023]"
                    }`}
                  >
                    {msg.content || (
                      <span className="inline-block h-4 w-4 animate-pulse rounded-full bg-current opacity-40" />
                    )}
                  </div>
                </div>
              ))
            )}
            <div ref={chatEndRef} />
          </div>

          {chatError && (
            <p className="mb-3 rounded-xl border border-[#f5c6b0] bg-[#fef0ea] px-3 py-2 text-sm text-[#9b3210]">
              {chatError}
            </p>
          )}

          {/* Input row */}
          <div className="flex gap-2">
            <input
              type="text"
              value={chatInput}
              onChange={(e) => setChatInput(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && !e.shiftKey && sendChatMessage()}
              disabled={chatLoading}
              placeholder="Ask about the system — e.g. 'Which factor is most critical?' or 'Why is this a Prisoner's Dilemma?'"
              className="flex-1 rounded-xl border border-[#d4cab9] bg-[#fffdfa] px-4 py-2.5 text-sm text-[#223329] outline-none transition focus:border-[#0f766e] focus:ring-2 focus:ring-[#0f766e]/20 disabled:opacity-60"
            />
            <button
              type="button"
              onClick={sendChatMessage}
              disabled={chatLoading || !chatInput.trim()}
              className="flex items-center gap-2 rounded-xl bg-[#0f766e] px-5 py-2.5 text-sm font-medium text-white transition hover:bg-[#0d6660] disabled:cursor-not-allowed disabled:opacity-50"
            >
              {chatLoading ? (
                <svg
                  className="h-4 w-4 animate-spin"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth={2}
                >
                  <path d="M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4M4.93 19.07l2.83-2.83M16.24 7.76l2.83-2.83" />
                </svg>
              ) : (
                <svg
                  className="h-4 w-4"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth={2}
                  strokeLinecap="round"
                  strokeLinejoin="round"
                >
                  <line x1="22" y1="2" x2="11" y2="13" />
                  <polygon points="22 2 15 22 11 13 2 9 22 2" />
                </svg>
              )}
              Send
            </button>
          </div>
        </section>
      </main>
    </div>
  );
}
