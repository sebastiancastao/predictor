"use client";

import { type MouseEvent, type PointerEvent, useMemo, useRef, useState } from "react";

const CANVAS_WIDTH = 1180;
const CANVAS_HEIGHT = 760;
const NODE_RADIUS = 28;
const MAX_LOOP_DEPTH = 6;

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
};

type LoopInsight = {
  id: string;
  nodeIds: string[];
  edgeIds: string[];
  polarity: RelationshipPolarity;
  kind: "Reinforcement" | "Equilibrium";
};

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
  const [aiMode, setAiMode] = useState<"replace" | "add">("replace");
  const [aiLoading, setAiLoading] = useState(false);
  const [aiError, setAiError] = useState<string | null>(null);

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

  const clearBoard = () => {
    setNodes([]);
    setEdges([]);
    setPendingSourceId(null);
    setDraggingNodeId(null);
    nextNodeNumber.current = 1;
    nextEdgeNumber.current = 1;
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
        body: JSON.stringify({ question: aiPrompt, existingFactors: existingLabels }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.error ?? "Generation failed");
      }

      const { factors, relationships } = data as {
        factors: { label: string }[];
        relationships: { from: string; to: string; label: string; polarity: number }[];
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
            };
            edgeCounter++;
            return edge;
          });

        setNodes((current) => [...current, ...addedNodes]);
        setEdges((current) => [...current, ...addedEdges]);
        nextNodeNumber.current = nodeCounter;
        nextEdgeNumber.current = edgeCounter;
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
          }));

        setNodes(freshNodes);
        setEdges(freshEdges);
        setPendingSourceId(null);
        setDraggingNodeId(null);
        nextNodeNumber.current = freshNodes.length + 1;
        nextEdgeNumber.current = freshEdges.length + 1;
      }

      setMode("factor");
    } catch (error) {
      setAiError(error instanceof Error ? error.message : "Something went wrong.");
    } finally {
      setAiLoading(false);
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
                        strokeWidth={2.6}
                        fill="none"
                        markerEnd={markerEnd}
                        opacity={0.93}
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
                          <span
                            className={`rounded-full border px-2 py-0.5 text-xs font-medium ${
                              badgeClassByPolarity[edge.polarity]
                            }`}
                          >
                            {edge.polarity === 1 ? "Positive" : "Negative"}
                          </span>
                          <button
                            type="button"
                            onClick={() => removeEdge(edge.id)}
                            className="ml-auto rounded-full border border-[#e3c5b2] px-2.5 py-1 text-xs font-medium text-[#8c300a] transition hover:bg-[#ffe8db]"
                          >
                            Remove
                          </button>
                        </div>
                        <p className="mt-2 text-sm text-[#1b3023]">
                          {fromName}
                          {" -> "}
                          {toName}
                        </p>
                        <p className="mt-1 text-xs text-[#61776c]">{edge.label}</p>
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
      </main>
    </div>
  );
}
