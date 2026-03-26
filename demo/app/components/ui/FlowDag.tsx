"use client";

import React, { useCallback, useMemo, useRef, useEffect } from "react";
import ReactFlow, {
  Background,
  Controls,
  type Node,
  type Edge,
  type OnConnect,
  type NodeTypes,
  type ReactFlowInstance,
  Handle,
  Position,
  useNodesState,
  useEdgesState,
  addEdge,
  MarkerType,
} from "reactflow";
import "reactflow/dist/style.css";
import { OP_CATEGORIES, type OpCategory, type DagNode, type DagEdge } from "@/app/lib/data";

// Custom node component — supports unary (1 target handle) and binary (L/R target handles)
function OperatorNode({ data }: { data: { label: string; category: OpCategory; desc: string; selected?: boolean; disabled?: boolean; isBinary?: boolean } }) {
  const cat = OP_CATEGORIES[data.category];
  const disabled = data.disabled;
  return (
    <div
      className={`px-4 py-2.5 rounded-lg border-2 text-center min-w-[140px] transition-all relative ${
        disabled ? "opacity-35 cursor-default" : "cursor-pointer"
      } ${data.selected ? "ring-2 ring-blue-400 shadow-md" : ""}`}
      style={{
        borderColor: disabled ? "#d1d5db" : cat.color + "60",
        backgroundColor: disabled ? "#f9fafb" : cat.color + "12",
      }}
      title={data.desc}
    >
      {data.isBinary ? (
        <>
          <Handle type="target" position={Position.Top} id="left"
            className="!w-2 !h-2 !bg-gray-400" style={{ left: "35%" }} />
          <Handle type="target" position={Position.Top} id="right"
            className="!w-2 !h-2 !bg-gray-400" style={{ left: "65%" }} />
        </>
      ) : (
        <Handle type="target" position={Position.Top} className="!w-2 !h-2 !bg-gray-400" />
      )}
      {data.isBinary ? (
        <div className="flex justify-between -mt-0.5 mb-0 px-1" style={{ marginLeft: "10%", marginRight: "10%" }}>
          <span className="text-[9px] font-mono text-gray-400">L</span>
          <span className="text-[9px] font-mono text-gray-400">R</span>
        </div>
      ) : null}
      <div className="text-sm font-mono font-bold" style={{ color: disabled ? "#9ca3af" : cat.color }}>{data.label}</div>
      <Handle type="source" position={Position.Bottom} className="!w-2 !h-2 !bg-gray-400" />
    </div>
  );
}

const nodeTypes: NodeTypes = { operator: OperatorNode };

// Auto-layout: topological levels
function autoLayout(nodes: DagNode[], edges: DagEdge[]): Node[] {
  const levels: Record<string, number> = {};
  const visiting = new Set<string>();
  function getLevel(id: string): number {
    if (levels[id] !== undefined) return levels[id];
    if (visiting.has(id)) return 0; // cycle guard
    visiting.add(id);
    const parents = edges.filter(e => e.target === id).map(e => e.source);
    levels[id] = parents.length === 0 ? 0 : Math.max(...parents.map(getLevel)) + 1;
    visiting.delete(id);
    return levels[id];
  }
  nodes.forEach(n => getLevel(n.id));

  const maxLevel = Math.max(...Object.values(levels), 0);
  const levelGroups: string[][] = Array.from({ length: maxLevel + 1 }, () => []);
  nodes.forEach(n => levelGroups[levels[n.id]].push(n.id));

  const nodeW = 160, gapX = 40, gapY = 90;
  const maxCols = Math.max(...levelGroups.map(g => g.length));
  const totalW = maxCols * (nodeW + gapX);

  // Two-pass layout: first assign default positions, then adjust by parent avg x
  const positions: Record<string, number> = {};

  // Pass 1: default centered positions per level
  levelGroups.forEach((group) => {
    const groupW = group.length * (nodeW + gapX);
    const offsetX = (totalW - groupW) / 2;
    group.forEach((id, idx) => {
      positions[id] = offsetX + idx * (nodeW + gapX);
    });
  });

  // Pass 2: for nodes with parents, shift toward parent average x
  for (let lvl = 1; lvl <= maxLevel; lvl++) {
    const group = levelGroups[lvl];
    group.forEach(id => {
      const parents = edges.filter(e => e.target === id).map(e => e.source);
      if (parents.length > 0) {
        const avgParentX = parents.reduce((sum, pid) => sum + (positions[pid] ?? 0), 0) / parents.length;
        // Blend: 70% parent-driven, 30% original
        positions[id] = avgParentX * 0.7 + positions[id] * 0.3;
      }
    });
  }

  return nodes.map(n => ({
    id: n.id,
    type: "operator",
    position: { x: positions[n.id] ?? 0, y: levels[n.id] * gapY },
    data: { label: n.label, category: n.category, desc: n.desc },
  }));
}

function toFlowEdges(edges: DagEdge[], binaryNodeIds: Set<string>): Edge[] {
  // For binary nodes, assign left/right handles based on edge order
  const targetCounts: Record<string, number> = {};
  return edges.map((e, i) => {
    let targetHandle: string | undefined;
    if (binaryNodeIds.has(e.target)) {
      const idx = targetCounts[e.target] || 0;
      targetHandle = idx === 0 ? "left" : "right";
      targetCounts[e.target] = idx + 1;
    }
    return {
      id: `e-${i}-${e.source}-${e.target}`,
      source: e.source,
      target: e.target,
      targetHandle,
      label: e.label || undefined,
      labelStyle: { fontSize: 10, fontFamily: "monospace", fill: "#6b7280" },
      labelBgStyle: { fill: "#fff", fillOpacity: 0.85 },
      labelBgPadding: [4, 2] as [number, number],
      markerEnd: { type: MarkerType.ArrowClosed, width: 12, height: 12, color: "#94a3b8" },
      style: { stroke: "#94a3b8", strokeWidth: 1.5 },
      animated: false,
    };
  });
}

// Binary operators: determined by operator binding definition (2+ inputs)
const BINARY_OP_LABELS = new Set([
  "OpTextNLI", "OpTextPairScore", "OpTextSim",
  "OpImgSim", "OpImgPairScore", "OpTxtImgSim",
  "SemJoin", // competitor single operator (binary)
]);

// Detect binary nodes by label (not edge count)
function detectBinaryNodes(nodes: DagNode[]): Set<string> {
  return new Set(nodes.filter(n => BINARY_OP_LABELS.has(n.label)).map(n => n.id));
}

interface FlowDagProps {
  dagNodes: DagNode[];
  dagEdges: DagEdge[];
  editable?: boolean;
  onNodeClick?: (nodeId: string) => void;
  onNodesChange?: (nodes: DagNode[]) => void;
  onEdgesChange?: (edges: DagEdge[]) => void;
  onConnect?: (source: string, target: string) => void;
  selectedNodeId?: string | null;
  disabledNodeIds?: Set<string>;
  height?: number;
}

export default function FlowDag({
  dagNodes, dagEdges, editable = false, onNodeClick, onConnect: onConnectCb,
  selectedNodeId, disabledNodeIds, height = 300,
}: FlowDagProps) {
  const binaryIds = useMemo(() => detectBinaryNodes(dagNodes), [dagNodes]);

  const initialNodes = useMemo(() => {
    const laid = autoLayout(dagNodes, dagEdges);
    return laid.map(n => ({ ...n, data: { ...n.data, selected: n.id === selectedNodeId, disabled: disabledNodeIds?.has(n.id), isBinary: binaryIds.has(n.id) }, draggable: editable }));
  }, [dagNodes, dagEdges, selectedNodeId, disabledNodeIds, binaryIds, editable]);

  const initialEdges = useMemo(() => toFlowEdges(dagEdges, binaryIds), [dagEdges, binaryIds]);

  const [nodes, setNodes, onNodesChangeHandler] = useNodesState(initialNodes);
  const [edges, setEdges, onEdgesChangeHandler] = useEdgesState(initialEdges);

  // Sync when dagNodes/dagEdges change externally + re-fit view
  React.useEffect(() => {
    const laid = autoLayout(dagNodes, dagEdges);
    setNodes(laid.map(n => ({ ...n, data: { ...n.data, selected: n.id === selectedNodeId, disabled: disabledNodeIds?.has(n.id), isBinary: binaryIds.has(n.id) }, draggable: editable })));
    setEdges(toFlowEdges(dagEdges, binaryIds));
    setTimeout(() => rfInstance.current?.fitView({ padding: 0.05 }), 50);
  }, [dagNodes, dagEdges, selectedNodeId, disabledNodeIds, binaryIds, editable, setNodes, setEdges]);

  const handleConnect: OnConnect = useCallback((params) => {
    if (!editable || !params.source || !params.target) return;
    setEdges((eds: Edge[]) => {
      // Prevent multiple edges to the same target handle
      const targetHandle = params.targetHandle || null;
      const alreadyConnected = eds.some(e =>
        e.target === params.target && (e.targetHandle || null) === targetHandle
      );
      if (alreadyConnected) return eds;
      // For unary nodes (no targetHandle), allow only 1 incoming edge total
      if (!targetHandle) {
        const hasIncoming = eds.some(e => e.target === params.target);
        if (hasIncoming) return eds;
      }
      return addEdge({
        ...params,
        markerEnd: { type: MarkerType.ArrowClosed, width: 12, height: 12, color: "#94a3b8" },
        style: { stroke: "#94a3b8", strokeWidth: 1.5 },
      }, eds);
    });
    onConnectCb?.(params.source, params.target);
  }, [editable, setEdges, onConnectCb]);

  const handleNodeClick = useCallback((_: React.MouseEvent, node: Node) => {
    onNodeClick?.(node.id);
  }, [onNodeClick]);

  // Re-fit on container resize
  const rfInstance = useRef<ReactFlowInstance | null>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!containerRef.current || !rfInstance.current) return;
    const ro = new ResizeObserver(() => {
      rfInstance.current?.fitView({ padding: 0.05 });
    });
    ro.observe(containerRef.current);
    return () => ro.disconnect();
  }, []);

  return (
    <div ref={containerRef} className="rounded-lg border border-gray-200 bg-white" style={{ height }}>
      <ReactFlow
        onInit={(instance: ReactFlowInstance) => { rfInstance.current = instance; }}
        nodes={nodes}
        edges={edges}
        onNodesChange={editable ? onNodesChangeHandler : undefined}
        onEdgesChange={editable ? onEdgesChangeHandler : undefined}
        onConnect={editable ? handleConnect : undefined}
        onNodeClick={handleNodeClick}
        nodeTypes={nodeTypes}
        fitView
        fitViewOptions={{ padding: 0.05 }}
        proOptions={{ hideAttribution: true }}
        nodesDraggable={editable}
        nodesConnectable={editable}
        elementsSelectable={true}
        panOnDrag={true}
        zoomOnScroll={true}
        minZoom={0.5}
        maxZoom={2}
      >
        <Background color="#f1f5f9" gap={20} />
        {editable && <Controls showInteractive={false} />}
      </ReactFlow>
    </div>
  );
}
