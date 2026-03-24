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

// Custom node component
function OperatorNode({ data }: { data: { label: string; category: OpCategory; desc: string; selected?: boolean; disabled?: boolean } }) {
  const cat = OP_CATEGORIES[data.category];
  const disabled = data.disabled;
  return (
    <div
      className={`px-4 py-2.5 rounded-lg border-2 text-center min-w-[140px] transition-all ${
        disabled ? "opacity-35 cursor-default" : "cursor-pointer"
      } ${data.selected ? "ring-2 ring-blue-400 shadow-md" : ""}`}
      style={{
        borderColor: disabled ? "#d1d5db" : cat.color + "60",
        backgroundColor: disabled ? "#f9fafb" : cat.color + "12",
      }}
      title={data.desc}
    >
      <Handle type="target" position={Position.Top} className="!w-2 !h-2 !bg-gray-400" />
      <div className="text-sm font-mono font-bold" style={{ color: disabled ? "#9ca3af" : cat.color }}>{data.label}</div>
      <Handle type="source" position={Position.Bottom} className="!w-2 !h-2 !bg-gray-400" />
    </div>
  );
}

const nodeTypes: NodeTypes = { operator: OperatorNode };

// Auto-layout: topological levels
function autoLayout(nodes: DagNode[], edges: DagEdge[]): Node[] {
  const levels: Record<string, number> = {};
  function getLevel(id: string): number {
    if (levels[id] !== undefined) return levels[id];
    const parents = edges.filter(e => e.target === id).map(e => e.source);
    levels[id] = parents.length === 0 ? 0 : Math.max(...parents.map(getLevel)) + 1;
    return levels[id];
  }
  nodes.forEach(n => getLevel(n.id));

  const maxLevel = Math.max(...Object.values(levels), 0);
  const levelGroups: string[][] = Array.from({ length: maxLevel + 1 }, () => []);
  nodes.forEach(n => levelGroups[levels[n.id]].push(n.id));

  const nodeW = 160, gapX = 40, gapY = 90;
  const maxCols = Math.max(...levelGroups.map(g => g.length));
  const totalW = maxCols * (nodeW + gapX);

  return nodes.map(n => {
    const lvl = levels[n.id];
    const group = levelGroups[lvl];
    const idx = group.indexOf(n.id);
    const groupW = group.length * (nodeW + gapX);
    const offsetX = (totalW - groupW) / 2;

    return {
      id: n.id,
      type: "operator",
      position: { x: offsetX + idx * (nodeW + gapX), y: lvl * gapY },
      data: { label: n.label, category: n.category, desc: n.desc },
    };
  });
}

function toFlowEdges(edges: DagEdge[]): Edge[] {
  return edges.map((e, i) => ({
    id: `e-${i}-${e.source}-${e.target}`,
    source: e.source,
    target: e.target,
    markerEnd: { type: MarkerType.ArrowClosed, width: 12, height: 12, color: "#94a3b8" },
    style: { stroke: "#94a3b8", strokeWidth: 1.5 },
    animated: false,
  }));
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
  const initialNodes = useMemo(() => {
    const laid = autoLayout(dagNodes, dagEdges);
    return laid.map(n => ({ ...n, data: { ...n.data, selected: n.id === selectedNodeId, disabled: disabledNodeIds?.has(n.id) }, draggable: editable }));
  }, [dagNodes, dagEdges, selectedNodeId, disabledNodeIds, editable]);

  const initialEdges = useMemo(() => toFlowEdges(dagEdges), [dagEdges]);

  const [nodes, setNodes, onNodesChangeHandler] = useNodesState(initialNodes);
  const [edges, setEdges, onEdgesChangeHandler] = useEdgesState(initialEdges);

  // Sync when dagNodes/dagEdges change externally + re-fit view
  React.useEffect(() => {
    const laid = autoLayout(dagNodes, dagEdges);
    setNodes(laid.map(n => ({ ...n, data: { ...n.data, selected: n.id === selectedNodeId, disabled: disabledNodeIds?.has(n.id) }, draggable: editable })));
    setEdges(toFlowEdges(dagEdges));
    setTimeout(() => rfInstance.current?.fitView({ padding: 0.05 }), 50);
  }, [dagNodes, dagEdges, selectedNodeId, disabledNodeIds, editable, setNodes, setEdges]);

  const handleConnect: OnConnect = useCallback((params) => {
    if (!editable || !params.source || !params.target) return;
    setEdges((eds: Edge[]) => addEdge({
      ...params,
      markerEnd: { type: MarkerType.ArrowClosed, width: 12, height: 12, color: "#94a3b8" },
      style: { stroke: "#94a3b8", strokeWidth: 1.5 },
    }, eds));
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
