"use client";

import React, { useState, useEffect, useRef } from "react";
import dynamic from "next/dynamic";
import { motion, AnimatePresence } from "framer-motion";
import { PLANS, OP_CATEGORIES, type PlanDef, type OpCategory, type DagNode, type DagEdge } from "@/app/lib/data";

const FlowDag = dynamic(() => import("@/app/components/ui/FlowDag"), { ssr: false });

const PLAN_ORDER = ["planA", "planB", "planC"];

interface OpInfo { op: string; cat: string; prefix: string; desc: string; bindings: string; outputs: string; opType: string; }

const TEXT_OPS: OpInfo[] = [
  { op: "Split", cat: "structural", prefix: "OpText", desc: "Segments text into ordered units", bindings: "input: string", outputs: "seg_idx, content", opType: "FLAT_MAP" },
  { op: "Outline", cat: "structural", prefix: "OpText", desc: "Extracts hierarchical sections", bindings: "input: string", outputs: "sec_idx, level, title, content", opType: "FLAT_MAP" },
  { op: "Table", cat: "structural", prefix: "OpText", desc: "Extracts embedded tables into rows", bindings: "input: string", outputs: "tab_idx, row_idx, col_name, cell_text", opType: "FLAT_MAP" },
  { op: "NER", cat: "attributive", prefix: "OpText", desc: "Identifies and classifies entity spans", bindings: "input: string", outputs: "entity_type, mention_text, score", opType: "FLAT_MAP" },
  { op: "Cls", cat: "attributive", prefix: "OpText", desc: "Classifies text into predefined labels", bindings: "input: string", outputs: "label, score", opType: "MAP" },
  { op: "Senti", cat: "attributive", prefix: "OpText", desc: "Identifies sentiment polarity", bindings: "input: string", outputs: "polarity, score", opType: "MAP" },
  { op: "QA", cat: "attributive", prefix: "OpText", desc: "Extracts answer with confidence", bindings: "input: string", outputs: "answer, evidence_text, score", opType: "MAP" },
  { op: "Keyphrase", cat: "attributive", prefix: "OpText", desc: "Extracts key phrases", bindings: "input: string", outputs: "keyphrase, score", opType: "FLAT_MAP" },
  { op: "Tox", cat: "attributive", prefix: "OpText", desc: "Detects toxicity", bindings: "input: string", outputs: "is_toxic, top_label, score", opType: "MAP" },
  { op: "Lang", cat: "attributive", prefix: "OpText", desc: "Identifies language (ISO 639-1)", bindings: "input: string", outputs: "language_code, score", opType: "MAP" },
  { op: "Claim", cat: "attributive", prefix: "OpText", desc: "Extracts and verifies claims", bindings: "input: string", outputs: "claim_text, verdict, evidence_text, score", opType: "FLAT_MAP" },
  { op: "Rel", cat: "associative", prefix: "OpText", desc: "Extracts (subject, predicate, object) triples", bindings: "input: string", outputs: "subject, predicate, object, score", opType: "FLAT_MAP" },
  { op: "Event", cat: "associative", prefix: "OpText", desc: "Extracts event role-argument bindings", bindings: "input: string", outputs: "event_type, role, argument, score", opType: "FLAT_MAP" },
  { op: "NLI", cat: "associative", prefix: "OpText", desc: "Determines inference relation between two texts", bindings: "left: string, right: string", outputs: "label, score", opType: "MAP" },
  { op: "Coref", cat: "associative", prefix: "OpText", desc: "Groups coreferent mentions into clusters", bindings: "input: string", outputs: "cluster_idx, mention_text", opType: "FLAT_MAP" },
  { op: "PairScore", cat: "associative", prefix: "OpText", desc: "Scores query-document relevance", bindings: "left: string, right: string", outputs: "score", opType: "MAP" },
  { op: "Sim", cat: "associative", prefix: "OpText", desc: "Symmetric sentence similarity", bindings: "left: string, right: string", outputs: "score", opType: "MAP" },
  { op: "Relevance", cat: "associative", prefix: "OpText", desc: "Binary relevance judgment", bindings: "input: string", outputs: "relevant, score", opType: "MAP" },
  { op: "Sum", cat: "generative", prefix: "OpText", desc: "Condenses text into summary", bindings: "input: string", outputs: "summary", opType: "MAP" },
  { op: "Trans", cat: "generative", prefix: "OpText", desc: "Translates to target language", bindings: "input: string", outputs: "translation", opType: "MAP" },
  { op: "Rew", cat: "generative", prefix: "OpText", desc: "Paraphrases or modifies text style", bindings: "input: string", outputs: "content", opType: "MAP" },
  { op: "Embed", cat: "latent", prefix: "OpText", desc: "Encodes text into vector", bindings: "input: string", outputs: "vector", opType: "MAP" },
];

const IMG_OPS: OpInfo[] = [
  { op: "Region", cat: "structural", prefix: "OpImg", desc: "Segments image into indexed regions", bindings: "image: image", outputs: "region_idx, bbox, mask", opType: "FLAT_MAP" },
  { op: "OCR", cat: "structural", prefix: "OpImg", desc: "Extracts text from image", bindings: "image: image", outputs: "bbox, text, score", opType: "FLAT_MAP" },
  { op: "Cls", cat: "attributive", prefix: "OpImg", desc: "Classifies image into categories", bindings: "image: image", outputs: "label, score", opType: "MAP" },
  { op: "Obj", cat: "attributive", prefix: "OpImg", desc: "Detects objects with bounding boxes", bindings: "image: image", outputs: "bbox, label, score", opType: "FLAT_MAP" },
  { op: "Keypt", cat: "attributive", prefix: "OpImg", desc: "Identifies semantic keypoints", bindings: "image: image", outputs: "kpt_idx, point, label", opType: "FLAT_MAP" },
  { op: "VQA", cat: "attributive", prefix: "OpImg", desc: "Answers questions about the image", bindings: "image: image", outputs: "answer, score", opType: "MAP" },
  { op: "Depth", cat: "attributive", prefix: "OpImg", desc: "Estimates monocular depth map", bindings: "input: image", outputs: "depth_map, min_depth, max_depth", opType: "MAP" },
  { op: "Face", cat: "attributive", prefix: "OpImg", desc: "Recognizes facial expression", bindings: "input: image", outputs: "emotion, score", opType: "MAP" },
  { op: "SceneRel", cat: "associative", prefix: "OpImg", desc: "Extracts visual relationship triples", bindings: "image: image", outputs: "subject, predicate, object, score", opType: "FLAT_MAP" },
  { op: "PairScore", cat: "associative", prefix: "OpImg", desc: "Scores visual similarity of image pair", bindings: "image_left: image, image_right: image", outputs: "score", opType: "MAP" },
  { op: "Sim", cat: "associative", prefix: "OpImg", desc: "Symmetric image-pair similarity", bindings: "left: image, right: image", outputs: "score", opType: "MAP" },
  { op: "Cap", cat: "generative", prefix: "OpImg", desc: "Generates image caption", bindings: "image: image", outputs: "caption", opType: "MAP" },
  { op: "Edit", cat: "generative", prefix: "OpImg", desc: "Edits image given instruction", bindings: "image: image", outputs: "image", opType: "MAP" },
  { op: "Embed", cat: "latent", prefix: "OpImg", desc: "Encodes image into vector", bindings: "image: image", outputs: "vector", opType: "MAP" },
];

/* DagGraph removed — now using FlowDag (React Flow) */

export default function D2Plans({ onNext }: { onNext?: () => void }) {
  const [selectedPlan, setSelectedPlan] = useState("planA");
  const [selectedOp, setSelectedOp] = useState<OpInfo | null>(null);
  const [selectedDagNode, setSelectedDagNode] = useState<string | null>(null);
  const [revealedCount, setRevealedCount] = useState(0);
  const [generating, setGenerating] = useState(false);
  const [showAddMenu, setShowAddMenu] = useState(false);

  // Manual plan builder state
  const [buildingManually, setBuildingManually] = useState(false);
  const [customNodes, setCustomNodes] = useState<DagNode[]>([]);
  const [customEdges, setCustomEdges] = useState<DagEdge[]>([]);
  const [customPlanCount, setCustomPlanCount] = useState(0);
  const [editingNodeId, setEditingNodeId] = useState<string | null>(null);
  const [nodeBindings, setNodeBindings] = useState<Record<string, Record<string, string>>>({}); // nodeId → { slot → column }

  // Custom plans stored here
  const [customPlans, setCustomPlans] = useState<Record<string, PlanDef>>({});
  const [refining, setRefining] = useState<string | null>(null);
  const [highlightedCatalogOp, setHighlightedCatalogOp] = useState<string | null>(null);
  const allPlanIds = [...PLAN_ORDER.slice(0, revealedCount), ...Object.keys(customPlans)];

  const addPlanLLM = () => {
    if (revealedCount >= PLAN_ORDER.length || generating) return;
    setShowAddMenu(false);
    setGenerating(true);
    const nextPlanId = PLAN_ORDER[revealedCount];
    setTimeout(() => {
      setRevealedCount(c => c + 1);
      setSelectedPlan(nextPlanId);
      setGenerating(false);
    }, 800);
  };

  const startManualBuild = () => {
    setShowAddMenu(false);
    setBuildingManually(true);
    setCustomNodes([]);
    setCustomEdges([]);
    setEditingNodeId(null);
  };

  const addNodeFromCatalog = (info: OpInfo) => {
    if (!buildingManually) return;
    const id = `custom_${info.prefix}${info.op}_${Date.now()}`;
    const catMap: Record<string, OpCategory> = {
      structural: "structural", attributive: "attributive", associative: "associative",
      generative: "generative", latent: "latent",
    };
    setCustomNodes(prev => [...prev, {
      id, label: `${info.prefix}${info.op}`,
      category: catMap[info.cat] || "attributive",
      desc: info.desc,
    }]);
  };

  const handleManualNodeClick = (nodeId: string) => {
    if (!buildingManually) return;
    setEditingNodeId(editingNodeId === nodeId ? null : nodeId);
  };

  const handleManualConnect = (source: string, target: string) => {
    // Prevent duplicate edges
    if (customEdges.some(e => e.source === source && e.target === target)) return;
    setCustomEdges(prev => [...prev, { source, target }]);
  };

  const removeCustomNode = (nodeId: string) => {
    setCustomNodes(prev => prev.filter(n => n.id !== nodeId));
    setCustomEdges(prev => prev.filter(e => e.source !== nodeId && e.target !== nodeId));
  };

  const finishManualBuild = () => {
    const planId = `custom_${customPlanCount}`;
    const plan: PlanDef = {
      id: planId,
      name: `Custom ${customPlanCount + 1}`,
      subtitle: "User-defined plan",
      description: "Manually constructed operator DAG.",
      qualityBadge: "?", costBadge: "?", latencyBadge: "?",
      nodes: customNodes,
      edges: customEdges,
    };
    setCustomPlans(prev => ({ ...prev, [planId]: plan }));
    setCustomPlanCount(c => c + 1);
    setSelectedPlan(planId);
    setBuildingManually(false);
  };

  const refinePlan = (planId: string) => {
    if (refining) return;
    setRefining(planId);
    setTimeout(() => {
      if (customPlans[planId]) {
        setCustomPlans(prev => {
          const updated = { ...prev };
          delete updated[planId];
          return updated;
        });
        setRevealedCount(c => Math.max(c, 1));
        setSelectedPlan("planA");
        // Show changelog popup
        setRefineLog([
          "+ Added SCAN(desc), SCAN(images) input nodes",
          "~ Replaced OpTextSim → OpImgSim (cross-modal similarity)",
          "+ Added σ sim≥λ threshold filter",
          "~ Fixed bindings: left=text_vector, right=image_vector",
        ]);
      }
      setRefining(null);
    }, 1500);
  };

  const [compareMode, setCompareMode] = useState(false);
  const plan = PLANS[selectedPlan] || customPlans[selectedPlan];

  // Refine changelog popup
  const [refineLog, setRefineLog] = useState<string[] | null>(null);

  // ─── Auto-play: triggered when user clicks "Build manually" ─────────────
  // Simulates building a wrong plan with node additions + binding edits
  const autoPlayTimers = useRef<ReturnType<typeof setTimeout>[]>([]);
  const autoPlayRan = useRef(false);
  useEffect(() => {
    if (!buildingManually || autoPlayRan.current) return;
    autoPlayRan.current = true;

    const node1: DagNode = { id: "w_txt_embed", label: "OpTextEmbed", category: "latent",      desc: "Embed description into vector" };
    const node2: DagNode = { id: "w_img_embed", label: "OpImgEmbed",  category: "latent",      desc: "Embed image into vector" };
    const node3: DagNode = { id: "w_txt_sim",   label: "OpTextSim",   category: "associative", desc: "Text-to-text similarity" };

    const timers = autoPlayTimers.current;
    const t = (ms: number, fn: () => void) => { timers.push(setTimeout(fn, ms)); };

    // 1. Add nodes one by one with catalog highlight
    t(400, () => setHighlightedCatalogOp("OpTextEmbed"));
    t(700, () => { setCustomNodes(prev => [...prev, node1]); setHighlightedCatalogOp(null); });

    t(1100, () => setHighlightedCatalogOp("OpImgEmbed"));
    t(1400, () => { setCustomNodes(prev => [...prev, node2]); setHighlightedCatalogOp(null); });

    t(1800, () => setHighlightedCatalogOp("OpTextSim"));
    t(2100, () => { setCustomNodes(prev => [...prev, node3]); setHighlightedCatalogOp(null); });

    // 2. Connect edges
    t(2600, () => setCustomEdges(prev => [...prev, { source: "w_txt_embed", target: "w_txt_sim" }]));
    t(3000, () => setCustomEdges(prev => [...prev, { source: "w_img_embed", target: "w_txt_sim" }]));

    // 3. Click OpTextEmbed → show binding panel, set binding
    t(3600, () => setEditingNodeId("w_txt_embed"));
    t(4100, () => setNodeBindings(prev => ({ ...prev, "w_txt_embed": { input: "productDescriptors" } })));

    // 4. Click OpImgEmbed → show binding panel, set binding
    t(4700, () => setEditingNodeId("w_img_embed"));
    t(5200, () => setNodeBindings(prev => ({ ...prev, "w_img_embed": { image: "images" } })));

    // 5. Click OpTextSim → show binding panel, set bindings (wrong: text sim on embeddings)
    t(5800, () => setEditingNodeId("w_txt_sim"));
    t(6300, () => setNodeBindings(prev => ({ ...prev, "w_txt_sim": { left: "vector" } })));
    t(6800, () => setNodeBindings(prev => ({ ...prev, "w_txt_sim": { left: "vector", right: "vector" } })));

    // 6. Close editor — user will click Save Plan manually
    t(7400, () => setEditingNodeId(null));

    return () => { timers.forEach(clearTimeout); timers.length = 0; };
  }, [buildingManually]);

  return (
    <div className="flex flex-col items-center h-full px-6 overflow-y-auto">
      <div className="max-w-7xl w-full space-y-3 py-3">
        <div className="flex items-center justify-between">
          <h1 className="text-5xl font-bold tracking-tight text-gray-900">Logical Plans</h1>
          {allPlanIds.length > 1 && (
            <button onClick={() => setCompareMode(!compareMode)}
              className={`px-3 py-1 text-sm rounded-md border transition-all ${compareMode ? "border-[#0071e3]/50 bg-[#0071e3]/10 text-[#0071e3] font-medium" : "border-gray-300 text-gray-500 hover:text-gray-700"}`}>
              {compareMode ? "← Single View" : "Compare All"}
            </button>
          )}
        </div>

        {compareMode ? (
          /* Compare All view — 3 columns side by side */
          <div className="grid grid-cols-3 gap-3">
            {allPlanIds.map((planId) => {
              const p = PLANS[planId] || customPlans[planId];
              if (!p) return null;
              return (
                <div key={planId} className="rounded-xl border border-gray-200 bg-gray-50/50 p-3 flex flex-col">
                  <div className="mb-1">
                    <div className="text-base font-semibold text-gray-800">{p.name}</div>
                    <div className="text-sm text-gray-500">{p.subtitle}</div>
                  </div>
                  <div className="flex-1">
                    <FlowDag dagNodes={p.nodes} dagEdges={p.edges} height={340} />
                  </div>
                </div>
              );
            })}
          </div>
        ) : (

        <div className="flex gap-4">
          {/* Left: Operator Catalog (vertical) */}
          <motion.div className="w-64 flex-shrink-0 rounded-xl border border-gray-200 bg-gray-50/80 p-4 space-y-3"
            initial={{ opacity: 0, x: -20 }} animate={{ opacity: 1, x: 0 }} transition={{ delay: 0.1 }}>
            <div className="text-xs uppercase tracking-wider text-gray-500 font-medium">Operator Catalog</div>
            {/* Legend */}
            <div className="flex flex-wrap gap-x-3 gap-y-1">
              {Object.entries(OP_CATEGORIES).filter(([k]) => k !== "filter").map(([key, cat]) => (
                <div key={key} className="flex items-center gap-1">
                  <div className="w-2 h-2 rounded-sm" style={{ backgroundColor: cat.color }} />
                  <span className="text-xs text-gray-500">{cat.label}</span>
                </div>
              ))}
            </div>
            {/* Text + Image ops */}
            {[{ label: "Text", count: TEXT_OPS.length, ops: TEXT_OPS },
              { label: "Image", count: IMG_OPS.length, ops: IMG_OPS }].map(group => (
              <div key={group.label}>
                <div className="text-xs font-medium text-gray-400 uppercase mb-1">{group.label} ({group.count})</div>
                <div className="flex flex-wrap gap-1">
                  {group.ops.map(info => {
                    const c = OP_CATEGORIES[info.cat as OpCategory];
                    const fullName = info.prefix + info.op;
                    const used = plan?.nodes.some(n => n.label === fullName) ?? false;
                    const isAutoHighlight = highlightedCatalogOp === fullName;
                    return (
                      <button key={info.prefix + info.op} onClick={() => {
                          if (buildingManually) { addNodeFromCatalog(info); }
                          else { setSelectedOp(selectedOp?.op === info.op && selectedOp?.prefix === info.prefix ? null : info); }
                        }}
                        className={`text-xs font-mono px-2 py-1 rounded border cursor-pointer transition-all hover:shadow-sm ${buildingManually ? "hover:ring-2 hover:ring-orange-300" : ""} ${used ? "ring-2 ring-offset-1 font-bold" : ""} ${selectedOp?.op === info.op && selectedOp?.prefix === info.prefix ? "ring-2 ring-gray-400" : ""} ${isAutoHighlight ? "ring-2 ring-orange-400 scale-110 shadow-md" : ""}`}
                        style={{ borderColor: c.color + "30", backgroundColor: isAutoHighlight ? c.color + "20" : c.color + "08", color: c.color }}>
                        {info.op}
                      </button>
                    );
                  })}
                </div>
              </div>
            ))}
            {/* Operator detail */}
            <AnimatePresence>
              {selectedOp && (
                <motion.div className="rounded-lg border border-gray-200 bg-white p-2 space-y-1"
                  initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-mono font-bold" style={{ color: OP_CATEGORIES[selectedOp.cat as OpCategory].color }}>
                      {selectedOp.prefix}{selectedOp.op}
                    </span>
                    <button onClick={() => setSelectedOp(null)} className="text-gray-400 hover:text-gray-600 text-xs">×</button>
                  </div>
                  <div className="text-xs text-gray-600">{selectedOp.desc}</div>
                  <div className="text-xs">
                    <span className="text-gray-400">In: </span><span className="font-mono text-gray-600">{selectedOp.bindings}</span>
                  </div>
                  <div className="text-xs">
                    <span className="text-gray-400">Out: </span><span className="font-mono text-gray-600">{selectedOp.outputs}</span>
                  </div>
                </motion.div>
              )}
            </AnimatePresence>
          </motion.div>

          {/* Center+Right: Plan tabs + DAG */}
          <div className="flex-1 space-y-3">
            {/* Plan tabs (horizontal) + Add button */}
            {allPlanIds.length > 0 && <div className="flex gap-2">
              {allPlanIds.map((planId, i) => {
                const p = PLANS[planId] || customPlans[planId];
                if (!p) return null;
                const active = selectedPlan === planId;
                const letter = i < 26 ? String.fromCharCode(65 + i) : `${i + 1}`;
                return (
                  <motion.button key={planId} onClick={() => { if (!buildingManually) setSelectedPlan(planId); }}
                    className={`flex-1 text-left p-2.5 rounded-lg border transition-all ${
                      active ? "border-[#0071e3]/50 bg-[#0071e3]/[0.06]" : "border-gray-200 bg-gray-50/80 hover:border-gray-300"
                    }`}
                    initial={{ opacity: 0, y: -10 }} animate={{ opacity: 1, y: 0 }}
                    transition={{ type: "spring" as const, stiffness: 300, damping: 25 }}>
                    <div className="flex items-center gap-2">
                      <span className="w-6 h-6 rounded-full bg-gray-100 border border-gray-200 flex items-center justify-center text-xs font-bold text-gray-500">{letter}</span>
                      <div>
                        <span className={`text-base font-semibold ${active ? "text-[#0071e3]" : "text-gray-700"}`}>{p.name}</span>
                        <div className="text-sm text-gray-500">{p.subtitle}</div>
                      </div>
                    </div>
                  </motion.button>
                );
              })}

              {/* Generating spinner */}
              {generating && (
                <div className="flex-1 p-2.5 rounded-lg border-2 border-dashed border-gray-200 bg-gray-50/30 flex items-center justify-center gap-2">
                  <div className="w-4 h-4 rounded-full border-2 border-gray-200 border-t-gray-400 animate-spin" />
                  <span className="text-sm text-gray-400">Generating...</span>
                </div>
              )}

              {/* Building manually */}
              {buildingManually && (
                <div className="flex-1 p-2.5 rounded-lg border-2 border-orange-300 bg-orange-50/30 flex items-center justify-center">
                  <span className="text-sm text-orange-500 font-medium">Building...</span>
                </div>
              )}

              {/* + Add Plan button with dropdown */}
              {!generating && !buildingManually && (
                <div className="relative">
                  <button onClick={() => setShowAddMenu(!showAddMenu)}
                    className="h-full px-4 rounded-lg border-2 border-dashed border-gray-300 flex flex-col items-center justify-center gap-0.5 hover:border-gray-400 hover:bg-gray-50 transition-all">
                    <span className="text-lg text-gray-400">+</span>
                    <span className="text-xs text-gray-400">Add Plan</span>
                  </button>
                  {showAddMenu && (
                    <div className="absolute top-full mt-1 right-0 bg-white rounded-lg border border-gray-200 shadow-lg z-10 w-44 py-1">
                      {revealedCount < PLAN_ORDER.length && (
                        <button onClick={addPlanLLM}
                          className="w-full text-left px-3 py-2 text-sm hover:bg-gray-50 flex items-center gap-2">
                          <span>🤖</span> Generate by LLM
                        </button>
                      )}
                      <button onClick={startManualBuild}
                        className="w-full text-left px-3 py-2 text-sm hover:bg-gray-50 flex items-center gap-2">
                        <span>✏️</span> Build manually
                      </button>
                    </div>
                  )}
                </div>
              )}
            </div>}

            {/* DAG + Node detail side by side */}
            {buildingManually ? (
              /* Manual build mode — React Flow with drag-to-connect */
              <div className="rounded-xl border-2 border-orange-200 bg-orange-50/20 p-4 space-y-3">
                <div className="flex items-center justify-between">
                  <div>
                    <span className="text-sm font-semibold text-orange-600">Manual Plan Builder</span>
                    <span className="text-xs text-gray-500 ml-2">
                      Drag between node handles to connect. Click a node to edit bindings.
                    </span>
                  </div>
                  <div className="flex gap-2">
                    <button onClick={() => setBuildingManually(false)}
                      className="px-3 py-1 text-xs rounded-md border border-gray-300 text-gray-500 hover:text-gray-700">Cancel</button>
                    <button onClick={finishManualBuild} disabled={customNodes.length === 0}
                      className="px-3 py-1 text-xs rounded-md bg-orange-500 text-white hover:bg-orange-600 disabled:opacity-40">Save Plan</button>
                  </div>
                </div>
                {customNodes.length === 0 ? (
                  <div className="text-center py-8 text-sm text-gray-400">Click operators in the catalog on the left to add nodes</div>
                ) : (
                  <div className="flex gap-3">
                    {/* DAG — React Flow editable */}
                    <div className="flex-1">
                      <FlowDag
                        dagNodes={customNodes}
                        dagEdges={customEdges}
                        editable={true}
                        onNodeClick={handleManualNodeClick}
                        onConnect={handleManualConnect}
                        selectedNodeId={editingNodeId}
                        height={380}
                      />
                      {/* Node chips with delete */}
                      <div className="flex flex-wrap gap-1 mt-2">
                        {customNodes.map(n => {
                          const cat = OP_CATEGORIES[n.category as OpCategory];
                          const isEditing = editingNodeId === n.id;
                          return (
                            <span key={n.id} className={`text-xs font-mono px-2 py-0.5 rounded border flex items-center gap-1 cursor-pointer ${isEditing ? "ring-2 ring-orange-400" : ""}`}
                              style={{ borderColor: cat.color + "40", color: cat.color, backgroundColor: cat.color + "08" }}
                              onClick={() => setEditingNodeId(isEditing ? null : n.id)}>
                              {n.label}
                              <button onClick={(e) => { e.stopPropagation(); removeCustomNode(n.id); }} className="hover:text-red-500" title="Delete">×</button>
                            </span>
                          );
                        })}
                      </div>
                    </div>

                    {/* Right: Binding editor */}
                    {editingNodeId && (() => {
                      const node = customNodes.find(n => n.id === editingNodeId);
                      if (!node) return null;
                      const allOps = [...TEXT_OPS, ...IMG_OPS];
                      const opInfo = allOps.find(o => node.label === o.prefix + o.op);
                      const incomingEdges = customEdges.filter(e => e.target === editingNodeId);
                      const sourceNodes = incomingEdges.map(e => customNodes.find(n => n.id === e.source)).filter(Boolean);
                      const bindings = nodeBindings[editingNodeId] || {};

                      // Upstream outputs + dataset columns as available binding sources
                      const upstreamCols: string[] = [];
                      sourceNodes.forEach(src => {
                        if (!src) return;
                        const srcOp = allOps.find(o => src.label === o.prefix + o.op);
                        if (srcOp) srcOp.outputs.split(", ").forEach(c => upstreamCols.push(c.trim()));
                      });
                      // Add dataset columns for root nodes
                      const datasetCols = ["productDescriptors", "brandName", "articleType", "baseColour", "price", "images", "filename"];
                      const allCols = Array.from(new Set([...upstreamCols, ...datasetCols]));

                      return (
                        <motion.div className="w-56 rounded-lg border border-orange-200 bg-white p-3 space-y-2"
                          initial={{ opacity: 0, x: 10 }} animate={{ opacity: 1, x: 0 }} key={editingNodeId}>
                          <div className="flex items-center justify-between">
                            <span className="text-sm font-mono font-bold text-orange-600">{node.label}</span>
                            <button onClick={() => setEditingNodeId(null)} className="text-gray-400 hover:text-gray-600 text-xs">×</button>
                          </div>
                          {opInfo && (
                            <>
                              <div className="text-xs text-gray-500">{opInfo.desc}</div>
                              <div>
                                <div className="text-xs text-gray-400 font-medium mb-1">Input Bindings</div>
                                {opInfo.bindings.split(", ").map(slot => {
                                  const slotName = slot.split(":")[0].trim();
                                  const val = bindings[slotName] || "";
                                  return (
                                    <div key={slotName} className="flex items-center gap-1 mb-1">
                                      <span className="text-xs font-mono text-gray-600 w-14">{slotName}:</span>
                                      <select value={val}
                                        onChange={e => setNodeBindings(prev => ({
                                          ...prev, [editingNodeId]: { ...prev[editingNodeId], [slotName]: e.target.value }
                                        }))}
                                        className={`flex-1 px-1 py-0.5 rounded border text-xs outline-none bg-white transition-colors ${val ? "border-orange-300 bg-orange-50/50" : "border-gray-200"}`}>
                                        <option value="">-- select --</option>
                                        {allCols.map(c => <option key={c} value={c}>{c}</option>)}
                                      </select>
                                    </div>
                                  );
                                })}
                              </div>
                              <div>
                                <div className="text-xs text-gray-400 font-medium mb-0.5">Outputs</div>
                                <div className="text-xs font-mono text-gray-500">{opInfo.outputs}</div>
                              </div>
                            </>
                          )}
                          {!opInfo && <div className="text-xs text-gray-400 italic">No binding info available</div>}
                          <div className="text-xs text-gray-400">
                            Sources: {sourceNodes.map(s => s?.label).join(", ") || "dataset"}
                          </div>
                        </motion.div>
                      );
                    })()}
                  </div>
                )}
              </div>
            ) : allPlanIds.length === 0 ? (
              <div className="rounded-xl border-2 border-dashed border-gray-300 bg-gray-50/30 p-8 flex flex-col items-center justify-center h-48 relative">
                <div className="text-base text-gray-400 mb-4">No logical plans yet</div>
                <div className="flex gap-3">
                  {revealedCount < PLAN_ORDER.length && (
                    <button onClick={addPlanLLM}
                      className="px-5 py-2.5 rounded-lg bg-[#0071e3] text-white text-sm font-medium hover:bg-[#0077ed] transition-colors flex items-center gap-2">
                      Generate by LLM
                    </button>
                  )}
                  <button onClick={startManualBuild}
                    className="px-5 py-2.5 rounded-lg border border-gray-300 text-gray-600 text-sm font-medium hover:border-gray-400 hover:bg-gray-50 transition-colors flex items-center gap-2">
                    Build manually
                  </button>
                </div>
              </div>
            ) : (
              <AnimatePresence mode="wait">
                <motion.div key={selectedPlan}
                  initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}
                  transition={{ duration: 0.2 }}>
                  <div className="text-sm text-gray-600 mb-2">{plan.description}</div>
                  <div className="flex gap-3">
                    {/* DAG — React Flow read-only */}
                    <div className={`${selectedDagNode ? "flex-1" : "w-full"} transition-all`}>
                      <FlowDag
                        dagNodes={plan.nodes}
                        dagEdges={plan.edges}
                        onNodeClick={(id) => setSelectedDagNode(selectedDagNode === id ? null : id)}
                        selectedNodeId={selectedDagNode}
                        height={380}
                      />
                      {/* Refine button */}
                      <div className="flex items-center gap-2 mt-2">
                        <button onClick={() => refinePlan(selectedPlan)}
                          disabled={refining !== null}
                          className={`px-3 py-1.5 text-xs rounded-md border transition-all flex items-center gap-1.5 ${
                            refining === selectedPlan
                              ? "border-purple-300 bg-purple-50 text-purple-500"
                              : "border-gray-300 text-gray-500 hover:border-purple-300 hover:text-purple-600 hover:bg-purple-50/50"
                          } disabled:opacity-50`}>
                          {refining === selectedPlan ? (
                            <>
                              <span className="w-3 h-3 rounded-full border-2 border-purple-300 border-t-purple-500 animate-spin" />
                              Refining...
                            </>
                          ) : (
                            <>Refine with LLM</>
                          )}
                        </button>
                      </div>
                    </div>

                    {/* Node detail (right side) */}
                    <AnimatePresence>
                      {selectedDagNode && (() => {
                        const node = plan.nodes.find(n => n.id === selectedDagNode);
                        if (!node) return null;
                        const allOps = [...TEXT_OPS, ...IMG_OPS];
                        const opInfo = allOps.find(o => o.prefix + o.op === node.label);
                        const cat = OP_CATEGORIES[node.category as OpCategory];
                        return (
                          <motion.div className="w-56 flex-shrink-0 rounded-xl border p-4 space-y-2"
                            style={{ borderColor: cat.color + "30", backgroundColor: cat.color + "04" }}
                            initial={{ opacity: 0, x: 20, width: 0 }} animate={{ opacity: 1, x: 0, width: 224 }} exit={{ opacity: 0, x: 20, width: 0 }}>
                            <div className="flex items-center justify-between">
                              <span className="text-base font-mono font-bold" style={{ color: cat.color }}>{node.label}</span>
                              <button onClick={() => setSelectedDagNode(null)} className="text-gray-400 hover:text-gray-600">×</button>
                            </div>
                            <div className="text-sm text-gray-600">{node.desc}</div>
                            {opInfo ? (
                              <div className="space-y-2 text-sm">
                                <div>
                                  <div className="text-gray-400 font-medium text-xs mb-0.5">Bindings</div>
                                  <div className="font-mono text-gray-700 bg-white rounded px-2 py-1.5 border border-gray-100 text-xs">{opInfo.bindings}</div>
                                </div>
                                <div>
                                  <div className="text-gray-400 font-medium text-xs mb-0.5">Outputs</div>
                                  <div className="font-mono text-gray-700 bg-white rounded px-2 py-1.5 border border-gray-100 text-xs">{opInfo.outputs}</div>
                                </div>
                                <div className="text-xs text-gray-400">{opInfo.opType}</div>
                              </div>
                            ) : (
                              <div className="text-sm text-gray-400 italic">Task-agnostic operator</div>
                            )}
                          </motion.div>
                        );
                      })()}
                    </AnimatePresence>
                  </div>
                </motion.div>
              </AnimatePresence>
            )}
          </div>
        </div>

        )}

        <div className="flex justify-center">
          <motion.button onClick={onNext}
            className="px-6 py-2 rounded-xl bg-[#0071e3] text-white text-sm font-medium hover:bg-[#0077ed] transition-colors"
            whileHover={{ scale: 1.03 }} whileTap={{ scale: 0.97 }}
            initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.5 }}>
            Compile to Physical Plans →
          </motion.button>
        </div>
      </div>

      {/* Refine changelog popup */}
      <AnimatePresence>
        {refineLog && (
          <motion.div className="fixed inset-0 z-50 flex items-center justify-center bg-black/20"
            initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
            onClick={() => setRefineLog(null)}>
            <motion.div className="bg-white rounded-xl border border-gray-200 shadow-xl p-5 max-w-md w-full mx-4"
              initial={{ scale: 0.9, opacity: 0 }} animate={{ scale: 1, opacity: 1 }} exit={{ scale: 0.9, opacity: 0 }}
              onClick={e => e.stopPropagation()}>
              <div className="flex items-center justify-between mb-3">
                <span className="text-sm font-semibold text-gray-800">Refinement Changes</span>
                <button onClick={() => setRefineLog(null)} className="text-gray-400 hover:text-gray-600 text-lg leading-none">&times;</button>
              </div>
              <div className="space-y-1.5">
                {refineLog.map((line, i) => {
                  const isAdd = line.startsWith("+");
                  const isChange = line.startsWith("~");
                  return (
                    <div key={i} className={`text-sm font-mono px-2 py-1 rounded ${
                      isAdd ? "bg-green-50 text-green-700" : isChange ? "bg-amber-50 text-amber-700" : "bg-red-50 text-red-700"
                    }`}>
                      {line}
                    </div>
                  );
                })}
              </div>
              <button onClick={() => setRefineLog(null)}
                className="mt-4 w-full py-2 rounded-lg bg-[#0071e3] text-white text-sm font-medium hover:bg-[#0077ed] transition-colors">
                OK
              </button>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
