"use client";

import React, { useState, useEffect, useRef } from "react";
import dynamic from "next/dynamic";
import { motion, AnimatePresence } from "framer-motion";
import { PLANS, OP_CATEGORIES, setActivePlans, type PlanDef, type OpCategory, type DagNode, type DagEdge } from "@/app/lib/data";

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

const REL_OPS: OpInfo[] = [
  { op: "SCAN", cat: "filter", prefix: "", desc: "Reads a table from the dataset", bindings: "table: relation", outputs: "row", opType: "SOURCE" },
  { op: "Const", cat: "filter", prefix: "", desc: "Emits a constant string value (e.g., label list, question template)", bindings: "—", outputs: "value", opType: "SOURCE" },
  { op: "σ", cat: "filter", prefix: "", desc: "Filters rows by a predicate (selection)", bindings: "input: relation", outputs: "row", opType: "MAP" },
  { op: "π", cat: "filter", prefix: "", desc: "Projects specific columns", bindings: "input: relation", outputs: "row", opType: "MAP" },
  { op: "⋈", cat: "filter", prefix: "", desc: "Joins two relations on a condition", bindings: "left: relation, right: relation", outputs: "row", opType: "MAP" },
  { op: "γ", cat: "filter", prefix: "", desc: "Groups and aggregates rows", bindings: "input: relation", outputs: "group, agg", opType: "MAP" },
  { op: "τ", cat: "filter", prefix: "", desc: "Sorts rows by a key (order by)", bindings: "input: relation", outputs: "row", opType: "MAP" },
  { op: "δ", cat: "filter", prefix: "", desc: "Removes duplicate rows (distinct)", bindings: "input: relation", outputs: "row", opType: "MAP" },
  { op: "TopK", cat: "filter", prefix: "", desc: "Selects top-K rows by score", bindings: "input: relation", outputs: "row, rank", opType: "MAP" },
];

/* DagGraph removed — now using FlowDag (React Flow) */

export default function D2Plans({ onNext }: { onNext?: () => void }) {
  const [selectedPlan, setSelectedPlan] = useState("planA");
  const [selectedOp, setSelectedOp] = useState<OpInfo | null>(null);
  const [catalogExpanded, setCatalogExpanded] = useState(true);
  const [catalogFilter, setCatalogFilter] = useState("");
  const [catalogCatFilter, setCatalogCatFilter] = useState<string | null>(null); // category filter
  const [catalogArityFilter, setCatalogArityFilter] = useState<"all" | "unary" | "binary">("all");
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

  // Sync to shared store so Physical/Optimize pages can read it
  useEffect(() => {
    setActivePlans(allPlanIds, customPlans);
  }, [allPlanIds.join(","), customPlans]);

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

  const [competitorCount, setCompetitorCount] = useState(0);

  const addCompetitor = () => {
    setShowAddMenu(false);
    const planId = `competitor_${competitorCount}`;
    const plan: PlanDef = {
      id: planId,
      name: `Baseline ${competitorCount + 1}`,
      subtitle: "Single Operator",
      description: "No decomposition — applies a single SemJoin operator.",
      qualityBadge: "0.92", costBadge: "$0.12", latencyBadge: "6.0s",
      nodes: [
        { id: "comp_scan_desc", label: "SCAN(desc)",    category: "filter",      desc: "Read product descriptions" },
        { id: "comp_scan_img",  label: "SCAN(images)",   category: "filter",      desc: "Read product images" },
        { id: "comp_join",      label: "SemJoin",        category: "associative", desc: "Single LLM call per pair — no decomposition" },
      ],
      edges: [
        { source: "comp_scan_desc", target: "comp_join", label: "desc" },
        { source: "comp_scan_img",  target: "comp_join", label: "image" },
      ],
    };
    setCustomPlans(prev => ({ ...prev, [planId]: plan }));
    setCompetitorCount(c => c + 1);
    setSelectedPlan(planId);
  };

  const [pendingScan, setPendingScan] = useState(false);
  const [pendingConst, setPendingConst] = useState(false);
  const [constValue, setConstValue] = useState("");
  const TABLES = ["StyleDetails", "ImageMapping"];

  const addNodeFromCatalog = (info: OpInfo) => {
    if (!buildingManually) return;
    if (info.op === "SCAN") { setPendingScan(true); return; }
    if (info.op === "Const") { setPendingConst(true); setConstValue(""); return; }
    const id = `custom_${info.prefix}${info.op}_${Date.now()}`;
    const catMap: Record<string, OpCategory> = {
      structural: "structural", attributive: "attributive", associative: "associative",
      generative: "generative", latent: "latent", filter: "filter",
    };
    setCustomNodes(prev => [...prev, {
      id, label: `${info.prefix}${info.op}`,
      category: catMap[info.cat] || "attributive",
      desc: info.desc,
    }]);
  };

  const addScanNode = (table: string) => {
    const id = `custom_SCAN_${table}_${Date.now()}`;
    setCustomNodes(prev => [...prev, {
      id, label: `SCAN(${table})`,
      category: "filter" as OpCategory,
      desc: `Read ${table} table`,
    }]);
    setPendingScan(false);
  };

  const addConstNode = () => {
    if (!constValue.trim()) return;
    const short = constValue.length > 15 ? constValue.slice(0, 15) + "..." : constValue;
    const id = `custom_Const_${Date.now()}`;
    setCustomNodes(prev => [...prev, {
      id, label: `"${short}"`,
      category: "filter" as OpCategory,
      desc: `Constant: ${constValue}`,
    }]);
    setPendingConst(false);
  };

  const handleManualNodeClick = (nodeId: string) => {
    if (!buildingManually) return;
    setEditingNodeId(editingNodeId === nodeId ? null : nodeId);
  };

  // Pending connection: waiting for user to pick a column
  const [pendingConnect, setPendingConnect] = useState<{ source: string; target: string } | null>(null);
  const pendingConnectRef = useRef(pendingConnect);
  pendingConnectRef.current = pendingConnect;
  const [autoHighlightCol, setAutoHighlightCol] = useState<string | null>(null);

  const handleManualConnect = (source: string, target: string) => {
    if (customEdges.some(e => e.source === source && e.target === target)) return;
    const srcNode = customNodes.find(n => n.id === source);
    const allOps = [...TEXT_OPS, ...IMG_OPS, ...REL_OPS];
    const srcOp = srcNode ? allOps.find(o => srcNode.label === o.prefix + o.op) : null;
    const srcOutputs = srcOp ? srcOp.outputs.split(", ").map(s => s.trim()) : [];
    const datasetCols = ["productDescriptors", "brandName", "articleType", "baseColour", "images", "filename"];
    const availableCols = srcOutputs.length > 0 ? srcOutputs : datasetCols;

    if (availableCols.length <= 1) {
      setCustomEdges(prev => [...prev, { source, target, label: availableCols[0] || undefined }]);
    } else {
      setPendingConnect({ source, target });
    }
  };

  const finishConnect = (col: string) => {
    const pc = pendingConnectRef.current;
    if (!pc) return;
    setCustomEdges(prev => [...prev, { source: pc.source, target: pc.target, label: col }]);
    setPendingConnect(null);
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
      description: "Manually constructed operator DAG. May have issues — try Refine with LLM to fix.",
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
          "+ Added SCAN(desc), SCAN(images) as input sources",
          "+ Added σ sim≥λ threshold filter at output",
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
  // Simulates building a wrong plan: adds nodes, connects with column labels
  const autoPlayTimers = useRef<ReturnType<typeof setTimeout>[]>([]);
  const autoPlayRan = useRef(false);
  useEffect(() => {
    if (!buildingManually || autoPlayRan.current) return;
    autoPlayRan.current = true;

    // Wrong plan: correct operators but missing SCAN inputs and σ threshold
    const node1: DagNode = { id: "w_sum",       label: "OpTextSum",   category: "generative",  desc: "Summarize HTML description" };
    const node2: DagNode = { id: "w_txt_embed", label: "OpTextEmbed", category: "latent",      desc: "Embed summary into vector" };
    const node3: DagNode = { id: "w_img_embed", label: "OpImgEmbed",  category: "latent",      desc: "Embed image into vector" };
    const node4: DagNode = { id: "w_sim",       label: "OpImgSim",    category: "associative", desc: "Cross-modal similarity in CLIP space" };

    const timers = autoPlayTimers.current;
    const t = (ms: number, fn: () => void) => { timers.push(setTimeout(fn, ms)); };

    // 1. Add nodes one by one with catalog highlight
    t(400, () => setHighlightedCatalogOp("OpTextSum"));
    t(700, () => { setCustomNodes(prev => [...prev, node1]); setHighlightedCatalogOp(null); });

    t(1100, () => setHighlightedCatalogOp("OpTextEmbed"));
    t(1400, () => { setCustomNodes(prev => [...prev, node2]); setHighlightedCatalogOp(null); });

    t(1800, () => setHighlightedCatalogOp("OpImgEmbed"));
    t(2100, () => { setCustomNodes(prev => [...prev, node3]); setHighlightedCatalogOp(null); });

    t(2500, () => setHighlightedCatalogOp("OpImgSim"));
    t(2800, () => { setCustomNodes(prev => [...prev, node4]); setHighlightedCatalogOp(null); });

    // 2. Connect edges
    t(3400, () => setPendingConnect({ source: "w_sum", target: "w_txt_embed" }));
    t(3700, () => setAutoHighlightCol("summary"));
    t(4000, () => { finishConnect("summary"); setAutoHighlightCol(null); });

    t(4400, () => setPendingConnect({ source: "w_txt_embed", target: "w_sim" }));
    t(4700, () => setAutoHighlightCol("vector"));
    t(5000, () => { finishConnect("vector"); setAutoHighlightCol(null); });

    t(5400, () => setPendingConnect({ source: "w_img_embed", target: "w_sim" }));
    t(5700, () => setAutoHighlightCol("vector"));
    t(6000, () => { finishConnect("vector"); setAutoHighlightCol(null); });

    // Auto-play stops here — user clicks Save Plan, Refine, Generate manually

    return () => { timers.forEach(clearTimeout); timers.length = 0; };
  }, [buildingManually]);

  return (
    <div className="flex flex-col items-center h-full px-6 overflow-y-auto">
      <div className="max-w-7xl w-full space-y-3 py-3">
        <div className="relative">
          <h1 className="text-4xl font-bold tracking-tight text-gray-900 text-center">Logical Plans</h1>
          {allPlanIds.length > 1 && (
            <button onClick={() => setCompareMode(!compareMode)}
              className={`absolute right-0 top-1/2 -translate-y-1/2 px-3 py-1 text-sm rounded-md border transition-all ${compareMode ? "border-[#0071e3]/50 bg-[#0071e3]/10 text-[#0071e3] font-medium" : "border-gray-300 text-gray-500 hover:text-gray-700"}`}>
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
          <motion.div className={`${catalogExpanded ? "flex-1 max-w-[48%]" : "w-76"} flex-shrink-0 rounded-xl border border-gray-200 bg-gray-50/80 p-4 space-y-3 transition-all overflow-y-auto`} style={{ maxHeight: "calc(100vh - 180px)" }}
            initial={{ opacity: 0, x: -20 }} animate={{ opacity: 1, x: 0 }} transition={{ delay: 0.1 }}>
            <div className="flex items-center justify-between">
              <span className="text-sm uppercase tracking-wider text-gray-700 font-semibold">Operator Catalog</span>
              <button onClick={() => setCatalogExpanded(!catalogExpanded)}
                className="text-xs text-gray-400 hover:text-gray-600 transition-colors">
                {catalogExpanded ? "▼ Collapse" : "▶ Expand"}
              </button>
            </div>
            {/* Filters: category + arity */}
            <div className="space-y-1.5">
              <div className="flex flex-wrap gap-1 items-center">
                <span className="text-xs text-gray-400 font-medium mr-0.5">Category:</span>
                <button onClick={() => setCatalogCatFilter(null)}
                  className={`text-xs px-2 py-0.5 rounded-full border transition-all ${catalogCatFilter === null ? "bg-gray-700 text-white border-gray-700" : "border-gray-200 text-gray-500 hover:border-gray-300"}`}>
                  All
                </button>
                {Object.entries(OP_CATEGORIES).filter(([k]) => k !== "filter").map(([key, cat]) => (
                  <button key={key} onClick={() => setCatalogCatFilter(catalogCatFilter === key ? null : key)}
                    className={`text-xs px-2 py-0.5 rounded-full border transition-all flex items-center gap-1 ${catalogCatFilter === key ? "font-bold text-white" : "text-gray-600 hover:border-gray-300"}`}
                    style={{
                      borderColor: catalogCatFilter === key ? cat.color : undefined,
                      backgroundColor: catalogCatFilter === key ? cat.color : undefined,
                    }}>
                    <div className="w-1.5 h-1.5 rounded-full" style={{ backgroundColor: catalogCatFilter === key ? "white" : cat.color }} />
                    {cat.label}
                  </button>
                ))}
              </div>
              <div className="flex gap-1 items-center">
                <span className="text-xs text-gray-400 font-medium mr-0.5">Arity:</span>
                {(["all", "unary", "binary"] as const).map(a => (
                  <button key={a} onClick={() => setCatalogArityFilter(a)}
                    className={`text-xs px-2 py-0.5 rounded-full border transition-all ${catalogArityFilter === a
                      ? a === "binary" ? "bg-orange-100 text-orange-600 border-orange-200 font-bold"
                        : a === "unary" ? "bg-emerald-50 text-emerald-600 border-emerald-200 font-bold"
                        : "bg-gray-700 text-white border-gray-700"
                      : "border-gray-200 text-gray-500 hover:border-gray-300"}`}>
                    {a === "all" ? "All" : a === "unary" ? "Unary" : "Binary"}
                  </button>
                ))}
              </div>
            </div>
            {/* Text + Image ops */}
            {[{ label: "Relational", count: REL_OPS.length, ops: REL_OPS },
              { label: "Text", count: TEXT_OPS.length, ops: TEXT_OPS },
              { label: "Image", count: IMG_OPS.length, ops: IMG_OPS }].map(group => (
              <div key={group.label}>
                {(() => {
                  const q = catalogFilter.toLowerCase();
                  const filtered = group.ops.filter(info => {
                    // Text search
                    if (q) {
                      const full = (info.prefix + info.op).toLowerCase();
                      if (!full.includes(q) && !info.desc.toLowerCase().includes(q) && !info.cat.includes(q)) return false;
                    }
                    // Category filter
                    if (catalogCatFilter && info.cat !== catalogCatFilter) return false;
                    // Arity filter
                    if (catalogArityFilter !== "all") {
                      const isBin = info.bindings.split(", ").length >= 2;
                      if (catalogArityFilter === "binary" && !isBin) return false;
                      if (catalogArityFilter === "unary" && isBin) return false;
                    }
                    return true;
                  });
                  return (<>
                <div className="text-sm font-semibold text-gray-600 uppercase mb-2 mt-1 border-b border-gray-200 pb-1">{group.label} ({filtered.length})</div>
                {catalogExpanded ? (
                  /* Expanded: 2-col grid with type notation */
                  <div className="grid grid-cols-2 gap-1">
                    {filtered.map(info => {
                      const c = OP_CATEGORIES[info.cat as OpCategory];
                      const fullName = info.prefix + info.op;
                      const used = plan?.nodes.some(n => n.label === fullName) ?? false;
                      const inputs = info.bindings.split(", ").map(s => s.split(":")[0].trim());
                      const outputs = info.outputs.split(", ").map(s => s.trim());
                      const isBinary = inputs.length >= 2;
                      const isFlatMap = info.opType === "FLAT_MAP";
                      const notation = isBinary
                        ? `R[${inputs[0]}] × S[${inputs[1]}] → T[..., ${outputs.slice(0, 2).join(", ")}]`
                        : `R[${inputs[0]}] ${isFlatMap ? "→*" : "→"} R[..., ${outputs.slice(0, 2).join(", ")}]`;
                      return (
                        <button key={fullName} onClick={() => {
                            if (buildingManually) addNodeFromCatalog(info);
                            else setSelectedOp(selectedOp?.op === info.op && selectedOp?.prefix === info.prefix ? null : info);
                          }}
                          className={`w-full text-left px-2.5 py-2 rounded-lg border-l-[3px] border transition-all hover:shadow-sm ${used ? "ring-1 ring-offset-1 font-bold" : ""} ${selectedOp?.op === info.op && selectedOp?.prefix === info.prefix ? "ring-1 ring-gray-400 bg-white" : ""}`}
                          style={{ borderLeftColor: c.color, borderColor: c.color + "20", backgroundColor: c.color + "06" }}>
                          <div className="flex items-center gap-1.5">
                            <span className="text-sm font-mono font-bold" style={{ color: c.color }}>{info.op}</span>
                            <span className={`text-[10px] px-1.5 py-0.5 rounded-full font-bold ${isBinary ? "bg-orange-100 text-orange-600 border border-orange-200" : "bg-emerald-50 text-emerald-600 border border-emerald-200"}`}>
                              {isBinary ? "Binary" : "Unary"}
                            </span>
                          </div>
                          <div className="text-xs text-gray-500 mt-0.5 truncate">{info.desc}</div>
                          <div className="text-xs font-mono text-purple-500 mt-0.5">{notation}</div>
                        </button>
                      );
                    })}
                  </div>
                ) : (
                  /* Collapsed: compact pills with tooltip */
                  <div className="flex flex-wrap gap-1">
                    {filtered.map(info => {
                      const c = OP_CATEGORIES[info.cat as OpCategory];
                      const fullName = info.prefix + info.op;
                      const used = plan?.nodes.some(n => n.label === fullName) ?? false;
                      const isAutoHighlight = highlightedCatalogOp === fullName;
                      const inputs = info.bindings.split(", ");
                      const isBinary = inputs.length >= 2;
                      return (
                        <button key={fullName}
                          onClick={() => {
                            if (buildingManually) addNodeFromCatalog(info);
                            else setSelectedOp(selectedOp?.op === info.op && selectedOp?.prefix === info.prefix ? null : info);
                          }}
                          title={`${fullName} — ${info.desc}\n${isBinary ? "Binary" : "Unary"} ${info.opType}\nIn: ${info.bindings}\nOut: ${info.outputs}`}
                          className={`text-xs font-mono px-2 py-1 rounded border cursor-pointer transition-all hover:shadow-sm ${buildingManually ? "hover:ring-2 hover:ring-orange-300" : ""} ${used ? "ring-2 ring-offset-1 font-bold" : ""} ${selectedOp?.op === info.op && selectedOp?.prefix === info.prefix ? "ring-2 ring-gray-400" : ""} ${isAutoHighlight ? "ring-2 ring-orange-400 scale-110 shadow-md" : ""}`}
                          style={{ borderColor: c.color + "30", backgroundColor: isAutoHighlight ? c.color + "20" : c.color + "08", color: c.color }}>
                          {info.op}{isBinary ? "×" : ""}
                        </button>
                      );
                    })}
                  </div>
                )}
                </>); })()}
              </div>
            ))}
            {/* Selected op detail (collapsed mode only) */}
            {!catalogExpanded && (
              <AnimatePresence>
                {selectedOp && (() => {
                  const inputs = selectedOp.bindings.split(", ").map(s => s.split(":")[0].trim());
                  const outputs = selectedOp.outputs.split(", ").map(s => s.trim());
                  const isBinary = inputs.length >= 2;
                  const isFlatMap = selectedOp.opType === "FLAT_MAP";
                  const notation = isBinary
                    ? `R[${inputs[0]}] × S[${inputs[1]}] → T[${[...inputs, ...outputs].join(", ")}]`
                    : `R[${inputs[0]}] ${isFlatMap ? "→*" : "→"} R[${[...inputs, ...outputs].join(", ")}]`;
                  return (
                    <motion.div className="rounded-lg border border-gray-200 bg-white p-2 space-y-1"
                      initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-mono font-bold" style={{ color: OP_CATEGORIES[selectedOp.cat as OpCategory].color }}>
                          {selectedOp.prefix}{selectedOp.op}
                        </span>
                        <span className={`text-[10px] px-1.5 py-0.5 rounded-full font-bold ${isBinary ? "bg-orange-100 text-orange-600 border border-orange-200" : "bg-emerald-50 text-emerald-600 border border-emerald-200"}`}>
                          {isBinary ? "Binary" : "Unary"} {selectedOp.opType}
                        </span>
                        <button onClick={() => setSelectedOp(null)} className="text-gray-400 hover:text-gray-600 text-xs">×</button>
                      </div>
                      <div className="text-xs text-gray-600">{selectedOp.desc}</div>
                      <div className="text-[11px] font-mono text-purple-600 bg-purple-50 rounded px-1.5 py-1 border border-purple-100">
                        {notation}
                      </div>
                    </motion.div>
                  );
                })()}
              </AnimatePresence>
            )}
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
                      <button onClick={() => {
                          if (revealedCount >= PLAN_ORDER.length) { alert("No more plans available to generate."); setShowAddMenu(false); }
                          else addPlanLLM();
                        }}
                        className="w-full text-left px-3 py-2 text-sm hover:bg-gray-50 flex items-center gap-2">
                        <span>🤖</span> Generate by LLM
                      </button>
                      <button onClick={startManualBuild}
                        className="w-full text-left px-3 py-2 text-sm hover:bg-gray-50 flex items-center gap-2">
                        <span>✏️</span> Build manually
                      </button>
                      <button onClick={addCompetitor}
                        className="w-full text-left px-3 py-2 text-sm hover:bg-gray-50 flex items-center gap-2 border-t border-gray-100">
                        <span>⚔️</span> Add Competitor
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
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span className="text-base font-semibold text-orange-600 flex-shrink-0">Manual Plan Builder</span>
                    <span className="text-xs text-gray-400">Click catalog to add, drag handles to connect</span>
                  </div>
                  <div className="flex gap-2 flex-shrink-0">
                    <button onClick={() => setBuildingManually(false)}
                      className="px-3 py-1 text-xs rounded-md border border-gray-300 text-gray-500 hover:text-gray-700 whitespace-nowrap">Cancel</button>
                    <button onClick={finishManualBuild} disabled={customNodes.length === 0}
                      className="px-3 py-1 text-xs rounded-md bg-orange-500 text-white hover:bg-orange-600 disabled:opacity-40 whitespace-nowrap">Save Plan</button>
                  </div>
                </div>
                {customNodes.length === 0 ? (
                  <div className="text-center py-8 text-sm text-gray-400">Click operators in the catalog on the left to add nodes</div>
                ) : (<>
                  <div>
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
                        return (
                          <span key={n.id} className="text-xs font-mono px-2 py-0.5 rounded border flex items-center gap-1"
                            style={{ borderColor: cat.color + "40", color: cat.color, backgroundColor: cat.color + "08" }}>
                            {n.label}
                            <button onClick={() => removeCustomNode(n.id)} className="hover:text-red-500" title="Delete">×</button>
                          </span>
                        );
                      })}
                    </div>
                  </div>

                  {/* SCAN table picker popup */}
                  <AnimatePresence>
                    {pendingScan && (
                      <motion.div className="fixed inset-0 z-50 flex items-center justify-center bg-black/20"
                        initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
                        onClick={() => setPendingScan(false)}>
                        <motion.div className="bg-white rounded-xl border border-gray-200 shadow-xl p-4 max-w-xs w-full mx-4"
                          initial={{ scale: 0.9, opacity: 0 }} animate={{ scale: 1, opacity: 1 }} exit={{ scale: 0.9, opacity: 0 }}
                          onClick={e => e.stopPropagation()}>
                          <div className="text-sm font-semibold text-gray-800 mb-3">Select Table to Scan</div>
                          <div className="space-y-1.5">
                            {TABLES.map(t => (
                              <button key={t} onClick={() => addScanNode(t)}
                                className="w-full text-left px-3 py-2.5 text-sm font-mono rounded-lg border border-gray-200 hover:border-blue-300 hover:bg-blue-50 transition-all">
                                {t}
                              </button>
                            ))}
                          </div>
                        </motion.div>
                      </motion.div>
                    )}
                  </AnimatePresence>

                  {/* Const value popup */}
                  {pendingConst && (
                    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/20"
                      onClick={() => setPendingConst(false)}>
                      <div className="bg-white rounded-xl border border-gray-200 shadow-xl p-4 max-w-xs w-full mx-4"
                        onClick={e => e.stopPropagation()}>
                        <div className="text-sm font-semibold text-gray-800 mb-3">Enter Constant Value</div>
                        <input type="text" value={constValue} onChange={e => setConstValue(e.target.value)}
                          onKeyDown={e => { if (e.key === "Enter") addConstNode(); }}
                          placeholder='e.g., "shoe, sandal, boot"'
                          className="w-full px-3 py-2 text-sm font-mono rounded-lg border border-gray-200 outline-none focus:border-orange-300 mb-3" autoFocus />
                        <button onClick={addConstNode} disabled={!constValue.trim()}
                          className="w-full py-2 rounded-lg bg-orange-500 text-white text-sm font-medium hover:bg-orange-600 disabled:opacity-40 transition-colors">
                          Add Constant
                        </button>
                      </div>
                    </div>
                  )}

                  {/* Column picker popup */}
                  <AnimatePresence>
                    {pendingConnect && (() => {
                      const srcNode = customNodes.find(n => n.id === pendingConnect.source);
                      const tgtNode = customNodes.find(n => n.id === pendingConnect.target);
                      const allOps = [...TEXT_OPS, ...IMG_OPS];
                      const srcOp = srcNode ? allOps.find(o => srcNode.label === o.prefix + o.op) : null;
                      const srcOutputs = srcOp ? srcOp.outputs.split(", ").map(s => s.trim()) : [];
                      const datasetCols = ["productDescriptors", "brandName", "articleType", "baseColour", "images", "filename"];
                      const cols = srcOutputs.length > 0 ? srcOutputs : datasetCols;
                      return (
                        <motion.div className="fixed inset-0 z-50 flex items-center justify-center bg-black/20"
                          initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
                          onClick={() => setPendingConnect(null)}>
                          <motion.div className="bg-white rounded-xl border border-gray-200 shadow-xl p-4 max-w-xs w-full mx-4"
                            initial={{ scale: 0.9, opacity: 0 }} animate={{ scale: 1, opacity: 1 }} exit={{ scale: 0.9, opacity: 0 }}
                            onClick={e => e.stopPropagation()}>
                            <div className="text-sm font-semibold text-gray-800 mb-1">Select Column</div>
                            <div className="text-xs text-gray-500 mb-3">
                              {srcNode?.label} → {tgtNode?.label}
                            </div>
                            <div className="space-y-1">
                              {cols.map(col => {
                                const highlighted = autoHighlightCol === col;
                                return (
                                  <button key={col} onClick={() => { finishConnect(col); setAutoHighlightCol(null); }}
                                    className={`w-full text-left px-3 py-2 text-sm font-mono rounded-lg border transition-all ${
                                      highlighted ? "border-orange-400 bg-orange-100 scale-[1.02] shadow-sm" : "border-gray-200 hover:border-orange-300 hover:bg-orange-50"
                                    }`}>
                                    {col}
                                  </button>
                                );
                              })}
                            </div>
                          </motion.div>
                        </motion.div>
                      );
                    })()}
                  </AnimatePresence>
                </>)}
              </div>
            ) : allPlanIds.length === 0 ? (
              <div className="rounded-xl border-2 border-dashed border-gray-300 bg-gray-50/30 p-8 flex flex-col items-center justify-center h-48 relative">
                <div className="text-base text-gray-400 mb-4">No logical plans yet</div>
                <div className="flex gap-3">
                  <button onClick={addPlanLLM}
                    className="px-5 py-2.5 rounded-lg bg-[#0071e3] text-white text-sm font-medium hover:bg-[#0077ed] transition-colors flex items-center gap-2">
                    Generate by LLM
                  </button>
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
                  <div>
                    <FlowDag
                      dagNodes={plan.nodes}
                      dagEdges={plan.edges}
                      height={380}
                    />
                    {/* Refine button */}
                    <button onClick={() => refinePlan(selectedPlan)}
                      disabled={refining !== null}
                      className={`w-full mt-2 py-2 text-sm rounded-lg border transition-all flex items-center justify-center gap-2 ${
                        refining === selectedPlan
                          ? "border-purple-300 bg-purple-50 text-purple-500"
                          : "border-gray-300 text-gray-500 hover:border-purple-300 hover:text-purple-600 hover:bg-purple-50/50"
                      } disabled:opacity-50`}>
                      {refining === selectedPlan ? (
                        <>
                          <span className="w-4 h-4 rounded-full border-2 border-purple-300 border-t-purple-500 animate-spin" />
                          Refining...
                        </>
                      ) : (
                        <>Refine with LLM</>
                      )}
                    </button>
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
