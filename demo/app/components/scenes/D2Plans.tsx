"use client";

import React, { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { PLANS, OP_CATEGORIES, type PlanDef, type OpCategory } from "@/app/lib/data";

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

function DagGraph({ plan, onNodeClick }: { plan: PlanDef; onNodeClick?: (nodeId: string) => void }) {
  // Simple topological layout: assign levels by longest path from sources
  const nodeMap = new Map(plan.nodes.map(n => [n.id, n]));
  const levels: Record<string, number> = {};

  function getLevel(id: string): number {
    if (levels[id] !== undefined) return levels[id];
    const parents = plan.edges.filter(e => e.target === id).map(e => e.source);
    levels[id] = parents.length === 0 ? 0 : Math.max(...parents.map(getLevel)) + 1;
    return levels[id];
  }
  plan.nodes.forEach(n => getLevel(n.id));

  const maxLevel = Math.max(...Object.values(levels), 0);
  const levelGroups: string[][] = Array.from({ length: maxLevel + 1 }, () => []);
  plan.nodes.forEach(n => levelGroups[levels[n.id]].push(n.id));

  const nodeW = 130, nodeH = 36, gapX = 20, gapY = 44;
  const positions: Record<string, { x: number; y: number }> = {};

  levelGroups.forEach((group, lvl) => {
    const totalW = group.length * nodeW + (group.length - 1) * gapX;
    group.forEach((id, idx) => {
      positions[id] = { x: (idx * (nodeW + gapX)) - totalW / 2 + nodeW / 2, y: 8 + lvl * (nodeH + gapY) };
    });
  });

  const svgW = Math.max(500, (Math.max(...levelGroups.map(g => g.length)) * (nodeW + gapX)));
  const svgH = (maxLevel + 1) * (nodeH + gapY);
  const offsetX = svgW / 2;

  return (
    <div className="bg-gray-50 rounded-lg border border-gray-200 overflow-x-auto">
      <svg width={svgW} height={svgH} className="mx-auto block">
        <defs>
          <marker id="arrow" markerWidth="6" markerHeight="4" refX="6" refY="2" orient="auto">
            <path d="M0,0 L6,2 L0,4" fill="#cbd5e1" />
          </marker>
        </defs>
        {/* Edges */}
        {plan.edges.map((e, i) => {
          const from = positions[e.source];
          const to = positions[e.target];
          if (!from || !to) return null;
          return (
            <line key={i}
              x1={offsetX + from.x} y1={from.y + nodeH + 4}
              x2={offsetX + to.x} y2={to.y - 4}
              stroke="#cbd5e1" strokeWidth={1.5} markerEnd="url(#arrow)" />
          );
        })}
        {/* Nodes */}
        {plan.nodes.map(node => {
          const pos = positions[node.id];
          if (!pos) return null;
          const cat = OP_CATEGORIES[node.category as OpCategory];
          return (
            <g key={node.id} onClick={() => onNodeClick?.(node.id)} className="cursor-pointer">
              <rect x={offsetX + pos.x - nodeW / 2} y={pos.y} width={nodeW} height={nodeH} rx={6}
                fill={cat.color + "12"} stroke={cat.color + "40"} strokeWidth={1.5}
                className="hover:stroke-2 transition-all" />
              <text x={offsetX + pos.x} y={pos.y + nodeH / 2 + 1}
                textAnchor="middle" dominantBaseline="middle"
                className="font-mono font-bold pointer-events-none" fill={cat.color} fontSize={12}>
                {node.label}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export default function D2Plans({ onNext }: { onNext?: () => void }) {
  const [selectedPlan, setSelectedPlan] = useState("planA");
  const [selectedOp, setSelectedOp] = useState<OpInfo | null>(null);
  const [selectedDagNode, setSelectedDagNode] = useState<string | null>(null);
  const [revealedCount, setRevealedCount] = useState(0);

  // Animate plans appearing one by one on mount
  React.useEffect(() => {
    if (revealedCount < PLAN_ORDER.length) {
      const timer = setTimeout(() => {
        setRevealedCount(c => c + 1);
      }, 1000);
      return () => clearTimeout(timer);
    }
  }, [revealedCount]);

  // Auto-select first revealed plan
  React.useEffect(() => {
    if (revealedCount > 0 && PLAN_ORDER.indexOf(selectedPlan) >= revealedCount) {
      setSelectedPlan(PLAN_ORDER[0]);
    }
  }, [revealedCount, selectedPlan]);

  const plan = PLANS[selectedPlan];

  return (
    <div className="flex flex-col items-center h-full px-6 overflow-y-auto">
      <div className="max-w-7xl w-full space-y-3 py-3">
        <motion.div className="text-center space-y-1"
          initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }}
          transition={{ type: "spring" as const, stiffness: 300, damping: 30 }}>
          <h1 className="text-5xl font-bold tracking-tight text-gray-900">Logical Plans</h1>
        </motion.div>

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
                    const used = plan.nodes.some(n => n.label === fullName);
                    return (
                      <button key={info.prefix + info.op} onClick={() => setSelectedOp(selectedOp?.op === info.op && selectedOp?.prefix === info.prefix ? null : info)}
                        className={`text-xs font-mono px-2 py-1 rounded border cursor-pointer transition-all hover:shadow-sm ${used ? "ring-2 ring-offset-1 font-bold" : ""} ${selectedOp?.op === info.op && selectedOp?.prefix === info.prefix ? "ring-2 ring-gray-400" : ""}`}
                        style={{ borderColor: c.color + "30", backgroundColor: c.color + "08", color: c.color }}>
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
            {/* Plan tabs (horizontal) */}
            <div className="flex gap-2">
              {PLAN_ORDER.map((planId, i) => {
                const p = PLANS[planId];
                const revealed = i < revealedCount;
                const active = selectedPlan === planId && revealed;

                if (!revealed) {
                  return (
                    <div key={planId} className="flex-1 p-2 rounded-lg border-2 border-dashed border-gray-200 bg-gray-50/30">
                      <div className="flex items-center gap-2 text-gray-300">
                        <div className="w-3 h-3 rounded-full border-2 border-gray-200 border-t-gray-400 animate-spin" />
                        <span className="text-xs">Generating...</span>
                      </div>
                    </div>
                  );
                }

                return (
                  <motion.button key={planId} onClick={() => setSelectedPlan(planId)}
                    className={`flex-1 text-left p-2.5 rounded-lg border transition-all ${
                      active
                        ? "border-[#0071e3]/50 bg-[#0071e3]/[0.06]"
                        : "border-gray-200 bg-gray-50/80 hover:border-gray-300"
                    }`}
                    initial={{ opacity: 0, y: -10 }} animate={{ opacity: 1, y: 0 }}
                    transition={{ type: "spring" as const, stiffness: 300, damping: 25 }}>
                    <span className={`text-base font-semibold ${active ? "text-[#0071e3]" : "text-gray-700"}`}>{p.name}</span>
                    <div className="text-sm text-gray-500 mt-0.5">{p.subtitle}</div>
                  </motion.button>
                );
              })}
            </div>

            {/* DAG + Node detail side by side */}
            {PLAN_ORDER.indexOf(selectedPlan) >= revealedCount ? (
              <div className="rounded-xl border-2 border-dashed border-gray-200 bg-gray-50/30 p-8 flex flex-col items-center justify-center h-48">
                <div className="w-6 h-6 rounded-full border-2 border-gray-200 border-t-gray-400 animate-spin mb-3" />
                <div className="text-base text-gray-400">Generating plans...</div>
              </div>
            ) : (
              <AnimatePresence mode="wait">
                <motion.div key={selectedPlan}
                  initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}
                  transition={{ duration: 0.2 }}>
                  <div className="text-sm text-gray-600 mb-2">{plan.description}</div>
                  <div className="flex gap-3">
                    {/* DAG */}
                    <div className={`${selectedDagNode ? "flex-1" : "w-full"} transition-all`}>
                      <DagGraph plan={plan} onNodeClick={(id) => setSelectedDagNode(selectedDagNode === id ? null : id)} />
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

        <div className="flex justify-center">
          <motion.button onClick={onNext}
            className="px-6 py-2 rounded-xl bg-[#0071e3] text-white text-sm font-medium hover:bg-[#0077ed] transition-colors"
            whileHover={{ scale: 1.03 }} whileTap={{ scale: 0.97 }}
            initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.5 }}>
            Compile to Physical Plans →
          </motion.button>
        </div>
      </div>
    </div>
  );
}
