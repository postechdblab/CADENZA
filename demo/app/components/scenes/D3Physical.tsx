"use client";

import { useState, useEffect } from "react";
import dynamic from "next/dynamic";
import { motion, AnimatePresence } from "framer-motion";
import { PLANS, OPERATOR_ROUTERS, NON_ROUTABLE_OPS, OP_CATEGORIES, getActivePlanIds, getActivePlans, setPhysicalState, type OpCategory, type OperatorRouter } from "@/app/lib/data";

const FlowDag = dynamic(() => import("@/app/components/ui/FlowDag"), { ssr: false });

function BackendList({ router, expandedBackend, setExpandedBackend, disabledBackends, toggleBackend }: {
  router: OperatorRouter;
  expandedBackend: number | null;
  setExpandedBackend: (n: number | null) => void;
  disabledBackends: Set<number>;
  toggleBackend: (i: number) => void;
}) {
  return (
    <div className="space-y-2.5">
      <div className="text-sm uppercase tracking-wider text-gray-500 font-medium">Backend Implementations</div>
      {router.backends.map((b, i) => {
        const off = disabledBackends.has(i);
        return (
          <div key={i} className={`rounded-lg border p-3.5 transition-all ${off ? "opacity-40" : ""}`}
            style={{ borderColor: b.color + "20", backgroundColor: off ? "#f9fafb" : b.color + "05" }}>
            <div className="flex items-center gap-2 mb-1">
              <div className="w-3.5 h-3.5 rounded-full flex-shrink-0" style={{ backgroundColor: off ? "#d1d5db" : b.color }} />
              <span className="text-base font-semibold" style={{ color: off ? "#9ca3af" : b.color }}>{b.name}</span>
              <span className="text-sm text-gray-400 italic">{b.role.replace('_', '-')}</span>
              <span className="ml-auto" />
              {/* Toggle */}
              <button onClick={() => toggleBackend(i)}
                className={`w-9 h-5 rounded-full transition-colors relative ${off ? "bg-gray-300" : "bg-green-400"}`}>
                <div className={`absolute top-0.5 w-4 h-4 rounded-full bg-white shadow transition-all ${off ? "left-0.5" : "left-[18px]"}`} />
              </button>
            </div>
            {!off && (
              <>
                <div className="text-sm text-gray-600">{b.desc}</div>
                <div className="text-sm text-gray-400 font-mono mt-0.5">{b.model}</div>
                <button onClick={() => setExpandedBackend(expandedBackend === i ? null : i)}
                  className="text-sm text-gray-500 hover:text-gray-700 transition-colors mt-1.5">
                  {expandedBackend === i ? "▼ Hide code" : "▶ Show synthesized code"}
                </button>
                {expandedBackend === i && b.code && (
                  <div className="mt-2 px-3 py-2 rounded bg-gray-100 border border-gray-200">
                    <code className="text-sm font-mono text-gray-600 whitespace-pre-wrap">{b.code}</code>
                  </div>
                )}
              </>
            )}
          </div>
        );
      })}
    </div>
  );
}

export default function D3Physical({ onNext }: { onNext?: () => void }) {
  const planIds = getActivePlanIds();
  const allPlans = getActivePlans();
  const [selectedPlanId, setSelectedPlanId] = useState(planIds[0] || "");
  const [selectedOp, setSelectedOp] = useState<string | null>(null);
  const [selectedOpPerPlan, setSelectedOpPerPlan] = useState<Record<string, string | null>>({});
  const [expandedBackend, setExpandedBackend] = useState<number | null>(null);
  const [disabledMap, setDisabledMap] = useState<Record<string, Set<number>>>({});
  const [generatingRouter, setGeneratingRouter] = useState(false);
  const [generatedRouters, setGeneratedRouters] = useState<Record<string, boolean>>({});
  const [disabledFeatures, setDisabledFeatures] = useState<Record<string, Set<number>>>({});
  // For competitor single-ops: which physical impl is selected (only one)
  const [selectedImpl, setSelectedImpl] = useState<Record<string, number>>({}); // opLabel → backend index

  const plan = allPlans[selectedPlanId] || PLANS[selectedPlanId];
  const router = selectedOp ? OPERATOR_ROUTERS[selectedOp] : null;
  const isCompetitorOp = selectedOp === "SemJoin" || selectedOp === "SemFilter";
  // Key scoped to current plan to avoid cross-plan state sharing
  const stateKey = (op: string) => `${selectedPlanId}:${op}`;

  // Sync physical state to shared store
  useEffect(() => {
    setPhysicalState({ disabledBackends: disabledMap, selectedImpl, generatedRouters });
  }, [disabledMap, selectedImpl, generatedRouters]);

  const toggleBackend = (i: number) => {
    if (!selectedOp) return;
    const key = stateKey(selectedOp);
    setDisabledMap(prev => {
      const current = new Set(prev[key] || []);
      if (current.has(i)) current.delete(i);
      else current.add(i);
      return { ...prev, [key]: current };
    });
  };

  const toggleFeature = (i: number) => {
    if (!selectedOp) return;
    const key = stateKey(selectedOp);
    setDisabledFeatures(prev => {
      const current = new Set(prev[key] || []);
      if (current.has(i)) current.delete(i);
      else current.add(i);
      return { ...prev, [key]: current };
    });
  };

  const generateRouter = () => {
    if (!selectedOp || generatingRouter) return;
    setGeneratingRouter(true);
    setTimeout(() => {
      setGeneratedRouters(prev => ({ ...prev, [stateKey(selectedOp!)]: true }));
      setGeneratingRouter(false);
    }, 1200);
  };

  const handleNodeClick = (nodeId: string) => {
    const node = plan.nodes.find(n => n.id === nodeId);
    if (!node) return;
    const hasRouter = !NON_ROUTABLE_OPS.has(node.label) && OPERATOR_ROUTERS[node.label];
    if (hasRouter) {
      const newOp = selectedOp === node.label ? null : node.label;
      setSelectedOp(newOp);
      setSelectedOpPerPlan(prev => ({ ...prev, [selectedPlanId]: newOp }));
      setExpandedBackend(null);
    }
  };

  // Highlight the selected node / disable non-routable nodes
  const selectedNodeId = selectedOp && plan ? plan.nodes.find(n => n.label === selectedOp)?.id ?? null : null;
  const disabledNodeIds = new Set(
    (plan?.nodes || []).filter(n => NON_ROUTABLE_OPS.has(n.label) || !OPERATOR_ROUTERS[n.label]).map(n => n.id)
  );

  return (
    <div className="flex flex-col items-center h-full px-6 overflow-y-auto">
      <div className="max-w-7xl w-full space-y-4 py-3">
        <motion.div
          initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }}
          transition={{ type: "spring" as const, stiffness: 300, damping: 30 }}>
          <h1 className="text-4xl font-bold tracking-tight text-gray-900 text-center">Physical Plans</h1>
        </motion.div>

        {planIds.length === 0 && (
          <div className="rounded-xl border-2 border-dashed border-gray-300 bg-gray-50/30 p-8 text-center text-base text-gray-400">
            No plans yet — create plans in the Logical Plans step first.
          </div>
        )}

        {/* Plan tabs */}
        {planIds.length > 0 && <div className="flex gap-2">
          {planIds.map(pid => {
            const p = allPlans[pid];
            if (!p) return null;
            return (
              <button key={pid} onClick={() => {
                  // Save current op selection before switching
                  if (selectedOp) setSelectedOpPerPlan(prev => ({ ...prev, [selectedPlanId]: selectedOp }));
                  setSelectedPlanId(pid);
                  setSelectedOp(selectedOpPerPlan[pid] ?? null);
                  setExpandedBackend(null);
                }}
                className={`px-4 py-2 text-base rounded-md border transition-all ${
                  selectedPlanId === pid
                    ? "border-[#0071e3]/40 bg-[#0071e3]/10 text-[#0071e3] font-medium"
                    : "border-gray-200 text-gray-600 hover:text-gray-700"
                }`}>
                {p.name} <span className="text-sm text-gray-400 ml-1">{p.subtitle}</span>
              </button>
            );
          })}
        </div>}

        {planIds.length > 0 && plan && <div className="flex gap-4 overflow-hidden">
          {/* Left: Plan DAG */}
          <div className="w-72 flex-shrink-0 space-y-2">
            <div className="text-sm text-gray-400">Click an operator node to inspect its backends</div>
            <FlowDag
              dagNodes={plan.nodes}
              dagEdges={plan.edges}
              onNodeClick={handleNodeClick}
              selectedNodeId={selectedNodeId}
              disabledNodeIds={disabledNodeIds}
              height={420}
            />
          </div>

          {/* Right: Backend detail */}
          <div className="flex-1 min-w-0 overflow-y-auto" style={{ maxHeight: "calc(100vh - 200px)" }}>
            <AnimatePresence mode="wait">
              {!router ? (
                <motion.div key="empty" className="flex flex-col items-center justify-center h-64 text-center"
                  initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
                  <div className="text-3xl mb-2 opacity-20">&#128270;</div>
                  <div className="text-lg text-gray-500 mb-1">Select an Operator</div>
                  <div className="text-base text-gray-400 max-w-[280px]">Click a node in the DAG to see its compiled backend implementations.</div>
                </motion.div>
              ) : isCompetitorOp ? (
                /* Competitor single-op: pick one physical implementation */
                <motion.div key={selectedOp} className="rounded-xl border border-gray-200 bg-gray-50/80 p-4 space-y-3"
                  initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}>
                  <div>
                    <div className="text-lg font-semibold text-gray-800">{router.title}</div>
                    <div className="text-base text-gray-600 mt-0.5">{router.desc}</div>
                  </div>
                  <div className="text-sm text-gray-500">Select a physical implementation:</div>
                  <div className="space-y-2 max-h-80 overflow-y-auto">
                    {router.backends.map((b, i) => {
                      const chosen = (selectedImpl[stateKey(selectedOp!)] ?? 0) === i;
                      return (
                        <button key={i} onClick={() => setSelectedImpl(prev => ({ ...prev, [stateKey(selectedOp!)]: i }))}
                          className={`w-full text-left rounded-lg border p-3.5 transition-all ${
                            chosen ? "border-[#0071e3] bg-[#0071e3]/5 ring-1 ring-[#0071e3]/30" : "border-gray-200 hover:border-gray-300"
                          }`}>
                          <div className="flex items-center gap-2 mb-1">
                            <div className={`w-4 h-4 rounded-full border-2 flex items-center justify-center ${chosen ? "border-[#0071e3]" : "border-gray-300"}`}>
                              {chosen && <div className="w-2 h-2 rounded-full bg-[#0071e3]" />}
                            </div>
                            <span className="text-base font-semibold" style={{ color: b.color }}>{b.name}</span>
                            <span className="text-sm text-gray-400 italic">{b.role.replace('_', '-')}</span>
                          </div>
                          <div className="text-sm text-gray-600 ml-6">{b.desc}</div>
                          <div className="text-xs text-gray-400 font-mono ml-6 mt-0.5">{b.model}</div>
                          {chosen && b.code && (
                            <div className="mt-2 ml-6 px-3 py-2 rounded bg-gray-100 border border-gray-200">
                              <code className="text-xs font-mono text-gray-600 whitespace-pre-wrap">{b.code}</code>
                            </div>
                          )}
                        </button>
                      );
                    })}
                  </div>
                </motion.div>
              ) : (
                <motion.div key={selectedOp} className="rounded-xl border border-gray-200 bg-gray-50/80 p-4 space-y-3"
                  initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}>
                  <div>
                    <div className="text-lg font-semibold text-gray-800">{router.title}</div>
                    <div className="text-base text-gray-600 mt-0.5">{router.desc}</div>
                  </div>

                  {/* Router (left) → SVG lines → Backends (right) */}
                  <div className="flex flex-col lg:flex-row items-stretch gap-2">
                    {/* Left: Router */}
                    <div className="lg:w-72 flex-shrink-0 flex flex-col justify-center">
                      {!generatedRouters[stateKey(selectedOp!)] ? (
                        <div className="rounded-lg border-2 border-dashed border-purple-200 bg-purple-50/30 p-8 flex flex-col items-center justify-center gap-3 my-4">
                          <div className="text-sm text-purple-400">No router yet</div>
                          <button onClick={generateRouter} disabled={generatingRouter}
                            className="px-4 py-2 rounded-lg border border-purple-300 text-purple-600 text-sm font-medium hover:bg-purple-50 transition-all flex items-center gap-2 disabled:opacity-50">
                            {generatingRouter ? (
                              <>
                                <span className="w-4 h-4 rounded-full border-2 border-purple-300 border-t-purple-600 animate-spin" />
                                Generating...
                              </>
                            ) : "Generate Router"}
                          </button>
                        </div>
                      ) : (
                        <motion.div className="rounded-lg border border-purple-200 bg-purple-50/50 p-3.5 space-y-3"
                          initial={{ opacity: 0, x: -10 }} animate={{ opacity: 1, x: 0 }}>
                          <div className="text-sm font-semibold text-purple-700 uppercase tracking-wider">Data-Aware Router</div>

                          {/* Feature toggles */}
                          <div className="space-y-1.5">
                            <div className="text-xs text-gray-400 font-medium">Features</div>
                            {router.feature !== "N/A" && router.feature.split(" · ").map((feat, i) => {
                              const off = (disabledFeatures[stateKey(selectedOp!)] || new Set()).has(i);
                              return (
                                <div key={feat} className={`flex items-center justify-between px-2.5 py-1.5 rounded-md border transition-all ${off ? "border-gray-200 bg-gray-50 opacity-50" : "border-purple-200 bg-white"}`}>
                                  <span className={`text-xs font-mono ${off ? "text-gray-400 line-through" : "text-gray-700"}`}>{feat}</span>
                                  <button onClick={() => toggleFeature(i)}
                                    className={`w-8 h-4 rounded-full transition-colors relative ${off ? "bg-gray-300" : "bg-purple-400"}`}>
                                    <div className={`absolute top-0.5 w-3 h-3 rounded-full bg-white shadow transition-all ${off ? "left-0.5" : "left-[16px]"}`} />
                                  </button>
                                </div>
                              );
                            })}
                          </div>

                          {/* Router pseudo-code */}
                          <div className="px-2.5 py-2 rounded bg-gray-100 border border-gray-200">
                            <code className="text-xs font-mono text-gray-600 whitespace-pre-wrap leading-relaxed">{
                              (() => {
                                const feats = router.feature.split(" · ");
                                const active = feats.filter((_, i) => !(disabledFeatures[stateKey(selectedOp!)] || new Set()).has(i));
                                const enabledBackends = router.backends.filter((_, i) => !(disabledMap[stateKey(selectedOp!)] || new Set()).has(i));
                                if (active.length === 0) return "# No features selected";
                                const lines = [`def router_fn(row):`, `  score = f(${active.join(", ")})`];
                                enabledBackends.forEach((b, i) => {
                                  if (i === 0) lines.push(`  if score > t${i}: → ${b.name}`);
                                  else if (i < enabledBackends.length - 1) lines.push(`  elif score > t${i}: → ${b.name}`);
                                  else lines.push(`  else: → ${b.name}`);
                                });
                                return lines.join("\n");
                              })()
                            }</code>
                          </div>
                        </motion.div>
                      )}
                    </div>

                    {/* Middle: SVG connection lines */}
                    {generatedRouters[stateKey(selectedOp!)] && (
                      <div className="hidden lg:block w-16 flex-shrink-0 relative">
                        <svg className="w-full h-full" preserveAspectRatio="none">
                          {router.backends.map((b, i) => {
                            const n = router.backends.length;
                            const off = (disabledMap[stateKey(selectedOp!)] || new Set()).has(i);
                            // Fan out from center-left to evenly spaced points on right
                            const yPct = n === 1 ? 50 : (15 + (i / (n - 1)) * 70);
                            return (
                              <g key={i} opacity={off ? 0.15 : 1}>
                                <line x1="0" y1="50%" x2="100%" y2={`${yPct}%`}
                                  stroke={b.color} strokeWidth={2} strokeDasharray={off ? "4 3" : "none"} />
                                <circle cx="100%" cy={`${yPct}%`} r="4" fill={b.color} />
                              </g>
                            );
                          })}
                          <circle cx="0" cy="50%" r="5" fill="#8b5cf6" />
                        </svg>
                      </div>
                    )}

                    {/* Right: Backends */}
                    <div className="flex-1">
                      <BackendList
                        router={router}
                        expandedBackend={expandedBackend}
                        setExpandedBackend={setExpandedBackend}
                        disabledBackends={disabledMap[stateKey(selectedOp!)] || new Set()}
                        toggleBackend={toggleBackend}
                      />
                    </div>
                  </div>
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        </div>}

        <div className="flex justify-center pt-2">
          <motion.button onClick={onNext}
            className="px-6 py-2 rounded-xl bg-[#0071e3] text-white text-sm font-medium hover:bg-[#0077ed] transition-colors"
            whileHover={{ scale: 1.03 }} whileTap={{ scale: 0.97 }}>
            Run Optimization →
          </motion.button>
        </div>
      </div>
    </div>
  );
}
