"use client";

import { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { PLANS, OPERATOR_ROUTERS, NON_ROUTABLE_OPS, OP_CATEGORIES, type OpCategory, type OperatorRouter } from "@/app/lib/data";

const PLAN_ORDER = ["planA", "planB", "planC"];

function BackendList({ router, expandedBackend, setExpandedBackend }: {
  router: OperatorRouter; expandedBackend: number | null; setExpandedBackend: (n: number | null) => void;
}) {
  return (
    <div className="space-y-2">
      <div className="text-sm uppercase tracking-wider text-gray-500">Backend Implementations</div>
      {router.backends.map((b, i) => (
        <div key={i} className="rounded-lg border p-3"
          style={{ borderColor: b.color + "20", backgroundColor: b.color + "05" }}>
          <div className="flex items-center gap-2 mb-1">
            <div className="w-3 h-3 rounded-full" style={{ backgroundColor: b.color }} />
            <span className="text-lg font-semibold" style={{ color: b.color }}>{b.name}</span>
            <span className="text-base text-gray-500 italic">{b.role.replace('_', '-')}</span>
          </div>
          <div className="text-base text-gray-600">{b.desc}</div>
          <button onClick={() => setExpandedBackend(expandedBackend === i ? null : i)}
            className="text-sm text-gray-500 hover:text-gray-700 transition-colors mt-1.5">
            {expandedBackend === i ? "▼ Hide code" : "▶ Show synthesized code"}
          </button>
          {expandedBackend === i && b.code && (
            <div className="mt-2 px-3 py-2 rounded bg-gray-100 border border-gray-200">
              <code className="text-base font-mono text-gray-600 whitespace-pre-wrap">{b.code}</code>
            </div>
          )}
        </div>
      ))}
      <div className="text-sm text-gray-400 italic">
        Routing distribution will be determined by Bayesian Optimization.
      </div>
    </div>
  );
}

export default function D3Physical({ onNext }: { onNext?: () => void }) {
  const [selectedPlanId, setSelectedPlanId] = useState("planA");
  const [selectedOp, setSelectedOp] = useState<string | null>(null);
  const [expandedBackend, setExpandedBackend] = useState<number | null>(null);

  const plan = PLANS[selectedPlanId];
  const router = selectedOp ? OPERATOR_ROUTERS[selectedOp] : null;

  return (
    <div className="flex flex-col items-center h-full px-6 overflow-y-auto">
      <div className="max-w-7xl w-full space-y-4 py-3">
        <motion.div className="text-center"
          initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }}
          transition={{ type: "spring" as const, stiffness: 300, damping: 30 }}>
          <h1 className="text-5xl font-bold tracking-tight text-gray-900">Physical Compilation</h1>
        </motion.div>

        <div className="flex gap-4">
          {/* Left: plan selector + operators */}
          <div className="w-56 flex-shrink-0 space-y-3">
            <div className="flex gap-1">
              {PLAN_ORDER.map(pid => (
                <button key={pid} onClick={() => { setSelectedPlanId(pid); setSelectedOp(null); setExpandedBackend(null); }}
                  className={`flex-1 py-1.5 text-xs rounded-md border transition-all ${
                    selectedPlanId === pid
                      ? "border-[#0071e3]/40 bg-[#0071e3]/10 text-[#0071e3] font-medium"
                      : "border-gray-200 text-gray-600 hover:text-gray-700"
                  }`}>
                  {PLANS[pid].name}
                </button>
              ))}
            </div>

            <div className="text-xs text-gray-400">Click an operator to inspect backends</div>

            <div className="space-y-1">
              {plan.nodes.map(node => {
                const cat = OP_CATEGORIES[node.category as OpCategory];
                const hasRouter = !NON_ROUTABLE_OPS.has(node.label) && OPERATOR_ROUTERS[node.label];
                const isSelected = selectedOp === node.label;
                return (
                  <button key={node.id}
                    onClick={() => { if (hasRouter) { setSelectedOp(node.label); setExpandedBackend(null); } }}
                    className={`w-full text-left px-2.5 py-1.5 rounded-lg border text-sm font-mono transition-all ${
                      isSelected ? "border-[#0071e3]/50 bg-[#0071e3]/10"
                        : hasRouter ? "border-gray-200 bg-gray-50/80 hover:border-gray-300 cursor-pointer"
                        : "border-gray-200 bg-transparent opacity-30 cursor-default"
                    }`}>
                    <div className="flex items-center gap-1.5">
                      <div className="w-2 h-2 rounded-sm flex-shrink-0" style={{ backgroundColor: cat.color }} />
                      <span style={{ color: isSelected ? "#0071e3" : cat.color }}>{node.label}</span>
                      {!hasRouter && <span className="text-xs text-gray-400 ml-auto">no router</span>}
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Right: Backend detail */}
          <div className="flex-1">
            <AnimatePresence mode="wait">
              {!router ? (
                <motion.div key="empty" className="flex flex-col items-center justify-center h-64 text-center"
                  initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
                  <div className="text-3xl mb-2 opacity-20">&#128270;</div>
                  <div className="text-base text-gray-500 mb-1">Select an Operator</div>
                  <div className="text-sm text-gray-400 max-w-[250px]">Click a highlighted operator to see its compiled backend implementations.</div>
                </motion.div>
              ) : (
                <motion.div key={selectedOp} className="rounded-xl border border-gray-200 bg-gray-50/80 p-4 space-y-4"
                  initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}>
                  <div>
                    <div className="text-base font-semibold text-gray-800">{router.title}</div>
                    <div className="text-sm text-gray-600 mt-0.5">{router.desc}</div>
                    <div className="text-xs text-gray-400 mt-0.5 font-mono">Router feature: {router.feature}</div>
                  </div>

                  <BackendList router={router} expandedBackend={expandedBackend} setExpandedBackend={setExpandedBackend} />
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        </div>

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
