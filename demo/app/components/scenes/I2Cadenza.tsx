"use client";

import { motion } from "framer-motion";

const ARCH_STAGES = [
  { label: "Semantic Operator", sub: 'SemJoin("match descriptions with photos of the same brand")', color: "#6e6e73" },
  { label: "Logical Planner", sub: "Decomposes intent into alternative operator DAGs", color: "#0071e3" },
  { label: "Physical Planner", sub: "Selects implementations + data-aware router per operator", color: "#bf5af2" },
  { label: "Multi-Objective Tuner", sub: "BO tunes routing thresholds under quality-latency-cost", color: "#ff9f0a" },
  { label: "Execution Engine", sub: "Runs the optimized plan on full data", color: "#34c759" },
];

const ROUTING_EXAMPLE = {
  op: "TxtNER (Brand Extraction)",
  tiers: [
    { label: '"Adidas Men Black Tshirt"', backend: "Regex Match", note: "Explicit brand → free", color: "#34c759", pct: 55 },
    { label: '"Premium athletic apparel..."', backend: "BERT-NER", note: "Implicit → specialized", color: "#ff9f0a", pct: 35 },
    { label: '"Artisan handcrafted..."', backend: "GPT-4", note: "No signal → LLM", color: "#ff453a", pct: 10 },
  ],
};

export default function I2Cadenza() {
  return (
    <div className="flex flex-col items-center justify-center h-full px-6">
      <div className="max-w-5xl w-full space-y-5">
        <motion.div className="text-center space-y-2"
          initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }}
          transition={{ type: "spring" as const, stiffness: 300, damping: 30 }}>
          <h1 className="text-5xl font-bold tracking-tight text-gray-900">
            CADENZA
          </h1>
          <p className="text-xl text-gray-500 max-w-3xl mx-auto">
            A query optimizer for semantic operators that automatically compiles intents into <span className="text-gray-800 font-semibold">efficient, multi-backend execution plans</span>.
          </p>
        </motion.div>

        <div className="grid grid-cols-2 gap-6">
          {/* Left: Architecture */}
          <motion.div className="space-y-0"
            initial={{ opacity: 0, x: -20 }} animate={{ opacity: 1, x: 0 }} transition={{ delay: 0.1 }}>
            <div className="text-sm uppercase tracking-wider text-gray-500 font-medium mb-3">Architecture</div>
            {ARCH_STAGES.map((stage, i) => (
              <div key={i} className="flex flex-col items-center">
                {i > 0 && (
                  <motion.div className="flex flex-col items-center"
                    initial={{ scaleY: 0, opacity: 0 }} animate={{ scaleY: 1, opacity: 1 }}
                    transition={{ delay: i * 0.15 + 0.1 }} style={{ transformOrigin: "top" }}>
                    <div className="w-px h-2 bg-gray-200" />
                    <div className="w-0 h-0" style={{ borderLeft: "4px solid transparent", borderRight: "4px solid transparent", borderTop: "5px solid rgba(0,0,0,0.15)" }} />
                  </motion.div>
                )}
                <motion.div className="w-full px-4 py-2.5 rounded-lg border text-center"
                  style={{ borderColor: stage.color + "30", backgroundColor: stage.color + "08" }}
                  initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}
                  transition={{ delay: i * 0.15, type: "spring" as const, stiffness: 300, damping: 30 }}>
                  <div className="text-base font-semibold text-gray-800">{stage.label}</div>
                  <div className="text-sm mt-0.5" style={{ color: stage.color }}>{stage.sub}</div>
                </motion.div>
              </div>
            ))}
          </motion.div>

          {/* Right: Data-Aware Routing example */}
          <motion.div className="space-y-3"
            initial={{ opacity: 0, x: 20 }} animate={{ opacity: 1, x: 0 }} transition={{ delay: 0.3 }}>
            <div className="text-sm uppercase tracking-wider text-gray-500 font-medium">Data-Aware Routing: {ROUTING_EXAMPLE.op}</div>
            <div className="rounded-xl border border-gray-200 bg-gray-50/80 p-4 space-y-3">
              <div className="text-sm text-gray-600">Each input row is scored by difficulty → dispatched to the cheapest backend that can handle it:</div>

              {ROUTING_EXAMPLE.tiers.map((tier, i) => (
                <motion.div key={i} className="flex items-center gap-3"
                  initial={{ opacity: 0, x: 10 }} animate={{ opacity: 1, x: 0 }}
                  transition={{ delay: 0.4 + i * 0.1 }}>
                  <div className="w-3 h-3 rounded-full flex-shrink-0" style={{ backgroundColor: tier.color }} />
                  <div className="flex-1">
                    <div className="text-sm text-gray-700 font-mono">{tier.label}</div>
                    <div className="text-sm" style={{ color: tier.color }}>→ {tier.backend} <span className="text-gray-400 text-xs">({tier.note})</span></div>
                  </div>
                  <div className="text-lg font-mono font-bold" style={{ color: tier.color }}>{tier.pct}%</div>
                </motion.div>
              ))}

              {/* Distribution bar */}
              <motion.div className="flex h-4 rounded-full overflow-hidden mt-1"
                initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.7 }}>
                {ROUTING_EXAMPLE.tiers.map((tier, i) => (
                  <motion.div key={i} className="h-full flex items-center justify-center text-[10px] text-white font-bold"
                    style={{ backgroundColor: tier.color }}
                    initial={{ width: "0%" }} animate={{ width: `${tier.pct}%` }}
                    transition={{ delay: 0.8 + i * 0.1, duration: 0.5 }}>
                    {tier.pct > 15 ? `${tier.pct}%` : ""}
                  </motion.div>
                ))}
              </motion.div>
            </div>

            {/* Key benefit */}
            <motion.div className="rounded-lg border border-emerald-200 bg-emerald-50 p-4 text-center"
              initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.9 }}>
              <p className="text-base text-gray-700">
                Most inputs are <span className="text-emerald-600 font-semibold">easy</span> → handled by cheap backends.
                Only <span className="text-red-500 font-semibold">hard cases</span> go to LLMs.
              </p>
              <p className="text-sm text-gray-500 mt-1">
                Decomposition + routing = <span className="font-semibold">high quality at low cost</span>.
              </p>
            </motion.div>
          </motion.div>
        </div>
      </div>
    </div>
  );
}
