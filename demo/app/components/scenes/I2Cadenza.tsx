"use client";

import { motion } from "framer-motion";

const ARCH_STAGES = [
  { label: "Semantic Operator Instance", sub: 'SemFilter("black running shoes, white soles, no logo", image)', color: "#6e6e73" },
  { label: "Logical Planner", sub: "Decomposes intent into DAG of task-specific operators", color: "#0071e3" },
  { label: "Physical Planner", sub: "Compiles each operator with data-aware router + BO tuning", color: "#bf5af2" },
  { label: "Execution Engine", sub: "Runs the optimized plan", color: "#34c759" },
];

const ROUTING_TIERS = [
  { label: "Obviously not a shoe", backend: "Image classifier", cost: "instant", color: "#34c759", pct: 60 },
  { label: "Likely shoe, needs check", backend: "CLIP", cost: "fast", color: "#ff9f0a", pct: 30 },
  { label: "Ambiguous product", backend: "GPT-4V", cost: "accurate", color: "#ff453a", pct: 10 },
];

export default function I2Cadenza() {
  return (
    <div className="flex flex-col items-center justify-center h-full px-6">
      <div className="max-w-5xl w-full space-y-5">
        <motion.div className="text-center space-y-2"
          initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }}
          transition={{ type: "spring" as const, stiffness: 300, damping: 30 }}>
          <h1 className="text-5xl font-bold tracking-tight text-gray-900">
            CADENZA automates this.
          </h1>
          <p className="text-xl text-gray-500 max-w-2xl mx-auto">
            Like a database query optimizer: logical plan → physical plan → execute.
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
                    transition={{ delay: i * 0.2 + 0.1 }} style={{ transformOrigin: "top" }}>
                    <div className="w-px h-3 bg-gray-200" />
                    <div className="w-0 h-0" style={{ borderLeft: "5px solid transparent", borderRight: "5px solid transparent", borderTop: "6px solid rgba(0,0,0,0.15)" }} />
                  </motion.div>
                )}
                <motion.div className="w-full px-5 py-3 rounded-lg border text-center"
                  style={{ borderColor: stage.color + "30", backgroundColor: stage.color + "08" }}
                  initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}
                  transition={{ delay: i * 0.2, type: "spring" as const, stiffness: 300, damping: 30 }}>
                  <div className="text-sm font-semibold text-gray-800">{stage.label}</div>
                  <div className="text-sm mt-0.5" style={{ color: stage.color }}>{stage.sub}</div>
                </motion.div>
              </div>
            ))}
          </motion.div>

          {/* Right: Data-Aware Routing example */}
          <motion.div className="space-y-4"
            initial={{ opacity: 0, x: 20 }} animate={{ opacity: 1, x: 0 }} transition={{ delay: 0.3 }}>
            <div className="text-sm uppercase tracking-wider text-gray-500 font-medium">Per-Operator Routing (e.g., &ldquo;Is it a shoe?&rdquo;)</div>
            <div className="rounded-xl border border-gray-200 bg-gray-50/80 p-5 space-y-3">
              <div className="text-sm text-gray-600 mb-2">Each input scored by difficulty → cheapest capable backend:</div>

              {ROUTING_TIERS.map((tier, i) => (
                <motion.div key={i} className="flex items-center gap-3"
                  initial={{ opacity: 0, x: 10 }} animate={{ opacity: 1, x: 0 }}
                  transition={{ delay: 0.4 + i * 0.1 }}>
                  <div className="w-3 h-3 rounded-full flex-shrink-0" style={{ backgroundColor: tier.color }} />
                  <div className="flex-1">
                    <div className="text-sm text-gray-700 font-medium">{tier.label}</div>
                    <div className="text-sm" style={{ color: tier.color }}>→ {tier.backend} <span className="text-gray-400">({tier.cost})</span></div>
                  </div>
                  <div className="text-lg font-mono font-bold" style={{ color: tier.color }}>{tier.pct}%</div>
                </motion.div>
              ))}

              {/* Distribution bar */}
              <motion.div className="flex h-3 rounded-full overflow-hidden mt-2"
                initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.7 }}>
                {ROUTING_TIERS.map((tier, i) => (
                  <motion.div key={i} className="h-full" style={{ backgroundColor: tier.color }}
                    initial={{ width: "0%" }} animate={{ width: `${tier.pct}%` }}
                    transition={{ delay: 0.8 + i * 0.1, duration: 0.5 }} />
                ))}
              </motion.div>
            </div>

            {/* Cost summary */}
            <motion.div className="rounded-lg border border-emerald-200 bg-emerald-50 p-4"
              initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.9 }}>
              <div className="grid grid-cols-3 gap-4 text-center">
                <div>
                  <div className="text-xs text-gray-500">Quality</div>
                  <div className="text-lg font-bold font-mono text-emerald-600">0.88</div>
                  <div className="text-xs text-gray-400">vs GPT-4 0.91</div>
                </div>
                <div>
                  <div className="text-xs text-gray-500">Cost</div>
                  <div className="text-lg font-bold font-mono text-emerald-600">$1.50</div>
                  <div className="text-xs text-gray-400">33× cheaper</div>
                </div>
                <div>
                  <div className="text-xs text-gray-500">Latency</div>
                  <div className="text-lg font-bold font-mono text-emerald-600">20 sec</div>
                  <div className="text-xs text-gray-400">18× faster</div>
                </div>
              </div>
            </motion.div>
          </motion.div>
        </div>
      </div>
    </div>
  );
}
