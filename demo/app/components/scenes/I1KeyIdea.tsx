"use client";

import { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";

const STEPS = [
  { label: "Is it a running shoe?", detail: "Product type", tool: "CLIP classifier", cost: "$0.001" },
  { label: "Is body black?", detail: "Color check", tool: "Color model", cost: "$0.001" },
  { label: "White soles?", detail: "Part attribute", tool: "Region crop", cost: "$0.001" },
  { label: "No visible logo?", detail: "Negation", tool: "Object detector", cost: "$0.002" },
  { label: "All conditions?", detail: "Combine", tool: "Boolean AND", cost: "free" },
];

export default function I1KeyIdea() {
  const [decomposed, setDecomposed] = useState(false);

  return (
    <div className="flex flex-col items-center justify-center h-full px-6">
      <div className="max-w-7xl w-full space-y-6">
        <motion.div className="text-center space-y-3"
          initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }}
          transition={{ type: "spring" as const, stiffness: 300, damping: 30 }}>
          <h1 className="text-5xl font-bold tracking-tight text-gray-900">
            What if we could decompose?
          </h1>
          <p className="text-xl text-gray-500 max-w-2xl mx-auto">
            A monolithic LLM call is a black box. Break it into steps, and each step becomes independently optimizable.
          </p>
        </motion.div>

        {/* Before / After */}
        <div className="flex flex-col items-center min-h-[260px] justify-center">
          <AnimatePresence mode="wait">
            {!decomposed ? (
              <motion.div key="before" className="flex flex-col items-center gap-4"
                initial={{ opacity: 0, scale: 0.9 }} animate={{ opacity: 1, scale: 1 }}
                exit={{ opacity: 0, scale: 0.85 }} transition={{ duration: 0.3 }}>
                <div className="text-sm uppercase tracking-wider text-gray-500 mb-2">Before: One LLM Call</div>
                <div className="relative px-14 py-6 rounded-2xl border-2 border-orange-500/30 bg-orange-500/[0.06]"
                  style={{ boxShadow: "0 0 40px rgba(249,115,22,0.1)" }}>
                  <div className="text-center space-y-2">
                    <div className="text-lg text-gray-600">Product Image →</div>
                    <div className="text-2xl font-mono font-semibold text-orange-400">GPT-4V</div>
                    <div className="text-base text-gray-500">→ &ldquo;Black, white soles, no logo?&rdquo; → Yes/No</div>
                  </div>
                  <div className="absolute -top-3 -right-3 px-3 py-1 rounded-full bg-red-500/20 border border-red-500/30 text-base font-mono text-red-500">
                    $0.01/image
                  </div>
                </div>
                <div className="text-sm text-gray-600">5,000 images × $0.01 = <span className="text-red-500 font-semibold">$50</span></div>
              </motion.div>
            ) : (
              <motion.div key="after" className="flex flex-col items-center gap-5"
                initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.3 }}>
                <div className="text-sm uppercase tracking-wider text-gray-500 mb-1">After: Step-by-Step Pipeline</div>
                <div className="flex items-center gap-2 flex-wrap justify-center">
                  {STEPS.map((step, i) => (
                    <div key={i} className="flex items-center gap-2">
                      <motion.div
                        className="px-4 py-3 rounded-xl border border-gray-200 bg-gray-50 text-center w-40"
                        initial={{ opacity: 0, y: 20 }}
                        animate={{ opacity: 1, y: 0 }}
                        transition={{ delay: i * 0.1, type: "spring" as const, stiffness: 300, damping: 25 }}>
                        <div className="text-base font-semibold text-gray-800 mb-0.5">{step.label}</div>
                        <div className="text-sm text-gray-500 mb-1.5">{step.detail}</div>
                        <div className="flex items-center justify-between">
                          <span className="text-[#0071e3] font-mono text-sm">{step.tool}</span>
                          <span className="text-emerald-600 font-mono text-sm font-semibold">{step.cost}</span>
                        </div>
                      </motion.div>
                      {i < STEPS.length - 1 && (
                        <motion.span className="text-gray-400 text-lg"
                          initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: i * 0.1 + 0.05 }}>
                          →
                        </motion.span>
                      )}
                    </div>
                  ))}
                </div>

                <motion.div className="flex items-center gap-5 text-sm"
                  initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.5 }}>
                  <div className="px-4 py-2 rounded-full bg-emerald-50 border border-emerald-200 font-mono text-emerald-700">
                    Total: $0.005/image → 5,000 = <span className="font-bold">$1.50</span>
                  </div>
                  <div className="text-gray-600">vs $50 → <span className="text-emerald-700 font-bold">33× cheaper</span></div>
                </motion.div>
              </motion.div>
            )}
          </AnimatePresence>
        </div>

        {/* Button */}
        <div className="flex justify-center">
          <motion.button onClick={() => setDecomposed(!decomposed)}
            className="px-7 py-3 rounded-xl text-lg font-medium transition-all"
            style={{ backgroundColor: decomposed ? "rgba(0,0,0,0.06)" : "#0071e3", color: decomposed ? "rgba(0,0,0,0.7)" : "white" }}
            whileHover={{ scale: 1.03 }} whileTap={{ scale: 0.97 }}
            initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.3 }}>
            {decomposed ? "← Reset" : "Decompose →"}
          </motion.button>
        </div>
      </div>
    </div>
  );
}
