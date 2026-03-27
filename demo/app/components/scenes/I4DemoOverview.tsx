"use client";

import { motion } from "framer-motion";
import Link from "next/link";

const fade = (delay: number) => ({
  initial: { opacity: 0, y: 20 } as const,
  animate: { opacity: 1, y: 0 } as const,
  transition: { delay, type: "spring" as const, stiffness: 300, damping: 30 },
});

const STEPS = [
  { num: "1", label: "Data & Query", desc: "Pick a semantic query and plan preference" },
  { num: "2", label: "Logical Plans", desc: "Explore generated operator DAGs" },
  { num: "3", label: "Physical Compilation", desc: "Inspect data-aware routing per operator" },
  { num: "4", label: "Optimization", desc: "Run Bayesian optimization across plans" },
  { num: "5", label: "Results", desc: "Compare against baselines" },
];

export default function I4DemoOverview() {
  return (
    <div className="flex flex-col items-center justify-center h-full px-6">
      <div className="max-w-4xl w-full space-y-8">
        <motion.div className="text-center space-y-3" {...fade(0)}>
          <h1 className="text-5xl font-bold tracking-tight text-gray-900">
            Interactive Demo
          </h1>
          <p className="text-xl text-gray-500">
            Walk through the full CADENZA pipeline on an e-commerce brand-matching query.
          </p>
        </motion.div>

        <motion.div className="flex items-start justify-center gap-3" {...fade(0.15)}>
          {STEPS.map((step, i) => (
            <div key={i} className="flex items-center gap-3">
              <motion.div
                className="flex flex-col items-center w-36 text-center"
                initial={{ opacity: 0, y: 16 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ delay: 0.2 + i * 0.08, type: "spring" as const, stiffness: 300, damping: 25 }}
              >
                <div className="w-10 h-10 rounded-full bg-[#0071e3]/10 border border-[#0071e3]/20 flex items-center justify-center text-[#0071e3] font-bold text-lg mb-2">
                  {step.num}
                </div>
                <div className="text-sm font-semibold text-gray-800">{step.label}</div>
                <div className="text-xs text-gray-500 mt-1">{step.desc}</div>
              </motion.div>
              {i < STEPS.length - 1 && (
                <motion.div className="text-gray-300 text-lg mt-3"
                  initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.25 + i * 0.08 }}>
                  →
                </motion.div>
              )}
            </div>
          ))}
        </motion.div>

        <motion.div className="flex justify-center" {...fade(0.5)}>
          <Link href="/demo"
            className="px-8 py-3 rounded-xl bg-[#0071e3] text-white text-lg font-medium hover:bg-[#0077ed] transition-colors">
            Let&apos;s try it →
          </Link>
        </motion.div>
      </div>
    </div>
  );
}
