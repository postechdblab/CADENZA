"use client";

import { motion } from "framer-motion";
import Link from "next/link";

const fade = (delay: number) => ({
  initial: { opacity: 0, y: 20 } as const,
  animate: { opacity: 1, y: 0 } as const,
  transition: { delay, type: "spring" as const, stiffness: 300, damping: 30 },
});

const S1_STEPS = [
  { num: "a", label: "Query Builder", desc: "Select dataset, pick a SemJoin preset, set preference to Balanced" },
  { num: "b", label: "Logical Plans", desc: "Generate 3 decomposition strategies + monolithic baselines" },
  { num: "c", label: "Physical Plans", desc: "Inspect routed ensembles, toggle backends per operator" },
  { num: "d", label: "BO Tuning", desc: "Tune routing thresholds, compare against baselines" },
];

const S2_STEPS = [
  { num: "e", label: "Re-optimize", desc: "Switch preference to Budget and re-run optimization" },
  { num: "f", label: "Compare Runs", desc: "Side-by-side: Balanced → Plan C wins, Budget → Plan A wins" },
];

export default function I4DemoOverview() {
  return (
    <div className="flex flex-col items-center justify-center h-full px-6">
      <div className="max-w-5xl w-full space-y-7">
        <motion.div className="text-center space-y-2" {...fade(0)}>
          <h1 className="text-5xl font-bold tracking-tight text-gray-900">
            Demo Walkthrough
          </h1>
          <p className="text-lg text-gray-500 max-w-3xl mx-auto">
            Two scenarios on the E-Commerce brand-matching query.
          </p>
        </motion.div>

        {/* S1 */}
        <motion.div className="space-y-3" {...fade(0.1)}>
          <div className="flex items-center gap-2">
            <div className="px-2.5 py-1 rounded-md bg-[#0071e3]/10 text-[#0071e3] text-sm font-bold">S1</div>
            <span className="text-base font-semibold text-gray-800">One Intent, Three Strategies</span>
          </div>
          <div className="flex items-start justify-center gap-2">
            {S1_STEPS.map((step, i) => (
              <div key={i} className="flex items-center gap-2">
                <motion.div
                  className="flex flex-col items-center w-40 text-center"
                  initial={{ opacity: 0, y: 12 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ delay: 0.15 + i * 0.07 }}
                >
                  <div className="w-9 h-9 rounded-full bg-[#0071e3]/10 border border-[#0071e3]/20 flex items-center justify-center text-[#0071e3] font-bold text-base mb-1.5">
                    {step.num}
                  </div>
                  <div className="text-sm font-semibold text-gray-800">{step.label}</div>
                  <div className="text-xs text-gray-500 mt-1 leading-snug">{step.desc}</div>
                </motion.div>
                {i < S1_STEPS.length - 1 && (
                  <motion.div className="text-gray-300 text-lg mt-2"
                    initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.2 + i * 0.07 }}>
                    →
                  </motion.div>
                )}
              </div>
            ))}
          </div>
        </motion.div>

        {/* S2 */}
        <motion.div className="space-y-3" {...fade(0.35)}>
          <div className="flex items-center gap-2">
            <div className="px-2.5 py-1 rounded-md bg-[#bf5af2]/10 text-[#bf5af2] text-sm font-bold">S2</div>
            <span className="text-base font-semibold text-gray-800">Preference Changes Plan</span>
          </div>
          <div className="flex items-start justify-center gap-2">
            {S2_STEPS.map((step, i) => (
              <div key={i} className="flex items-center gap-2">
                <motion.div
                  className="flex flex-col items-center w-52 text-center"
                  initial={{ opacity: 0, y: 12 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ delay: 0.4 + i * 0.07 }}
                >
                  <div className="w-9 h-9 rounded-full bg-[#bf5af2]/10 border border-[#bf5af2]/20 flex items-center justify-center text-[#bf5af2] font-bold text-base mb-1.5">
                    {step.num}
                  </div>
                  <div className="text-sm font-semibold text-gray-800">{step.label}</div>
                  <div className="text-xs text-gray-500 mt-1 leading-snug">{step.desc}</div>
                </motion.div>
                {i < S2_STEPS.length - 1 && (
                  <motion.div className="text-gray-300 text-lg mt-2"
                    initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.45 + i * 0.07 }}>
                    →
                  </motion.div>
                )}
              </div>
            ))}
          </div>
        </motion.div>

        <motion.div className="flex justify-center" {...fade(0.55)}>
          <Link href="/demo"
            className="px-8 py-3 rounded-xl bg-[#0071e3] text-white text-lg font-medium hover:bg-[#0077ed] transition-colors">
            Let&apos;s try it →
          </Link>
        </motion.div>
      </div>
    </div>
  );
}
