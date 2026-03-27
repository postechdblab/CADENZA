"use client";

import { motion } from "framer-motion";

const fade = (delay: number) => ({
  initial: { opacity: 0, y: 20 } as const,
  animate: { opacity: 1, y: 0 } as const,
  transition: { delay, type: "spring" as const, stiffness: 300, damping: 30 },
});

export default function I0Problem() {
  return (
    <div className="flex flex-col items-center justify-center h-full px-6">
      <div className="max-w-7xl w-full space-y-5">
        {/* Title */}
        <motion.div className="text-center space-y-2" {...fade(0)}>
          <h1 className="text-5xl font-bold tracking-tight text-gray-900">
            Existing Approaches
          </h1>
          <p className="text-xl text-gray-500 max-w-3xl mx-auto">
            Current engines treat semantic operators as <span className="text-gray-800 font-semibold">monolithic executions</span> — one fixed strategy for all inputs.
          </p>
        </motion.div>

        {/* Two approaches */}
        <motion.div className="grid grid-cols-2 gap-5 max-w-6xl mx-auto" {...fade(0.15)}>
          {/* Method A: LLM-based */}
          <div className="rounded-xl border border-red-200 bg-red-50/50 p-5 space-y-4">
            <div className="text-lg font-semibold text-red-500">LLM-based</div>
            <p className="text-sm text-gray-600">
              Route every input pair to a general-purpose LLM (e.g., GPT-4V). High accuracy, but enormous cost at scale.
            </p>
            <div className="rounded-lg bg-red-100/50 border border-red-200 p-3 font-mono text-sm text-center">
              For each (desc, image) pair → <span className="text-red-500 font-bold">GPT-4V</span> → &ldquo;Same brand?&rdquo;
            </div>
            <div className="grid grid-cols-3 gap-2 text-center">
              <div>
                <div className="text-xs text-gray-500">Quality</div>
                <div className="text-xl font-bold font-mono text-emerald-500">0.90</div>
              </div>
              <div>
                <div className="text-xs text-gray-500">Cost (10K pairs)</div>
                <div className="text-xl font-bold font-mono text-red-500">$11.36</div>
              </div>
              <div>
                <div className="text-xs text-gray-500">Latency</div>
                <div className="text-xl font-bold font-mono text-red-500">~98min</div>
              </div>
            </div>
          </div>

          {/* Method B: Embedding */}
          <div className="rounded-xl border border-orange-200 bg-orange-50/50 p-5 space-y-4">
            <div className="text-lg font-semibold text-orange-500">Embedding-based</div>
            <p className="text-sm text-gray-600">
              Encode both sides with CLIP and compare via cosine similarity. Fast and cheap, but a single embedding cannot isolate brand signals.
            </p>
            <div className="rounded-lg bg-orange-100/50 border border-orange-200 p-3 font-mono text-sm text-center">
              CLIP(desc) ↔ CLIP(image) → cosine ≥ θ?
            </div>
            <div className="grid grid-cols-3 gap-2 text-center">
              <div>
                <div className="text-xs text-gray-500">Quality</div>
                <div className="text-xl font-bold font-mono text-red-500">0.55</div>
              </div>
              <div>
                <div className="text-xs text-gray-500">Cost (10K pairs)</div>
                <div className="text-xl font-bold font-mono text-emerald-500">$0.01</div>
              </div>
              <div>
                <div className="text-xs text-gray-500">Latency</div>
                <div className="text-xl font-bold font-mono text-emerald-500">10s</div>
              </div>
            </div>
          </div>
        </motion.div>

        {/* Key message */}
        <motion.div className="text-center space-y-2 max-w-3xl mx-auto" {...fade(0.3)}>
          <p className="text-lg text-gray-700 font-medium">
            The root cause: engines lack <span className="text-red-500">intent-internal awareness</span> to decompose complex intents into specialized strategies.
          </p>
          <p className="text-base text-gray-500">
            A smaller LLM is still costly at scale. An embedding is too coarse to capture brand-specific nuances.
          </p>
        </motion.div>
      </div>
    </div>
  );
}
