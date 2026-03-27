"use client";

import { useState, useEffect } from "react";
import { motion, AnimatePresence } from "framer-motion";

const APPROACHES = [
  {
    id: "empty",
    label: "",
    icon: "?",
    color: "#9ca3af",
    bgColor: "#f9fafb",
    borderColor: "#e5e7eb",
    desc: "",
    quality: "", cost: "", latency: "",
    verdict: "",
  },
  {
    id: "llm",
    label: "LLM-based",
    icon: "🤖",
    color: "#ef4444",
    bgColor: "#fef2f2",
    borderColor: "#fca5a5",
    desc: "GPT-4.1 per pair",
    quality: "0.90", cost: "$11.36", latency: "~98min",
    verdict: "Accurate, but extremely slow and expensive at scale.",
  },
  {
    id: "emb",
    label: "Embedding-based",
    icon: "📐",
    color: "#f59e0b",
    bgColor: "#fffbeb",
    borderColor: "#fcd34d",
    desc: "CLIP cosine similarity",
    quality: "0.55", cost: "$0.01", latency: "10s",
    verdict: "Fast and cheap, but too coarse — can't isolate brand signals.",
  },
  {
    id: "cascade",
    label: "Cascades",
    icon: "🔗",
    color: "#6366f1",
    bgColor: "#eef2ff",
    borderColor: "#a5b4fc",
    desc: "Embed → filter → LLM fallback",
    quality: "0.84", cost: "$7.39", latency: "~64min",
    verdict: "Pre-filter helps, but embeddings aren't selective enough — most pairs still hit LLM.",
  },
];

export default function I0Problem({ subStep: subStepProp, onSubStepChange }: { subStep?: number; onSubStepChange?: (n: number) => void }) {
  const subStep = subStepProp ?? 0;
  const setSubStep = onSubStepChange ?? (() => {});
  const MAX_SUB = APPROACHES.length - 1; // 0=empty, 1=LLM, 2=Emb, 3=Cascade
  const approach = APPROACHES[subStep] || APPROACHES[0];

  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      if (e.key === "ArrowRight" || e.key === "ArrowDown") {
        if (subStep < MAX_SUB) {
          e.stopImmediatePropagation();
          e.preventDefault();
          setSubStep(subStep + 1);
        }
      }
      if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
        if (subStep > 0) {
          e.stopImmediatePropagation();
          e.preventDefault();
          setSubStep(subStep - 1);
        }
      }
    };
    window.addEventListener("keydown", handler, true);
    return () => window.removeEventListener("keydown", handler, true);
  }, [subStep, setSubStep, MAX_SUB]);

  return (
    <div className="flex flex-col items-center justify-center h-full px-6">
      <div className="max-w-5xl w-full space-y-5">
        <motion.div className="text-center space-y-2"
          initial={{ opacity: 0, y: 16 }} animate={{ opacity: 1, y: 0 }}>
          <h1 className="text-4xl font-bold tracking-tight text-gray-900">Monolithic Execution</h1>
          <p className="text-lg text-gray-500 max-w-3xl mx-auto">
            Existing engines process every tuple through a <span className="text-gray-800 font-semibold">fixed, general-purpose backend</span>.
          </p>
        </motion.div>

        {/* Input → Black Box → Output */}
        <motion.div className="flex items-center justify-center gap-0"
          initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.1 }}>

          {/* Input: DB tables */}
          <div className="w-40 flex-shrink-0">
            <div className="rounded-lg border border-gray-200 bg-white overflow-hidden shadow-sm">
              <div className="bg-gray-50 border-b border-gray-200 px-3 py-1.5 text-xs font-semibold text-gray-600 flex items-center gap-1.5">
                <svg className="w-3 h-3 text-gray-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                  <path strokeLinecap="round" strokeLinejoin="round" d="M4 7v10c0 2 3 4 8 4s8-2 8-4V7M4 7c0 2 3 4 8 4s8-2 8-4M4 7c0-2 3-4 8-4s8 2 8 4" />
                </svg>
                Input Tables
              </div>
              <div className="px-3 py-2 space-y-1.5">
                <div className="flex items-center gap-1.5">
                  <span className="text-blue-500 text-xs">📝</span>
                  <span className="text-xs font-mono text-gray-700">Descriptions</span>
                </div>
                <div className="flex items-center gap-1.5">
                  <span className="text-purple-500 text-xs">🖼️</span>
                  <span className="text-xs font-mono text-gray-700">Images</span>
                </div>
                <div className="text-[10px] text-gray-400 text-right">100 × 100</div>
              </div>
            </div>
          </div>

          {/* Arrow: Input → Box */}
          <div className="w-12 flex items-center justify-center">
            <motion.div className="text-gray-300 text-2xl"
              animate={{ x: [0, 4, 0] }}
              transition={{ duration: 1.5, repeat: Infinity }}>
              →
            </motion.div>
          </div>

          {/* Middle: Monolithic Box */}
          <AnimatePresence mode="wait">
            <motion.div key={approach.id}
              className="w-56 h-48 rounded-2xl border-2 flex flex-col items-center justify-center gap-2 shadow-md transition-colors"
              style={{ borderColor: approach.borderColor, backgroundColor: approach.bgColor }}
              initial={{ opacity: 0, scale: 0.95 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0, scale: 0.95 }}
              transition={{ duration: 0.25 }}>
              {subStep === 0 ? (
                <>
                  <div className="text-4xl text-gray-300">?</div>
                  <div className="text-sm text-gray-400">Select a backend</div>
                  <div className="text-xs text-gray-300">Press → to explore</div>
                </>
              ) : (
                <>
                  <div className="text-4xl">{approach.icon}</div>
                  <div className="text-base font-semibold" style={{ color: approach.color }}>{approach.label}</div>
                  <div className="text-xs text-gray-500">{approach.desc}</div>
                </>
              )}
            </motion.div>
          </AnimatePresence>

          {/* Arrow: Box → Output */}
          <div className="w-12 flex items-center justify-center">
            <motion.div className="text-gray-300 text-2xl"
              animate={{ x: [0, 4, 0] }}
              transition={{ duration: 1.5, repeat: Infinity, delay: 0.3 }}>
              →
            </motion.div>
          </div>

          {/* Output */}
          <div className="w-40 flex-shrink-0">
            <div className="rounded-lg border border-gray-200 bg-white overflow-hidden shadow-sm">
              <div className="bg-gray-50 border-b border-gray-200 px-3 py-1.5 text-xs font-semibold text-gray-600">
                Output: Matched Pairs
              </div>
              <div className="px-3 py-2 space-y-1">
                {subStep === 0 ? (
                  <div className="text-xs text-gray-300 text-center py-4">—</div>
                ) : (
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between">
                      <span className="text-xs text-gray-500">Quality</span>
                      <span className={`text-sm font-bold font-mono ${approach.quality === "0.90" ? "text-emerald-500" : approach.quality === "0.55" ? "text-red-500" : "text-orange-500"}`}>
                        {approach.quality}
                      </span>
                    </div>
                    <div className="flex items-center justify-between">
                      <span className="text-xs text-gray-500">Cost</span>
                      <span className={`text-sm font-bold font-mono ${approach.cost === "$0.01" ? "text-emerald-500" : "text-red-500"}`}>
                        {approach.cost}
                      </span>
                    </div>
                    <div className="flex items-center justify-between">
                      <span className="text-xs text-gray-500">Latency</span>
                      <span className={`text-sm font-bold font-mono ${approach.latency === "10s" ? "text-emerald-500" : "text-red-500"}`}>
                        {approach.latency}
                      </span>
                    </div>
                  </div>
                )}
              </div>
            </div>
          </div>
        </motion.div>

        {/* Verdict */}
        <AnimatePresence mode="wait">
          {subStep > 0 && (
            <motion.div key={approach.id} className="text-center"
              initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}>
              <p className="text-base text-gray-600 max-w-2xl mx-auto">{approach.verdict}</p>
            </motion.div>
          )}
        </AnimatePresence>

        {/* Root cause — shown after seeing all 3 */}
        {subStep === MAX_SUB && (
          <motion.div className="text-center" initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.3 }}>
            <p className="text-lg text-red-500 font-semibold max-w-2xl mx-auto">
              The root cause: these engines never decompose the intent into specialized sub-tasks.
            </p>
          </motion.div>
        )}
      </div>
    </div>
  );
}
