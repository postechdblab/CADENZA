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
    icon: "openai",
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
    icon: "clip",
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
          <div className="w-48 flex-shrink-0">
            <div className="rounded-xl border border-gray-200 bg-white overflow-hidden shadow-sm">
              <div className="bg-gray-50 border-b border-gray-200 px-4 py-2 text-sm font-semibold text-gray-600 flex items-center gap-2">
                <svg className="w-4 h-4 text-gray-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                  <path strokeLinecap="round" strokeLinejoin="round" d="M4 7v10c0 2 3 4 8 4s8-2 8-4V7M4 7c0 2 3 4 8 4s8-2 8-4M4 7c0-2 3-4 8-4s8 2 8 4" />
                </svg>
                Input Tables
              </div>
              <div className="px-4 py-3 space-y-2">
                <div className="flex items-center gap-2">
                  <span className="text-lg">📝</span>
                  <span className="text-sm font-mono text-gray-700">Descriptions</span>
                </div>
                <div className="flex items-center gap-2">
                  <span className="text-lg">🖼️</span>
                  <span className="text-sm font-mono text-gray-700">Images</span>
                </div>
                <div className="text-xs text-gray-400 text-right">100 × 100 pairs</div>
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
              className="w-64 h-52 rounded-2xl border-2 flex flex-col items-center justify-center gap-2 shadow-md transition-colors"
              style={{ borderColor: approach.borderColor, backgroundColor: approach.bgColor }}
              initial={{ opacity: 0, scale: 0.95 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0, scale: 0.95 }}
              transition={{ duration: 0.25 }}>
              {subStep === 0 ? (
                <>
                  <div className="text-5xl text-gray-300">?</div>
                  <div className="text-base text-gray-400">Select a backend</div>
                  <div className="text-sm text-gray-300">Press → to explore</div>
                </>
              ) : (
                <>
                  <div className="w-14 h-14 flex items-center justify-center">
                    {approach.icon === "openai" ? (
                      <svg viewBox="0 0 24 24" className="w-12 h-12" fill="#10a37f">
                        <path d="M22.282 9.821a5.985 5.985 0 0 0-.516-4.91 6.046 6.046 0 0 0-6.51-2.9A6.065 6.065 0 0 0 4.981 4.18a5.985 5.985 0 0 0-3.998 2.9 6.046 6.046 0 0 0 .743 7.097 5.98 5.98 0 0 0 .51 4.911 6.051 6.051 0 0 0 6.515 2.9A5.985 5.985 0 0 0 13.26 24a6.056 6.056 0 0 0 5.772-4.206 5.99 5.99 0 0 0 3.997-2.9 6.056 6.056 0 0 0-.747-7.073zM13.26 22.43a4.476 4.476 0 0 1-2.876-1.04l.141-.081 4.779-2.758a.795.795 0 0 0 .392-.681v-6.737l2.02 1.168a.071.071 0 0 1 .038.052v5.583a4.504 4.504 0 0 1-4.494 4.494zM3.6 18.304a4.47 4.47 0 0 1-.535-3.014l.142.085 4.783 2.759a.771.771 0 0 0 .78 0l5.843-3.369v2.332a.08.08 0 0 1-.033.062L9.74 19.95a4.5 4.5 0 0 1-6.14-1.646zM2.34 7.896a4.485 4.485 0 0 1 2.366-1.973V11.6a.766.766 0 0 0 .388.676l5.815 3.355-2.02 1.168a.076.076 0 0 1-.071 0l-4.83-2.786A4.504 4.504 0 0 1 2.34 7.872zm16.597 3.855l-5.833-3.387L15.119 7.2a.076.076 0 0 1 .071 0l4.83 2.791a4.494 4.494 0 0 1-.676 8.105v-5.678a.79.79 0 0 0-.407-.667zm2.01-3.023l-.141-.085-4.774-2.782a.776.776 0 0 0-.785 0L9.409 9.23V6.897a.066.066 0 0 1 .028-.061l4.83-2.787a4.5 4.5 0 0 1 6.68 4.66zm-12.64 4.135l-2.02-1.164a.08.08 0 0 1-.038-.057V6.075a4.5 4.5 0 0 1 7.375-3.453l-.142.08L8.704 5.46a.795.795 0 0 0-.393.681zm1.097-2.365l2.602-1.5 2.607 1.5v2.999l-2.597 1.5-2.607-1.5z" />
                      </svg>
                    ) : approach.icon === "clip" ? (
                      <svg viewBox="0 0 24 24" className="w-12 h-12" fill="none" stroke="#f59e0b" strokeWidth={1.5}>
                        <circle cx="12" cy="12" r="9" />
                        <path d="M8 12h8M12 8v8" strokeLinecap="round" />
                        <path d="M9 9l6 6M15 9l-6 6" strokeLinecap="round" opacity={0.4} />
                      </svg>
                    ) : (
                      <span className="text-5xl">{approach.icon}</span>
                    )}
                  </div>
                  <div className="text-lg font-semibold" style={{ color: approach.color }}>{approach.label}</div>
                  <div className="text-base text-gray-500">{approach.desc}</div>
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
          <div className="w-48 flex-shrink-0">
            <div className="rounded-xl border border-gray-200 bg-white overflow-hidden shadow-sm">
              <div className="bg-gray-50 border-b border-gray-200 px-4 py-2 text-sm font-semibold text-gray-600">
                Performance
              </div>
              <div className="px-4 py-3">
                {subStep === 0 ? (
                  <div className="text-sm text-gray-300 text-center py-6">—</div>
                ) : (
                  <div className="space-y-2.5">
                    <div className="flex items-center justify-between">
                      <span className="text-sm text-gray-500">Quality</span>
                      <span className={`text-lg font-bold font-mono ${approach.quality === "0.90" ? "text-emerald-500" : approach.quality === "0.55" ? "text-red-500" : "text-orange-500"}`}>
                        {approach.quality}
                      </span>
                    </div>
                    <div className="flex items-center justify-between">
                      <span className="text-sm text-gray-500">Cost</span>
                      <span className={`text-lg font-bold font-mono ${approach.cost === "$0.01" ? "text-emerald-500" : "text-red-500"}`}>
                        {approach.cost}
                      </span>
                    </div>
                    <div className="flex items-center justify-between">
                      <span className="text-sm text-gray-500">Latency</span>
                      <span className={`text-lg font-bold font-mono ${approach.latency === "10s" ? "text-emerald-500" : "text-red-500"}`}>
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
            <p className="text-lg text-red-500 font-semibold max-w-4xl mx-auto">
              The root cause: these engines never decompose the intent into specialized sub-tasks.
            </p>
          </motion.div>
        )}
      </div>
    </div>
  );
}
