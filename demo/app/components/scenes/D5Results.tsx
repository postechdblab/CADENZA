"use client";

import React, { useState, useRef } from "react";
import { motion, AnimatePresence } from "framer-motion";
import Link from "next/link";
import { PLANS, OP_CATEGORIES, OPERATOR_ROUTERS, NON_ROUTABLE_OPS, PLAN_COLORS, getActivePlanIds, getActivePlans, enterComparisonMode, type OpCategory } from "@/app/lib/data";

const fade = (delay: number) => ({
  initial: { opacity: 0, y: 16 } as const,
  animate: { opacity: 1, y: 0 } as const,
  transition: { delay, type: "spring" as const, stiffness: 300, damping: 30 },
});

// ══════════════════════════════════════════════════════════════════════════════
// COST MODEL — all values computed from base measurements + routing ratios
// ══════════════════════════════════════════════════════════════════════════════

// ── Base measurements (Azure, 2026-03-27) ────────────────────────────────────
const N_PRODUCTS = 100;
const N_PAIRS = N_PRODUCTS * N_PRODUCTS; // 10,000

const LLM_COST_PER_PAIR = 0.001136;     // GPT-4.1: 556 in × $2/1M + 3 out × $8/1M (full HTML + image low)
const LLM_THROUGHPUT = 1.7;             // calls/sec @ 20 parallel (measured)
const LLM_QUALITY = 0.95;              // per-call quality when LLM handles it

const EMB_COST_PER_CALL = 0.000001;     // text-embedding-3-small
const EMB_THROUGHPUT = 20.4;            // calls/sec @ 20 parallel

const GPU_COST_PER_SEC = 0.1 / 3600;   // $0.1/hour GPU assumption

// ── Per-backend specs: { throughput (calls/sec), cost/call ($), quality } ─────
const BACKENDS: Record<string, { tp: number; cost: number; q: number }> = {
  regex:      { tp: 100000, cost: 0,                              q: 0.80 },
  bert_ner:   { tp: 3000,   cost: (1/3000) * GPU_COST_PER_SEC,   q: 0.92 },
  blip2:      { tp: 8,      cost: (1/8) * GPU_COST_PER_SEC,      q: 0.85 },
  tesseract:  { tp: 5,      cost: 0,                              q: 0.70 },
  easyocr:    { tp: 7,      cost: (1/7) * GPU_COST_PER_SEC,      q: 0.88 },
  yolo:       { tp: 200,    cost: (1/200) * GPU_COST_PER_SEC,     q: 0.82 },
  gdino:      { tp: 30,     cost: (1/30) * GPU_COST_PER_SEC,      q: 0.93 },
  deberta:    { tp: 1500,   cost: (1/1500) * GPU_COST_PER_SEC,    q: 0.90 },
  str_match:  { tp: 500000, cost: 0,                              q: 0.75 },
  tfidf:      { tp: 50000,  cost: 0,                              q: 0.72 },
  crossenc:   { tp: 1000,   cost: (1/1000) * GPU_COST_PER_SEC,    q: 0.88 },
  clip_cos:   { tp: 5000,   cost: (1/5000) * GPU_COST_PER_SEC,    q: 0.80 },
  siglip:     { tp: 800,    cost: (1/800) * GPU_COST_PER_SEC,     q: 0.90 },
  llm:        { tp: LLM_THROUGHPUT, cost: LLM_COST_PER_PAIR,      q: LLM_QUALITY },
};

// ── Operator routing specs ───────────────────────────────────────────────────
// Each operator: { count: number of calls, routing: [{ backend, ratio }] }
type OpSpec = { count: number; routing: { backend: string; ratio: number }[] };

function calcOp(spec: OpSpec) {
  let cost = 0, time = 0, qualWeighted = 0;
  for (const r of spec.routing) {
    const b = BACKENDS[r.backend];
    const calls = spec.count * r.ratio;
    cost += calls * b.cost;
    time += calls / b.tp;
    qualWeighted += r.ratio * b.q;
  }
  return { cost, time, quality: qualWeighted };
}

function calcPlan(ops: OpSpec[]) {
  let totalCost = 0, totalTime = 0;
  const qualities: number[] = [];
  for (const op of ops) {
    const r = calcOp(op);
    totalCost += r.cost;
    totalTime += r.time;
    qualities.push(r.quality);
  }
  // Plan quality = geometric mean of per-operator qualities
  const avgQ = Math.pow(qualities.reduce((a, b) => a * b, 1), 1 / qualities.length);
  return { cost: totalCost, time: totalTime, quality: avgQ };
}

function fmt$(v: number) { return v < 0.01 ? `$${v.toFixed(4)}` : `$${v.toFixed(2)}`; }
function fmtTime(s: number) { return s >= 120 ? `~${Math.round(s / 60)}min` : `${Math.round(s)}s`; }

// ── Plan A: Caption + NER + NLI ──────────────────────────────────────────────
const planAOps: OpSpec[] = [
  { count: N_PRODUCTS, routing: [{ backend: "regex", ratio: 0.90 }, { backend: "bert_ner", ratio: 0.08 }, { backend: "llm", ratio: 0.02 }] },
  { count: N_PRODUCTS, routing: [{ backend: "blip2", ratio: 0.80 }, { backend: "llm", ratio: 0.20 }] },
  { count: N_PAIRS,    routing: [{ backend: "str_match", ratio: 0.85 }, { backend: "deberta", ratio: 0.12 }, { backend: "llm", ratio: 0.03 }] },
];
const planA = calcPlan(planAOps);

// ── Plan B: OCR + NER + TextSim ──────────────────────────────────────────────
const planBOps: OpSpec[] = [
  { count: N_PRODUCTS, routing: [{ backend: "regex", ratio: 0.90 }, { backend: "bert_ner", ratio: 0.08 }, { backend: "llm", ratio: 0.02 }] },
  { count: N_PRODUCTS, routing: [{ backend: "tesseract", ratio: 0.70 }, { backend: "easyocr", ratio: 0.22 }, { backend: "llm", ratio: 0.08 }] },
  { count: N_PAIRS,    routing: [{ backend: "tfidf", ratio: 0.80 }, { backend: "crossenc", ratio: 0.15 }, { backend: "llm", ratio: 0.05 }] },
];
const planB = calcPlan(planBOps);

// ── Plan C: ObjDetect + NER + TxtImgSim ──────────────────────────────────────
const planCOps: OpSpec[] = [
  { count: N_PRODUCTS, routing: [{ backend: "regex", ratio: 0.90 }, { backend: "bert_ner", ratio: 0.08 }, { backend: "llm", ratio: 0.02 }] },
  { count: N_PRODUCTS, routing: [{ backend: "yolo", ratio: 0.85 }, { backend: "gdino", ratio: 0.12 }, { backend: "llm", ratio: 0.03 }] },
  { count: N_PAIRS,    routing: [{ backend: "clip_cos", ratio: 0.75 }, { backend: "siglip", ratio: 0.18 }, { backend: "llm", ratio: 0.07 }] },
];
const planC = calcPlan(planCOps);

// ── Baseline calculations ────────────────────────────────────────────────────
const llmCost = N_PAIRS * LLM_COST_PER_PAIR;
const llmTime = N_PAIRS / LLM_THROUGHPUT;

const embCost = N_PRODUCTS * 2 * EMB_COST_PER_CALL;
const embTime = N_PRODUCTS * 2 / EMB_THROUGHPUT + 0.5;

// LLM-Cascades: quick text-only LLM (~48% cost, faster) on all → 40% full LLM
const cascCost = N_PAIRS * LLM_COST_PER_PAIR * 0.48 + N_PAIRS * 0.40 * LLM_COST_PER_PAIR;
const cascTime = N_PAIRS / (LLM_THROUGHPUT * 1.8) + N_PAIRS * 0.40 / LLM_THROUGHPUT; // text-only is 1.8× faster

// LLM-Embedding-Cascades: embed all → CLIP can't isolate brands → 65% LLM
const embCascCost = embCost + N_PAIRS * 0.65 * LLM_COST_PER_PAIR;
const embCascTime = embTime + N_PAIRS * 0.65 / LLM_THROUGHPUT;

const EXEC_RESULTS: Record<string, { quality: number; latency: string; cost: string }> = {
  planA: { quality: +planA.quality.toFixed(2), latency: fmtTime(planA.time), cost: fmt$(planA.cost) },
  planB: { quality: +planB.quality.toFixed(2), latency: fmtTime(planB.time), cost: fmt$(planB.cost) },
  planC: { quality: +planC.quality.toFixed(2), latency: fmtTime(planC.time), cost: fmt$(planC.cost) },
};

const BASELINE_RESULTS: Record<string, { quality: number; latency: string; cost: string; label: string }> = {
  "LLM-based":                { quality: 0.90, latency: fmtTime(llmTime),     cost: fmt$(llmCost),     label: "LLM-based" },
  "Embedding-based":          { quality: 0.55, latency: fmtTime(embTime),     cost: fmt$(embCost),     label: "Embedding-based" },
  "LLM-Cascades":             { quality: 0.88, latency: fmtTime(cascTime),    cost: fmt$(cascCost),    label: "LLM-Cascades" },
  "LLM-Embedding-Cascades":   { quality: 0.84, latency: fmtTime(embCascTime), cost: fmt$(embCascCost), label: "LLM-Embedding-Cascades" },
};

const MATCHED_RESULTS = [
  { descId: "10102", descText: "Reebok Verona Supreme 2 — lightweight running shoe with KineticFit panels, mesh ventilation...", imgId: "10102", score: 0.94 },
  { descId: "10579", descText: "Puma Men Black Polo Tshirt — 100% cotton, ribbed and tipped collar, buttoned chest placket...", imgId: "10579", score: 0.91 },
  { descId: "14737", descText: "Arrow Men Stripes Grey Shirt — formal striped shirt, cotton blend, full sleeves...", imgId: "14737", score: 0.87 },
  { descId: "5299", descText: "Reebok Unisex Red Backpack — durable construction, padded shoulder straps...", imgId: "5299", score: 0.85 },
];

export default function D5Results({ onGoTo }: { onNext?: () => void; onGoTo?: (step: number) => void }) {
  const planIds = getActivePlanIds();
  const allPlans = getActivePlans();
  const cadenzaIds = planIds.filter(id => {
    const p = allPlans[id];
    return p && !p.nodes.some(n => n.label === "SemJoin" || n.label === "SemFilter");
  });
  const competitorIds = planIds.filter(id => !cadenzaIds.includes(id));

  // Winner = best CADENZA plan (planC if available)
  const winnerId = cadenzaIds.includes("planC") ? "planC" : cadenzaIds[0];
  const winner = allPlans[winnerId] || PLANS[winnerId];
  const winnerResult = EXEC_RESULTS[winnerId] || { quality: 0.89, latency: "62s", cost: "$0.95" };

  const [executed, setExecuted] = useState(false);
  const [progress, setProgress] = useState(0);
  const [baselinesRunning, setBaselinesRunning] = useState(false);
  const [baselinesDone, setBaselinesDone] = useState<string[]>([]);
  const [selectedOp, setSelectedOp] = useState<string | null>(null);
  const timersRef = useRef<NodeJS.Timeout[]>([]);

  const startExecution = () => {
    setExecuted(false);
    setProgress(0);
    const interval = setInterval(() => {
      setProgress(prev => {
        if (prev >= 100) { clearInterval(interval); setExecuted(true); return 100; }
        return prev + 2;
      });
    }, 60);
  };

  const runBaselines = () => {
    setBaselinesRunning(true);
    setBaselinesDone([]);
    const keys = Object.keys(BASELINE_RESULTS);
    keys.forEach((key, i) => {
      const t = setTimeout(() => {
        setBaselinesDone(prev => [...prev, key]);
        if (i === keys.length - 1) setBaselinesRunning(false);
      }, (i + 1) * 800);
      timersRef.current.push(t);
    });
  };

  React.useEffect(() => { startExecution(); return () => timersRef.current.forEach(clearTimeout); }, []);

  return (
    <div className="flex flex-col items-center h-full px-6 overflow-y-auto">
      <div className="max-w-7xl w-full space-y-4 py-3">
        <motion.div {...fade(0)}>
          <h1 className="text-4xl font-bold tracking-tight text-gray-900 text-center">Execution Results</h1>
        </motion.div>

        {/* Execution progress */}
        {!executed && (
          <motion.div className="rounded-xl border border-gray-200 bg-gray-50 p-4 space-y-2"
            initial={{ opacity: 0 }} animate={{ opacity: 1 }}>
            <div className="flex items-center justify-between text-sm text-gray-600">
              <span>Executing {winner?.name || "Plan C"} on 100 products...</span>
              <span className="font-mono">{progress}%</span>
            </div>
            <div className="h-2 bg-gray-100 rounded-full overflow-hidden">
              <div className="h-full bg-[#0071e3] rounded-full transition-all duration-100" style={{ width: `${progress}%` }} />
            </div>
          </motion.div>
        )}

        {executed && (<>
          {/* CADENZA Result */}
          <motion.div {...fade(0.1)} className="rounded-xl border border-emerald-200 bg-emerald-50/50 p-4">
            <div className="flex items-center gap-3 mb-3">
              <span className="text-2xl">🏆</span>
              <div>
                <div className="text-lg font-semibold text-gray-900">{winner?.name}: {winner?.subtitle}</div>
                <div className="text-sm text-gray-600">{winner?.description}</div>
              </div>
            </div>
            <div className="grid grid-cols-3 gap-4">
              {[
                { label: "Quality (F1)", value: String(winnerResult.quality), color: "#34c759" },
                { label: "Latency (10K pairs)", value: winnerResult.latency, color: "#0071e3" },
                { label: "Cost (10K pairs)", value: winnerResult.cost, color: "#bf5af2" },
              ].map(m => (
                <div key={m.label} className="text-center">
                  <div className="text-3xl font-bold font-mono" style={{ color: m.color }}>{m.value}</div>
                  <div className="text-sm text-gray-500 mt-0.5">{m.label}</div>
                </div>
              ))}
            </div>
          </motion.div>

          {/* Sample matched results */}
          <motion.div {...fade(0.2)} className="rounded-xl border border-gray-200 bg-gray-50/50 p-4">
            <div className="text-sm text-gray-500 mb-3">Sample Matched Pairs — Description ↔ Image</div>
            <div className="space-y-2">
              {MATCHED_RESULTS.map((pair, i) => (
                <motion.div key={i} className="flex items-center gap-4 px-3 py-2 rounded-lg border border-gray-200 bg-white"
                  initial={{ opacity: 0, x: -10 }} animate={{ opacity: 1, x: 0 }} transition={{ delay: 0.3 + i * 0.1 }}>
                  <div className="flex-1">
                    <div className="text-xs text-gray-400 mb-0.5">Description #{pair.descId}</div>
                    <div className="text-sm text-gray-700 leading-snug">{pair.descText}</div>
                  </div>
                  <div className="flex flex-col items-center gap-0.5 px-2">
                    <span className="text-gray-300">↔</span>
                    <span className="text-base font-mono font-bold text-emerald-500">{pair.score}</span>
                  </div>
                  <div className="flex-shrink-0">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img src={`/images/${pair.imgId}.jpg`} alt={`Product ${pair.imgId}`}
                      className="w-16 h-16 rounded-lg object-cover border border-gray-200" />
                  </div>
                </motion.div>
              ))}
            </div>
          </motion.div>

          {/* Run Baselines button */}
          {baselinesDone.length === 0 && !baselinesRunning && competitorIds.length > 0 && (
            <motion.div {...fade(0.4)} className="flex justify-center">
              <button onClick={runBaselines}
                className="px-6 py-2.5 rounded-xl border border-gray-400 text-gray-700 text-sm font-medium hover:bg-gray-50 transition-all">
                Run Baselines for Comparison
              </button>
            </motion.div>
          )}

          {/* Comparison table — grows as baselines complete */}
          {(baselinesDone.length > 0 || baselinesRunning) && (
            <motion.div {...fade(0)} className="rounded-xl border border-gray-200 bg-gray-50/50 p-4">
              <div className="text-sm font-semibold text-gray-700 mb-3">Comparison — 100 Products</div>
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-gray-200">
                    <th className="text-left py-2 text-gray-500 font-medium">Method</th>
                    <th className="text-right py-2 text-gray-500 font-medium">Quality</th>
                    <th className="text-right py-2 text-gray-500 font-medium">Latency</th>
                    <th className="text-right py-2 text-gray-500 font-medium">Cost</th>
                  </tr>
                </thead>
                <tbody>
                  {/* CADENZA winner row */}
                  <tr className="border-b border-emerald-100 bg-emerald-50/30">
                    <td className="py-2 font-semibold text-emerald-700">{winner?.name} (CADENZA) 🏆</td>
                    <td className="py-2 text-right font-mono font-bold text-emerald-600">{winnerResult.quality}</td>
                    <td className="py-2 text-right font-mono text-gray-600">{winnerResult.latency}</td>
                    <td className="py-2 text-right font-mono text-gray-600">{winnerResult.cost}</td>
                  </tr>
                  {/* Baseline rows — appear one by one */}
                  <AnimatePresence>
                    {baselinesDone.map(key => {
                      const r = BASELINE_RESULTS[key];
                      return (
                        <motion.tr key={key} className="border-b border-gray-100"
                          initial={{ opacity: 0, x: -20 }} animate={{ opacity: 1, x: 0 }}>
                          <td className="py-2 text-gray-700">{r.label}</td>
                          <td className={`py-2 text-right font-mono ${r.quality > winnerResult.quality ? "text-orange-500 font-bold" : "text-gray-500"}`}>{r.quality}</td>
                          <td className="py-2 text-right font-mono text-gray-500">{r.latency}</td>
                          <td className="py-2 text-right font-mono text-gray-500">{r.cost}</td>
                        </motion.tr>
                      );
                    })}
                  </AnimatePresence>
                  {baselinesRunning && (
                    <tr>
                      <td colSpan={4} className="py-2 text-center text-gray-400 text-xs">
                        <span className="inline-block w-3 h-3 rounded-full border-2 border-gray-300 border-t-gray-500 animate-spin mr-2 align-middle" />
                        Running baselines...
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </motion.div>
          )}

          {/* Try different priority */}
          <motion.div {...fade(0.5)} className="text-center space-y-2">
            <div className="text-sm text-gray-500">Want to explore different trade-offs?</div>
            <button onClick={() => {
                enterComparisonMode({
                  priority: "balanced",
                  winnerId,
                  winnerName: winner?.name || "Plan C",
                  quality: winnerResult.quality,
                  latency: parseFloat(winnerResult.latency),
                  cost: parseFloat(winnerResult.cost.replace("$", "")),
                  utility: 0,
                });
                onGoTo?.(4); // Go to Optimize (step index 4)
              }}
              className="inline-block px-5 py-2 rounded-xl border border-gray-300 text-sm text-gray-600 hover:text-gray-800 hover:border-gray-400 transition-all">
              ↩ Change Priority & Re-optimize
            </button>
          </motion.div>
        </>)}
      </div>
    </div>
  );
}
