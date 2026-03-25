"use client";

import React, { useState } from "react";
import { motion } from "framer-motion";
import Link from "next/link";
import { PLANS, OP_CATEGORIES, OPERATOR_ROUTERS, NON_ROUTABLE_OPS, type OpCategory } from "@/app/lib/data";

const fade = (delay: number) => ({
  initial: { opacity: 0, y: 16 } as const,
  animate: { opacity: 1, y: 0 } as const,
  transition: { delay, type: "spring" as const, stiffness: 300, damping: 30 },
});

const WINNER = PLANS.planC;

// Mock final router distributions after BO
const FINAL_ROUTER: Record<string, number[]> = {
  OpTextSplit: [55, 45],
  OpTextNER: [48, 38, 14],
  OpImgCls: [42, 40, 18],
  OpTextNLI: [35, 45, 20],
  OpImgVQA: [60, 40],
};

const MATCHED_RESULTS = [
  { descId: "10102", descText: "Reebok Verona Supreme 2 — lightweight running shoe with KineticFit panels, mesh ventilation...", imgId: "10102", score: 0.94 },
  { descId: "10579", descText: "Puma Men Black Polo Tshirt — 100% cotton, ribbed and tipped collar, buttoned chest placket...", imgId: "10579", score: 0.91 },
  { descId: "14737", descText: "Arrow Men Stripes Grey Shirt — formal striped shirt, cotton blend, full sleeves...", imgId: "14737", score: 0.87 },
  { descId: "5299", descText: "Reebok Unisex Red Backpack — durable construction, padded shoulder straps...", imgId: "5299", score: 0.85 },
];

// Full dataset execution metrics (5,000 products)
const FULL_METRICS = { quality: "0.89", latency: "62s", cost: "$0.95" };

export default function D5Results() {
  const [selectedOp, setSelectedOp] = useState<string | null>(null);
  const [executed, setExecuted] = useState(false);
  const [progress, setProgress] = useState(0);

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

  // Auto-start on mount
  React.useEffect(() => { startExecution(); }, []);

  return (
    <div className="flex flex-col items-center h-full px-6 overflow-y-auto">
      <div className="max-w-7xl w-full space-y-4 py-3">
        <motion.div className="" {...fade(0)}>
          <h1 className="text-4xl font-bold tracking-tight text-gray-900 text-center">Execution Results</h1>
        </motion.div>

        {/* Execution progress */}
        {!executed && (
          <motion.div className="rounded-xl border border-gray-200 bg-gray-50 p-4 space-y-2"
            initial={{ opacity: 0 }} animate={{ opacity: 1 }}>
            <div className="flex items-center justify-between text-sm text-gray-600">
              <span>Executing optimized Plan C on 5,000 products...</span>
              <span className="font-mono">{progress}%</span>
            </div>
            <div className="h-2 bg-gray-100 rounded-full overflow-hidden">
              <div className="h-full bg-[#0071e3] rounded-full transition-all duration-100" style={{ width: `${progress}%` }} />
            </div>
          </motion.div>
        )}

        {/* Winner + metrics — shown after execution */}
        {executed && (<>

        <motion.div {...fade(0.1)} className="rounded-xl border border-emerald-200 bg-emerald-50/50 p-4">
          <div className="flex items-center gap-3 mb-3">
            <span className="text-2xl">🏆</span>
            <div>
              <div className="text-lg font-semibold text-gray-900">{WINNER.name}: {WINNER.subtitle}</div>
              <div className="text-sm text-gray-600">{WINNER.description}</div>
            </div>
          </div>
          <div className="grid grid-cols-3 gap-4">
            {[
              { label: "Quality (F1)", value: FULL_METRICS.quality, color: "#34c759" },
              { label: "Latency (5K)", value: FULL_METRICS.latency, color: "#0071e3" },
              { label: "Cost (5K)", value: FULL_METRICS.cost, color: "#bf5af2" },
            ].map(m => (
              <div key={m.label} className="text-center">
                <div className="text-3xl font-bold font-mono" style={{ color: m.color }}>{m.value}</div>
                <div className="text-sm text-gray-500 mt-0.5">{m.label}</div>
              </div>
            ))}
          </div>
        </motion.div>

        {/* Sample matched results with real images */}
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
                  <span className="text-gray-300">⟷</span>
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

        {/* Final plan DAG with clickable router results */}
        <motion.div {...fade(0.4)} className="rounded-xl border border-gray-200 bg-gray-50/50 p-4">
          <div className="text-sm text-gray-500 mb-3">Optimized Plan — click operators to see final routing</div>
          <div className="flex flex-wrap gap-2 items-center mb-3">
            {WINNER.nodes.map((node, i) => {
              const cat = OP_CATEGORIES[node.category as OpCategory];
              const hasRouter = !NON_ROUTABLE_OPS.has(node.label) && OPERATOR_ROUTERS[node.label];
              const isSelected = selectedOp === node.label;
              return (
                <div key={node.id} className="flex items-center gap-2">
                  <button
                    onClick={() => hasRouter && setSelectedOp(isSelected ? null : node.label)}
                    className={`px-3 py-1.5 rounded-lg border text-sm font-mono font-semibold transition-all ${
                      isSelected ? "ring-2 ring-gray-400" : ""
                    } ${hasRouter ? "cursor-pointer hover:shadow-sm" : "opacity-40 cursor-default"}`}
                    style={{ borderColor: cat.color + "30", backgroundColor: cat.color + "08", color: cat.color }}>
                    {node.label}
                  </button>
                  {i < WINNER.nodes.length - 1 && <span className="text-gray-300">→</span>}
                </div>
              );
            })}
          </div>

          {/* Router detail for selected operator */}
          {selectedOp && OPERATOR_ROUTERS[selectedOp] && (() => {
            const router = OPERATOR_ROUTERS[selectedOp];
            const dist = FINAL_ROUTER[selectedOp] || router.backends.map(() => Math.round(100 / router.backends.length));
            return (
              <motion.div className="rounded-lg border border-gray-200 bg-white p-3 space-y-2"
                initial={{ opacity: 0, y: -5 }} animate={{ opacity: 1, y: 0 }}>
                <div className="flex items-center justify-between">
                  <span className="text-base font-semibold text-gray-800">{router.title}</span>
                  <button onClick={() => setSelectedOp(null)} className="text-gray-400 hover:text-gray-600">×</button>
                </div>
                <div className="text-sm text-gray-600">{router.desc}</div>
                <div className="flex h-3 rounded-full overflow-hidden">
                  {router.backends.map((b, bi) => (
                    <div key={bi} className="h-full" style={{ width: `${dist[bi]}%`, backgroundColor: b.color }} />
                  ))}
                </div>
                <div className="flex gap-3">
                  {router.backends.map((b, bi) => (
                    <div key={bi} className="flex items-center gap-1.5 text-sm">
                      <div className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: b.color }} />
                      <span style={{ color: b.color }} className="font-medium">{b.name}</span>
                      <span className="font-mono font-bold" style={{ color: b.color }}>{dist[bi]}%</span>
                    </div>
                  ))}
                </div>
              </motion.div>
            );
          })()}
        </motion.div>

        {/* Try different priority */}
        <motion.div {...fade(0.5)} className="text-center space-y-2">
          <div className="text-sm text-gray-500">Want to explore different trade-offs?</div>
          <Link href="/demo"
            className="inline-block px-5 py-2 rounded-xl border border-gray-300 text-sm text-gray-600 hover:text-gray-800 hover:border-gray-400 transition-all">
            ↩ Change Priority & Re-optimize
          </Link>
        </motion.div>
        </>)}
      </div>
    </div>
  );
}
