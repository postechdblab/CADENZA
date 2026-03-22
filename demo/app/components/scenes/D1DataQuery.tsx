"use client";

import { useState } from "react";
import { motion } from "framer-motion";
import { QUERY_PRESETS, PRIORITY_PRESETS } from "@/app/lib/data";

const OPERATORS = ["SemFilter", "SemJoin", "SemMap", "SemTopK", "SemAgg"];
const COLUMNS = ["productDisplayName", "productDescriptors", "productImage", "brandName", "articleType", "baseColour", "price"];

const SAMPLE_PRODUCTS = [
  { id: "A1", name: "Adidas Ultraboost", brand: "Adidas", type: "Sports Shoes", price: "₹6,999", emoji: "👟" },
  { id: "A2", name: "Nike Air Max 90", brand: "Nike", type: "Sports Shoes", price: "₹4,995", emoji: "👟" },
  { id: "A3", name: "Puma RS-X", brand: "Puma", type: "Sports Shoes", price: "₹3,499", emoji: "👟" },
  { id: "A4", name: "Reebok Backpack", brand: "Reebok", type: "Backpacks", price: "₹1,299", emoji: "🎒" },
  { id: "A5", name: "FILA White Socks", brand: "FILA", type: "Socks", price: "₹249", emoji: "🧦" },
  { id: "A6", name: "Arrow Grey Shirt", brand: "Arrow", type: "Shirts", price: "₹1,899", emoji: "👔" },
  { id: "A7", name: "Doodle Tshirt", brand: "Doodle", type: "Tshirts", price: "₹249", emoji: "👕" },
  { id: "A8", name: "Lee Cooper Jeans", brand: "Lee Cooper", type: "Jeans", price: "₹2,499", emoji: "👖" },
  { id: "A9", name: "Titan Watch", brand: "Titan", type: "Watches", price: "₹3,995", emoji: "⌚" },
];

const fade = (delay: number) => ({
  initial: { opacity: 0, y: 12 } as const,
  animate: { opacity: 1, y: 0 } as const,
  transition: { delay, type: "spring" as const, stiffness: 300, damping: 30 },
});

export default function D1DataQuery({ onNext }: { onNext?: () => void }) {
  const [selectedPreset, setSelectedPreset] = useState("q7");
  const [operator, setOperator] = useState("SemJoin");
  const [intent, setIntent] = useState("Find visually similar products from competing brands");
  const [selectedCols, setSelectedCols] = useState<string[]>(["productDisplayName", "productDescriptors", "productImage"]);
  const [priorityId, setPriorityId] = useState("balanced");
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [wq, setWq] = useState(1.0);
  const [wl, setWl] = useState(0.4);
  const [wc, setWc] = useState(0.3);

  const applyPreset = (id: string) => {
    const p = QUERY_PRESETS.find(q => q.id === id);
    if (!p) return;
    setSelectedPreset(id);
    setOperator(p.operator);
    setIntent(p.intent);
    setSelectedCols(p.columns);
  };

  const applyPriority = (id: string) => {
    setPriorityId(id);
    const p = PRIORITY_PRESETS.find(pp => pp.id === id);
    if (p) { setWq(p.wq); setWl(p.wl); setWc(p.wc); }
  };

  const toggleCol = (col: string) => {
    setSelectedCols(prev => prev.includes(col) ? prev.filter(c => c !== col) : [...prev, col]);
  };

  const currentPriority = PRIORITY_PRESETS.find(p => p.id === priorityId)!;

  return (
    <div className="flex flex-col items-center h-full px-6 overflow-y-auto">
      <div className="max-w-6xl w-full space-y-2 py-2">
        <motion.div className="text-center space-y-1" {...fade(0)}>
          <h1 className="text-5xl font-bold tracking-tight text-gray-900">Data & Query</h1>
        </motion.div>

        {/* Data Explorer */}
        <motion.div {...fade(0.05)} className="rounded-xl border border-gray-200 bg-gray-50/80 p-4">
          <div className="text-xs uppercase tracking-wider text-gray-500 mb-3">E-Commerce Fashion Dataset — 5,000 products</div>
          <div className="grid grid-cols-3 sm:grid-cols-4 md:grid-cols-5 lg:grid-cols-9 gap-2">
            {SAMPLE_PRODUCTS.map((p, i) => (
              <motion.div key={p.id}
                className="rounded-lg border border-gray-200 bg-gray-50/80 p-2 text-center hover:border-gray-300 hover:bg-gray-100 transition-all cursor-pointer"
                initial={{ opacity: 0, scale: 0.9 }} animate={{ opacity: 1, scale: 1 }}
                transition={{ delay: 0.1 + i * 0.03 }}>
                <div className="text-xl mb-1">{p.emoji}</div>
                <div className="text-[10px] font-medium text-gray-500 truncate">{p.name}</div>
                <div className="text-[10px] text-gray-600">{p.brand} · {p.price}</div>
              </motion.div>
            ))}
          </div>
        </motion.div>

        {/* Query Builder */}
        <motion.div {...fade(0.1)} className="rounded-xl border border-gray-200 bg-gray-50/80 p-4 space-y-3">
          <div className="flex items-center gap-2 flex-wrap">
            <span className="text-xs uppercase tracking-wider text-gray-500">Presets</span>
            {QUERY_PRESETS.map(p => (
              <button key={p.id} onClick={() => applyPreset(p.id)}
                className={`px-2 py-0.5 text-xs rounded-md border transition-all ${
                  selectedPreset === p.id
                    ? "border-[#0071e3]/50 bg-[#0071e3]/15 text-[#0071e3] font-medium"
                    : "border-gray-200 text-gray-600 hover:text-gray-700"
                }`}>
                {p.id.toUpperCase()}: {p.operator}{p.implemented && <span className="ml-1 text-emerald-400">●</span>}
              </button>
            ))}
          </div>

          <div className="font-mono text-xs bg-gray-50 rounded-lg p-3 border border-gray-200 space-y-0.5">
            <div><span className="text-[#0071e3]">SELECT</span> <span className="text-gray-600">...</span></div>
            <div><span className="text-[#0071e3]">FROM</span> <span className="text-emerald-400">StyleDetails</span></div>
            <div>
              <span className="text-[#0071e3]">WHERE</span>{" "}
              <select value={operator} onChange={e => setOperator(e.target.value)}
                className="bg-transparent border-b border-[#bf5af2]/40 text-[#bf5af2] outline-none cursor-pointer text-xs">
                {OPERATORS.map(op => <option key={op} value={op} className="bg-gray-100">{op}</option>)}
              </select>
              <span className="text-gray-500"> (</span>
            </div>
            <div className="pl-4">
              <span className="text-gray-600">intent: </span>
              <input type="text" value={intent} onChange={e => setIntent(e.target.value)}
                className="bg-transparent border-b border-gray-200 text-orange-300/80 outline-none w-full max-w-[380px] focus:border-orange-400/40 text-xs" />
            </div>
            <div className="pl-4"><span className="text-gray-600">columns: </span><span className="text-gray-600">[{selectedCols.join(", ")}]</span></div>
            <div><span className="text-gray-500">)</span></div>
          </div>

          <div className="flex items-center gap-1.5 flex-wrap">
            <span className="text-xs uppercase tracking-wider text-gray-500">Cols</span>
            {COLUMNS.map(col => (
              <label key={col} className="flex items-center gap-0.5 cursor-pointer">
                <input type="checkbox" checked={selectedCols.includes(col)} onChange={() => toggleCol(col)} className="accent-[#0071e3] w-2.5 h-2.5" />
                <span className={`text-xs font-mono ${selectedCols.includes(col) ? "text-gray-800 font-medium" : "text-gray-400"}`}>{col}</span>
              </label>
            ))}
          </div>
        </motion.div>

        {/* Priority */}
        <motion.div {...fade(0.15)} className="rounded-xl border border-gray-200 bg-gray-50/80 p-4 space-y-3">
          <div className="text-xs uppercase tracking-wider text-gray-500">Priority</div>

          {/* Preset buttons */}
          <div className="flex gap-2">
            {PRIORITY_PRESETS.map(p => (
              <button key={p.id} onClick={() => applyPriority(p.id)}
                className={`flex-1 py-1.5 rounded-lg border text-sm font-medium transition-all ${
                  priorityId === p.id
                    ? "border-[#0071e3]/50 bg-[#0071e3]/10 text-[#0071e3]"
                    : "border-gray-200 text-gray-600 hover:text-gray-700"
                }`}>
                {p.label}
              </button>
            ))}
          </div>

          {/* 5-bar visualization */}
          <div className="grid grid-cols-3 gap-3">
            {[
              { label: "Quality", bars: currentPriority.bars[0], color: "#34c759" },
              { label: "Speed", bars: currentPriority.bars[1], color: "#ff9f0a" },
              { label: "Cost", bars: currentPriority.bars[2], color: "#ff453a" },
            ].map(item => (
              <div key={item.label} className="space-y-1">
                <div className="text-xs text-gray-600">{item.label}</div>
                <div className="flex gap-0.5">
                  {[1,2,3,4,5].map(i => (
                    <div key={i} className="h-3 flex-1 rounded-sm transition-all duration-200"
                      style={{ backgroundColor: i <= item.bars ? item.color : "rgba(0,0,0,0.06)" }} />
                  ))}
                </div>
              </div>
            ))}
          </div>

          {/* Weight mapping */}
          <div className="flex items-center justify-between">
            <span className="text-xs font-mono text-gray-500">
              → w_quality={wq.toFixed(1)} w_latency={wl.toFixed(1)} w_cost={wc.toFixed(1)}
            </span>
            <button onClick={() => setShowAdvanced(!showAdvanced)}
              className="text-xs text-gray-500 hover:text-gray-700 transition-colors">
              {showAdvanced ? "Hide" : "Advanced"}
            </button>
          </div>

          {showAdvanced && (
            <div className="grid grid-cols-3 gap-3 pt-1">
              {[
                { label: "w_quality", value: wq, set: setWq, color: "#34c759" },
                { label: "w_latency", value: wl, set: setWl, color: "#ff9f0a" },
                { label: "w_cost", value: wc, set: setWc, color: "#ff453a" },
              ].map(s => (
                <div key={s.label}>
                  <div className="flex justify-between text-xs mb-0.5">
                    <span className="text-gray-600">{s.label}</span>
                    <span className="font-mono" style={{ color: s.color }}>{s.value.toFixed(1)}</span>
                  </div>
                  <input type="range" min={0} max={10} value={s.value * 10} onChange={e => s.set(Number(e.target.value) / 10)}
                    className="w-full h-1 rounded-full appearance-none cursor-pointer" style={{ accentColor: s.color }} />
                </div>
              ))}
            </div>
          )}
        </motion.div>

        <motion.div className="flex justify-center" {...fade(0.2)}>
          <motion.button onClick={onNext}
            className="px-6 py-2 rounded-xl bg-[#0071e3] text-white text-sm font-medium hover:bg-[#0077ed] transition-colors"
            whileHover={{ scale: 1.03 }} whileTap={{ scale: 0.97 }}>
            Compile with CADENZA →
          </motion.button>
        </motion.div>
      </div>
    </div>
  );
}
