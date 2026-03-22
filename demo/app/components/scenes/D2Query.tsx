"use client";

import { useState } from "react";
import { motion } from "framer-motion";
import { QUERY_PRESETS, PRIORITY_PRESETS } from "@/app/lib/data";

const OPERATORS = ["SemFilter", "SemJoin", "SemMap", "SemTopK", "SemAgg"];
const COLUMNS = ["productDisplayName", "productDescriptors", "productImage", "brandName", "articleType", "baseColour", "price"];

const fade = (delay: number) => ({
  initial: { opacity: 0, y: 12 } as const,
  animate: { opacity: 1, y: 0 } as const,
  transition: { delay, type: "spring" as const, stiffness: 300, damping: 30 },
});

function SqlPreview({ operator, intent, cols, rightCols }: { operator: string; intent: string; cols: string[]; rightCols?: string[] }) {
  const kw = (s: string) => <span className="text-[#0071e3]">{s}</span>;
  const op = (s: string) => <span className="text-[#bf5af2]">{s}</span>;
  const str = (s: string) => <span className="text-orange-600">&apos;{s}&apos;</span>;
  const tbl = (s: string) => <span className="text-emerald-600">{s}</span>;
  const col = (s: string) => <span className="text-gray-600">{s}</span>;
  const colList = cols.join(", ");

  switch (operator) {
    case "SemFilter":
      return (<>
        <div>{kw("SELECT")} *</div>
        <div>{kw("FROM")} {tbl("StyleDetails")}</div>
        <div>{kw("WHERE")} {op("SEM_FILTER")}({str(intent)}, {col(colList)})</div>
      </>);
    case "SemJoin":
      return (<>
        <div>{kw("SELECT")} *</div>
        <div>{kw("FROM")} {tbl("StyleDetails")} {col("t1")}</div>
        <div>{op("SEM_JOIN")} {tbl("StyleDetails")} {col("t2")}</div>
        <div>  {kw("ON")} {str(intent)}</div>
        <div>  {kw("LEFT")} ({col(colList)})</div>
        <div>  {kw("RIGHT")} ({col(rightCols?.join(", ") || colList)})</div>
      </>);
    case "SemMap":
      return (<>
        <div>{kw("SELECT")} *, {op("SEM_MAP")}({str(intent)}, {col(colList)}) {kw("AS")} {col("output")}</div>
        <div>{kw("FROM")} {tbl("StyleDetails")}</div>
      </>);
    case "SemTopK":
      return (<>
        <div>{kw("SELECT")} *</div>
        <div>{kw("FROM")} {tbl("StyleDetails")}</div>
        <div>{kw("ORDER BY")} {op("SEM_RANK")}({str(intent)}, {col(colList)})</div>
        <div>{kw("LIMIT")} {col("K")}</div>
      </>);
    case "SemAgg":
      return (<>
        <div>{kw("SELECT")} {op("SEM_AGG")}({str(intent)}, {col(colList)}) {kw("AS")} {col("summary")}</div>
        <div>{kw("FROM")} {tbl("StyleDetails")}</div>
      </>);
    default:
      return <div>{operator}({str(intent)}, {col(colList)})</div>;
  }
}

export default function D2Query({ onNext }: { onNext?: () => void }) {
  const [selectedPreset, setSelectedPreset] = useState<string | null>("q8");
  const [operator, setOperator] = useState("SemJoin");
  const [intent, setIntent] = useState("Match each product description to its most fitting product image");
  const [selectedCols, setSelectedCols] = useState<string[]>(["productDisplayName", "productDescriptors"]);
  const [rightCols, setRightCols] = useState<string[]>(["productImage"]);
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
    setRightCols(p.rightColumns || []);
  };

  const applyPriority = (id: string) => {
    setPriorityId(id);
    const p = PRIORITY_PRESETS.find(pp => pp.id === id);
    if (p) { setWq(p.wq); setWl(p.wl); setWc(p.wc); }
  };

  const toggleCol = (col: string) => {
    setSelectedCols(prev => prev.includes(col) ? prev.filter(c => c !== col) : [...prev, col]);
  };
  const toggleRightCol = (col: string) => {
    setRightCols(prev => prev.includes(col) ? prev.filter(c => c !== col) : [...prev, col]);
  };
  const isJoin = operator === "SemJoin";

  const currentPriority = PRIORITY_PRESETS.find(p => p.id === priorityId)!;

  return (
    <div className="flex flex-col items-center justify-center h-full px-6">
      <div className="max-w-4xl w-full space-y-2">
        <motion.div className="text-center" {...fade(0)}>
          <h1 className="text-5xl font-bold tracking-tight text-gray-900">Query</h1>
        </motion.div>

        {/* Query Builder */}
        <motion.div {...fade(0.05)} className="rounded-xl border border-gray-200 bg-gray-50/50 p-4 space-y-3">
          {/* Presets + Custom */}
          <div className="flex items-center gap-2 flex-wrap">
            <span className="text-xs uppercase tracking-wider text-gray-500">Query</span>
            {QUERY_PRESETS.map(p => (
              <button key={p.id} onClick={() => applyPreset(p.id)}
                className={`px-3 py-1 text-xs rounded-md border transition-all ${
                  selectedPreset === p.id
                    ? "border-[#0071e3]/50 bg-[#0071e3]/10 text-[#0071e3] font-medium"
                    : "border-gray-200 text-gray-500 hover:text-gray-700"
                }`}>
                {p.id.toUpperCase()}: {p.operator}{p.implemented && <span className="ml-1 text-emerald-500">●</span>}
              </button>
            ))}
            <button onClick={() => { setSelectedPreset(null); setIntent(""); }}
              className={`px-3 py-1 text-xs rounded-md border transition-all ${
                selectedPreset === null
                  ? "border-[#0071e3]/50 bg-[#0071e3]/10 text-[#0071e3] font-medium"
                  : "border-dashed border-gray-300 text-gray-400 hover:text-gray-600"
              }`}>
              + Custom
            </button>
          </div>

          {/* Operator selector */}
          <div className="flex items-center gap-3">
            <span className="text-xs uppercase tracking-wider text-gray-500">Operator</span>
            <div className="flex gap-1">
              {OPERATORS.map(op => (
                <button key={op} onClick={() => setOperator(op)}
                  className={`px-3 py-1 text-xs font-mono rounded-md border transition-all ${
                    operator === op
                      ? "border-[#bf5af2]/50 bg-[#bf5af2]/10 text-[#bf5af2] font-medium"
                      : "border-gray-200 text-gray-500 hover:text-gray-700"
                  }`}>
                  {op}
                </button>
              ))}
            </div>
          </div>

          {/* Intent input */}
          <div>
            <span className="text-xs uppercase tracking-wider text-gray-500 block mb-1">Intent</span>
            <input type="text" value={intent} onChange={e => { setIntent(e.target.value); setSelectedPreset(null); }}
              className="w-full px-3 py-1.5 rounded-lg border border-gray-200 bg-white text-sm text-gray-800 outline-none focus:border-[#0071e3]/50 focus:ring-1 focus:ring-[#0071e3]/20 transition-all"
              placeholder="Describe what you want to find or compute..." />
          </div>

          {/* Column checkboxes */}
          {isJoin ? (
            <div className="grid grid-cols-2 gap-4">
              <div>
                <span className="text-xs uppercase tracking-wider text-gray-500 block mb-1">Left Columns</span>
                <div className="flex flex-wrap gap-1.5">
                  {COLUMNS.map(col => (
                    <label key={col} className="flex items-center gap-1 cursor-pointer">
                      <input type="checkbox" checked={selectedCols.includes(col)} onChange={() => toggleCol(col)} className="accent-[#0071e3] w-3 h-3" />
                      <span className={`text-xs font-mono ${selectedCols.includes(col) ? "text-gray-800 font-medium" : "text-gray-400"}`}>{col}</span>
                    </label>
                  ))}
                </div>
              </div>
              <div>
                <span className="text-xs uppercase tracking-wider text-gray-500 block mb-1">Right Columns</span>
                <div className="flex flex-wrap gap-1.5">
                  {COLUMNS.map(col => (
                    <label key={col} className="flex items-center gap-1 cursor-pointer">
                      <input type="checkbox" checked={rightCols.includes(col)} onChange={() => toggleRightCol(col)} className="accent-[#bf5af2] w-3 h-3" />
                      <span className={`text-xs font-mono ${rightCols.includes(col) ? "text-gray-800 font-medium" : "text-gray-400"}`}>{col}</span>
                    </label>
                  ))}
                </div>
              </div>
            </div>
          ) : (
            <div className="flex items-center gap-2 flex-wrap">
              <span className="text-xs uppercase tracking-wider text-gray-500">Columns</span>
              {COLUMNS.map(col => (
                <label key={col} className="flex items-center gap-1 cursor-pointer">
                  <input type="checkbox" checked={selectedCols.includes(col)} onChange={() => toggleCol(col)} className="accent-[#0071e3] w-3 h-3" />
                  <span className={`text-xs font-mono ${selectedCols.includes(col) ? "text-gray-800 font-medium" : "text-gray-400"}`}>{col}</span>
                </label>
              ))}
            </div>
          )}

          {/* SQL Preview */}
          <div className="font-mono text-sm bg-white rounded-lg p-3 border border-gray-200 space-y-0.5 leading-relaxed">
            <SqlPreview operator={operator} intent={intent} cols={selectedCols} rightCols={isJoin ? rightCols : undefined} />
          </div>
        </motion.div>

        {/* Priority */}
        <motion.div {...fade(0.1)} className="rounded-xl border border-gray-200 bg-gray-50/50 p-3 space-y-2">
          <div className="text-xs uppercase tracking-wider text-gray-500">Plan Preference</div>

          <div className="flex gap-2">
            {PRIORITY_PRESETS.map(p => (
              <button key={p.id} onClick={() => applyPriority(p.id)}
                className={`flex-1 py-1.5 rounded-lg border text-sm font-medium transition-all ${
                  priorityId === p.id
                    ? "border-[#0071e3]/50 bg-[#0071e3]/10 text-[#0071e3]"
                    : "border-gray-200 text-gray-500 hover:text-gray-700"
                }`}>
                {p.label}
              </button>
            ))}
          </div>

          <div className="grid grid-cols-3 gap-4">
            {[
              { label: "Quality", bars: currentPriority.bars[0], color: "#34c759" },
              { label: "Speed", bars: currentPriority.bars[1], color: "#ff9f0a" },
              { label: "Cost", bars: currentPriority.bars[2], color: "#ff453a" },
            ].map(item => (
              <div key={item.label} className="space-y-1">
                <div className="text-xs text-gray-500">{item.label}</div>
                <div className="flex gap-0.5">
                  {[1,2,3,4,5].map(i => (
                    <div key={i} className="h-3 flex-1 rounded-sm transition-all duration-200"
                      style={{ backgroundColor: i <= item.bars ? item.color : "rgba(0,0,0,0.06)" }} />
                  ))}
                </div>
              </div>
            ))}
          </div>

          <div className="flex items-center justify-between">
            <span className="text-xs font-mono text-gray-400">
              → w_quality={wq.toFixed(1)} w_latency={wl.toFixed(1)} w_cost={wc.toFixed(1)}
            </span>
            <button onClick={() => setShowAdvanced(!showAdvanced)}
              className={`px-3 py-1 text-xs rounded-md border transition-all ${
                showAdvanced
                  ? "border-[#0071e3]/50 bg-[#0071e3]/10 text-[#0071e3] font-medium"
                  : "border-gray-300 text-gray-500 hover:text-gray-700 hover:border-gray-400"
              }`}>
              {showAdvanced ? "▼ Hide Advanced" : "▶ Advanced Settings"}
            </button>
          </div>

          {showAdvanced && (
            <div className="space-y-3 pt-1">
              <div className="grid grid-cols-3 gap-4">
                {[
                  { label: "w_quality", value: wq, set: setWq, color: "#34c759" },
                  { label: "w_latency", value: wl, set: setWl, color: "#ff9f0a" },
                  { label: "w_cost", value: wc, set: setWc, color: "#ff453a" },
                ].map(s => (
                  <div key={s.label}>
                    <div className="flex justify-between text-xs mb-0.5">
                      <span className="text-gray-500">{s.label}</span>
                      <span className="font-mono" style={{ color: s.color }}>{s.value.toFixed(1)}</span>
                    </div>
                    <input type="range" min={0} max={10} value={s.value * 10} onChange={e => s.set(Number(e.target.value) / 10)}
                      className="w-full h-1 rounded-full appearance-none cursor-pointer" style={{ accentColor: s.color }} />
                  </div>
                ))}
              </div>
              <div className="border-t border-gray-200 pt-2">
                <div className="text-xs uppercase tracking-wider text-gray-400 mb-2">Planner Settings</div>
                <div className="grid grid-cols-4 gap-3">
                  {[
                    { label: "Seed Plans (B_log)", value: "3", desc: "Independent synthesis attempts" },
                    { label: "Refinement (b_ref)", value: "2", desc: "Max LLM repair rounds per seed" },
                    { label: "BO Trials", value: "20", desc: "Bayesian optimization budget" },
                    { label: "Validation Size", value: "200", desc: "Tuples for BO evaluation" },
                  ].map(s => (
                    <div key={s.label} className="text-xs">
                      <div className="text-gray-500 mb-0.5">{s.label}</div>
                      <input type="text" defaultValue={s.value}
                        className="w-full px-2 py-1 rounded border border-gray-200 bg-white text-gray-800 font-mono text-xs outline-none focus:border-[#0071e3]/50" />
                      <div className="text-[9px] text-gray-400 mt-0.5">{s.desc}</div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}
        </motion.div>

        <motion.div className="flex justify-center" {...fade(0.15)}>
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
