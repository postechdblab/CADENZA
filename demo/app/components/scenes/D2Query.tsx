"use client";

import React, { useState } from "react";
import { motion } from "framer-motion";
import { PRIORITY_PRESETS } from "@/app/lib/data";

const TABLES = [
  { name: "StyleDetails", cols: ["id", "productDisplayName", "brandName", "articleType", "baseColour", "price", "productDescriptors"] },
  { name: "ImageMapping", cols: ["id", "filename", "images"] },
];

const OPERATORS = ["SemFilter", "SemJoin", "SemMap", "SemTopK", "SemAgg"];
const COMPARATORS = ["=", "!=", "<", "<=", ">", ">=", "IN", "LIKE"];

interface FilterRow { col: string; op: string; value: string; }

const AUTOTYPE_INTENT = "Find products where the image shows a casual, everyday style suitable for weekend outings";

const PRESETS = [
  { label: "Q1: Filter Reebok Backpacks", op: "SemFilter", tables: [0], intent: "The product is a backpack from Reebok", leftCols: ["productDisplayName", "productDescriptors"], rightCols: [] as string[], filters: [] as FilterRow[] },
  { label: "Q2: Filter by Image", op: "SemFilter", tables: [1], intent: "Sports shoes predominantly yellow and silver", leftCols: ["images"], rightCols: [] as string[], filters: [] as FilterRow[] },
  { label: "Q3: Extract Brand", op: "SemMap", tables: [0], intent: "Extract the brand name from the product description", leftCols: ["productDisplayName", "productDescriptors"], rightCols: [] as string[], filters: [] as FilterRow[] },
  { label: "Q4: Desc↔Image Match", op: "SemJoin", tables: [0, 1], intent: "Match each product description to its most fitting product image", leftCols: ["productDisplayName", "productDescriptors"], rightCols: ["images"], filters: [] as FilterRow[] },
];

export default function D2Query({ onNext }: { onNext?: () => void }) {
  const [leftTableIdx, setLeftTableIdx] = useState(-1);
  const [rightTableIdx, setRightTableIdx] = useState(-1);
  const [filters, setFilters] = useState<FilterRow[]>([]);
  const [operator, setOperator] = useState("");
  const [intent, setIntent] = useState("");
  const [leftCols, setLeftCols] = useState<string[]>([]);
  const [rightCols, setRightCols] = useState<string[]>([]);
  const [autoTyping, setAutoTyping] = useState(false);
  const [autoStep, setAutoStep] = useState(-1);
  const [priorityId, setPriorityId] = useState("quality");
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [wq, setWq] = useState(1.0);
  const [wl, setWl] = useState(0.2);
  const [wc, setWc] = useState(0.1);
  const [bLog, setBLog] = useState("");
  const [bRef, setBRef] = useState("");
  const [boTrials, setBoTrials] = useState("");
  const [valSize, setValSize] = useState("");

  const isJoin = operator === "SemJoin";
  const leftTable = leftTableIdx >= 0 ? TABLES[leftTableIdx] : null;
  const rightTable = rightTableIdx >= 0 ? TABLES[rightTableIdx] : null;
  const currentPriority = PRIORITY_PRESETS.find(p => p.id === priorityId)!;

  const applyPriority = (id: string) => {
    setPriorityId(id);
    const p = PRIORITY_PRESETS.find(pp => pp.id === id);
    if (p) { setWq(p.wq); setWl(p.wl); setWc(p.wc); }
  };

  // Auto-type
  React.useEffect(() => {
    if (!autoTyping || autoStep < 0) return;
    const steps = [
      () => setLeftTableIdx(1),
      () => setOperator("SemFilter"),
      ...AUTOTYPE_INTENT.match(/.{1,3}/g)!.map((_c, i) => () => setIntent(AUTOTYPE_INTENT.slice(0, (i + 1) * 3))),
      () => setLeftCols(["images"]),
      () => setFilters([{ col: "price", op: "<=", value: "5000" }]),
      // Config auto-fill
      () => { setShowAdvanced(true); },
      () => setWq(1.0),
      () => setWl(0.4),
      () => { setWc(0.3); setPriorityId("balanced"); },
      () => setBLog("3"),
      () => setBRef("2"),
      () => setBoTrials("20"),
      () => setValSize("50"),
      () => setAutoTyping(false),
    ];
    if (autoStep >= steps.length) { setAutoTyping(false); return; }
    const delay = autoStep <= 3 ? 400 : autoStep <= 3 + AUTOTYPE_INTENT.length / 3 ? 50 : 350;
    const timer = setTimeout(() => { steps[autoStep](); setAutoStep(p => p + 1); }, delay);
    return () => clearTimeout(timer);
  }, [autoTyping, autoStep]);

  const handleAutoDemo = () => {
    setLeftTableIdx(-1); setRightTableIdx(-1); setOperator(""); setIntent("");
    setLeftCols([]); setRightCols([]); setFilters([]);
    setPriorityId("quality"); setShowAdvanced(false);
    setWq(1.0); setWl(0.2); setWc(0.1);
    setBLog(""); setBRef(""); setBoTrials(""); setValSize("");
    setAutoTyping(true); setAutoStep(0);
  };

  const handlePreset = (p: typeof PRESETS[0]) => {
    setLeftTableIdx(p.tables[0]); setRightTableIdx(p.tables.length > 1 ? p.tables[1] : -1);
    setOperator(p.op); setIntent(p.intent); setLeftCols(p.leftCols); setRightCols(p.rightCols);
    setFilters(p.filters);
  };

  const addFilter = () => setFilters(prev => [...prev, { col: leftTable?.cols[0] || "", op: "=", value: "" }]);

  // SQL preview
  const sqlLines: string[] = [];
  if (operator === "SemMap" && intent) sqlLines.push(`SELECT *, SEM_MAP('${intent}', ${leftCols.join(", ")}) AS output`);
  else sqlLines.push("SELECT *");
  if (leftTable) sqlLines.push(`FROM ${leftTable.name}${isJoin ? " t1" : ""}`);
  if (isJoin && rightTable) sqlLines.push(`SEM_JOIN ${rightTable.name} t2`);
  if (isJoin && intent) sqlLines.push(`  ON '${intent}'`);
  if (isJoin && leftCols.length) sqlLines.push(`  LEFT (${leftCols.join(", ")})`);
  if (isJoin && rightCols.length) sqlLines.push(`  RIGHT (${rightCols.join(", ")})`);
  if (!isJoin && operator === "SemFilter" && intent) sqlLines.push(`WHERE SEM_FILTER('${intent}', ${leftCols.join(", ")})`);
  filters.forEach((f, i) => { if (f.col && f.value) sqlLines.push(`${i === 0 && !isJoin && operator !== "SemFilter" ? "WHERE" : "  AND"} ${f.col} ${f.op} ${f.value}`); });

  return (
    <div className="flex flex-col items-center justify-center h-full px-6 overflow-y-auto">
      <div className="max-w-7xl w-full space-y-3">
        <div className="flex items-center justify-between">
          <h1 className="text-4xl font-bold tracking-tight text-gray-900 text-center">Query</h1>
          <div className="flex gap-1.5">
            {PRESETS.map((p, i) => (
              <button key={i} onClick={() => handlePreset(p)}
                className="px-2.5 py-1 text-xs rounded-md border border-gray-200 text-gray-500 hover:text-gray-700">{p.label}</button>
            ))}
            <button onClick={handleAutoDemo}
              className="px-2.5 py-0.5 text-xs rounded-md border-2 border-dashed border-[#0071e3]/40 text-[#0071e3] hover:bg-[#0071e3]/5 font-medium">✨ Custom</button>
          </div>
        </div>

        {/* Query Builder row */}
        <div className="grid grid-cols-5 gap-2">
          {/* Left 3/5: Builder */}
          <div className="col-span-3 space-y-2">
            {/* ① FROM */}
            <div className="rounded-lg border border-gray-200 bg-gray-50/50 p-2">
              <div className="text-sm uppercase tracking-wider text-gray-500 mb-1">① FROM</div>
              <div className="flex gap-2">
                {TABLES.map((t, i) => {
                  const isLeft = leftTableIdx === i;
                  const isRight = rightTableIdx === i;
                  const selected = isLeft || isRight;
                  return (
                    <button key={t.name} onClick={() => {
                      if (isLeft) { setLeftTableIdx(-1); setLeftCols([]); }
                      else if (isRight) { setRightTableIdx(-1); setRightCols([]); }
                      else if (leftTableIdx < 0) setLeftTableIdx(i);
                      else if (isJoin && rightTableIdx < 0) setRightTableIdx(i);
                      else setLeftTableIdx(i);
                    }}
                      className={`flex-1 p-1.5 rounded-lg border text-left transition-all ${selected ? "border-[#0071e3]/50 bg-[#0071e3]/5" : "border-gray-200 hover:border-gray-300"}`}>
                      <div className="flex items-center justify-between">
                        <span className={`text-base font-mono font-semibold ${selected ? "text-[#0071e3]" : "text-gray-700"}`}>{t.name}</span>
                        {isLeft && <span className="text-[9px] px-1 py-0.5 rounded bg-blue-100 text-blue-600">L</span>}
                        {isRight && <span className="text-[9px] px-1 py-0.5 rounded bg-purple-100 text-purple-600">R</span>}
                      </div>
                      <div className="flex flex-wrap gap-1 mt-0.5">
                        {t.cols.map(c => <span key={c} className="text-xs font-mono text-gray-400">{c}</span>)}
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* ② WHERE */}
            <div className="rounded-lg border border-gray-200 bg-gray-50/50 p-2">
              <div className="flex items-center justify-between mb-1">
                <span className="text-sm uppercase tracking-wider text-gray-500">② WHERE</span>
                <button onClick={addFilter} className="text-xs text-[#0071e3] hover:underline">+ Filter</button>
              </div>
              {filters.length === 0 && <div className="text-xs text-gray-400 italic">No pre-filters</div>}
              {filters.map((f, i) => (
                <div key={i} className="flex items-center gap-1 mb-1">
                  <input type="text" value={f.col} onChange={e => { const u = [...filters]; u[i].col = e.target.value; setFilters(u); }}
                    className="flex-1 px-1.5 py-0.5 rounded border border-gray-200 text-xs font-mono outline-none" placeholder="column" />
                  <select value={f.op} onChange={e => { const u = [...filters]; u[i].op = e.target.value; setFilters(u); }}
                    className="px-1 py-0.5 rounded border border-gray-200 text-xs outline-none bg-white">
                    {COMPARATORS.map(c => <option key={c}>{c}</option>)}
                  </select>
                  <input type="text" value={f.value} onChange={e => { const u = [...filters]; u[i].value = e.target.value; setFilters(u); }}
                    className="flex-1 px-1.5 py-0.5 rounded border border-gray-200 text-xs font-mono outline-none" placeholder="value" />
                  <button onClick={() => setFilters(prev => prev.filter((_, idx) => idx !== i))} className="text-gray-300 hover:text-red-400 text-xs">×</button>
                </div>
              ))}
            </div>

            {/* ③ SEMANTIC */}
            <div className="rounded-lg border border-gray-200 bg-gray-50/50 p-2">
              <div className="text-sm uppercase tracking-wider text-gray-500 mb-1">③ SEMANTIC</div>
              <div className="flex gap-1 mb-1.5">
                {OPERATORS.map(op => (
                  <button key={op} onClick={() => setOperator(op)}
                    className={`px-2 py-0.5 text-xs font-mono rounded-md border transition-all ${
                      operator === op ? "border-[#bf5af2]/50 bg-[#bf5af2]/10 text-[#bf5af2] font-semibold" : "border-gray-200 text-gray-500"
                    }`}>{op}</button>
                ))}
              </div>
              {operator && (
                <div className="space-y-1.5">
                  <input type="text" value={intent} onChange={e => setIntent(e.target.value)}
                    className="w-full px-2.5 py-1 rounded-lg border border-gray-200 text-base outline-none focus:border-[#0071e3]/50"
                    placeholder="Describe the semantic condition..." />
                  <div className={`grid ${isJoin ? "grid-cols-2" : "grid-cols-1"} gap-2`}>
                    <div>
                      <span className="text-xs text-gray-500">{isJoin ? `Left: ${leftTable?.name || "—"}` : "Columns"}</span>
                      <div className="flex flex-wrap gap-1 mt-0.5">
                        {(leftTable?.cols || []).map(c => (
                          <button key={c} onClick={() => setLeftCols(prev => prev.includes(c) ? prev.filter(x => x !== c) : [...prev, c])}
                            className={`text-xs font-mono px-1.5 py-0.5 rounded border ${leftCols.includes(c) ? "border-[#0071e3]/50 bg-[#0071e3]/10 text-[#0071e3]" : "border-gray-200 text-gray-400"}`}>{c}</button>
                        ))}
                      </div>
                    </div>
                    {isJoin && (
                      <div>
                        <span className="text-xs text-gray-500">Right: {rightTable?.name || "—"}</span>
                        <div className="flex flex-wrap gap-1 mt-0.5">
                          {(rightTable?.cols || []).map(c => (
                            <button key={c} onClick={() => setRightCols(prev => prev.includes(c) ? prev.filter(x => x !== c) : [...prev, c])}
                              className={`text-xs font-mono px-1.5 py-0.5 rounded border ${rightCols.includes(c) ? "border-[#bf5af2]/50 bg-[#bf5af2]/10 text-[#bf5af2]" : "border-gray-200 text-gray-400"}`}>{c}</button>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* Right 2/5: SQL Preview */}
          <div className="col-span-2 rounded-lg border border-gray-200 bg-gray-50/50 p-2">
            <div className="text-sm uppercase tracking-wider text-gray-500 mb-1">SQL Preview</div>
            <div className="font-mono text-sm bg-white rounded-lg p-2.5 border border-gray-200 min-h-[160px] space-y-0.5 leading-relaxed">
              {sqlLines.length > 0 ? sqlLines.map((line, i) => (
                <div key={i} dangerouslySetInnerHTML={{ __html: line
                  .replace(/\b(SELECT|FROM|WHERE|ORDER BY|LIMIT|AND|ON|LEFT|RIGHT|AS)\b/g, '<span class="text-[#0071e3]">$1</span>')
                  .replace(/(SEM_FILTER|SEM_JOIN|SEM_MAP|SEM_RANK|SEM_AGG)/g, '<span class="text-[#bf5af2] font-semibold">$1</span>')
                }} />
              )) : <div className="text-gray-300 italic">Build your query...</div>}
            </div>
          </div>
        </div>

        {/* CADENZA Config row */}
        <div className="rounded-xl border border-gray-200 bg-gray-50/50 p-3">
          <div className="flex items-center justify-between mb-2">
            <div className="text-sm uppercase tracking-wider text-gray-500">CADENZA Configuration</div>
            <button onClick={() => setShowAdvanced(!showAdvanced)}
              className={`px-2.5 py-1 text-xs rounded-md border ${showAdvanced ? "border-[#0071e3]/40 text-[#0071e3]" : "border-gray-200 text-gray-500"}`}>
              {showAdvanced ? "▼ Advanced" : "▶ Advanced"}
            </button>
          </div>
          <div className="flex items-center gap-3">
            <div className="flex gap-1.5">
              {PRIORITY_PRESETS.filter(p => p.id !== "custom").map(p => (
                <button key={p.id} onClick={() => applyPriority(p.id)}
                  className={`px-3 py-1 text-sm rounded-md border transition-all ${
                    priorityId === p.id ? "border-[#0071e3]/50 bg-[#0071e3]/10 text-[#0071e3] font-medium" : "border-gray-200 text-gray-500"
                  }`}>{p.label}</button>
              ))}
              {priorityId === "custom" && (
                <span className="px-3 py-1 text-sm rounded-md border border-orange-300 bg-orange-50 text-orange-600 font-medium">Custom</span>
              )}
            </div>
            {priorityId !== "custom" && (
              <div className="flex gap-3 flex-1">
                {[
                  { label: "Quality", bars: currentPriority.bars[0], color: "#34c759" },
                  { label: "Speed", bars: currentPriority.bars[1], color: "#ff9f0a" },
                  { label: "Cost", bars: currentPriority.bars[2], color: "#ff453a" },
                ].map(item => (
                  <div key={item.label} className="flex items-center gap-1.5">
                    <span className="text-sm text-gray-500">{item.label}</span>
                    <div className="flex gap-px">
                      {[1,2,3,4,5].map(i => (
                        <div key={i} className="w-3 h-3 rounded-sm transition-all"
                          style={{ backgroundColor: i <= item.bars ? item.color : "rgba(0,0,0,0.06)" }} />
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            )}
            <span className="text-sm font-mono text-gray-500">w_q={wq} w_l={wl} w_c={wc}</span>
          </div>

          {showAdvanced && (
            <div className="mt-3 pt-3 border-t border-gray-200 space-y-3">
              <div className="grid grid-cols-3 gap-3">
                {[
                  { label: "w_quality", value: wq, set: setWq, color: "#34c759" },
                  { label: "w_latency", value: wl, set: setWl, color: "#ff9f0a" },
                  { label: "w_cost", value: wc, set: setWc, color: "#ff453a" },
                ].map(s => (
                  <div key={s.label} className="flex items-center gap-2">
                    <span className="text-sm text-gray-500 w-20">{s.label}</span>
                    <input type="range" min={0} max={10} value={s.value * 10} onChange={e => { s.set(Number(e.target.value) / 10); setPriorityId("custom"); }}
                      className="flex-1" style={{ accentColor: s.color }} />
                    <span className="text-sm font-mono w-8" style={{ color: s.color }}>{s.value.toFixed(1)}</span>
                  </div>
                ))}
              </div>
              <div className="grid grid-cols-4 gap-3">
                {[
                  { label: "Seed Plans (B_log)", value: bLog, set: setBLog, desc: "Synthesis attempts" },
                  { label: "Refinement (b_ref)", value: bRef, set: setBRef, desc: "Repair rounds" },
                  { label: "BO Trials", value: boTrials, set: setBoTrials, desc: "Per plan" },
                  { label: "Validation Size", value: valSize, set: setValSize, desc: "Tuples" },
                ].map(s => (
                  <div key={s.label}>
                    <div className="text-sm text-gray-600 mb-0.5">{s.label}</div>
                    <input type="text" value={s.value} onChange={e => s.set(e.target.value)} placeholder="—"
                      className="w-full px-2 py-1 rounded border border-gray-200 bg-white text-sm font-mono outline-none focus:border-[#0071e3]/50" />
                    <div className="text-xs text-gray-400 mt-0.5">{s.desc}</div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        <div className="flex justify-center">
          <motion.button onClick={onNext} disabled={!operator || !intent}
            className="px-6 py-2 rounded-xl bg-[#0071e3] text-white text-sm font-medium hover:bg-[#0077ed] disabled:opacity-40 transition-colors"
            whileHover={{ scale: 1.03 }} whileTap={{ scale: 0.97 }}>
            Compile with CADENZA →
          </motion.button>
        </div>
      </div>
    </div>
  );
}
