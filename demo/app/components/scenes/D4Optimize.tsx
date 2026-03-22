"use client";

import { useState, useEffect, useRef, useCallback } from "react";
import { motion } from "framer-motion";
import { PLANS, OPERATOR_ROUTERS, NON_ROUTABLE_OPS, OP_CATEGORIES, PRIORITY_PRESETS, PLAN_COLORS, type OpCategory } from "@/app/lib/data";

const PLAN_IDS = ["planA", "planB", "planC"] as const;
const PLAN_LABELS: Record<string, string> = { planA: "Plan A", planB: "Plan B", planC: "Plan C" };
const PLAN_SUBS: Record<string, string> = { planA: "Direct Embedding", planB: "Caption + Text", planC: "Hybrid" };
const TRIALS_PER_PLAN = 20;

interface OperatorState { routerDist: number[]; threshold: number; }
interface Trial {
  trial: number; quality: number; latency: number; cost: number;
  operators: Record<string, OperatorState>;
}

function generateTrials(planId: string): Trial[] {
  const plan = PLANS[planId];
  const seed = planId === "planA" ? 1 : planId === "planB" ? 2 : 3;
  const rng = (i: number) => { const x = Math.sin(seed * 1000 + i * 137.5) * 10000; return x - Math.floor(x); };

  // Starting point (warm-start) and convergence target per plan
  const configs: Record<string, { q0: number; qT: number; l0: number; lT: number; c0: number; cT: number }> = {
    planA: { q0: 0.48, qT: 0.63, l0: 2.2, lT: 1.2, c0: 0.022, cT: 0.012 },
    planB: { q0: 0.65, qT: 0.80, l0: 5.5, lT: 3.5, c0: 0.11, cT: 0.065 },
    planC: { q0: 0.72, qT: 0.89, l0: 4.2, lT: 2.5, c0: 0.07, cT: 0.038 },
  };
  const cfg = configs[planId] || configs.planC;
  const ops = plan.nodes.filter(n => !NON_ROUTABLE_OPS.has(n.label) && OPERATOR_ROUTERS[n.label]);

  return Array.from({ length: TRIALS_PER_PLAN }, (_, i) => {
    const p = i / (TRIALS_PER_PLAN - 1); // 0 to 1
    // BO converges: early trials explore (high noise), later exploit (low noise, near target)
    const explore = Math.max(0.1, 1 - p * 1.2); // exploration factor decays
    const q = Math.min(1, Math.max(0, cfg.q0 + (cfg.qT - cfg.q0) * p + (rng(i*3) - 0.5) * 0.12 * explore));
    const l = Math.max(0.3, cfg.l0 + (cfg.lT - cfg.l0) * p + (rng(i*3+1) - 0.5) * 1.5 * explore);
    const c = Math.max(0.003, cfg.c0 + (cfg.cT - cfg.c0) * p + (rng(i*3+2) - 0.5) * 0.03 * explore);
    const operators: Record<string, OperatorState> = {};
    ops.forEach((node, oi) => {
      const router = OPERATOR_ROUTERS[node.label];
      if (!router) return;
      const nB = router.backends.length;
      const raw = Array.from({ length: nB }, (_, bi) => {
        if (bi === 0) return 25 + p*30 + (rng(i*17+oi*7+bi)-0.5)*15;
        if (bi === nB-1) return 25 - p*15 + (rng(i*17+oi*7+bi)-0.5)*10;
        return 25 + (rng(i*17+oi*7+bi)-0.5)*10;
      });
      const sum = raw.reduce((a,b)=>a+b,0);
      const dist = raw.map(v => Math.max(3, Math.round(v/sum*100)));
      dist[0] += 100 - dist.reduce((a,b)=>a+b,0);
      operators[node.label] = { routerDist: dist, threshold: +(0.3+p*0.4+(rng(i*23+oi)-0.5)*0.2).toFixed(2) };
    });
    return { trial: i+1, quality: +q.toFixed(3), latency: +l.toFixed(1), cost: +c.toFixed(4), operators };
  });
}

// Matches CADENZA's actual utility: log-normalized cost and latency
const MAX_COST = 0.12; // baseline LLM-only cost on validation set
const MAX_LATENCY = 6.0; // baseline LLM-only latency on validation set

function utilFn(q: number, l: number, c: number, wq: number, wl: number, wc: number) {
  const cNorm = Math.log1p(c) / Math.log1p(MAX_COST);
  const lNorm = Math.log1p(l) / Math.log1p(MAX_LATENCY);
  return wq * q - wc * cNorm - wl * lNorm;
}

type PlanState = "idle" | "running" | "done";

export default function D4Optimize({ onNext }: { onNext?: () => void }) {
  const [wq, setWq] = useState(1.0);
  const [wl, setWl] = useState(0.4);
  const [wc, setWc] = useState(0.3);
  const [priorityId, setPriorityId] = useState("balanced");
  const [showWeights, setShowWeights] = useState(false);
  const [validationDone, setValidationDone] = useState(false);
  const [validating, setValidating] = useState(false);

  const [status, setStatus] = useState<Record<string, PlanState>>({ planA: "idle", planB: "idle", planC: "idle" });
  const [trials, setTrials] = useState<Record<string, Trial[]>>({ planA: [], planB: [], planC: [] });
  const [viewPlan, setViewPlan] = useState<string>("planC");
  const [inspectOp, setInspectOp] = useState<string | null>(null);
  const [selectedPoint, setSelectedPoint] = useState<{ pid: string; trial: Trial } | null>(null);

  const logRef = useRef<HTMLDivElement>(null);
  const timersRef = useRef<NodeJS.Timeout[]>([]);

  const applyPriority = (id: string) => {
    setPriorityId(id);
    const p = PRIORITY_PRESETS.find(pp => pp.id === id);
    if (p) { setWq(p.wq); setWl(p.wl); setWc(p.wc); }
  };

  // Ensure validation is done, then call cb
  const ensureValidation = useCallback((cb: () => void) => {
    if (validationDone) { cb(); return; }
    setValidating(true);
    setValidationDone(false);
    const t = setTimeout(() => { setValidationDone(true); setValidating(false); cb(); }, 2000);
    timersRef.current.push(t);
  }, [validationDone]);

  const optimizePlan = useCallback((pid: string) => {
    ensureValidation(() => {
      setStatus(prev => ({ ...prev, [pid]: "running" }));
      setTrials(prev => ({ ...prev, [pid]: [] }));
      setViewPlan(pid);
      const allTrials = generateTrials(pid);
      allTrials.forEach((t, i) => {
        const timer = setTimeout(() => {
          setTrials(prev => ({ ...prev, [pid]: [...prev[pid], t] }));
          if (i === allTrials.length - 1) setStatus(prev => ({ ...prev, [pid]: "done" }));
        }, (i + 1) * 280);
        timersRef.current.push(timer);
      });
    });
  }, [ensureValidation]);

  const optimizeAll = useCallback(() => {
    setStatus({ planA: "idle", planB: "idle", planC: "idle" });
    setTrials({ planA: [], planB: [], planC: [] });
    ensureValidation(() => {
      PLAN_IDS.forEach((pid, pi) => {
        const startDelay = pi * (TRIALS_PER_PLAN * 280 + 400);
        const timer = setTimeout(() => {
          setStatus(prev => ({ ...prev, [pid]: "running" }));
          setViewPlan(pid);
          const allTrials = generateTrials(pid);
          allTrials.forEach((t, i) => {
            const tt = setTimeout(() => {
              setTrials(prev => ({ ...prev, [pid]: [...prev[pid], t] }));
              if (i === allTrials.length - 1) setStatus(prev => ({ ...prev, [pid]: "done" }));
            }, (i + 1) * 280);
            timersRef.current.push(tt);
          });
        }, startDelay);
        timersRef.current.push(timer);
      });
    });
  }, [ensureValidation]);

  // Cleanup timers
  useEffect(() => () => { timersRef.current.forEach(clearTimeout); }, []);

  useEffect(() => { if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight; }, [trials]);

  const anyRunning = PLAN_IDS.some(pid => status[pid] === "running");
  const allDone = PLAN_IDS.every(pid => status[pid] === "done");
  const anyDone = PLAN_IDS.some(pid => status[pid] === "done");

  const findWinner = () => {
    let best = { planId: "", trial: null as Trial | null, u: -Infinity };
    for (const pid of PLAN_IDS) {
      for (const t of trials[pid]) {
        const u = utilFn(t.quality, t.latency, t.cost, wq, wl, wc);
        if (u > best.u) best = { planId: pid, trial: t, u };
      }
    }
    return best.trial ? (best as { planId: string; trial: Trial; u: number }) : null;
  };
  const winner = allDone ? findWinner() : null;

  // View state
  const viewTrials = trials[viewPlan] || [];
  const latestTrial = viewTrials[viewTrials.length - 1];
  const viewPlanDef = PLANS[viewPlan];
  const viewOps = viewPlanDef?.nodes.filter(n => !NON_ROUTABLE_OPS.has(n.label) && OPERATOR_ROUTERS[n.label]) || [];

  return (
    <div className="flex flex-col items-center h-full px-6 overflow-y-auto">
      <div className="max-w-7xl w-full space-y-3 py-2">
        {/* Title */}
        <h1 className="text-4xl font-bold tracking-tight text-gray-900 text-center">Multi-Objective Optimization</h1>

        {/* Priority row */}
        <div className="flex items-center gap-3 flex-wrap">
          {PRIORITY_PRESETS.map(p => (
            <button key={p.id} onClick={() => applyPriority(p.id)}
              className={`px-3 py-1 text-xs rounded-md border transition-all ${priorityId === p.id ? "border-[#0071e3]/40 bg-[#0071e3]/10 text-[#0071e3] font-medium" : "border-gray-200 text-gray-600"}`}>
              {p.label}
            </button>
          ))}
          <button onClick={() => setShowWeights(!showWeights)}
            className={`px-2 py-1 text-xs rounded-md border ${showWeights ? "border-[#0071e3]/40 text-[#0071e3]" : "border-gray-200 text-gray-500"}`}>⚙</button>
          <span className="text-sm font-mono text-gray-400">w_q={wq} w_l={wl} w_c={wc}</span>
          <button onClick={optimizeAll} disabled={anyRunning}
            className="ml-auto px-4 py-1.5 rounded-xl text-sm font-medium bg-[#0071e3] text-white hover:bg-[#0077ed] disabled:opacity-40 transition-all">
            {anyRunning ? "Running..." : anyDone ? "Re-optimize All" : "▶ Optimize All"}
          </button>
        </div>

        {showWeights && (
          <div className="grid grid-cols-3 gap-3 rounded-lg border border-gray-200 bg-gray-50 p-2">
            {[{ l: "w_quality", v: wq, s: setWq, c: "#34c759" }, { l: "w_latency", v: wl, s: setWl, c: "#ff9f0a" }, { l: "w_cost", v: wc, s: setWc, c: "#ff453a" }].map(x => (
              <div key={x.l} className="flex items-center gap-2">
                <span className="text-xs text-gray-500 w-16">{x.l}</span>
                <input type="range" min={0} max={10} value={x.v*10} onChange={e => x.s(Number(e.target.value)/10)} className="flex-1" style={{ accentColor: x.c }} />
                <span className="text-xs font-mono w-6" style={{ color: x.c }}>{x.v.toFixed(1)}</span>
              </div>
            ))}
          </div>
        )}

        {/* Validation */}
        {validating && (
          <div className="rounded-lg border border-gray-200 bg-gray-50 p-2 font-mono text-xs text-gray-500">
            Preparing validation set — 200 tuples, oracle labels...
          </div>
        )}

        {/* Plan cards — ALWAYS visible */}
        <div className="grid grid-cols-3 gap-3">
          {PLAN_IDS.map(pid => {
            const t = trials[pid];
            const pct = (t.length / TRIALS_PER_PLAN) * 100;
            const st = status[pid];
            const isView = viewPlan === pid;
            // Best trial for this plan
            const bestTrial = t.length > 0 ? t.reduce((a, b) => utilFn(a.quality, a.latency, a.cost, wq, wl, wc) >= utilFn(b.quality, b.latency, b.cost, wq, wl, wc) ? a : b) : null;

            return (
              <button key={pid} onClick={() => setViewPlan(pid)}
                className={`text-left rounded-xl border p-3 transition-all ${isView ? "border-gray-400 bg-white shadow-sm" : "border-gray-200 bg-gray-50/50 hover:border-gray-300"}`}>
                {/* Header */}
                <div className="flex items-center justify-between mb-2">
                  <div>
                    <span className="text-base font-semibold" style={{ color: PLAN_COLORS[pid] }}>{PLAN_LABELS[pid]}</span>
                    <span className="text-sm text-gray-400 ml-1.5">{PLAN_SUBS[pid]}</span>
                  </div>
                  {st === "idle" && (
                    <span onClick={(e) => { e.stopPropagation(); optimizePlan(pid); }}
                      className={`px-2.5 py-1 text-xs rounded-md border border-gray-300 text-gray-500 hover:text-gray-700 hover:border-gray-400 ${anyRunning ? "opacity-30 pointer-events-none" : "cursor-pointer"}`}>
                      ▶ Optimize
                    </span>
                  )}
                  {st === "running" && <span className="text-base text-orange-500 font-mono">{t.length}/{TRIALS_PER_PLAN}</span>}
                  {st === "done" && <span className="text-sm text-emerald-500 font-medium">✓ Done</span>}
                </div>

                {/* Progress bar */}
                <div className="h-2 bg-gray-100 rounded-full overflow-hidden mb-3">
                  <div className="h-full rounded-full transition-all duration-300" style={{ width: `${pct}%`, backgroundColor: PLAN_COLORS[pid] }} />
                </div>

                {/* Best result (if any trials done) */}
                {bestTrial && (
                  <div className="text-sm font-mono text-gray-500">
                    Best: Q={bestTrial.quality.toFixed(2)} L={bestTrial.latency.toFixed(1)}s C=${bestTrial.cost.toFixed(3)} U={utilFn(bestTrial.quality, bestTrial.latency, bestTrial.cost, wq, wl, wc).toFixed(2)}
                  </div>
                )}
              </button>
            );
          })}
        </div>

        {/* Log + Pareto — shown when any trials exist */}
        {(anyRunning || anyDone) && validationDone && (
          <div className="flex gap-3">
            {/* Log */}
            <div className="flex-1 rounded-xl border border-gray-200 bg-gray-50 p-3">
              <div className="text-sm uppercase tracking-wider text-gray-500 mb-2">BO Trial Log</div>
              <div ref={logRef} className="max-h-48 overflow-y-auto">
                {PLAN_IDS.flatMap(pid =>
                  trials[pid].map((t, i) => {
                    const u = utilFn(t.quality, t.latency, t.cost, wq, wl, wc);
                    const isBest = winner?.planId === pid && winner?.trial.trial === t.trial;
                    return (
                      <div key={`${pid}-${i}`} className={`text-sm font-mono flex gap-2 py-0.5 ${isBest ? "font-bold" : ""}`}
                        style={{ color: isBest ? PLAN_COLORS[pid] : "#999" }}>
                        <span className="w-14" style={{ color: PLAN_COLORS[pid] }}>{PLAN_LABELS[pid]}</span>
                        <span className="w-8 text-right">t{t.trial}</span>
                        <span className="w-16">Q={t.quality.toFixed(2)}</span>
                        <span className="w-16">L={t.latency.toFixed(1)}s</span>
                        <span className="w-18">C=${t.cost.toFixed(3)}</span>
                        <span className="w-16">U={u.toFixed(2)}</span>
                        {isBest && <span>★</span>}
                      </div>
                    );
                  })
                )}
              </div>
            </div>

            {/* Pareto */}
            <div className="w-80 rounded-xl border border-gray-200 bg-gray-50 p-3">
              <div className="text-sm uppercase tracking-wider text-gray-500 mb-2">Quality vs Cost</div>
              <div className="relative h-48 border border-gray-200 rounded bg-white">
                {/* X axis label */}
                <div className="absolute bottom-1 inset-x-0 text-xs text-gray-400 text-center pointer-events-none">Cost →</div>
                {/* Y axis label */}
                <div className="absolute text-xs text-gray-400 pointer-events-none" style={{ writingMode: "vertical-rl", transform: "rotate(180deg)", left: 4, top: "50%", marginTop: "-1.5em" }}>Quality →</div>
                {PLAN_IDS.map(pid =>
                  trials[pid].map((t, i) => {
                    const isBest = winner?.planId === pid && winner?.trial.trial === t.trial;
                    return (
                      <div key={`${pid}-${i}`}
                        className="absolute rounded-full transition-all duration-300 cursor-pointer hover:ring-2 hover:ring-gray-400"
                        onClick={() => setSelectedPoint(selectedPoint?.trial.trial === t.trial && selectedPoint?.pid === pid ? null : { pid, trial: t })}
                        style={{
                          width: isBest ? 16 : 9, height: isBest ? 16 : 9,
                          backgroundColor: PLAN_COLORS[pid], opacity: isBest ? 1 : 0.5,
                          left: `${Math.min(85, (t.cost/0.12)*75+10)}%`,
                          bottom: `${Math.min(85, (t.quality-0.5)/0.5*75+10)}%`,
                          border: (selectedPoint?.trial.trial === t.trial && selectedPoint?.pid === pid) ? "2px solid #333" : isBest ? "2px solid white" : "none",
                          boxShadow: isBest ? "0 0 6px rgba(0,0,0,0.3)" : "none",
                          transform: "translate(-50%, 50%)",
                        }} />
                    );
                  })
                )}
                <div className="absolute top-2 right-2 space-y-1">
                  {PLAN_IDS.map(pid => (
                    <div key={pid} className="flex items-center gap-1.5">
                      <div className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: PLAN_COLORS[pid] }} />
                      <span className="text-xs text-gray-500">{PLAN_LABELS[pid]}</span>
                    </div>
                  ))}
                </div>
              </div>
              {selectedPoint && (
                <div className="mt-2 text-xs font-mono text-gray-600 flex gap-3">
                  <span style={{ color: PLAN_COLORS[selectedPoint.pid] }}>{PLAN_LABELS[selectedPoint.pid]} t{selectedPoint.trial.trial}</span>
                  <span>Q={selectedPoint.trial.quality.toFixed(3)}</span>
                  <span>L={selectedPoint.trial.latency.toFixed(1)}s</span>
                  <span>C=${selectedPoint.trial.cost.toFixed(4)}</span>
                </div>
              )}
            </div>
          </div>
        )}

        {/* Per-operator router state — shown when selected plan has trials */}
        {latestTrial && viewOps.length > 0 && (
          <div className="rounded-xl border border-gray-200 bg-gray-50 p-3">
            <div className="flex items-center gap-2 mb-2">
              <span className="text-base font-semibold" style={{ color: PLAN_COLORS[viewPlan] }}>{PLAN_LABELS[viewPlan]}</span>
              <span className="text-xs text-gray-400">Per-operator routing — Trial {latestTrial.trial}/{TRIALS_PER_PLAN}</span>
            </div>
            <div className="grid grid-cols-2 lg:grid-cols-3 gap-2">
              {viewOps.map(node => {
                const opState = latestTrial.operators[node.label];
                const router = OPERATOR_ROUTERS[node.label];
                if (!opState || !router) return null;
                const cat = OP_CATEGORIES[node.category as OpCategory];
                const isInspected = inspectOp === node.label;
                return (
                  <button key={node.id} onClick={() => setInspectOp(isInspected ? null : node.label)}
                    className={`text-left rounded-lg border p-2 transition-all ${isInspected ? "ring-2 ring-gray-400" : "hover:border-gray-300"}`}
                    style={{ borderColor: cat.color + "25" }}>
                    <div className="flex items-center gap-1.5 mb-1">
                      <div className="w-2 h-2 rounded-sm" style={{ backgroundColor: cat.color }} />
                      <span className="text-xs font-mono font-bold" style={{ color: cat.color }}>{node.label}</span>
                    </div>
                    <div className="flex h-2 rounded-full overflow-hidden mb-1">
                      {router.backends.map((b, bi) => (
                        <div key={bi} className="h-full transition-all duration-500" style={{ width: `${opState.routerDist[bi]}%`, backgroundColor: b.color }} />
                      ))}
                    </div>
                    <div className="flex gap-2 text-xs">
                      {router.backends.map((b, bi) => (
                        <span key={bi} style={{ color: b.color }}>{b.name} {opState.routerDist[bi]}%</span>
                      ))}
                    </div>
                    {router.backends.length > 1 && <div className="text-xs text-gray-500 mt-0.5">θ = {opState.threshold}</div>}
                  </button>
                );
              })}
            </div>

            {/* Operator detail panel */}
            {inspectOp && OPERATOR_ROUTERS[inspectOp] && (() => {
              const router = OPERATOR_ROUTERS[inspectOp];
              const opState = latestTrial.operators[inspectOp];
              return (
                <motion.div className="rounded-lg border border-gray-200 bg-white p-3 mt-2"
                  initial={{ opacity: 0, y: -5 }} animate={{ opacity: 1, y: 0 }}>
                  <div className="flex items-center justify-between mb-2">
                    <div>
                      <span className="text-sm font-semibold text-gray-800">{router.title}</span>
                      <span className="text-xs text-gray-400 ml-2">{inspectOp}</span>
                    </div>
                    <button onClick={() => setInspectOp(null)} className="text-gray-400 hover:text-gray-600">×</button>
                  </div>
                  <div className="text-sm text-gray-600 mb-2">{router.desc}</div>
                  <div className="space-y-1.5">
                    {router.backends.map((b, bi) => (
                      <div key={bi} className="flex items-center gap-2 text-sm">
                        <div className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: b.color }} />
                        <span className="font-medium" style={{ color: b.color }}>{b.name}</span>
                        <span className="text-gray-400 italic">{b.role.replace('_','-')}</span>
                        <span className="ml-auto font-mono font-semibold" style={{ color: b.color }}>{opState?.routerDist[bi] ?? "?"}%</span>
                      </div>
                    ))}
                  </div>
                </motion.div>
              );
            })()}
          </div>
        )}

        {/* Winner */}
        {winner && !anyRunning && (
          <motion.div className="rounded-xl border border-yellow-500/30 bg-yellow-50 p-3 flex items-center gap-3"
            initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}>
            <span className="text-2xl">🏆</span>
            <div className="flex-1">
              <div className="text-base font-semibold text-gray-800">{PLAN_LABELS[winner.planId]} Wins — Utility {winner.u.toFixed(3)}</div>
              <div className="text-sm text-gray-600">Q: {winner.trial.quality.toFixed(2)} | L: {winner.trial.latency.toFixed(1)}s | C: ${winner.trial.cost.toFixed(3)}</div>
            </div>
            <button onClick={onNext}
              className="px-5 py-1.5 rounded-xl bg-[#0071e3] text-white text-sm font-medium hover:bg-[#0077ed] transition-colors">
              Results →
            </button>
          </motion.div>
        )}
      </div>
    </div>
  );
}
