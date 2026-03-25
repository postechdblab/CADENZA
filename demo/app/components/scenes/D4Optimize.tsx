"use client";

import { useState, useEffect, useRef, useCallback } from "react";
import dynamic from "next/dynamic";
import { motion, AnimatePresence } from "framer-motion";
import { PLANS, OPERATOR_ROUTERS, NON_ROUTABLE_OPS, OP_CATEGORIES, PRIORITY_PRESETS, PLAN_COLORS, getActivePlanIds, getActivePlans, getPhysicalState, type OpCategory } from "@/app/lib/data";

const FlowDag = dynamic(() => import("@/app/components/ui/FlowDag"), { ssr: false });
const TRIALS_PER_PLAN = 20;

interface OperatorState { routerDist: number[]; threshold: number; }
interface Trial {
  trial: number; quality: number; latency: number; cost: number;
  operators: Record<string, OperatorState>;
}

function generateTrials(planId: string): Trial[] {
  const allPlans = getActivePlans();
  const plan = allPlans[planId] || PLANS[planId];
  const seed = planId === "planA" ? 1 : planId === "planB" ? 2 : planId === "planC" ? 3 : 4;
  const rng = (i: number) => { const x = Math.sin(seed * 1000 + i * 137.5) * 10000; return x - Math.floor(x); };
  const configs: Record<string, { q0: number; qT: number; l0: number; lT: number; c0: number; cT: number }> = {
    planA: { q0: 0.50, qT: 0.65, l0: 25, lT: 18, c0: 0.25, cT: 0.15 },
    planB: { q0: 0.62, qT: 0.80, l0: 58, lT: 45, c0: 0.90, cT: 0.62 },
    planC: { q0: 0.72, qT: 0.89, l0: 85, lT: 62, c0: 1.40, cT: 0.95 },
  };
  // Baseline/competitor: expensive single-operator
  const defaultCfg = { q0: 0.85, qT: 0.92, l0: 6.5, lT: 6.0, c0: 0.13, cT: 0.12 };
  const cfg = configs[planId] || defaultCfg;
  const ops = plan.nodes.filter(n => !NON_ROUTABLE_OPS.has(n.label) && OPERATOR_ROUTERS[n.label]);

  return Array.from({ length: TRIALS_PER_PLAN }, (_, i) => {
    const p = i / (TRIALS_PER_PLAN - 1);
    const explore = Math.max(0.1, 1 - p * 1.2);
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

const MAX_COST = 12.5;    // baseline LLM-based cost on 5K products
const MAX_LATENCY = 320;  // baseline LLM-based latency on 5K products
function utilFn(q: number, l: number, c: number, wq: number, wl: number, wc: number) {
  return wq * q - wc * (Math.log1p(c) / Math.log1p(MAX_COST)) - wl * (Math.log1p(l) / Math.log1p(MAX_LATENCY));
}

type PlanState = "idle" | "running" | "done";

export default function D4Optimize({ onNext }: { onNext?: () => void }) {
  const PLAN_IDS = getActivePlanIds();
  const allPlansMap = getActivePlans();
  const physicalState = getPhysicalState();
  const planLabel = (pid: string) => allPlansMap[pid]?.name || pid;

  const [wq, setWq] = useState(1.0);
  const [wl, setWl] = useState(0.4);
  const [wc, setWc] = useState(0.3);
  const [priorityId, setPriorityId] = useState("balanced");
  const [showWeights, setShowWeights] = useState(false);
  const [validationDone, setValidationDone] = useState(false);
  const [validating, setValidating] = useState(false);

  const initStatus: Record<string, PlanState> = {};
  const initTrials: Record<string, Trial[]> = {};
  PLAN_IDS.forEach(id => { initStatus[id] = "idle"; initTrials[id] = []; });

  const [status, setStatus] = useState<Record<string, PlanState>>(initStatus);
  const [trials, setTrials] = useState<Record<string, Trial[]>>(initTrials);
  const [viewPlan, setViewPlan] = useState<string>(PLAN_IDS[0] || "planA");
  const [inspectOp, setInspectOp] = useState<string | null>(null);
  // User-overridden router_p logits: opLabel → number[] (softmax weights)
  const [userLogits, setUserLogits] = useState<Record<string, number[]>>({});

  const logRef = useRef<HTMLDivElement>(null);
  const timersRef = useRef<NodeJS.Timeout[]>([]);

  const switchToPlan = (pid: string) => {
    setViewPlan(pid);
    const p = allPlansMap[pid] || PLANS[pid];
    const firstOp = p?.nodes.find(n => !NON_ROUTABLE_OPS.has(n.label) && OPERATOR_ROUTERS[n.label]);
    setInspectOp(firstOp?.label ?? null);
  };

  const applyPriority = (id: string) => {
    setPriorityId(id);
    const p = PRIORITY_PRESETS.find(pp => pp.id === id);
    if (p) { setWq(p.wq); setWl(p.wl); setWc(p.wc); }
  };

  const ensureValidation = useCallback((cb: () => void) => {
    if (validationDone) { cb(); return; }
    setValidating(true);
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
        }, (i + 1) * 250);
        timersRef.current.push(timer);
      });
    });
  }, [ensureValidation]);

  // Separate plan groups
  const competitorIds = PLAN_IDS.filter(id => {
    const p = allPlansMap[id];
    return p && (p.nodes.some(n => n.label === "SemJoin" || n.label === "SemFilter"));
  });
  const cadenzaIds = PLAN_IDS.filter(id => !competitorIds.includes(id));

  const optimizeGroup = useCallback((pids: string[], singleRun = false) => {
    pids.forEach(pid => { setStatus(prev => ({ ...prev, [pid]: "idle" })); setTrials(prev => ({ ...prev, [pid]: [] })); });
    ensureValidation(() => {
      if (singleRun) {
        // Baselines: single trial each, instant
        pids.forEach((pid, pi) => {
          const timer = setTimeout(() => {
            setStatus(prev => ({ ...prev, [pid]: "running" }));
            switchToPlan(pid);
            const allTrials = generateTrials(pid);
            // Take only the last (converged) trial as the single result
            const result = allTrials[allTrials.length - 1];
            const tt = setTimeout(() => {
              setTrials(prev => ({ ...prev, [pid]: [result] }));
              setStatus(prev => ({ ...prev, [pid]: "done" }));
            }, 500);
            timersRef.current.push(tt);
          }, pi * 800);
          timersRef.current.push(timer);
        });
      } else {
        // CADENZA: full BO
        pids.forEach((pid, pi) => {
          const startDelay = pi * (TRIALS_PER_PLAN * 250 + 400);
          const timer = setTimeout(() => {
            setStatus(prev => ({ ...prev, [pid]: "running" }));
            switchToPlan(pid);
            const allTrials = generateTrials(pid);
            allTrials.forEach((t, i) => {
              const tt = setTimeout(() => {
                setTrials(prev => ({ ...prev, [pid]: [...prev[pid], t] }));
                if (i === allTrials.length - 1) setStatus(prev => ({ ...prev, [pid]: "done" }));
              }, (i + 1) * 250);
              timersRef.current.push(tt);
            });
          }, startDelay);
          timersRef.current.push(timer);
        });
      }
    });
  }, [ensureValidation]);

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

  // Add a manual trial using current user-adjusted router_p logits
  const addManualTrial = () => {
    const pid = viewPlan;
    const existing = trials[pid] || [];
    const trialNum = existing.length + 1;
    const rng = () => Math.random();

    // Compute metrics based on user logits — more cheap backends → lower cost but potentially lower quality
    const ops = (allPlansMap[pid] || PLANS[pid])?.nodes.filter(n => !NON_ROUTABLE_OPS.has(n.label) && OPERATOR_ROUTERS[n.label]) || [];
    let avgCheapRatio = 0;
    const operators: Record<string, OperatorState> = {};
    ops.forEach(node => {
      const router = OPERATOR_ROUTERS[node.label];
      if (!router) return;
      const dist = getOpDist(node.label);
      if (!dist) return;
      operators[node.label] = { routerDist: dist, threshold: +(0.3 + rng() * 0.4).toFixed(2) };
      // cheap ratio = % going to first (cheapest) backend
      avgCheapRatio += dist[0] / 100;
    });
    avgCheapRatio /= Math.max(ops.length, 1);

    // Higher cheap ratio → lower cost, lower quality
    const baseQ = pid === "planA" ? 0.63 : pid === "planB" ? 0.80 : 0.89;
    const baseC = pid === "planA" ? 0.012 : pid === "planB" ? 0.065 : 0.038;
    const baseL = pid === "planA" ? 1.2 : pid === "planB" ? 3.5 : 2.5;
    const q = Math.min(1, Math.max(0.3, baseQ - (avgCheapRatio - 0.5) * 0.15 + (rng() - 0.5) * 0.05));
    const c = Math.max(0.003, baseC * (1.5 - avgCheapRatio) + (rng() - 0.5) * 0.005);
    const l = Math.max(0.3, baseL * (1.3 - avgCheapRatio * 0.6) + (rng() - 0.5) * 0.3);

    const newTrial: Trial = {
      trial: trialNum, quality: +q.toFixed(3), latency: +l.toFixed(1), cost: +c.toFixed(4), operators,
    };
    setTrials(prev => ({ ...prev, [pid]: [...prev[pid], newTrial] }));
  };

  const viewTrials = trials[viewPlan] || [];
  const latestTrial = viewTrials[viewTrials.length - 1];
  const viewPlanDef = allPlansMap[viewPlan] || PLANS[viewPlan];
  const viewIsBaseline = competitorIds.includes(viewPlan);
  const viewOps = viewPlanDef?.nodes.filter(n => !NON_ROUTABLE_OPS.has(n.label) && OPERATOR_ROUTERS[n.label]) || [];

  const handleDagClick = (nodeId: string) => {
    const node = viewPlanDef.nodes.find(n => n.id === nodeId);
    if (!node) return;
    if (!NON_ROUTABLE_OPS.has(node.label) && OPERATOR_ROUTERS[node.label])
      setInspectOp(inspectOp === node.label ? null : node.label);
  };
  const inspectNodeId = inspectOp ? viewPlanDef?.nodes.find(n => n.label === inspectOp)?.id ?? null : null;
  const disabledNodeIds = new Set(
    viewPlanDef?.nodes.filter(n => NON_ROUTABLE_OPS.has(n.label) || !OPERATOR_ROUTERS[n.label]).map(n => n.id) || []
  );

  // softmax: logits → probabilities → percentages
  const softmax = (logits: number[]): number[] => {
    const maxL = Math.max(...logits);
    const exps = logits.map(l => Math.exp(l - maxL));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps.map(e => Math.round((e / sum) * 100));
  };

  // Get routing distribution: user logits → trial data → default
  const getOpDist = (opLabel: string): number[] | undefined => {
    const router = OPERATOR_ROUTERS[opLabel];
    if (!router) return undefined;
    if (userLogits[opLabel]) {
      const pcts = softmax(userLogits[opLabel]);
      // fix rounding to sum to 100
      pcts[0] += 100 - pcts.reduce((a, b) => a + b, 0);
      return pcts;
    }
    if (latestTrial?.operators[opLabel]?.routerDist) return latestTrial.operators[opLabel].routerDist;
    const n = router.backends.length;
    const base = Math.floor(100 / n);
    return router.backends.map((_, i) => i === 0 ? base + (100 - base * n) : base);
  };

  // Get current logits for an operator
  const getLogits = (opLabel: string): number[] => {
    if (userLogits[opLabel]) return userLogits[opLabel];
    // Derive logits from current distribution (reverse softmax approximation)
    const dist = getOpDist(opLabel);
    const router = OPERATOR_ROUTERS[opLabel];
    if (!dist || !router) return [0];
    return dist.map(p => Math.log(Math.max(p, 1) / 100));
  };

  return (
    <div className="flex flex-col items-center h-full px-6 overflow-y-auto">
      <div className="max-w-7xl w-full space-y-3 py-2">
        <h1 className="text-4xl font-bold tracking-tight text-gray-900 text-center">Multi-Objective Optimization</h1>

        {/* Priority + controls */}
        <div className="flex items-center gap-3 flex-wrap">
          {PRIORITY_PRESETS.map(p => (
            <button key={p.id} onClick={() => applyPriority(p.id)}
              className={`px-3 py-1 text-sm rounded-md border transition-all ${priorityId === p.id ? "border-[#0071e3]/40 bg-[#0071e3]/10 text-[#0071e3] font-medium" : "border-gray-200 text-gray-600"}`}>
              {p.label}
            </button>
          ))}
          <button onClick={() => setShowWeights(!showWeights)}
            className={`px-2 py-1 text-sm rounded-md border ${showWeights ? "border-[#0071e3]/40 text-[#0071e3]" : "border-gray-200 text-gray-500"}`}>⚙</button>
          <span className="text-sm font-mono text-gray-400">w_q={wq} w_l={wl} w_c={wc}</span>
          <div className="ml-auto flex gap-2">
            {cadenzaIds.length > 0 && (
              <button onClick={() => optimizeGroup(cadenzaIds, false)} disabled={anyRunning}
                className="px-4 py-1.5 rounded-xl text-sm font-medium bg-[#0071e3] text-white hover:bg-[#0077ed] disabled:opacity-40 transition-all">
                {anyRunning ? "Running..." : "Optimize CADENZA"}
              </button>
            )}
            {competitorIds.length > 0 && (
              <button onClick={() => optimizeGroup(competitorIds, true)} disabled={anyRunning}
                className="px-4 py-1.5 rounded-xl text-sm font-medium border border-gray-400 text-gray-700 hover:bg-gray-50 disabled:opacity-40 transition-all">
                {anyRunning ? "Running..." : "Optimize Baselines"}
              </button>
            )}
          </div>
        </div>

        {showWeights && (
          <div className="grid grid-cols-3 gap-3 rounded-lg border border-gray-200 bg-gray-50 p-2">
            {[{ l: "w_quality", v: wq, s: setWq, c: "#34c759" }, { l: "w_latency", v: wl, s: setWl, c: "#ff9f0a" }, { l: "w_cost", v: wc, s: setWc, c: "#ff453a" }].map(x => (
              <div key={x.l} className="flex items-center gap-2">
                <span className="text-sm text-gray-500 w-16">{x.l}</span>
                <input type="range" min={0} max={10} value={x.v*10} onChange={e => x.s(Number(e.target.value)/10)} className="flex-1" style={{ accentColor: x.c }} />
                <span className="text-sm font-mono w-6" style={{ color: x.c }}>{x.v.toFixed(1)}</span>
              </div>
            ))}
          </div>
        )}

        {validating && (
          <div className="rounded-lg border border-gray-200 bg-gray-50 p-2 text-sm font-mono text-gray-500">
            Preparing validation set — 50 tuples, oracle labels...
          </div>
        )}

        {/* CADENZA Plans */}
        {cadenzaIds.length > 0 && (
          <div>
            <div className="text-xs uppercase tracking-wider text-gray-400 font-medium mb-1.5">CADENZA Plans — Bayesian Optimization</div>
            <div className="flex gap-2 flex-wrap">
              {cadenzaIds.map(pid => {
                const t = trials[pid] || [];
                const pct = (t.length / TRIALS_PER_PLAN) * 100;
                const st = status[pid] || "idle";
                const isView = viewPlan === pid;
                const bestTrial = t.length > 0 ? t.reduce((a, b) => utilFn(a.quality, a.latency, a.cost, wq, wl, wc) >= utilFn(b.quality, b.latency, b.cost, wq, wl, wc) ? a : b) : null;
                return (
                  <button key={pid} onClick={() => switchToPlan(pid)}
                    className={`text-left rounded-lg border px-2.5 py-1.5 w-64 transition-all ${isView ? "border-[#0071e3] bg-white shadow-sm" : "border-gray-200 bg-gray-50/50 hover:border-gray-300"}`}>
                    <div className="flex items-center justify-between mb-1">
                      <span className="text-sm font-semibold" style={{ color: PLAN_COLORS[pid] || "#0071e3" }}>{planLabel(pid)}</span>
                      {st === "running" && <span className="text-sm text-orange-500 font-mono">{t.length}/{TRIALS_PER_PLAN}</span>}
                      {st === "done" && <span className="text-xs text-emerald-500 font-medium">Done</span>}
                    </div>
                    <div className="h-1 bg-gray-100 rounded-full overflow-hidden mb-1">
                      <div className="h-full rounded-full transition-all duration-300" style={{ width: `${pct}%`, backgroundColor: PLAN_COLORS[pid] || "#0071e3" }} />
                    </div>
                    {bestTrial && (
                      <div className="text-xs font-mono text-gray-500">
                        Q={bestTrial.quality.toFixed(2)} L={bestTrial.latency.toFixed(1)}s C=${bestTrial.cost.toFixed(3)}
                      </div>
                    )}
                  </button>
                );
              })}
            </div>
          </div>
        )}

        {/* Baseline Plans */}
        {competitorIds.length > 0 && (
          <div>
            <div className="text-xs uppercase tracking-wider text-gray-400 font-medium mb-1.5">Baselines — Single Run</div>
            <div className="flex gap-2 flex-wrap">
              {competitorIds.map(pid => {
                const t = trials[pid] || [];
                const st = status[pid] || "idle";
                const isView = viewPlan === pid;
                const result = t[0];
                return (
                  <button key={pid} onClick={() => switchToPlan(pid)}
                    className={`text-left rounded-lg border px-2.5 py-1.5 w-64 transition-all ${isView ? "border-gray-500 bg-white shadow-sm" : "border-gray-200 bg-gray-50/50 hover:border-gray-300"}`}>
                    <div className="flex items-center justify-between mb-1">
                      <span className="text-sm font-semibold text-gray-700">{planLabel(pid)}</span>
                      {st === "done" && <span className="text-xs text-emerald-500 font-medium">Done</span>}
                    </div>
                    {result ? (
                      <div className="text-xs font-mono text-gray-500">
                        Q={result.quality.toFixed(2)} L={result.latency.toFixed(1)}s C=${result.cost.toFixed(3)}
                      </div>
                    ) : (
                      <div className="text-xs text-gray-400">Not evaluated</div>
                    )}
                  </button>
                );
              })}
            </div>
          </div>
        )}

        {/* Row 2: 3 columns — DAG+Summary | Routing Detail | Trial Log + Pareto */}
        {PLAN_IDS.length > 0 && viewPlanDef && <div className="grid grid-cols-[280px_1fr_300px] gap-3">
          {/* Col 1: DAG + operator routing summary */}
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <div className="text-sm text-gray-400">
                <span className="font-semibold" style={{ color: PLAN_COLORS[viewPlan] || "#666" }}>{planLabel(viewPlan)}</span>
                {latestTrial && !viewIsBaseline ? ` Trial ${latestTrial.trial}/${TRIALS_PER_PLAN}` : ""}
              </div>
              {!viewIsBaseline && (
                <button onClick={addManualTrial} disabled={anyRunning}
                  className="px-2.5 py-1 text-xs rounded-md border border-purple-300 text-purple-600 hover:bg-purple-50 transition-all disabled:opacity-30">
                  + Add Trial
                </button>
              )}
            </div>
              <FlowDag
                dagNodes={viewPlanDef.nodes}
                dagEdges={viewPlanDef.edges}
                onNodeClick={handleDagClick}
                selectedNodeId={inspectNodeId}
                disabledNodeIds={disabledNodeIds}
                height={240}
              />
              <div className="space-y-1">
                {viewOps.map(node => {
                  const dist = getOpDist(node.label);
                  const router = OPERATOR_ROUTERS[node.label];
                  if (!dist || !router) return null;
                  const cat = OP_CATEGORIES[node.category as OpCategory];
                  const isActive = inspectOp === node.label;
                  const isComp = node.label === "SemJoin" || node.label === "SemFilter";
                  return (
                    <button key={node.id} onClick={() => setInspectOp(isActive ? null : node.label)}
                      className={`w-full text-left rounded-md border px-2 py-1.5 transition-all ${isActive ? "ring-1 ring-gray-400 bg-white" : "bg-gray-50/50 hover:bg-white"}`}
                      style={{ borderColor: cat.color + "25" }}>
                      <div className="flex items-center gap-1.5">
                        <span className="text-xs font-mono font-bold" style={{ color: cat.color }}>{node.label}</span>
                        {isComp ? (
                          <span className="text-[10px] text-gray-400 ml-auto">single impl</span>
                        ) : (
                          <div className="flex-1 flex h-1.5 rounded-full overflow-hidden">
                            {router.backends.map((b, bi) => (
                              <div key={bi} className="h-full transition-all duration-500" style={{ width: `${dist[bi]}%`, backgroundColor: b.color }} />
                            ))}
                          </div>
                        )}
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Col 2: Routing detail + user control */}
            <div>
              <AnimatePresence mode="wait">
                {!inspectOp ? (
                  <motion.div key="empty" className="flex flex-col items-center justify-center h-full text-center"
                    initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
                    <div className="text-base text-gray-400 mb-1">Select an Operator</div>
                    <div className="text-sm text-gray-300">Click a node to see routing details</div>
                  </motion.div>
                ) : (() => {
                  const router = OPERATOR_ROUTERS[inspectOp];
                  const dist = getOpDist(inspectOp);
                  const opState = latestTrial?.operators[inspectOp];
                  if (!router || !dist) return null;
                  const isCompetitorOp = inspectOp === "SemJoin" || inspectOp === "SemFilter";

                  if (isCompetitorOp) {
                    const chosenIdx = physicalState.selectedImpl[inspectOp] ?? 0;
                    const chosen = router.backends[chosenIdx];
                    return (
                      <motion.div key={inspectOp} className="rounded-xl border border-gray-200 bg-gray-50/80 p-4 space-y-3"
                        initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}>
                        <div className="flex items-center justify-between">
                          <div>
                            <div className="text-base font-semibold text-gray-800">{router.title}</div>
                            <div className="text-sm text-gray-500">{router.desc}</div>
                          </div>
                          <button onClick={() => setInspectOp(null)} className="text-gray-400 hover:text-gray-600 text-lg">×</button>
                        </div>
                        <div className="rounded-lg border p-3" style={{ borderColor: chosen.color + "40", backgroundColor: chosen.color + "08" }}>
                          <div className="flex items-center gap-2 mb-1">
                            <div className="w-3 h-3 rounded-full" style={{ backgroundColor: chosen.color }} />
                            <span className="text-base font-semibold" style={{ color: chosen.color }}>{chosen.name}</span>
                            <span className="text-sm text-gray-400 italic">{chosen.role.replace('_', '-')}</span>
                          </div>
                          <div className="text-sm text-gray-600">{chosen.desc}</div>
                          {chosen.code && (
                            <div className="mt-2 px-3 py-2 rounded bg-gray-100 border border-gray-200">
                              <code className="text-xs font-mono text-gray-600 whitespace-pre-wrap">{chosen.code}</code>
                            </div>
                          )}
                        </div>
                        <div className="text-xs text-gray-400">Selected in Physical Plans. No router — single implementation.</div>
                      </motion.div>
                    );
                  }

                  const logits = getLogits(inspectOp);
                  return (
                    <motion.div key={inspectOp} className="rounded-xl border border-gray-200 bg-gray-50/80 p-4 space-y-3"
                      initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}>
                      <div className="flex items-center justify-between">
                        <div>
                          <div className="text-base font-semibold text-gray-800">{router.title}</div>
                          <div className="text-sm text-gray-500">{router.desc}</div>
                        </div>
                        <button onClick={() => setInspectOp(null)} className="text-gray-400 hover:text-gray-600 text-lg">×</button>
                      </div>

                      {/* Router features */}
                      {router.feature !== "N/A" && (
                        <div className="rounded-lg border border-purple-200 bg-purple-50/30 p-3">
                          <div className="text-xs font-semibold text-purple-700 uppercase tracking-wider mb-1.5">Router Features</div>
                          <div className="flex flex-wrap gap-1.5">
                            {router.feature.split(" · ").map((feat, i) => (
                              <span key={i} className="text-xs font-mono text-purple-700 px-2 py-0.5 rounded-full border border-purple-200 bg-white">{feat}</span>
                            ))}
                          </div>
                        </div>
                      )}

                      {/* Per-backend router_p sliders + distribution */}
                      <div className="space-y-2">
                        <div className="text-xs font-semibold text-gray-500 uppercase tracking-wider">router_p (softmax logits) → Routing Distribution</div>
                        {router.backends.map((b, bi) => (
                          <div key={bi} className="rounded-lg border p-2.5"
                            style={{ borderColor: b.color + "25", backgroundColor: b.color + "05" }}>
                            <div className="flex items-center gap-2 mb-1">
                              <div className="w-2.5 h-2.5 rounded-full flex-shrink-0" style={{ backgroundColor: b.color }} />
                              <span className="text-sm font-semibold" style={{ color: b.color }}>{b.name}</span>
                              <span className="text-xs text-gray-400 italic">{b.role.replace('_', '-')}</span>
                              <span className="ml-auto text-sm font-mono font-bold" style={{ color: b.color }}>{dist[bi]}%</span>
                            </div>
                            <div className="flex items-center gap-2">
                              <span className="text-[10px] text-gray-400 font-mono w-6">{logits[bi].toFixed(1)}</span>
                              <input type="range" min={-30} max={30} value={logits[bi] * 10}
                                onChange={e => {
                                  const newLogits = [...logits];
                                  newLogits[bi] = Number(e.target.value) / 10;
                                  setUserLogits(prev => ({ ...prev, [inspectOp!]: newLogits }));
                                }}
                                className="flex-1 h-1.5 rounded-full appearance-none cursor-pointer"
                                style={{ accentColor: b.color }} />
                            </div>
                          </div>
                        ))}
                      </div>

                      {/* Overall routing bar */}
                      <div className="flex h-5 rounded-lg overflow-hidden border border-gray-200">
                        {router.backends.map((b, bi) => (
                          <div key={bi} className="h-full flex items-center justify-center text-[10px] text-white font-bold transition-all duration-300"
                            style={{ width: `${dist[bi]}%`, backgroundColor: b.color }}>
                            {dist[bi] > 10 ? `${dist[bi]}%` : ""}
                          </div>
                        ))}
                      </div>

                    </motion.div>
                  );
                })()}
              </AnimatePresence>
            </div>

            {/* Col 3: Trial log + Pareto */}
            <div className="space-y-2">
              {/* Pareto */}
              <div className="rounded-lg border border-gray-200 bg-gray-50 p-2">
                <div className="text-xs uppercase tracking-wider text-gray-400 mb-1">Quality vs Cost</div>
                <div className="relative h-44 border border-gray-200 rounded bg-white">
                  <div className="absolute bottom-0.5 inset-x-0 text-xs text-gray-400 text-center pointer-events-none">Cost →</div>
                  <div className="absolute text-xs text-gray-400 pointer-events-none" style={{ writingMode: "vertical-rl", transform: "rotate(180deg)", left: 2, top: "50%", marginTop: "-1em" }}>Quality →</div>
                  {PLAN_IDS.map(pid =>
                    trials[pid].map((t, i) => {
                      const isBest = winner?.planId === pid && winner?.trial.trial === t.trial;
                      return (
                        <div key={`${pid}-${i}`}
                          className="absolute rounded-full transition-all duration-300"
                          style={{
                            width: isBest ? 14 : 8, height: isBest ? 14 : 8,
                            backgroundColor: PLAN_COLORS[pid], opacity: isBest ? 1 : 0.4,
                            left: `${Math.min(88, (t.cost/2.0)*70+10)}%`,
                            bottom: `${Math.min(88, (t.quality-0.4)/0.6*70+10)}%`,
                            border: isBest ? "2px solid white" : "none",
                            boxShadow: isBest ? "0 0 4px rgba(0,0,0,0.3)" : "none",
                            transform: "translate(-50%, 50%)",
                          }} />
                      );
                    })
                  )}
                </div>
              </div>

              {/* Trial log */}
              <div className="rounded-lg border border-gray-200 bg-gray-50 p-2">
                <div className="text-xs uppercase tracking-wider text-gray-400 mb-1">Trial Log</div>
                <div ref={logRef} className="max-h-36 overflow-y-auto space-y-px">
                  {PLAN_IDS.flatMap(pid =>
                    trials[pid].map((t, i) => {
                      const u = utilFn(t.quality, t.latency, t.cost, wq, wl, wc);
                      const isBest = winner?.planId === pid && winner?.trial.trial === t.trial;
                      return (
                        <div key={`${pid}-${i}`} className={`text-xs font-mono flex gap-1 ${isBest ? "font-bold" : ""}`}
                          style={{ color: isBest ? PLAN_COLORS[pid] || "#666" : "#aaa" }}>
                          <span className="w-16 truncate" style={{ color: PLAN_COLORS[pid] || "#666" }}>{planLabel(pid)}</span>
                          <span className="w-4">{t.trial}</span>
                          <span className="w-10">Q{t.quality.toFixed(2)}</span>
                          <span className="w-12">C{t.cost.toFixed(3)}</span>
                          <span className="w-10">U{u.toFixed(2)}</span>
                          {isBest && <span>★</span>}
                        </div>
                      );
                    })
                  )}
                </div>
              </div>
            </div>
          </div>}

        {/* Winner */}
        {winner && !anyRunning && (
          <motion.div className="rounded-xl border border-yellow-500/30 bg-yellow-50 p-3 flex items-center gap-3"
            initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}>
            <span className="text-2xl">🏆</span>
            <div className="flex-1">
              <div className="text-base font-semibold text-gray-800">{planLabel(winner.planId)} — Utility {winner.u.toFixed(3)}</div>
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
