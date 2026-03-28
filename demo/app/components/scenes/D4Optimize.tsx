"use client";

import React, { useState, useEffect, useRef, useCallback } from "react";
import dynamic from "next/dynamic";
import { motion, AnimatePresence } from "framer-motion";
import { PLANS, OPERATOR_ROUTERS, NON_ROUTABLE_OPS, OP_CATEGORIES, PRIORITY_PRESETS, PLAN_COLORS, getActivePlanIds, getActivePlans, getPhysicalState, isComparisonMode, getPrevRun, exitComparisonMode, saveRun, getRunHistory, type RunRecord, type OpCategory } from "@/app/lib/data";

const FlowDag = dynamic(() => import("@/app/components/ui/FlowDag"), { ssr: false });
const TRIALS_PER_PLAN = 20;

interface OperatorState { routerDist: number[]; threshold: number; }
interface Trial {
  trial: number; quality: number; latency: number; cost: number;
  operators: Record<string, OperatorState>;
}

function generateTrials(planId: string, costWeight = 0.3): Trial[] {
  const allPlans = getActivePlans();
  const plan = allPlans[planId] || PLANS[planId];
  const baseSeed = planId === "planA" ? 1 : planId === "planB" ? 2 : planId === "planC" ? 3 : 4;
  const seed = baseSeed + Math.round(costWeight * 100); // different costWeight → different trajectory
  const rng = (i: number) => { const x = Math.sin(seed * 1000 + i * 137.5) * 10000; return x - Math.floor(x); };
  const configs: Record<string, { q0: number; qT: number; l0: number; lT: number; c0: number; cT: number }> = {
    // 50-tuple validation set: latency in seconds, cost in dollars
    // Full-scale costs/latencies ÷ 200 (10K pairs / 50 tuples)
    // Plan A (Caption+NLI): Q=0.82, cheap but BLIP-2 captioning is slow (8 calls/s)
    planA: { q0: 0.62, qT: 0.82, l0: 3.0, lT: 1.8, c0: 0.006, cT: 0.00185 },
    // Plan B (OCR+TextSim): Q=0.78, lower Q because OCR fails on stylized logos
    planB: { q0: 0.56, qT: 0.78, l0: 3.5, lT: 2.2, c0: 0.010, cT: 0.0029 },
    // Plan C (ObjDetect+CrossModal): Q=0.83 highest — YOLO fast (200/s), robust logo detection
    planC: { q0: 0.65, qT: 0.83, l0: 3.0, lT: 1.4, c0: 0.012, cT: 0.004 },
  };
  // Per-baseline configs (keyed by plan ID pattern)
  const baselineConfigs: Record<string, typeof configs.planA> = {
    "competitor_0": { q0: 0.88, qT: 0.90, l0: 9.0, lT: 7.5, c0: 0.16, cT: 0.14 },  // Baseline 1: LLM-based (high Q, high C)
    "competitor_1": { q0: 0.78, qT: 0.84, l0: 4.0, lT: 2.5, c0: 0.06, cT: 0.035 },  // Baseline 2: Cascades (mid Q, mid C)
  };
  const defaultCfg = { q0: 0.85, qT: 0.90, l0: 8.0, lT: 6.0, c0: 0.15, cT: 0.12 };
  const baseCfg = configs[planId] || baselineConfigs[planId] || defaultCfg;

  // Adjust targets based on costWeight: budget (high wc) → BO pushes toward cheaper routing
  // Plan C's quality depends on expensive cross-modal backends → drops more under budget
  // Plan A's quality is inherently stable (simple NLI check) → drops less
  const costShift = Math.max(0, (costWeight - 0.3) / 0.7); // 0 for balanced, 1 for budget
  const isExpensivePlan = planId === "planC";
  const isCheapPlan = planId === "planA";
  // Budget shifts:
  // - Plan A (cheap): quality barely drops, cost drops a lot (NLI → more string match)
  // - Plan C (expensive): quality drops significantly (skip expensive backends), cost stays high (structural cost)
  const cfg = {
    q0: baseCfg.q0 - costShift * (isCheapPlan ? 0.03 : isExpensivePlan ? 0.15 : 0.08),
    qT: baseCfg.qT - costShift * (isCheapPlan ? 0.04 : isExpensivePlan ? 0.18 : 0.10),
    l0: baseCfg.l0 * (1 - costShift * 0.2),
    lT: baseCfg.lT * (1 - costShift * 0.3),
    c0: baseCfg.c0 * (1 - costShift * 0.15),
    cT: baseCfg.cT * (1 - costShift * (isCheapPlan ? 0.55 : isExpensivePlan ? 0.10 : 0.30)),
  };

  const ops = plan.nodes.filter(n => !NON_ROUTABLE_OPS.has(n.label) && OPERATOR_ROUTERS[n.label]);

  return Array.from({ length: TRIALS_PER_PLAN }, (_, i) => {
    const t = i / (TRIALS_PER_PLAN - 1); // 0→1
    // BO-like progression: slow start (explore), rapid middle (exploit), plateau (converge)
    // S-curve: progress = 1 / (1 + exp(-8*(t-0.45)))
    const progress = 1 / (1 + Math.exp(-8 * (t - 0.45)));
    // Exploration noise: high early, drops mid, very low late
    const explore = t < 0.3 ? 0.9 : t < 0.6 ? 0.5 : 0.12;
    // Occasional regression (BO tries bad configs early)
    const regression = (i === 2 || i === 5) ? -0.06 : (i === 8) ? -0.02 : 0;
    const lRange = Math.abs(cfg.l0 - cfg.lT);
    const cRange = Math.abs(cfg.c0 - cfg.cT);
    const q = Math.min(1, Math.max(0, cfg.q0 + (cfg.qT - cfg.q0) * progress + regression + (rng(i*3) - 0.5) * 0.10 * explore));
    const l = Math.max(cfg.lT * 0.85, cfg.l0 + (cfg.lT - cfg.l0) * progress + (rng(i*3+1) - 0.5) * lRange * 0.5 * explore);
    const c = Math.max(cfg.cT * 0.7, cfg.c0 + (cfg.cT - cfg.c0) * progress + (rng(i*3+2) - 0.5) * cRange * 0.5 * explore);
    const operators: Record<string, OperatorState> = {};
    ops.forEach((node, oi) => {
      const router = OPERATOR_ROUTERS[node.label];
      if (!router) return;
      const nB = router.backends.length;
      // costWeight affects routing: high cost weight → more cheap, low → more expensive
      const cheapBias = costWeight * 35;  // balanced(0.3)→10.5, budget(1.0)→35
      const raw = Array.from({ length: nB }, (_, bi) => {
        if (bi === 0) return 20 + progress*25 + cheapBias + (rng(i*17+oi*7+bi)-0.5)*10;
        if (bi === nB-1) return Math.max(5, 30 - progress*10 - cheapBias*0.8 + (rng(i*17+oi*7+bi)-0.5)*8);
        return 25 + (rng(i*17+oi*7+bi)-0.5)*8;
      });
      const sum = raw.reduce((a,b)=>a+b,0);
      const dist = raw.map(v => Math.max(3, Math.round(v/sum*100)));
      dist[0] += 100 - dist.reduce((a,b)=>a+b,0);
      operators[node.label] = { routerDist: dist, threshold: +(0.3+progress*0.4+(rng(i*23+oi)-0.5)*0.2).toFixed(2) };
    });
    return { trial: i+1, quality: +q.toFixed(3), latency: +l.toFixed(1), cost: +c.toFixed(4), operators };
  });
}

const MAX_COST = 0.15;    // baseline LLM-based cost on 50-tuple validation
const MAX_LATENCY = 8.0;  // baseline LLM-based latency on 50-tuple validation
function utilFn(q: number, l: number, c: number, wq: number, wl: number, wc: number) {
  return wq * q - wc * (Math.log1p(c) / Math.log1p(MAX_COST)) - wl * (Math.log1p(l) / Math.log1p(MAX_LATENCY));
}

type PlanState = "idle" | "running" | "done";

export default function D4Optimize({ onNext }: { onNext?: () => void }) {
  const PLAN_IDS = getActivePlanIds();
  const allPlansMap = getActivePlans();
  const physicalState = getPhysicalState();
  const planLabel = (pid: string) => allPlansMap[pid]?.name || pid;
  const compMode = isComparisonMode();
  const prevRun = getPrevRun();
  // Clear stale comparison mode on mount if no history
  useEffect(() => { if (compMode && getRunHistory().length === 0) exitComparisonMode(); }, []);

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
  const trialsRef = useRef(trials);
  trialsRef.current = trials;
  const [viewPlan, setViewPlan] = useState<string>(PLAN_IDS[0] || "planA");
  const [inspectOp, setInspectOp] = useState<string | null>(null);
  const [userLogits, setUserLogits] = useState<Record<string, number[]>>({});
  const [pendingPids, setPendingPids] = useState<string[]>([]); // plans that should finish before showing winner
  const [showCompare, setShowCompare] = useState(false);
  const [compareRuns, setCompareRuns] = useState<[number, number] | null>(null);
  const [cmpPlan, setCmpPlan] = useState("");
  const [cmpOp, setCmpOp] = useState<string | null>(null);

  const logRef = useRef<HTMLDivElement>(null);
  const timersRef = useRef<NodeJS.Timeout[]>([]);
  // Track previous winner for comparison on re-optimize
  const [prevWinner, setPrevWinner] = useState<{ planId: string; trial: { quality: number; latency: number; cost: number }; u: number; priority: string } | null>(null);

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

  const optimizePlan = (pid: string) => {
    ensureValidation(() => {
      setStatus(prev => ({ ...prev, [pid]: "running" }));
      setTrials(prev => ({ ...prev, [pid]: [] }));
      setViewPlan(pid);
      const allTrials = generateTrials(pid, wc);
      allTrials.forEach((t, i) => {
        const timer = setTimeout(() => {
          setTrials(prev => ({ ...prev, [pid]: [...prev[pid], t] }));
          if (i === allTrials.length - 1) setStatus(prev => ({ ...prev, [pid]: "done" }));
        }, (i + 1) * 250);
        timersRef.current.push(timer);
      });
    });
  };

  // Separate plan groups
  const competitorIds = PLAN_IDS.filter(id => {
    const p = allPlansMap[id];
    return p && (p.nodes.some(n => n.label === "SemJoin" || n.label === "SemFilter"));
  });
  const cadenzaIds = PLAN_IDS.filter(id => !competitorIds.includes(id));

  const optimizeGroup = (pids: string[], singleRun = false) => {
    // Save current winner before re-optimizing (only for CADENZA runs)
    if (!singleRun) {
      if (winner) setPrevWinner({ ...winner, priority: priorityId });
      savedRef.current = false;
      autoCompareShown.current = false;
    }
    setPendingPids(pids);
    pids.forEach(pid => { setStatus(prev => ({ ...prev, [pid]: "idle" })); setTrials(prev => ({ ...prev, [pid]: [] })); });
    ensureValidation(() => {
      if (singleRun) {
        // Baselines: single run each
        // LLM-based: instant (no params to tune)
        // Cascades: brief computation to determine θ, then single result
        let cumDelay = 0;
        pids.forEach((pid) => {
          const plan = allPlansMap[pid] || PLANS[pid];
          const semOp = plan?.nodes.find(n => n.label === "SemJoin" || n.label === "SemFilter");
          const implIdx = semOp ? (physicalState.selectedImpl[`${pid}:${semOp.label}`] ?? 0) : 0;
          const implName = semOp ? (OPERATOR_ROUTERS[semOp.label]?.backends[implIdx]?.name || "") : "";
          const needsTuning = implName.includes("Cascades");

          const timer = setTimeout(() => {
            setStatus(prev => ({ ...prev, [pid]: "running" }));
            switchToPlan(pid);
            const allTrials = generateTrials(pid, wc);
            const result = allTrials[allTrials.length - 1]; // converged result
            const delay = needsTuning ? 1500 : 500; // Cascades: θ computation takes a moment
            const tt = setTimeout(() => {
              setTrials(prev => ({ ...prev, [pid]: [result] }));
              setStatus(prev => ({ ...prev, [pid]: "done" }));
            }, delay);
            timersRef.current.push(tt);
          }, cumDelay);
          timersRef.current.push(timer);
          cumDelay += (needsTuning ? 2200 : 1000);
        });
      } else {
        // CADENZA: full BO
        pids.forEach((pid, pi) => {
          const startDelay = pi * (TRIALS_PER_PLAN * 250 + 400);
          const timer = setTimeout(() => {
            setStatus(prev => ({ ...prev, [pid]: "running" }));
            switchToPlan(pid);
            const allTrials = generateTrials(pid, wc);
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
  };

  useEffect(() => () => { timersRef.current.forEach(clearTimeout); }, []);
  useEffect(() => { if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight; }, [trials]);

  const anyRunning = PLAN_IDS.some(pid => status[pid] === "running");
  const anyDone = PLAN_IDS.some(pid => status[pid] === "done");
  // allDone = all PENDING plans finished (not just "no one is running")
  const allDone = pendingPids.length > 0
    ? pendingPids.every(pid => status[pid] === "done") && !anyRunning
    : !anyRunning && anyDone;

  // Auto-save run — only when user explicitly triggers via "Save Run" or navigates to Results
  // Not auto-save on every group finish to avoid duplicate runs
  const savedRef = useRef(false);
  const saveCurrentRun = () => {
    if (savedRef.current) return;
    const currentTrials = trialsRef.current;
    const hasSomeTrials = PLAN_IDS.some(pid => (currentTrials[pid] || []).length > 0);
    if (!hasSomeTrials) return;
    savedRef.current = true;
    const winners: Record<string, { quality: number; latency: number; cost: number; utility: number }> = {};
    let overallWinner = "";
    let bestU = -Infinity;
    for (const pid of PLAN_IDS) {
      const ts = currentTrials[pid] || [];
      if (ts.length === 0) continue;
      const best = ts.reduce((a, b) => utilFn(a.quality, a.latency, a.cost, wq, wl, wc) >= utilFn(b.quality, b.latency, b.cost, wq, wl, wc) ? a : b);
      const u = utilFn(best.quality, best.latency, best.cost, wq, wl, wc);
      winners[pid] = { quality: best.quality, latency: best.latency, cost: best.cost, utility: u };
      if (u > bestU) { bestU = u; overallWinner = pid; }
    }
    const trialData: Record<string, { trial: number; quality: number; latency: number; cost: number }[]> = {};
    const routingData: Record<string, Record<string, number[]>> = {};
    PLAN_IDS.forEach(pid => {
      const ts = currentTrials[pid] || [];
      trialData[pid] = ts.map(t => ({ trial: t.trial, quality: t.quality, latency: t.latency, cost: t.cost }));
      const lastTrial = ts[ts.length - 1];
      if (lastTrial?.operators) {
        routingData[pid] = {};
        Object.entries(lastTrial.operators).forEach(([opLabel, state]) => {
          routingData[pid][opLabel] = state.routerDist;
        });
      }
    });
    console.log("[saveRun]", PLAN_IDS.map(pid => {
      const ts = currentTrials[pid] || [];
      const lastOps = ts[ts.length - 1]?.operators;
      return `${pid}:${ts.length}t,routing:${lastOps ? Object.keys(lastOps).join("+") : "none"}`;
    }).join(" | "));
    saveRun({ priority: priorityId, wq, wl, wc, trials: trialData, winners, routing: routingData, overallWinner });
  };
  const autoCompareShown = useRef(false);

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

  // Auto-save when optimization finishes
  useEffect(() => {
    console.log("[Optimize] winner:", winner?.planId, "anyRunning:", anyRunning, "allDone:", allDone, "pendingPids:", pendingPids, "status:", JSON.stringify(status));
    if (winner && !anyRunning) saveCurrentRun();
  }, [winner, anyRunning]);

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
    const baseQ = pid === "planA" ? 0.80 : pid === "planB" ? 0.76 : 0.82;
    const baseC = pid === "planA" ? 0.002 : pid === "planB" ? 0.003 : 0.004;
    const baseL = pid === "planA" ? 1.8 : pid === "planB" ? 2.2 : 1.4;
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

        {/* Previous run summary (comparison mode) */}
        {compMode && prevRun && (
          <div className="rounded-lg border border-blue-200 bg-blue-50/50 p-3 flex items-center gap-4">
            <div className="text-sm text-blue-700 font-medium">Previous run ({prevRun.priority}):</div>
            <div className="text-sm font-mono text-blue-600">
              {prevRun.winnerName} — Q:{prevRun.quality.toFixed(2)} L:{prevRun.latency}s C:${prevRun.cost.toFixed(2)}
            </div>
            <div className="text-xs text-blue-400 ml-auto">Change priority below and re-optimize</div>
          </div>
        )}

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
                {anyRunning ? "Running..." : compMode ? "Re-optimize CADENZA" : "Optimize CADENZA"}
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
              {(!viewIsBaseline || (() => {
                // Allow Add Trial for Cascades baselines
                const p = allPlansMap[viewPlan] || PLANS[viewPlan];
                const semOp = p?.nodes.find(n => n.label === "SemJoin" || n.label === "SemFilter");
                const idx = semOp ? (physicalState.selectedImpl[`${viewPlan}:${semOp.label}`] ?? 0) : 0;
                const impl = semOp ? (OPERATOR_ROUTERS[semOp.label]?.backends[idx]?.name || "") : "";
                return impl.includes("Cascades");
              })()) && (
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
                    const chosenIdx = physicalState.selectedImpl[`${viewPlan}:${inspectOp}`] ?? 0;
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
                        {/* θ values — show if Cascades impl */}
                        {chosen.name.includes("Cascades") && (() => {
                          const t = trials[viewPlan] || [];
                          const hasTuned = t.length > 0;
                          return (
                            <div className="rounded-lg border border-purple-100 bg-purple-50/30 p-3 space-y-2">
                              <div className="text-xs font-semibold text-purple-700 uppercase tracking-wider">Threshold Parameters</div>
                              <div className="flex gap-4">
                                <div className="flex items-center gap-2">
                                  <span className="text-sm font-mono text-gray-500">θ₁ =</span>
                                  <input type="number" step="0.01" min="0" max="1"
                                    value={hasTuned ? 0.78 : ""}
                                    placeholder="?"
                                    className="w-16 text-sm font-mono font-bold text-purple-600 bg-white border border-purple-200 rounded px-1.5 py-0.5 outline-none focus:border-purple-400" readOnly={!hasTuned} />
                                </div>
                                <div className="flex items-center gap-2">
                                  <span className="text-sm font-mono text-gray-500">θ₂ =</span>
                                  <input type="number" step="0.01" min="0" max="1"
                                    value={hasTuned ? 0.25 : ""}
                                    placeholder="?"
                                    className="w-16 text-sm font-mono font-bold text-purple-600 bg-white border border-purple-200 rounded px-1.5 py-0.5 outline-none focus:border-purple-400" readOnly={!hasTuned} />
                                </div>
                              </div>
                              {hasTuned && <div className="text-xs text-gray-400">Computed from validation set</div>}
                            </div>
                          );
                        })()}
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
                  {PLAN_IDS.map(pid => {
                    const isBaseline = competitorIds.includes(pid);
                    return trials[pid].map((t, i) => {
                      const isBest = winner?.planId === pid && winner?.trial.trial === t.trial;
                      // Log scale for cost to fit both $0.15 and $12.50
                      const costPct = Math.min(88, (t.cost / 0.15) * 70 + 10);
                      const qualPct = Math.min(88, (t.quality - 0.4) / 0.6 * 75 + 8);
                      return (
                        <div key={`${pid}-${i}`}
                          className={`absolute transition-all duration-300 ${isBaseline ? "rotate-45" : "rounded-full"}`}
                          style={{
                            width: isBaseline ? 12 : isBest ? 14 : 8,
                            height: isBaseline ? 12 : isBest ? 14 : 8,
                            backgroundColor: PLAN_COLORS[pid] || (isBaseline ? "#f97316" : "#666"),
                            opacity: isBest || isBaseline ? 1 : 0.4,
                            left: `${costPct}%`,
                            bottom: `${qualPct}%`,
                            border: isBest ? "2px solid white" : isBaseline ? "2px solid white" : "none",
                            boxShadow: isBest || isBaseline ? "0 0 4px rgba(0,0,0,0.3)" : "none",
                            transform: "translate(-50%, 50%)",
                          }} />
                      );
                    });
                  })}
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
                          <span className="w-14 truncate" style={{ color: PLAN_COLORS[pid] || "#666" }}>{planLabel(pid).replace("Baseline ", "Base ")}</span>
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
          <motion.div className="rounded-xl border border-yellow-500/30 bg-yellow-50 p-3 space-y-2"
            initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}>
            <div className="flex items-center gap-3">
              <span className="text-2xl">🏆</span>
              <div className="flex-1">
                <div className="text-base font-semibold text-gray-800">{planLabel(winner.planId)} wins — Utility {winner.u.toFixed(3)}</div>
                <div className="text-sm text-gray-600">Q: {winner.trial.quality.toFixed(2)} | L: {winner.trial.latency.toFixed(1)}s | C: ${winner.trial.cost.toFixed(3)}</div>
              </div>
              <div className="flex gap-2">
                {(compMode || getRunHistory().length >= 1) && (
                  <button onClick={() => {
                      saveCurrentRun();
                      const h = getRunHistory();
                      if (h.length >= 2) {
                        setCompareRuns([h.length - 2, h.length - 1]);
                        setCmpPlan(""); setCmpOp(null);
                        setShowCompare(true);
                      }
                    }}
                    className="px-4 py-1.5 rounded-xl border border-purple-300 text-purple-600 text-sm font-medium hover:bg-purple-50 transition-colors">
                    Compare Runs
                  </button>
                )}
                <button onClick={() => { saveCurrentRun(); onNext?.(); }}
                  className="px-5 py-1.5 rounded-xl bg-[#0071e3] text-white text-sm font-medium hover:bg-[#0077ed] transition-colors">
                  Results →
                </button>
              </div>
            </div>
            {/* Comparison with previous run */}
            {(compMode && prevRun && prevRun.winnerId !== winner.planId) ? (
              <div className="pt-3 border-t border-yellow-200 space-y-2">
                <div className="text-sm text-orange-600 font-semibold">Winner changed! Different priority → different optimal plan.</div>
                <table className="w-full text-sm">
                  <thead>
                    <tr className="text-gray-400 text-xs">
                      <th className="text-left py-1">Run</th>
                      <th className="text-left py-1">Priority</th>
                      <th className="text-left py-1">Winner</th>
                      <th className="text-right py-1">Quality</th>
                      <th className="text-right py-1">Cost</th>
                    </tr>
                  </thead>
                  <tbody className="font-mono">
                    <tr className="text-gray-500">
                      <td className="py-1">Previous</td>
                      <td className="py-1 capitalize">{prevRun.priority}</td>
                      <td className="py-1 font-semibold">{prevRun.winnerName}</td>
                      <td className="py-1 text-right">{prevRun.quality.toFixed(2)}</td>
                      <td className="py-1 text-right">${prevRun.cost.toFixed(3)}</td>
                    </tr>
                    <tr className="text-emerald-600 font-semibold">
                      <td className="py-1">Current</td>
                      <td className="py-1 capitalize">{priorityId}</td>
                      <td className="py-0.5">{planLabel(winner.planId)}</td>
                      <td className="py-1 text-right">{winner.trial.quality.toFixed(2)}</td>
                      <td className="py-1 text-right">${winner.trial.cost.toFixed(3)}</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            ) : prevWinner && prevWinner.planId !== winner.planId ? (
              <div className="flex items-center gap-2 pt-1 border-t border-yellow-200">
                <span className="text-xs text-gray-400">vs previous ({prevWinner.priority}):</span>
                <span className="text-xs font-semibold text-gray-500">{planLabel(prevWinner.planId)}</span>
                <span className="text-xs font-mono text-gray-400">Q:{prevWinner.trial.quality.toFixed(2)} L:{prevWinner.trial.latency.toFixed(1)}s C:${prevWinner.trial.cost.toFixed(3)}</span>
                <span className="text-xs text-orange-500 font-medium ml-auto">Winner changed!</span>
              </div>
            ) : null}
          </motion.div>
        )}

        {/* Compare Runs button removed — now inline with Results → */}
        {false && (
          <div />
        )}
      </div>

      {/* Compare Runs Overlay */}
      {showCompare && (() => {
        const history = getRunHistory();
        const runA = compareRuns ? history.find(r => r.id === compareRuns[0]) : null;
        const runB = compareRuns ? history.find(r => r.id === compareRuns[1]) : null;
        const comparablePids = PLAN_IDS.filter(pid => runA?.winners[pid] || runB?.winners[pid]);
        return (
          <div className="fixed inset-0 z-50 bg-black/30 flex items-center justify-center" onClick={() => setShowCompare(false)}>
            <div className="bg-white rounded-2xl shadow-2xl w-[92vw] max-w-6xl h-[85vh] overflow-y-auto p-6 space-y-4"
              onClick={e => e.stopPropagation()}>
              <div className="flex items-center justify-between">
                <h2 className="text-xl font-bold text-gray-800">Compare Optimization Runs</h2>
                <button onClick={() => setShowCompare(false)} className="text-gray-400 hover:text-gray-600 text-xl">&times;</button>
              </div>

              {/* Run selectors + summary */}
              <div className="grid grid-cols-2 gap-4">
                {[0, 1].map(side => {
                  const selId = compareRuns?.[side] ?? 0;
                  const run = side === 0 ? runA : runB;
                  const color = side === 0 ? "purple" : "orange";
                  return (
                    <div key={side} className={`rounded-lg border p-3 ${side === 0 ? "border-purple-200 bg-purple-50/30" : "border-orange-200 bg-orange-50/30"}`}>
                      <div className={`text-sm font-semibold mb-1.5 ${side === 0 ? "text-purple-600" : "text-orange-600"}`}>
                        {side === 0 ? "Run A" : "Run B"}
                      </div>
                      <select value={selId} onChange={e => {
                          const newId = Number(e.target.value);
                          setCompareRuns(prev => prev ? (side === 0 ? [newId, prev[1]] : [prev[0], newId]) as [number, number] : [newId, newId]);
                        }}
                        className="w-full px-3 py-2 text-sm rounded-md border border-gray-200 bg-white mb-2">
                        {history.map(r => (
                          <option key={r.id} value={r.id}>Run #{r.id + 1} — {r.priority} (w_q={r.wq} w_c={r.wc})</option>
                        ))}
                      </select>
                      {run && (
                        <div className={`text-sm font-semibold text-${color}-600`}>Winner: {planLabel(run.overallWinner)}</div>
                      )}
                    </div>
                  );
                })}
              </div>

              {/* Plan selector + DAG + routing comparison */}
              {runA && runB && (() => {
                const activeCmpPlan = cmpPlan || comparablePids[0] || "";
                const plan = allPlansMap[activeCmpPlan] || PLANS[activeCmpPlan];
                const aWin = runA.winners[activeCmpPlan];
                const bWin = runB.winners[activeCmpPlan];
                const ops = plan?.nodes.filter(n => !NON_ROUTABLE_OPS.has(n.label) && OPERATOR_ROUTERS[n.label]) || [];

                return (<>
                  {/* Plan tabs */}
                  <div className="flex gap-2 flex-wrap">
                    {comparablePids.map(pid => (
                      <button key={pid} onClick={() => { setCmpPlan(pid); setCmpOp(null); }}
                        className={`px-4 py-2 text-base rounded-md border transition-all ${activeCmpPlan === pid ? "border-gray-500 bg-white shadow-sm font-medium" : "border-gray-200 text-gray-500 hover:border-gray-300"}`}>
                        {planLabel(pid)}
                        {runA.overallWinner === pid && <span className="ml-1 text-xs text-purple-500 font-bold">★A</span>}
                        {runB.overallWinner === pid && <span className="ml-1 text-xs text-orange-500 font-bold">★B</span>}
                      </button>
                    ))}
                  </div>

                  {plan && (
                    <div className="flex gap-4">
                      {/* Left: DAG + operator list */}
                      <div className="w-64 flex-shrink-0 space-y-2">
                        <FlowDag dagNodes={plan.nodes} dagEdges={plan.edges} height={220}
                          onNodeClick={(id) => {
                            const n = plan.nodes.find(nd => nd.id === id);
                            if (n && !NON_ROUTABLE_OPS.has(n.label) && OPERATOR_ROUTERS[n.label])
                              setCmpOp(cmpOp === n.label ? null : n.label);
                          }}
                          selectedNodeId={cmpOp ? plan.nodes.find(n => n.label === cmpOp)?.id ?? null : null}
                          disabledNodeIds={new Set(plan.nodes.filter(n => NON_ROUTABLE_OPS.has(n.label) || !OPERATOR_ROUTERS[n.label]).map(n => n.id))}
                        />
                        {/* Metrics comparison */}
                        <div className="rounded-lg border border-gray-200 p-3">
                          <table className="w-full font-mono text-sm">
                            <thead><tr className="text-gray-400 text-sm"><th></th><th className="text-right text-purple-600">Run A</th><th className="text-right text-orange-600">Run B</th></tr></thead>
                            <tbody>
                              <tr><td className="text-gray-500">Quality</td><td className="text-right">{aWin?.quality.toFixed(3) ?? "—"}</td><td className="text-right">{bWin?.quality.toFixed(3) ?? "—"}</td></tr>
                              <tr><td className="text-gray-500">Latency</td><td className="text-right">{aWin?.latency.toFixed(1) ?? "—"}s</td><td className="text-right">{bWin?.latency.toFixed(1) ?? "—"}s</td></tr>
                              <tr><td className="text-gray-500">Cost</td><td className="text-right">${aWin?.cost.toFixed(4) ?? "—"}</td><td className="text-right">${bWin?.cost.toFixed(4) ?? "—"}</td></tr>
                              <tr className="font-bold"><td className="text-gray-500">Utility</td><td className="text-right">{aWin?.utility.toFixed(3) ?? "—"}</td><td className="text-right">{bWin?.utility.toFixed(3) ?? "—"}</td></tr>
                            </tbody>
                          </table>
                        </div>
                      </div>

                      {/* Right: selected operator routing comparison */}
                      <div className="flex-1">
                        {!cmpOp ? (
                          <div className="flex items-center justify-center h-full text-gray-400 text-base">Click an operator to compare routing</div>
                        ) : (() => {
                          const router = OPERATOR_ROUTERS[cmpOp];
                          if (!router) return null;
                          const aDist = runA.routing?.[activeCmpPlan]?.[cmpOp] || null;
                          const bDist = runB.routing?.[activeCmpPlan]?.[cmpOp] || null;
                          const hasData = aDist || bDist;
                          return (
                            <div className="rounded-xl border border-gray-200 p-4 space-y-3">
                              <div className="text-base font-semibold text-gray-800">{router.title}</div>
                              <div className="text-sm text-gray-500">{router.desc}</div>

                              {!hasData && <div className="text-sm text-gray-400 italic py-4">No routing data available for this operator. Make sure optimization was run for this plan in both runs.</div>}

                              {/* Routing distribution comparison */}
                              <div className="space-y-2">
                                {router.backends.map((b, bi) => (
                                  <div key={bi} className="rounded-md border p-2.5" style={{ borderColor: b.color + "25", backgroundColor: b.color + "05" }}>
                                    <div className="flex items-center gap-2 mb-1.5">
                                      <div className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: b.color }} />
                                      <span className="text-sm font-semibold" style={{ color: b.color }}>{b.name}</span>
                                      <span className="text-xs text-gray-400 italic">{b.role.replace('_', '-')}</span>
                                    </div>
                                    {/* Side-by-side routing bars */}
                                    <div className="grid grid-cols-2 gap-2">
                                      <div className="flex items-center gap-1.5">
                                        <span className="text-xs text-purple-600 font-semibold w-5">A</span>
                                        <div className="flex-1 h-3 bg-gray-100 rounded-full overflow-hidden">
                                          <div className="h-full rounded-full" style={{ width: `${aDist?.[bi] ?? 0}%`, backgroundColor: b.color, opacity: 0.7 }} />
                                        </div>
                                        <span className="text-sm font-mono font-bold" style={{ color: b.color }}>{aDist?.[bi] ?? "—"}%</span>
                                      </div>
                                      <div className="flex items-center gap-1.5">
                                        <span className="text-xs text-orange-600 font-semibold w-5">B</span>
                                        <div className="flex-1 h-3 bg-gray-100 rounded-full overflow-hidden">
                                          <div className="h-full rounded-full" style={{ width: `${bDist?.[bi] ?? 0}%`, backgroundColor: b.color }} />
                                        </div>
                                        <span className="text-sm font-mono font-bold" style={{ color: b.color }}>{bDist?.[bi] ?? "—"}%</span>
                                      </div>
                                    </div>
                                  </div>
                                ))}
                              </div>

                              {/* Overall routing bars */}
                              <div className="space-y-1.5">
                                <div className="flex items-center gap-2">
                                  <span className="text-xs text-purple-600 font-semibold w-4 flex-shrink-0">A</span>
                                  <div className="flex-1 flex h-4 rounded-full overflow-hidden border border-gray-200">
                                    {router.backends.map((b, bi) => (
                                      <div key={bi} className="h-full flex items-center justify-center text-[9px] text-white font-bold"
                                        style={{ width: `${aDist?.[bi] ?? 0}%`, backgroundColor: b.color, opacity: 0.7 }}>
                                        {(aDist?.[bi] ?? 0) > 12 ? `${aDist?.[bi]}%` : ""}
                                      </div>
                                    ))}
                                  </div>
                                </div>
                                <div className="flex items-center gap-2">
                                  <span className="text-xs text-orange-600 font-semibold w-4 flex-shrink-0">B</span>
                                  <div className="flex-1 flex h-4 rounded-full overflow-hidden border border-gray-200">
                                    {router.backends.map((b, bi) => (
                                      <div key={bi} className="h-full flex items-center justify-center text-[9px] text-white font-bold"
                                        style={{ width: `${bDist?.[bi] ?? 0}%`, backgroundColor: b.color }}>
                                        {(bDist?.[bi] ?? 0) > 12 ? `${bDist?.[bi]}%` : ""}
                                      </div>
                                    ))}
                                  </div>
                                </div>
                              </div>
                            </div>
                          );
                        })()}
                      </div>
                    </div>
                  )}
                </>);
              })()}
            </div>
          </div>
        );
      })()}
    </div>
  );
}
