"use client";

import React, { useState, useCallback, useEffect } from "react";
import { AnimatePresence, motion } from "framer-motion";
import SceneNav from "../components/ui/SceneNav";
import D1Data from "../components/scenes/D1Data";
import D2Query from "../components/scenes/D2Query";
import D3Plans from "../components/scenes/D2Plans";
import D4Physical from "../components/scenes/D3Physical";
import D5Optimize from "../components/scenes/D4Optimize";
import D6Results from "../components/scenes/D5Results";

const SCENES = [D1Data, D2Query, D3Plans, D4Physical, D5Optimize, D6Results];
const TOTAL = SCENES.length;

const slideVariants = {
  enter: (direction: number) => ({ x: direction > 0 ? 80 : -80, opacity: 0 }),
  center: { x: 0, opacity: 1 },
  exit: (direction: number) => ({ x: direction > 0 ? -80 : 80, opacity: 0 }),
};

export default function DemoPage() {
  const [step, setStep] = useState(0);
  const [direction, setDirection] = useState(0);
  const [maxUnlocked, setMaxUnlocked] = useState(99); // All unlocked for debugging

  const goTo = useCallback((n: number) => {
    if (n < 0 || n >= TOTAL || n > maxUnlocked) return;
    setDirection(n > step ? 1 : -1);
    setStep(n);
  }, [step, maxUnlocked]);

  const handleNext = useCallback(() => {
    const next = step + 1;
    if (next >= TOTAL) return;
    setMaxUnlocked(prev => Math.max(prev, next));
    setDirection(1);
    setStep(next);
  }, [step]);

  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      if (e.key === "ArrowRight" || e.key === "ArrowDown") { e.preventDefault(); goTo(step + 1); }
      if (e.key === "ArrowLeft" || e.key === "ArrowUp") { e.preventDefault(); goTo(step - 1); }
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [step, goTo]);

  const Scene = SCENES[step];

  return (
    <div className="h-[100dvh] flex flex-col overflow-hidden">
      <SceneNav mode="demo" scene={step} total={TOTAL} onSceneChange={goTo} maxUnlocked={maxUnlocked} />
      <main className="flex-1 pt-12 overflow-auto">
        <AnimatePresence mode="wait" custom={direction}>
          <motion.div key={step} custom={direction} variants={slideVariants}
            initial="enter" animate="center" exit="exit"
            transition={{ type: "spring" as const, stiffness: 400, damping: 35, duration: 0.35 }}
            className="h-full">
            <Scene onNext={handleNext} onGoTo={goTo} />
          </motion.div>
        </AnimatePresence>
      </main>
    </div>
  );
}
