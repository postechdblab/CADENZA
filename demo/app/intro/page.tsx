"use client";

import React, { useState, useEffect, useCallback } from "react";
import { AnimatePresence, motion } from "framer-motion";
import SceneNav from "../components/ui/SceneNav";
import I0SemQuery from "../components/scenes/I0SemQuery";
import I1Problem from "../components/scenes/I0Problem";
import I2Decompose from "../components/scenes/I1KeyIdea";
import I3Cadenza from "../components/scenes/I2Cadenza";
import I4DemoOverview from "../components/scenes/I4DemoOverview";

const SCENE_COMPONENTS = [I0SemQuery, I1Problem, I2Decompose, I3Cadenza, I4DemoOverview];
const TOTAL = SCENE_COMPONENTS.length;

const slideVariants = {
  enter: (direction: number) => ({ x: direction > 0 ? 80 : -80, opacity: 0 }),
  center: { x: 0, opacity: 1 },
  exit: (direction: number) => ({ x: direction > 0 ? -80 : 80, opacity: 0 }),
};

// Sub-step config per scene (0 = no sub-pages)
// Sub-step config per scene
const SUB_STEPS: Record<number, number> = {
  0: 3, // SemQuery: multimodal → pipelines → semantic ops
  1: 4, // Monolithic: empty → LLM → Embedding → Cascades
};

export default function IntroPage() {
  const [step, setStep] = useState(0);
  const [direction, setDirection] = useState(0);
  const [subStep, setSubStep] = useState(0);

  const goTo = useCallback((n: number) => {
    if (n < 0 || n >= TOTAL) return;
    setDirection(n > step ? 1 : -1);
    setStep(n);
    setSubStep(0); // reset sub-step on scene change
  }, [step]);

  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "ArrowRight" || e.key === "ArrowDown") { e.preventDefault(); goTo(step + 1); }
      else if (e.key === "ArrowLeft" || e.key === "ArrowUp") { e.preventDefault(); goTo(step - 1); }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [step, goTo]);

  const ActiveScene = SCENE_COMPONENTS[step];

  return (
    <div className="h-[100dvh] flex flex-col overflow-hidden">
      <SceneNav scene={step} onSceneChange={goTo} mode="intro" total={TOTAL}
        subSteps={SUB_STEPS[step]} currentSubStep={subStep} onSubStepChange={setSubStep} />
      <main className="flex-1 pt-12 overflow-auto">
        <AnimatePresence mode="wait" custom={direction}>
          <motion.div key={step} custom={direction} variants={slideVariants}
            initial="enter" animate="center" exit="exit"
            transition={{ type: "spring" as const, stiffness: 400, damping: 35, duration: 0.35 }}
            className="h-full">
            <ActiveScene subStep={subStep} onSubStepChange={setSubStep} />
          </motion.div>
        </AnimatePresence>
      </main>
    </div>
  );
}
