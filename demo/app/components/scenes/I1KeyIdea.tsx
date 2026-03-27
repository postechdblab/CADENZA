"use client";

import { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";

const PLANS = [
  {
    id: "A", name: "Plan A: Caption + NLI",
    steps: [
      { op: "TxtNER", desc: "Extract brand from text", tool: "Regex / BERT-NER", color: "#bf5af2" },
      { op: "ImgCap", desc: "Caption the image", tool: "BLIP-2", color: "#ff9f0a" },
      { op: "TxtNLI", desc: "Caption entails brand?", tool: "DeBERTa NLI", color: "#32ade6" },
    ],
    pros: "Cheap — NLI is mostly string match",
    cons: "Caption may not mention brand",
    quality: "0.75",
  },
  {
    id: "B", name: "Plan B: OCR + TextSim",
    steps: [
      { op: "TxtNER", desc: "Extract brand from text", tool: "Regex / BERT-NER", color: "#bf5af2" },
      { op: "ImgOCR", desc: "Read text from image", tool: "EasyOCR", color: "#ff9f0a" },
      { op: "TxtSim", desc: "Brand text matches?", tool: "CrossEncoder", color: "#32ade6" },
    ],
    pros: "Direct text comparison — accurate when logo text is visible",
    cons: "Fails on stylized/non-text logos",
    quality: "0.82",
  },
  {
    id: "C", name: "Plan C: ObjDetect + CrossModal",
    steps: [
      { op: "TxtNER", desc: "Extract brand from text", tool: "Regex / BERT-NER", color: "#bf5af2" },
      { op: "ImgObj", desc: "Detect logo region", tool: "YOLOv8 / DINO", color: "#ff9f0a" },
      { op: "TxtImgSim", desc: "Logo ↔ brand match?", tool: "CLIP / SigLIP", color: "#32ade6" },
    ],
    pros: "Most robust — works on any logo type",
    cons: "Object detection is expensive",
    quality: "0.89",
  },
];

export default function I1KeyIdea() {
  const [selectedPlan, setSelectedPlan] = useState(0);
  const plan = PLANS[selectedPlan];

  return (
    <div className="flex flex-col items-center justify-center h-full px-6">
      <div className="max-w-6xl w-full space-y-6">
        <motion.div className="text-center space-y-3"
          initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }}
          transition={{ type: "spring" as const, stiffness: 300, damping: 30 }}>
          <h1 className="text-5xl font-bold tracking-tight text-gray-900">
            Key Insight: Decompose the Intent
          </h1>
          <p className="text-xl text-gray-500 max-w-3xl mx-auto">
            An intent can be compiled into a <span className="text-gray-800 font-semibold">logical DAG</span> that makes intermediate reasoning explicit,
            enabling <span className="text-gray-800 font-semibold">tailored physical implementations</span> rather than one-size-fits-all model calls.
          </p>
        </motion.div>

        {/* Plan tabs */}
        <motion.div className="flex justify-center gap-3"
          initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.1 }}>
          {PLANS.map((p, i) => (
            <button key={p.id} onClick={() => setSelectedPlan(i)}
              className={`px-5 py-2.5 rounded-xl text-sm font-medium transition-all ${
                selectedPlan === i ? "bg-[#0071e3] text-white shadow-md" : "bg-gray-100 text-gray-600 hover:bg-gray-200"
              }`}>
              {p.name}
            </button>
          ))}
        </motion.div>

        {/* Selected plan detail */}
        <AnimatePresence mode="wait">
          <motion.div key={plan.id} className="max-w-4xl mx-auto"
            initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}
            transition={{ duration: 0.2 }}>

            {/* Common text side + plan-specific image side */}
            <div className="rounded-xl border border-gray-200 bg-gray-50/50 p-6 space-y-5">
              {/* Pipeline visualization */}
              <div className="flex items-center justify-center gap-3">
                {plan.steps.map((step, i) => (
                  <div key={i} className="flex items-center gap-3">
                    <div className="px-5 py-3 rounded-xl border text-center w-48"
                      style={{ borderColor: step.color + "40", backgroundColor: step.color + "08" }}>
                      <div className="text-base font-mono font-bold" style={{ color: step.color }}>{step.op}</div>
                      <div className="text-sm text-gray-600 mt-1">{step.desc}</div>
                      <div className="text-xs text-gray-400 mt-1 font-mono">{step.tool}</div>
                    </div>
                    {i < plan.steps.length - 1 && <span className="text-gray-300 text-xl">→</span>}
                  </div>
                ))}
                <span className="text-gray-300 text-xl">→</span>
                <div className="px-4 py-3 rounded-xl border border-emerald-200 bg-emerald-50 text-center">
                  <div className="text-lg font-mono font-bold text-emerald-600">Q={plan.quality}</div>
                </div>
              </div>

              {/* Pros/Cons */}
              <div className="grid grid-cols-2 gap-4 text-sm">
                <div className="flex items-start gap-2">
                  <span className="text-emerald-500 text-lg">+</span>
                  <span className="text-gray-700">{plan.pros}</span>
                </div>
                <div className="flex items-start gap-2">
                  <span className="text-red-400 text-lg">−</span>
                  <span className="text-gray-700">{plan.cons}</span>
                </div>
              </div>
            </div>
          </motion.div>
        </AnimatePresence>

        <motion.div className="text-center" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.3 }}>
          <p className="text-lg text-gray-600">
            All three share <span className="font-semibold">NER for brand extraction</span>, but employ different <span className="font-semibold">visual strategies</span>.
            The optimal plan depends on <span className="text-[#0071e3] font-semibold">user preferences</span> over quality, latency, and cost.
          </p>
        </motion.div>
      </div>
    </div>
  );
}
