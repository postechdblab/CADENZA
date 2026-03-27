"use client";

import { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";

const fade = (delay: number) => ({
  initial: { opacity: 0, y: 20 } as const,
  animate: { opacity: 1, y: 0 } as const,
  transition: { delay, type: "spring" as const, stiffness: 300, damping: 30 },
});

const DATA_SAMPLES = [
  { type: "text", label: "StyleDetails", icon: "📝", examples: ["Reebok Verona Supreme 2...", "Puma Men Black Polo...", "Arrow Stripes Grey Shirt..."] },
  { type: "image", label: "ImageMapping", icon: "🖼️", examples: ["10102.jpg", "10579.jpg", "14737.jpg"] },
];

export default function I0SemQuery() {
  const [transformed, setTransformed] = useState(false);

  return (
    <div className="flex flex-col items-center justify-center h-full px-6">
      <div className="max-w-5xl w-full space-y-6">
        <motion.div className="text-center space-y-3" {...fade(0)}>
          <h1 className="text-4xl font-bold tracking-tight text-gray-900">
            Semantic Operators
          </h1>
          <p className="text-lg text-gray-500 max-w-3xl mx-auto">
            Operators whose behavior is specified by <span className="text-gray-800 font-semibold">natural-language intents</span> over <span className="text-gray-800 font-semibold">multimodal data</span>.
          </p>
        </motion.div>

        {/* Multimodal data preview */}
        <motion.div className="grid grid-cols-2 gap-4 max-w-3xl mx-auto" {...fade(0.1)}>
          {DATA_SAMPLES.map(ds => (
            <div key={ds.label} className="rounded-xl border border-gray-200 bg-gray-50/50 p-4">
              <div className="flex items-center gap-2 mb-3">
                <span className="text-xl">{ds.icon}</span>
                <span className="text-sm font-semibold text-gray-700 font-mono">{ds.label}</span>
                <span className={`text-xs px-2 py-0.5 rounded-full ${ds.type === "text" ? "bg-blue-50 text-blue-600 border border-blue-200" : "bg-purple-50 text-purple-600 border border-purple-200"}`}>
                  {ds.type === "text" ? "Text" : "Image"}
                </span>
              </div>
              <div className="space-y-1.5">
                {ds.examples.map((ex, i) => (
                  <div key={i} className="flex items-center gap-2">
                    {ds.type === "image" ? (
                      <img src={`/images/${ex.replace(".jpg", "")}.jpg`} alt={ex}
                        className="w-10 h-10 rounded-lg object-cover border border-gray-200" />
                    ) : (
                      <div className="w-10 h-10 rounded-lg bg-gray-100 border border-gray-200 flex items-center justify-center text-xs text-gray-400 font-mono">
                        {i + 1}
                      </div>
                    )}
                    <span className="text-sm text-gray-600 truncate">{ex}</span>
                  </div>
                ))}
                <div className="text-2xl text-gray-400 text-center tracking-[0.5em] leading-none py-1">⋯</div>
              </div>
            </div>
          ))}
        </motion.div>

        {/* User question → Semantic SQL */}
        <motion.div className="max-w-3xl mx-auto" {...fade(0.2)}>
          <AnimatePresence mode="wait">
            {!transformed ? (
              <motion.div key="question" className="flex items-start gap-4 cursor-pointer"
                onClick={() => setTransformed(true)}
                initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0, y: -10 }}
                whileHover={{ scale: 1.01 }}>
                {/* User icon */}
                <div className="flex-shrink-0 flex flex-col items-center gap-1">
                  <div className="w-12 h-12 rounded-full bg-[#0071e3]/10 border-2 border-[#0071e3]/30 flex items-center justify-center">
                    <svg className="w-6 h-6 text-[#0071e3]" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                      <path strokeLinecap="round" strokeLinejoin="round" d="M16 7a4 4 0 11-8 0 4 4 0 018 0zM12 14a7 7 0 00-7 7h14a7 7 0 00-7-7z" />
                    </svg>
                  </div>
                  <span className="text-xs text-gray-400">Data Engineer</span>
                </div>
                {/* Speech bubble */}
                <div className="flex-1 rounded-2xl rounded-tl-none bg-gray-100 border border-gray-200 p-5 relative">
                  <div className="absolute -left-2 top-4 w-3 h-3 bg-gray-100 border-l border-b border-gray-200 rotate-45" />
                  <p className="text-lg text-gray-800 leading-relaxed">
                    &ldquo;I have product descriptions and product photos stored in separate databases with <span className="text-red-500 font-semibold">no shared key</span>. Can you <span className="text-[#0071e3] font-semibold">match each product description with the product photo from the same brand</span>?&rdquo;
                  </p>
                  <div className="mt-3 text-sm text-[#0071e3] font-medium flex items-center gap-1">
                    Click to translate to semantic SQL →
                  </div>
                </div>
              </motion.div>
            ) : (
              <motion.div key="sql" className="space-y-3"
                initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}>
                {/* Semantic SQL */}
                <div className="rounded-xl bg-blue-50 border border-blue-200 px-6 py-4 font-mono text-base">
                  <div className="text-xs text-[#0071e3] mb-2 font-sans font-medium">Semantic SQL</div>
                  <div><span className="text-[#0071e3]">SELECT</span> * <span className="text-[#0071e3]">FROM</span> <span className="text-emerald-600">StyleDetails</span> t1</div>
                  <div><span className="text-[#bf5af2]">SEM_JOIN</span> <span className="text-emerald-600">ImageMapping</span> t2</div>
                  <div>  <span className="text-[#0071e3]">ON</span> <span className="text-orange-500">&apos;match descriptions with photos of the same brand&apos;</span></div>
                </div>
                <div className="text-center">
                  <p className="text-base text-gray-600">
                    The system must reason over <span className="font-semibold">text</span> and <span className="font-semibold">images</span> to match products by brand.
                  </p>
                  <button onClick={() => setTransformed(false)}
                    className="mt-2 text-sm text-gray-400 hover:text-gray-600 transition-colors">
                    ← Back to question
                  </button>
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </motion.div>
      </div>
    </div>
  );
}
