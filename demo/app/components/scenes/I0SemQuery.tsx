"use client";

import { motion } from "framer-motion";

const fade = (delay: number) => ({
  initial: { opacity: 0, y: 20 } as const,
  animate: { opacity: 1, y: 0 } as const,
  transition: { delay, type: "spring" as const, stiffness: 300, damping: 30 },
});

export default function I0SemQuery() {
  return (
    <div className="flex flex-col items-center justify-center h-full px-6">
      <div className="max-w-4xl w-full space-y-8">
        <motion.div className="text-center space-y-4" {...fade(0)}>
          <h1 className="text-5xl font-bold tracking-tight text-gray-900">
            What are Semantic Queries?
          </h1>
          <p className="text-xl text-gray-500 max-w-3xl mx-auto leading-relaxed">
            Semantic operators extend SQL with natural-language conditions over multimodal data.
          </p>
        </motion.div>

        {/* Example: traditional vs semantic */}
        <motion.div className="max-w-3xl mx-auto space-y-4" {...fade(0.15)}>
          {/* Semantic SQL */}
          <div className="rounded-lg bg-blue-50 border border-blue-200 px-6 py-4 font-mono text-base">
            <span className="text-[#0071e3] text-sm block mb-2">Semantic SQL</span>
            <div className="whitespace-nowrap"><span className="text-[#0071e3]">WHERE</span> <span className="text-[#bf5af2]">SemFilter</span>(<span className="text-orange-500">&apos;black running shoes, white soles, no logo&apos;</span>, <span className="text-gray-600">image</span>)</div>
          </div>
        </motion.div>

        <motion.div className="text-center space-y-2" {...fade(0.3)}>
          <p className="text-lg text-gray-600">
            The system reasons over the actual pixels to find matching products.
          </p>
          <p className="text-base text-gray-500">
            Incredibly powerful — but as we&apos;ll see, it comes at a serious cost.
          </p>
        </motion.div>
      </div>
    </div>
  );
}
