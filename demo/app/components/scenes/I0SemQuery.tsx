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
      <div className="max-w-5xl w-full space-y-8">
        <motion.div className="text-center space-y-4" {...fade(0)}>
          <h1 className="text-5xl font-bold tracking-tight text-gray-900">
            Semantic Operators
          </h1>
          <p className="text-xl text-gray-500 max-w-3xl mx-auto leading-relaxed">
            A new class of operators whose behavior is specified by <span className="text-gray-800 font-semibold">natural-language intents</span> and
            executed via <span className="text-gray-800 font-semibold">model inference</span> over multimodal data.
          </p>
        </motion.div>

        {/* Scenario */}
        <motion.div className="max-w-3xl mx-auto rounded-xl border border-gray-200 bg-gray-50/50 p-5 space-y-3" {...fade(0.1)}>
          <div className="text-sm text-gray-400 uppercase tracking-wider font-medium">Scenario</div>
          <p className="text-base text-gray-700 leading-relaxed">
            An e-commerce platform onboards a vendor who delivers <span className="font-semibold text-blue-600">product descriptions</span> (text with brand, category, specs)
            and <span className="font-semibold text-purple-600">product photos</span> (images with logos but no metadata) as separate databases with <span className="font-semibold text-red-500">no shared identifier</span>.
          </p>
          <p className="text-base text-gray-600">
            To build a unified catalog, a data engineer writes:
          </p>
        </motion.div>

        {/* Semantic SQL */}
        <motion.div className="max-w-3xl mx-auto" {...fade(0.2)}>
          <div className="rounded-lg bg-blue-50 border border-blue-200 px-6 py-4 font-mono text-base">
            <div><span className="text-[#0071e3]">SELECT</span> * <span className="text-[#0071e3]">FROM</span> <span className="text-emerald-600">StyleDetails</span> t1</div>
            <div><span className="text-[#bf5af2]">SEM_JOIN</span> <span className="text-emerald-600">ImageMapping</span> t2</div>
            <div>  <span className="text-[#0071e3]">ON</span> <span className="text-orange-500">&apos;match product descriptions with product photos of the same brand&apos;</span></div>
          </div>
        </motion.div>

        <motion.div className="text-center space-y-2" {...fade(0.3)}>
          <p className="text-lg text-gray-600">
            The system must reason over <span className="font-semibold">text</span> and <span className="font-semibold">images</span> to match products by brand.
          </p>
          <p className="text-base text-gray-500">
            Incredibly powerful — but how should this be executed?
          </p>
        </motion.div>
      </div>
    </div>
  );
}
