"use client";

import { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";

const fade = (delay: number) => ({
  initial: { opacity: 0, y: 20 } as const,
  animate: { opacity: 1, y: 0 } as const,
  transition: { delay, type: "spring" as const, stiffness: 300, damping: 30 },
});

const TEXT_ROWS = [
  { id: 101, brand: "Reebok", name: "Verona Supreme 2", type: "Sports Shoes" },
  { id: 204, brand: "Puma", name: "Men Black Polo", type: "Tshirts" },
  { id: 315, brand: "Arrow", name: "Stripes Grey Shirt", type: "Shirts" },
  { id: 418, brand: "Nike", name: "Air Max 90", type: "Sports Shoes" },
  { id: 522, brand: "Adidas", name: "Ultraboost 22", type: "Sports Shoes" },
];
const IMG_ROWS = [
  { id: "A", file: "10102.jpg" },
  { id: "B", file: "10579.jpg" },
  { id: "C", file: "14737.jpg" },
  { id: "D", file: "5299.jpg" },
  { id: "E", file: "3312.jpg" },
];

export default function I0SemQuery() {
  const [transformed, setTransformed] = useState(false);

  return (
    <div className="flex flex-col items-center justify-center h-full px-6">
      <div className="max-w-5xl w-full space-y-4">
        <motion.div className="text-center space-y-3" {...fade(0)}>
          <h1 className="text-4xl font-bold tracking-tight text-gray-900">
            Semantic Operators
          </h1>
          <p className="text-lg text-gray-500 max-w-3xl mx-auto">
            Operators whose behavior is specified by <span className="text-gray-800 font-semibold">natural-language intents</span> over <span className="text-gray-800 font-semibold">multimodal data</span>.
          </p>
        </motion.div>

        {/* Two separate databases */}
        <motion.div className="grid grid-cols-2 gap-6 max-w-4xl mx-auto" {...fade(0.1)}>
          {/* Database A: Product Descriptions */}
          <div className="rounded-xl border-2 border-blue-200 bg-white overflow-hidden shadow-sm">
            <div className="bg-blue-50 border-b border-blue-200 px-4 py-2 flex items-center gap-2">
              <svg className="w-4 h-4 text-blue-500" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M4 7v10c0 2 3 4 8 4s8-2 8-4V7M4 7c0 2 3 4 8 4s8-2 8-4M4 7c0-2 3-4 8-4s8 2 8 4" />
              </svg>
              <span className="text-sm font-semibold text-blue-700">Product Descriptions</span>
            </div>
            <table className="w-full text-xs">
              <thead>
                <tr className="bg-gray-50 border-b border-gray-200 text-gray-500">
                  <th className="px-3 py-1.5 text-left font-medium">id</th>
                  <th className="px-3 py-1.5 text-left font-medium">brandName</th>
                  <th className="px-3 py-1.5 text-left font-medium">productName</th>
                  <th className="px-3 py-1.5 text-left font-medium">type</th>
                </tr>
              </thead>
              <tbody className="font-mono text-gray-700">
                {TEXT_ROWS.map(r => (
                  <tr key={r.id} className="border-b border-gray-100">
                    <td className="px-3 py-1.5 text-gray-400">{r.id}</td>
                    <td className="px-3 py-1.5 font-semibold">{r.brand}</td>
                    <td className="px-3 py-1.5">{r.name}</td>
                    <td className="px-3 py-1.5 text-gray-500">{r.type}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <div className="text-base text-gray-400 text-center py-0.5">⋮</div>
          </div>

          {/* Database B: Product Photos */}
          <div className="rounded-xl border-2 border-purple-200 bg-white overflow-hidden shadow-sm">
            <div className="bg-purple-50 border-b border-purple-200 px-4 py-2 flex items-center gap-2">
              <svg className="w-4 h-4 text-purple-500" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M4 7v10c0 2 3 4 8 4s8-2 8-4V7M4 7c0 2 3 4 8 4s8-2 8-4M4 7c0-2 3-4 8-4s8 2 8 4" />
              </svg>
              <span className="text-sm font-semibold text-purple-700">Product Images</span>
            </div>
            <table className="w-full text-xs">
              <thead>
                <tr className="bg-gray-50 border-b border-gray-200 text-gray-500">
                  <th className="px-3 py-1.5 text-left font-medium">id</th>
                  <th className="px-3 py-1.5 text-left font-medium">image</th>
                  <th className="px-3 py-1.5 text-left font-medium">filename</th>
                </tr>
              </thead>
              <tbody className="font-mono text-gray-700">
                {IMG_ROWS.map(r => (
                  <tr key={r.id} className="border-b border-gray-100">
                    <td className="px-3 py-1.5 text-gray-400">{r.id}</td>
                    <td className="px-3 py-1.5">
                      <img src={`/images/${r.file.replace(".jpg", "")}.jpg`} alt={r.file}
                        className="w-8 h-8 rounded object-cover border border-gray-200 inline-block" />
                    </td>
                    <td className="px-3 py-1.5 text-gray-500">{r.file}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <div className="text-base text-gray-400 text-center py-0.5">⋮</div>
          </div>
        </motion.div>

        {/* No shared key indicator */}
        <motion.div className="text-center" {...fade(0.15)}>
          <span className="inline-flex items-center gap-2 px-4 py-1.5 rounded-full bg-red-50 border border-red-200 text-sm text-red-600">
            <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M18.364 18.364A9 9 0 005.636 5.636m12.728 12.728A9 9 0 015.636 5.636m12.728 12.728L5.636 5.636" />
            </svg>
            No shared key between databases
          </span>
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
