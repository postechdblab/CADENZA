"use client";

import { motion } from "framer-motion";

const fade = (delay: number) => ({
  initial: { opacity: 0, y: 20 } as const,
  animate: { opacity: 1, y: 0 } as const,
  transition: { delay, type: "spring" as const, stiffness: 300, damping: 30 },
});

const PRODUCTS = [
  { name: "Adidas Ultraboost", emoji: "👟" },
  { name: "Nike Air Max", emoji: "👟" },
  { name: "Reebok Backpack", emoji: "🎒" },
  { name: "Puma T-shirt", emoji: "👕" },
  { name: "Arrow Shirt", emoji: "👔" },
  { name: "Casio Watch", emoji: "⌚" },
];

// Stacked card component — shows overlapping product cards
function StackedProducts({ count = 4 }: { count?: number }) {
  const items = PRODUCTS.slice(0, count);
  return (
    <div className="relative" style={{ width: 56 + count * 4, height: 64 + count * 4 }}>
      {items.map((p, i) => (
        <motion.div
          key={i}
          className="absolute w-14 h-16 rounded-lg border border-gray-200 bg-white flex flex-col items-center justify-center shadow-sm"
          style={{
            top: i * 4,
            left: i * 4,
            zIndex: count - i,
          }}
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.3 + i * 0.05 }}
        >
          <span className="text-2xl">{p.emoji}</span>
          <span className="text-[8px] text-gray-500 truncate w-12 text-center">{p.name.split(' ')[0]}</span>
        </motion.div>
      ))}
    </div>
  );
}

export default function I0Problem() {
  return (
    <div className="flex flex-col items-center justify-center h-full px-6">
      <div className="max-w-7xl w-full space-y-5">
        {/* Title */}
        <motion.div className="text-center space-y-2" {...fade(0)}>
          <h1 className="text-5xl font-bold tracking-tight text-gray-900">
            This is expensive.
          </h1>
          <p className="text-xl text-gray-500 max-w-3xl mx-auto">
            5,000 product images. Find <span className="text-gray-800 font-semibold">black running shoes with white soles and no visible logo</span>.
          </p>
        </motion.div>

        {/* Product thumbnails */}
        <motion.div className="flex justify-center gap-2 flex-wrap" {...fade(0.08)}>
          {PRODUCTS.map((p, i) => (
            <motion.div key={i}
              className="w-16 h-20 rounded-lg border border-gray-200 bg-gray-50 flex flex-col items-center justify-center gap-0.5"
              initial={{ opacity: 0, scale: 0.8 }} animate={{ opacity: 1, scale: 1 }}
              transition={{ delay: 0.12 + i * 0.04, type: "spring" as const, stiffness: 300, damping: 25 }}>
              <span className="text-xl">{p.emoji}</span>
              <span className="text-[9px] text-gray-500 text-center leading-tight px-0.5">{p.name}</span>
            </motion.div>
          ))}
          <div className="w-16 h-20 rounded-lg border border-dashed border-gray-300 flex items-center justify-center text-sm text-gray-400 font-medium">
            ×5K
          </div>
        </motion.div>

        {/* SQL query */}
        <motion.div {...fade(0.12)} className="max-w-2xl mx-auto rounded-lg bg-gray-50 border border-gray-200 px-5 py-3 font-mono text-base whitespace-nowrap overflow-x-auto">
          <div><span className="text-[#0071e3]">SELECT</span> * <span className="text-[#0071e3]">FROM</span> <span className="text-emerald-600">products</span></div>
          <div><span className="text-[#0071e3]">WHERE</span> <span className="text-[#bf5af2]">SemFilter</span>(<span className="text-orange-500">&apos;black running shoes, white soles, no logo&apos;</span>, <span className="text-gray-600">image</span>)</div>
        </motion.div>

        {/* Two approaches */}
        <motion.div className="grid grid-cols-2 gap-5 max-w-6xl mx-auto" {...fade(0.2)}>
          {/* Method A: GPT-4 */}
          <div className="rounded-xl border border-red-200 bg-red-50/50 p-5 space-y-4">
            <div className="text-base font-semibold text-red-500">Method A: GPT-4 for every image</div>
            <div className="flex items-center justify-center gap-4">
              {/* Stacked product images */}
              <div className="flex flex-col items-center gap-1">
                <StackedProducts count={4} />
                <div className="text-xs text-gray-400 mt-1">× 5,000</div>
              </div>

              <motion.div className="text-gray-300 text-xl"
                animate={{ opacity: [0.3, 1, 0.3] }}
                transition={{ duration: 1.5, repeat: Infinity }}>
                →
              </motion.div>

              {/* GPT-4V box */}
              <div className="px-5 py-4 rounded-lg bg-red-100 border border-red-200 text-center">
                <div className="text-lg font-mono font-bold text-red-500">GPT-4V</div>
                <div className="text-xs text-red-400 mt-1">&ldquo;Black, white sole,<br/>no logo?&rdquo;</div>
              </div>

              <div className="text-gray-300 text-xl">→</div>

              <div className="text-base text-gray-600 font-medium whitespace-nowrap">Yes/No</div>
            </div>
            {/* Metrics */}
            <div className="grid grid-cols-3 gap-2 text-center">
              <div>
                <div className="text-xs text-gray-500">Quality</div>
                <div className="text-lg font-bold font-mono text-emerald-500">~0.90</div>
              </div>
              <div>
                <div className="text-xs text-gray-500">Cost</div>
                <div className="text-lg font-bold font-mono text-red-500">~$50</div>
              </div>
              <div>
                <div className="text-xs text-gray-500">Latency</div>
                <div className="text-lg font-bold font-mono text-red-500">~6 min</div>
              </div>
            </div>
          </div>

          {/* Method B: CLIP */}
          <div className="rounded-xl border border-orange-200 bg-orange-50/50 p-5 space-y-4">
            <div className="text-base font-semibold text-orange-500">Method B: Embedding similarity</div>
            <div className="flex items-center justify-center gap-4">
              {/* Stacked images + query text */}
              <div className="flex flex-col items-center gap-2">
                <StackedProducts count={3} />
                <div className="px-2 py-0.5 rounded bg-orange-100 border border-orange-200 text-xs text-orange-600 whitespace-nowrap">&ldquo;black running shoes...&rdquo;</div>
              </div>

              <motion.div className="text-gray-300 text-xl"
                animate={{ opacity: [0.3, 1, 0.3] }}
                transition={{ duration: 1.5, repeat: Infinity, delay: 0.5 }}>
                →
              </motion.div>

              {/* CLIP box */}
              <div className="px-5 py-4 rounded-lg bg-orange-100 border border-orange-200 text-center">
                <div className="text-lg font-mono font-bold text-orange-500">CLIP</div>
                <div className="text-xs text-orange-400 mt-1">text↔image</div>
              </div>

              <div className="text-gray-300 text-xl">→</div>

              <div className="text-center">
                <div className="text-base font-mono text-gray-600">0.73</div>
                <div className="text-xs text-gray-400">≥ θ?</div>
              </div>

              <div className="text-gray-300 text-xl">→</div>

              <div className="text-base text-gray-600 font-medium whitespace-nowrap">Yes/No</div>
            </div>
            {/* Metrics */}
            <div className="grid grid-cols-3 gap-2 text-center">
              <div>
                <div className="text-xs text-gray-500">Quality</div>
                <div className="text-lg font-bold font-mono text-red-500">~0.47</div>
              </div>
              <div>
                <div className="text-xs text-gray-500">Cost</div>
                <div className="text-lg font-bold font-mono text-emerald-500">~$0.50</div>
              </div>
              <div>
                <div className="text-xs text-gray-500">Latency</div>
                <div className="text-lg font-bold font-mono text-emerald-500">~15 sec</div>
              </div>
            </div>
          </div>
        </motion.div>

        {/* Key message */}
        <motion.div className="text-center space-y-1" {...fade(0.35)}>
          <p className="text-lg text-gray-600">
            One fixed execution. No intermediate results, no per-input adaptation.
          </p>
        </motion.div>
      </div>
    </div>
  );
}
