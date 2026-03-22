"use client";

import Link from "next/link";
import { motion } from "framer-motion";

export default function LandingPage() {
  return (
    <div className="h-[100dvh] flex flex-col items-center justify-center px-6">
      <motion.div
        className="max-w-3xl w-full text-center space-y-8"
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ type: "spring" as const, stiffness: 300, damping: 30 }}
      >
        <div className="space-y-3">
          <div className="text-sm font-mono tracking-[0.3em] text-gray-400 uppercase">VLDB 2026 Demo</div>
          <h1 className="text-6xl font-bold tracking-tight text-gray-900">
            CADENZA
          </h1>
          <p className="text-lg text-gray-500 max-w-lg mx-auto leading-relaxed">
            Compiling natural-language intent into task-specific operator DAGs
            for semantic query processing.
          </p>
        </div>

        <div className="flex items-center justify-center gap-4">
          <Link href="/intro"
            className="px-8 py-3 rounded-xl bg-[#0071e3] text-white text-base font-medium hover:bg-[#0077ed] transition-colors">
            Intro Slides →
          </Link>
          <Link href="/demo"
            className="px-8 py-3 rounded-xl border border-gray-300 text-gray-600 text-base font-medium hover:border-gray-400 hover:text-gray-900 transition-all">
            Interactive Demo →
          </Link>
        </div>

        <p className="text-xs text-gray-300">
          Use arrow keys ← → to navigate within each section.
        </p>
      </motion.div>
    </div>
  );
}
