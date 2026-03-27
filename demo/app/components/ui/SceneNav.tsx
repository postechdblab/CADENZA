"use client";

import React from "react";
import Link from "next/link";

interface SceneNavProps {
  scene: number;
  onSceneChange: (n: number) => void;
  mode: "intro" | "demo";
  total: number;
  maxUnlocked?: number;
  subSteps?: number;
  currentSubStep?: number;
  onSubStepChange?: (n: number) => void;
}

const INTRO_TABS = ["Semantic Query", "Monolithic", "Decompose", "CADENZA", "Demo"];
const DEMO_TABS = ["Data", "Query", "Logical", "Physical", "Optimize", "Results"];

export default function SceneNav({ scene, onSceneChange, mode, total, maxUnlocked, subSteps, currentSubStep, onSubStepChange }: SceneNavProps) {
  const tabs = mode === "intro" ? INTRO_TABS : DEMO_TABS;
  const unlocked = maxUnlocked ?? total - 1;

  return (
    <nav className="fixed top-0 left-0 right-0 z-50 h-12 bg-white/90 backdrop-blur-md border-b border-gray-200">
     <div className="max-w-7xl mx-auto h-full flex items-center justify-between px-5">
      {/* Left */}
      <div className="flex-shrink-0 flex items-center gap-3">
        <Link href="/" className="text-sm font-semibold tracking-[0.2em] text-gray-800 font-mono hover:text-gray-900 transition-colors">
          CADENZA
        </Link>
        {mode === "demo" && (
          <Link href="/" className="text-[11px] text-gray-600 hover:text-gray-700 transition-colors">
            ← Intro
          </Link>
        )}
      </div>

      {/* Center: tabs */}
      <div className="flex items-center gap-0.5">
        <span className="text-[11px] uppercase tracking-wider text-gray-500 mr-2 font-medium">
          {mode === "intro" ? "Intro" : "Demo"}
        </span>
        {tabs.map((label, i) => {
          const active = scene === i;
          const locked = i > unlocked;
          const visited = i <= scene && !locked;
          return (
            <button key={i}
              onClick={() => !locked && onSceneChange(i)}
              disabled={locked}
              className={`px-2.5 py-1.5 text-xs rounded-md transition-all duration-200 ${
                locked
                  ? "text-gray-300 cursor-not-allowed"
                  : active
                    ? "bg-gray-200 text-gray-900 font-medium"
                    : visited
                      ? "text-gray-600 hover:text-gray-900/65 hover:bg-gray-100"
                      : "text-gray-500 hover:text-gray-600 hover:bg-gray-50"
              }`}>
              {locked ? "🔒 " : ""}{label}
            </button>
          );
        })}
      </div>

      {/* Right: arrows + sub-page dots */}
      <div className="flex items-center gap-2 flex-shrink-0">
        <button disabled={scene === 0} onClick={() => onSceneChange(scene - 1)}
          className="px-3 py-1 text-xs rounded-md border border-gray-200 text-gray-600 hover:text-gray-900 hover:border-gray-400 disabled:opacity-30 disabled:cursor-not-allowed transition-all">
          ←
        </button>
        {subSteps && subSteps > 1 && (
          <div className="flex gap-1 px-1">
            {Array.from({ length: subSteps }).map((_, i) => (
              <button key={i} onClick={() => onSubStepChange?.(i)}
                className={`w-1.5 h-1.5 rounded-full transition-all ${(currentSubStep ?? 0) === i ? "bg-[#0071e3] scale-125" : "bg-gray-300"}`} />
            ))}
          </div>
        )}
        {mode === "intro" && scene === total - 1 ? (
          <Link href="/demo"
            className="px-4 py-1 text-xs rounded-md bg-[#0071e3] text-white font-medium hover:bg-[#0077ed] transition-all">
            Try Demo →
          </Link>
        ) : (
          <button disabled={scene === total - 1 || scene >= unlocked} onClick={() => onSceneChange(scene + 1)}
            className="px-3 py-1 text-xs rounded-md border border-gray-200 text-gray-600 hover:text-gray-900 hover:border-gray-400 disabled:opacity-30 disabled:cursor-not-allowed transition-all">
            →
          </button>
        )}
      </div>
     </div>
    </nav>
  );
}
