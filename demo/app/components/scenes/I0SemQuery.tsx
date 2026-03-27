"use client";

import { useState, useEffect } from "react";
import { motion, AnimatePresence } from "framer-motion";

const fade = (delay: number) => ({
  initial: { opacity: 0, y: 20 } as const,
  animate: { opacity: 1, y: 0 } as const,
  transition: { delay, type: "spring" as const, stiffness: 300, damping: 30 },
});

const TEXT_ROWS = [
  { id: 101, content: '<p>The reebok Verona Supreme 2 is a running shoe with a difference. Lightweight and well ventilat...' },
  { id: 204, content: '<p><strong>Composition</strong><br/> Black polo neck t-shirt made of 100% cotton, with short sle...' },
  { id: 315, content: '<p><strong>Composition</strong><br/> Grey shirt with purple stripes, made of 100% superfine cotto...' },
  { id: 418, content: '<p>Nike Air Max 90 featuring visible Max Air unit in the heel. Leather and mesh upper for luftig...' },
];
const IMG_ROWS = [
  { id: "A", file: "10102.jpg" },
  { id: "B", file: "10579.jpg" },
  { id: "C", file: "14737.jpg" },
  { id: "D", file: "5299.jpg" },
];

// Multimodal data icons
const MODALITIES = [
  { icon: "📄", label: "Text", examples: ["Reviews", "Descriptions", "Articles"] },
  { icon: "🖼️", label: "Images", examples: ["Products", "Medical", "Satellite"] },
  { icon: "🎥", label: "Video", examples: ["Surveillance", "Lectures", "Ads"] },
  { icon: "🎵", label: "Audio", examples: ["Calls", "Podcasts", "Music"] },
  { icon: "📊", label: "Tables", examples: ["Sales", "Logs", "Sensors"] },
];

export default function I0SemQuery() {
  const [subStep, setSubStep] = useState(0);
  const [sqlShown, setSqlShown] = useState(false);
  const MAX_SUB = 2;

  // Capture arrow keys for sub-page navigation (before parent handler)
  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      if (e.key === "ArrowRight" || e.key === "ArrowDown") {
        if (subStep < MAX_SUB) {
          e.stopImmediatePropagation();
          e.preventDefault();
          setSubStep(s => s + 1);
          setSqlShown(false);
        }
        // at last sub-page: don't capture → parent handles scene change
      }
      if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
        if (subStep > 0) {
          e.stopImmediatePropagation();
          e.preventDefault();
          setSubStep(s => s - 1);
          setSqlShown(false);
        }
      }
    };
    window.addEventListener("keydown", handler, true); // capture phase
    return () => window.removeEventListener("keydown", handler, true);
  }, [subStep]);

  return (
    <div className="flex flex-col items-center justify-center h-full px-6">
      <div className="max-w-5xl w-full space-y-5">
        <AnimatePresence mode="wait">

          {/* ── Sub 0: Multimodal data is everywhere ── */}
          {subStep === 0 && (
            <motion.div key="s0" className="space-y-6" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0, x: -40 }}>
              <div className="text-center space-y-2">
                <h1 className="text-4xl font-bold tracking-tight text-gray-900">Real-World Data is Multimodal</h1>
                <p className="text-lg text-gray-500">Text, images, video, audio — valuable data lives across modalities.</p>
              </div>
              <div className="flex justify-center gap-5">
                {MODALITIES.map((m, i) => (
                  <motion.div key={m.label} className="flex flex-col items-center gap-2 w-28"
                    initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }}
                    transition={{ delay: 0.1 + i * 0.08 }}>
                    <div className="w-16 h-16 rounded-2xl bg-gray-50 border border-gray-200 flex items-center justify-center text-3xl shadow-sm">
                      {m.icon}
                    </div>
                    <span className="text-sm font-semibold text-gray-700">{m.label}</span>
                    <div className="text-xs text-gray-400 text-center leading-tight">
                      {m.examples.join(", ")}
                    </div>
                  </motion.div>
                ))}
              </div>
              <motion.div className="text-center text-base text-gray-600" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.5 }}>
                Analyzing this data is <span className="font-semibold text-gray-800">incredibly valuable</span> — but how?
              </motion.div>
            </motion.div>
          )}

          {/* ── Sub 1: Traditional approach — complex pipelines ── */}
          {subStep === 1 && (
            <motion.div key="s1" className="space-y-5" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0, x: -40 }}>
              <div className="text-center space-y-2">
                <h1 className="text-4xl font-bold tracking-tight text-gray-900">The Traditional Way</h1>
                <p className="text-lg text-gray-500">Hand-crafted pipelines for each task — brittle, expensive, hard to maintain.</p>
              </div>
              <div className="max-w-3xl mx-auto rounded-xl bg-gray-900 text-gray-300 p-5 font-mono text-xs overflow-x-auto shadow-lg leading-relaxed">
                <div className="text-gray-500 mb-1"># Multimodal analysis pipeline — product catalog matching</div>
                <div><span className="text-purple-400">import</span> torch, clip, easyocr, spacy</div>
                <div><span className="text-purple-400">from</span> transformers <span className="text-purple-400">import</span> BlipForConditionalGeneration, AutoModelForSeq...</div>
                <div className="text-gray-600 mt-1"># Load 4 different models (each with own dependencies)</div>
                <div>ner = spacy.load(<span className="text-yellow-300">&quot;en_core_web_trf&quot;</span>)</div>
                <div>captioner = BlipForConditionalGeneration.from_pretrained(<span className="text-yellow-300">&quot;Salesforce/blip2&quot;</span>)</div>
                <div>nli = AutoModelForSequenceClassification.from_pretrained(<span className="text-yellow-300">&quot;cross-encoder/nli&quot;</span>)</div>
                <div>ocr = easyocr.Reader([<span className="text-yellow-300">&quot;en&quot;</span>])</div>
                <div className="mt-1"><span className="text-blue-400">def</span> <span className="text-green-400">match_products</span>(descriptions, images, threshold=<span className="text-orange-300">0.7</span>):</div>
                <div className="pl-4">results = []</div>
                <div className="pl-4"><span className="text-blue-400">for</span> desc <span className="text-blue-400">in</span> tqdm(descriptions):</div>
                <div className="pl-8">entities = [(e.text, e.label_) <span className="text-blue-400">for</span> e <span className="text-blue-400">in</span> ner(desc).ents <span className="text-blue-400">if</span> e.label_ == <span className="text-yellow-300">&quot;ORG&quot;</span>]</div>
                <div className="pl-8"><span className="text-blue-400">for</span> img <span className="text-blue-400">in</span> images:</div>
                <div className="pl-12">caption = captioner.generate(preprocess(img))</div>
                <div className="pl-12">score = nli.predict([(caption, e[<span className="text-orange-300">0</span>]) <span className="text-blue-400">for</span> e <span className="text-blue-400">in</span> entities])</div>
                <div className="pl-12"><span className="text-blue-400">if</span> <span className="text-blue-400">any</span>(s &gt; threshold <span className="text-blue-400">for</span> s <span className="text-blue-400">in</span> score):</div>
                <div className="pl-16">results.append({`{`}<span className="text-yellow-300">&quot;desc&quot;</span>: desc, <span className="text-yellow-300">&quot;img&quot;</span>: img{`}`})</div>
                <div className="pl-12"><span className="text-blue-400">else</span>:</div>
                <div className="pl-16">ocr_text = ocr.readtext(img)</div>
                <div className="pl-16"><span className="text-blue-400">if</span> fuzzy_match(ocr_text, entities) &gt; threshold:</div>
                <div className="pl-20">results.append({`{...}`})</div>
                <div className="text-gray-600 mt-2"># 80+ lines · 4 models · GPU memory management · error handling · ...</div>
              </div>
              <div className="text-center text-base text-gray-600">
                Every new task needs a <span className="text-red-500 font-semibold">new pipeline</span>. What if there&apos;s a better way?
              </div>
            </motion.div>
          )}

          {/* ── Sub 2: Semantic operators — natural language in DB ── */}
          {subStep === 2 && (
            <motion.div key="s2" className="space-y-4" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0, x: -40 }}>
              <div className="text-center space-y-2">
                <h1 className="text-4xl font-bold tracking-tight text-gray-900">Semantic Operators</h1>
                <p className="text-lg text-gray-500">
                  Describe your intent in <span className="text-gray-800 font-semibold">natural language</span> — the system reasons over <span className="text-gray-800 font-semibold">multimodal data</span> for you.
                </p>
              </div>

              {/* Two databases */}
              <div className="grid grid-cols-2 gap-4 max-w-4xl mx-auto items-start">
                {/* Product Descriptions */}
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
                        <th className="px-3 py-1.5 text-left font-medium w-10">id</th>
                        <th className="px-3 py-1.5 text-left font-medium">content</th>
                      </tr>
                    </thead>
                    <tbody className="font-mono text-gray-600">
                      {TEXT_ROWS.map(r => (
                        <tr key={r.id} className="border-b border-gray-100">
                          <td className="px-3 py-1.5 text-gray-400">{r.id}</td>
                          <td className="px-3 py-1.5 text-gray-500"><div className="line-clamp-2 text-[11px] leading-tight">{r.content}</div></td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  <div className="text-lg text-gray-700 text-center py-0.5 font-bold">⋮</div>
                </div>

                {/* Product Images */}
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
                              className="w-7 h-7 rounded object-cover border border-gray-200 inline-block" />
                          </td>
                          <td className="px-3 py-1.5 text-gray-500">{r.file}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  <div className="text-lg text-gray-700 text-center py-0.5 font-bold">⋮</div>
                </div>
              </div>

              {/* User question → SQL */}
              <div className="max-w-2xl mx-auto">
                <AnimatePresence mode="wait">
                  {!sqlShown ? (
                    <motion.div key="q" className="flex items-start gap-4 cursor-pointer"
                      onClick={() => setSqlShown(true)}
                      initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0, y: -10 }}
                      whileHover={{ scale: 1.01 }}>
                      <div className="flex-shrink-0 flex flex-col items-center gap-1">
                        <div className="w-11 h-11 rounded-full bg-[#0071e3]/10 border-2 border-[#0071e3]/30 flex items-center justify-center">
                          <svg className="w-5 h-5 text-[#0071e3]" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                            <path strokeLinecap="round" strokeLinejoin="round" d="M16 7a4 4 0 11-8 0 4 4 0 018 0zM12 14a7 7 0 00-7 7h14a7 7 0 00-7-7z" />
                          </svg>
                        </div>
                        <span className="text-[10px] text-gray-400">Engineer</span>
                      </div>
                      <div className="flex-1 rounded-2xl rounded-tl-none bg-gray-100 border border-gray-200 p-4 relative">
                        <div className="absolute -left-2 top-3 w-3 h-3 bg-gray-100 border-l border-b border-gray-200 rotate-45" />
                        <p className="text-base text-gray-800 leading-relaxed">
                          &ldquo;I have product descriptions and product photos stored in separate databases with <span className="text-red-500 font-semibold">no shared key</span>. Can you <span className="text-[#0071e3] font-semibold">match each product description with the product photo from the same brand</span>?&rdquo;
                        </p>
                        <div className="mt-2 text-sm text-[#0071e3] font-medium">Click to see the semantic query →</div>
                      </div>
                    </motion.div>
                  ) : (
                    <motion.div key="sql" className="space-y-2"
                      initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}>
                      <div className="rounded-xl bg-blue-50 border border-blue-200 px-5 py-3 font-mono text-sm">
                        <div className="text-xs text-[#0071e3] mb-1.5 font-sans font-medium">Semantic SQL</div>
                        <div><span className="text-[#0071e3]">SELECT</span> * <span className="text-[#0071e3]">FROM</span> <span className="text-emerald-600">ProductDescriptions</span> t1</div>
                        <div><span className="text-[#bf5af2]">SEM_JOIN</span> <span className="text-emerald-600">ProductImages</span> t2</div>
                        <div>  <span className="text-[#0071e3]">ON</span> <span className="text-orange-500">&apos;match descriptions with photos of the same brand&apos;</span></div>
                      </div>
                      <div className="text-center text-sm text-gray-500">
                        No custom pipeline. Just one query.
                        <button onClick={() => setSqlShown(false)} className="ml-2 text-gray-400 hover:text-gray-600">← back</button>
                      </div>
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>
            </motion.div>
          )}

        </AnimatePresence>

        {/* Sub-page dots — top right */}
        <div className="fixed top-14 right-6 flex gap-1.5 z-40">
          {[0, 1, 2].map(i => (
            <button key={i} onClick={() => { setSubStep(i); setSqlShown(false); }}
              className={`w-2 h-2 rounded-full transition-all ${subStep === i ? "bg-[#0071e3] scale-125" : "bg-gray-300 hover:bg-gray-400"}`} />
          ))}
        </div>
      </div>
    </div>
  );
}
