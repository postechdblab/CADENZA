"use client";

import { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";

interface ColumnDef { name: string; type: "TEXT" | "IMAGE" | "NUM"; }

interface SampleProduct {
  id: string; emoji: string; name: string; brand: string; type: string; colour: string; price: string;
  desc: string;
}

interface TableDef {
  name: string; rows: string; modality: string; columns: ColumnDef[];
}

interface DatasetDef {
  id: string; name: string; desc: string; active: boolean;
  tables: TableDef[];
  samples: SampleProduct[];
}

const DATASETS: DatasetDef[] = [
  {
    id: "ecomm", name: "E-Commerce Fashion", active: true,
    desc: "Myntra product catalog — images, descriptions, structured attributes",
    tables: [
      { name: "StyleDetails", rows: "5,000", modality: "Text + Image", columns: [
        { name: "productDisplayName", type: "TEXT" }, { name: "brandName", type: "TEXT" }, { name: "articleType", type: "TEXT" },
        { name: "baseColour", type: "TEXT" }, { name: "price", type: "NUM" }, { name: "productDescriptors", type: "TEXT" }, { name: "productImage", type: "IMAGE" },
      ]},
      { name: "Styles", rows: "5,000", modality: "Text", columns: [
        { name: "id", type: "NUM" }, { name: "gender", type: "TEXT" }, { name: "masterCategory", type: "TEXT" },
        { name: "subCategory", type: "TEXT" }, { name: "articleType", type: "TEXT" }, { name: "baseColour", type: "TEXT" }, { name: "productDisplayName", type: "TEXT" },
      ]},
      { name: "ImageMapping", rows: "5,000", modality: "Text", columns: [
        { name: "id", type: "NUM" }, { name: "filename", type: "TEXT" }, { name: "link", type: "TEXT" },
      ]},
    ],
    samples: [
      { id: "10102", emoji: "👟", name: "Reebok Verona Supreme 2", brand: "Reebok", type: "Sports Shoes", colour: "Black", price: "₹6,999", desc: "Lightweight running shoe with KineticFit panels..." },
      { id: "10579", emoji: "👕", name: "Puma Men Polo Tshirt", brand: "Puma", type: "Tshirts", colour: "Black", price: "₹699", desc: "100% cotton polo with ribbed collar..." },
      { id: "5299", emoji: "🎒", name: "Reebok Unisex Backpack", brand: "Reebok", type: "Backpacks", colour: "Red", price: "₹1,299", desc: "Durable backpack with padded straps..." },
      { id: "14737", emoji: "👔", name: "Arrow Men Stripes Shirt", brand: "Arrow", type: "Shirts", colour: "Grey", price: "₹1,899", desc: "Formal striped shirt, cotton blend..." },
      { id: "3312", emoji: "👟", name: "Asics Gel Running Shoe", brand: "Asics", type: "Sports Shoes", colour: "Black", price: "₹3,312", desc: "Gel cushioning technology for comfort..." },
      { id: "41825", emoji: "👟", name: "Skechers Yellow Shoes", brand: "Skechers", type: "Sports Shoes", colour: "Yellow", price: "₹4,199", desc: "Memory foam insole, lightweight..." },
      { id: "10689", emoji: "👕", name: "Doodle Boy White Tshirt", brand: "Doodle", type: "Tshirts", colour: "White", price: "₹249", desc: "Graphic print on front, round neck..." },
      { id: "12418", emoji: "👛", name: "Reid & Taylor Wallet", brand: "Reid & Taylor", type: "Wallets", colour: "Black", price: "₹1,095", desc: "Genuine leather casual wallet..." },
      { id: "30179", emoji: "⌚", name: "Esprit Chrono Night Watch", brand: "Esprit", type: "Watches", colour: "Black", price: "₹7,995", desc: "Chronograph with stainless steel case..." },
    ],
  },
  {
    id: "movie", name: "Movie Reviews", active: false,
    desc: "IMDB movie reviews with sentiment and metadata",
    tables: [
      { name: "Movies", rows: "2,000", modality: "Text", columns: [{ name: "title", type: "TEXT" }, { name: "genres", type: "TEXT" }, { name: "year", type: "NUM" }] },
      { name: "Reviews", rows: "20,000", modality: "Text", columns: [{ name: "reviewText", type: "TEXT" }, { name: "rating", type: "NUM" }, { name: "movieId", type: "NUM" }] },
    ],
    samples: [],
  },
  {
    id: "wildlife", name: "Wildlife Camera Traps", active: false,
    desc: "Camera-trap images with species labels and geolocation",
    tables: [
      { name: "ImageTable", rows: "4,000", modality: "Image + Text", columns: [{ name: "Image", type: "IMAGE" }, { name: "City", type: "TEXT" }, { name: "StationID", type: "TEXT" }] },
    ],
    samples: [],
  },
];

const TYPE_COLORS = {
  TEXT: "bg-gray-50 border-gray-200 text-gray-600",
  IMAGE: "bg-purple-50 border-purple-200 text-purple-600",
  NUM: "bg-blue-50 border-blue-200 text-blue-600",
};

const fade = (delay: number) => ({
  initial: { opacity: 0, y: 12 } as const,
  animate: { opacity: 1, y: 0 } as const,
  transition: { delay, type: "spring" as const, stiffness: 300, damping: 30 },
});

// Table sample rows for table-click popup
const TABLE_SAMPLES: Record<string, Record<string, string>[]> = {
  StyleDetails: [
    { productDisplayName: "Reebok Verona Supreme 2", brandName: "Reebok", articleType: "Sports Shoes", baseColour: "Black", price: "₹6,999", productImage: "👟" },
    { productDisplayName: "Puma Men Polo Tshirt", brandName: "Puma", articleType: "Tshirts", baseColour: "Black", price: "₹699", productImage: "👕" },
    { productDisplayName: "Arrow Stripes Shirt", brandName: "Arrow", articleType: "Shirts", baseColour: "Grey", price: "₹1,899", productImage: "👔" },
  ],
  Styles: [
    { id: "10102", gender: "Men", masterCategory: "Footwear", subCategory: "Shoes", articleType: "Sports Shoes", baseColour: "Black", productDisplayName: "Reebok Verona Supreme 2" },
    { id: "10579", gender: "Men", masterCategory: "Apparel", subCategory: "Topwear", articleType: "Tshirts", baseColour: "Black", productDisplayName: "Puma Men Polo Tshirt" },
    { id: "59263", gender: "Women", masterCategory: "Accessories", subCategory: "Watches", articleType: "Watches", baseColour: "Silver", productDisplayName: "Titan Women Watch" },
  ],
  ImageMapping: [
    { id: "10102", filename: "10102.jpg", link: "http://assets.myntassets.com/...c6b651c3.jpg" },
    { id: "10579", filename: "10579.jpg", link: "http://assets.myntassets.com/...61893771.jpg" },
    { id: "59263", filename: "59263.jpg", link: "http://assets.myntassets.com/...Titan-Women.jpg" },
  ],
  Movies: [
    { title: "The Dark Knight", genres: "Action, Crime", year: "2008" },
    { title: "Inception", genres: "Sci-Fi, Thriller", year: "2010" },
  ],
  Reviews: [
    { reviewText: "A masterpiece of cinema...", rating: "9", movieId: "1" },
    { reviewText: "Overrated and pretentious...", rating: "3", movieId: "2" },
  ],
  ImageTable: [
    { Image: "🦌", City: "Denver", StationID: "S12" },
    { Image: "🐻", City: "Boulder", StationID: "S7" },
  ],
};

export default function D1Data({ onNext }: { onNext?: () => void }) {
  const [selectedDataset, setSelectedDataset] = useState("ecomm");
  const [selectedProduct, setSelectedProduct] = useState<SampleProduct | null>(null);
  const [selectedTable, setSelectedTable] = useState<TableDef | null>(null);
  const dataset = DATASETS.find(d => d.id === selectedDataset)!;

  return (
    <div className="flex flex-col items-center justify-center h-full px-6">
      <div className="max-w-6xl w-full space-y-4">
        <motion.div className="text-center" {...fade(0)}>
          <h1 className="text-5xl font-bold tracking-tight text-gray-900">Dataset</h1>
        </motion.div>

        {/* Dataset selector */}
        <motion.div className="flex gap-3 justify-center" {...fade(0.05)}>
          {DATASETS.map(ds => (
            <button key={ds.id} onClick={() => { if (ds.active) { setSelectedDataset(ds.id); setSelectedProduct(null); } }}
              className={`px-4 py-2 rounded-xl border text-left transition-all w-52 ${
                selectedDataset === ds.id ? "border-[#0071e3]/50 bg-[#0071e3]/5"
                  : ds.active ? "border-gray-200 hover:border-gray-300" : "border-gray-100 opacity-40 cursor-not-allowed"
              }`}>
              <div className={`text-sm font-semibold ${selectedDataset === ds.id ? "text-[#0071e3]" : "text-gray-800"}`}>{ds.name}</div>
              <div className="text-xs text-gray-500 mt-0.5">{ds.desc}</div>
            </button>
          ))}
        </motion.div>

        <div className="grid grid-cols-2 gap-4">
          {/* Left: Tables */}
          <motion.div {...fade(0.1)} className="rounded-xl border border-gray-200 bg-gray-50/50 p-4 space-y-2">
            <div className="text-sm font-medium text-gray-700">Tables <span className="text-gray-400 font-normal">— click to preview</span></div>
            {dataset.tables.map((table, i) => (
              <button key={i} onClick={() => setSelectedTable(table)}
                className="w-full text-left rounded-lg border border-gray-200 bg-white p-2.5 hover:border-gray-300 hover:shadow-sm transition-all">
                <div className="flex items-center justify-between mb-1">
                  <span className="text-sm font-semibold font-mono text-gray-800">{table.name}</span>
                  <span className="text-xs text-gray-400">{table.rows} rows</span>
                </div>
                <div className="flex flex-wrap gap-1">
                  {table.columns.map((col, j) => (
                    <span key={j} className={`text-xs font-mono px-1.5 py-0.5 rounded border ${TYPE_COLORS[col.type]}`}>{col.name}</span>
                  ))}
                </div>
              </button>
            ))}
          </motion.div>

          {/* Right: Sample products grid */}
          <motion.div {...fade(0.15)} className="rounded-xl border border-gray-200 bg-gray-50/50 p-4">
            <div className="text-sm font-medium text-gray-700 mb-3">Sample Data</div>
            <div className="grid grid-cols-3 gap-2">
              {dataset.samples.map((p, i) => (
                <motion.button key={p.id} onClick={() => setSelectedProduct(selectedProduct?.id === p.id ? null : p)}
                  className={`rounded-lg border p-1.5 text-center transition-all ${
                    selectedProduct?.id === p.id
                      ? "border-[#0071e3]/50 bg-[#0071e3]/5"
                      : "border-gray-200 bg-white hover:border-gray-300 hover:shadow-sm"
                  }`}
                  initial={{ opacity: 0, scale: 0.9 }} animate={{ opacity: 1, scale: 1 }}
                  transition={{ delay: 0.18 + i * 0.02 }}>
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src={`/images/${p.id}.jpg`} alt={p.name} className="w-14 h-14 object-cover rounded mx-auto mb-1" />
                  <div className="text-xs font-medium text-gray-800 truncate">{p.name}</div>
                  <div className="text-[10px] text-gray-500">{p.brand}</div>
                </motion.button>
              ))}
            </div>
          </motion.div>
        </div>

        {/* Product detail popup */}
        <AnimatePresence>
          {selectedProduct && (
            <motion.div
              className="fixed inset-0 z-50 flex items-center justify-center bg-black/20 backdrop-blur-sm"
              initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
              onClick={() => setSelectedProduct(null)}>
              <motion.div
                className="bg-white rounded-2xl border border-gray-200 shadow-xl max-w-2xl w-full mx-6 overflow-hidden"
                initial={{ opacity: 0, scale: 0.95, y: 20 }}
                animate={{ opacity: 1, scale: 1, y: 0 }}
                exit={{ opacity: 0, scale: 0.95, y: 20 }}
                onClick={e => e.stopPropagation()}>
                <div className="px-6 py-4 border-b border-gray-100 flex items-center justify-between">
                  <div className="flex items-center gap-4">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img src={`/images/${selectedProduct.id}.jpg`} alt={selectedProduct.name}
                      className="w-20 h-20 rounded-lg object-cover border border-gray-200" />
                    <div>
                      <div className="text-lg font-semibold text-gray-900">{selectedProduct.name}</div>
                      <div className="text-sm text-gray-500">{selectedProduct.brand} · {selectedProduct.type} · {selectedProduct.colour}</div>
                      <div className="text-sm font-mono text-gray-600">{selectedProduct.price}</div>
                    </div>
                  </div>
                  <button onClick={() => setSelectedProduct(null)} className="text-gray-400 hover:text-gray-600 text-xl">×</button>
                </div>
                <div className="px-6 py-4 space-y-3">
                  {/* StyleDetails row */}
                  <div>
                    <div className="text-xs font-mono text-gray-400 mb-1.5">StyleDetails</div>
                    <table className="w-full text-sm">
                      <tbody>
                        {[
                          ["productDisplayName", selectedProduct.name],
                          ["brandName", selectedProduct.brand],
                          ["articleType", selectedProduct.type],
                          ["baseColour", selectedProduct.colour],
                          ["price", selectedProduct.price],
                        ].map(([key, val]) => (
                          <tr key={key}>
                            <td className="text-gray-400 font-mono text-xs py-0.5 pr-4 whitespace-nowrap">{key}</td>
                            <td className="text-gray-800 py-0.5">{val}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  {/* Description */}
                  <div>
                    <div className="text-xs font-mono text-gray-400 mb-1">productDescriptors</div>
                    <div className="text-sm text-gray-600 bg-gray-50 rounded-lg p-3 border border-gray-100 italic">{selectedProduct.desc}</div>
                  </div>
                  {/* ImageMapping row */}
                  <div>
                    <div className="text-xs font-mono text-gray-400 mb-1">ImageMapping</div>
                    <div className="text-sm font-mono text-gray-600">
                      id: {selectedProduct.id} · filename: {selectedProduct.id}.jpg
                    </div>
                  </div>
                </div>
              </motion.div>
            </motion.div>
          )}
        </AnimatePresence>

        {/* Table preview popup */}
        <AnimatePresence>
          {selectedTable && (
            <motion.div className="fixed inset-0 z-50 flex items-center justify-center bg-black/20 backdrop-blur-sm"
              initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
              onClick={() => setSelectedTable(null)}>
              <motion.div className="bg-white rounded-2xl border border-gray-200 shadow-xl max-w-3xl w-full mx-6 overflow-hidden"
                initial={{ opacity: 0, scale: 0.95, y: 20 }} animate={{ opacity: 1, scale: 1, y: 0 }} exit={{ opacity: 0, scale: 0.95, y: 20 }}
                onClick={e => e.stopPropagation()}>
                <div className="px-6 py-4 border-b border-gray-100 flex items-center justify-between">
                  <div>
                    <span className="text-lg font-semibold font-mono text-gray-900">{selectedTable.name}</span>
                    <span className="text-sm text-gray-400 ml-3">{selectedTable.rows} rows · {selectedTable.modality}</span>
                  </div>
                  <button onClick={() => setSelectedTable(null)} className="text-gray-400 hover:text-gray-600 text-xl">×</button>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-sm">
                    <thead>
                      <tr className="border-b border-gray-100">
                        {selectedTable.columns.map((col, j) => (
                          <th key={j} className="text-left px-4 py-2 font-mono text-xs font-medium text-gray-500">
                            {col.name} <span className={`ml-1 text-[9px] px-1 py-0.5 rounded ${TYPE_COLORS[col.type]}`}>{col.type}</span>
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {(TABLE_SAMPLES[selectedTable.name] || []).map((row, ri) => (
                        <tr key={ri} className="border-b border-gray-50 hover:bg-gray-50/50">
                          {selectedTable.columns.map((col, ci) => (
                            <td key={ci} className="px-4 py-2 text-xs text-gray-700 font-mono max-w-[200px] truncate">{row[col.name] || "—"}</td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <div className="px-6 py-3 border-t border-gray-100 text-xs text-gray-400">
                  Showing {(TABLE_SAMPLES[selectedTable.name] || []).length} of {selectedTable.rows} rows
                </div>
              </motion.div>
            </motion.div>
          )}
        </AnimatePresence>

        <motion.div className="flex justify-center" {...fade(0.2)}>
          <motion.button onClick={onNext}
            className="px-6 py-2.5 rounded-xl bg-[#0071e3] text-white text-sm font-medium hover:bg-[#0077ed] transition-colors"
            whileHover={{ scale: 1.03 }} whileTap={{ scale: 0.97 }}>
            Configure Query →
          </motion.button>
        </motion.div>
      </div>
    </div>
  );
}
