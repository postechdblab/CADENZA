"use client";

import React, { useState } from "react";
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

// E-Commerce kept separate for the "Add Dataset" demo trick
const ECOMM_DATASET: DatasetDef = {
    id: "ecomm", name: "E-Commerce Fashion", active: true,
    desc: "Myntra product catalog — images, descriptions, structured attributes",
    tables: [
      { name: "StyleDetails", rows: "5,000", modality: "Text", columns: [
        { name: "id", type: "NUM" }, { name: "productDisplayName", type: "TEXT" }, { name: "brandName", type: "TEXT" },
        { name: "articleType", type: "TEXT" }, { name: "baseColour", type: "TEXT" }, { name: "price", type: "NUM" }, { name: "productDescriptors", type: "TEXT" },
      ]},
      { name: "ImageMapping", rows: "5,000", modality: "Image", columns: [
        { name: "id", type: "NUM" }, { name: "filename", type: "TEXT" }, { name: "images", type: "IMAGE" },
      ]},
    ],
    samples: [
      { id: "10102", emoji: "👟", name: "Reebok Verona Supreme 2", brand: "Reebok", type: "Sports Shoes", colour: "Black", price: "₹6,999", desc: '<p>The Reebok Verona Supreme 2 is a running shoe with a difference. It is lightweight and well ventilated, with a spectacular design. KineticFit sure-Fit panels accomodate the shift in size and shape of your foot through the foot strike. DMX Ride cushioning for a comfortable, smooth and flexible ride.<br/><br/><strong>Upper:</strong> Breathable mesh, synthetic overlays<br/><strong>Midsole:</strong> DMX Ride foam<br/><strong>Outsole:</strong> Rubber with flex grooves</p>' },
      { id: "10579", emoji: "👕", name: "Puma Men Polo Tshirt", brand: "Puma", type: "Tshirts", colour: "Black", price: "₹699", desc: '<p><strong>Composition:</strong> Black polo neck t-shirt made of 100% cotton, with short sleeves, ribbed and tipped collar with orange fabric tape inseam, buttoned chest placket, printed Leaping cat logo on left chest.<br/><br/><strong>Fitting:</strong> Regular<br/><strong>Wash care:</strong> Machine wash cold, do not bleach, line dry inside out in shade, warm iron only.</p>' },
      { id: "5299", emoji: "🎒", name: "Reebok Unisex Backpack", brand: "Reebok", type: "Backpacks", colour: "Red", price: "₹1,299", desc: '<p>Durable backpack with padded shoulder straps and mesh back panel for ventilation. Main zip compartment with internal organizer, front zip pocket, side mesh pockets for bottles.<br/><br/><strong>Material:</strong> 600D Polyester<br/><strong>Volume:</strong> 22L<br/><strong>Dimensions:</strong> 46 × 30 × 18 cm</p>' },
      { id: "14737", emoji: "👔", name: "Arrow Men Stripes Shirt", brand: "Arrow", type: "Shirts", colour: "Grey", price: "₹1,899", desc: '<p><strong>Composition:</strong> Grey shirt with purple stripes, made of 100% superfine cotton, tipped collar with buttoned front placket, full sleeves with buttoned cuffs, SPI 16 on shoulders, patch pocket on left chest, box pleat at the back.<br/><br/><strong>Fitting:</strong> Slim<br/><strong>Wash care:</strong> Machine wash cold inside out, do not bleach, tumble dry low.</p>' },
      { id: "3312", emoji: "👟", name: "Asics Gel Running Shoe", brand: "Asics", type: "Sports Shoes", colour: "Black", price: "₹3,312", desc: '<p>Running shoe featuring Gel cushioning technology in the rearfoot for shock absorption. Breathable mesh upper with reinforced stitching. Durable AHAR outsole for long-lasting wear.<br/><br/><strong>Upper:</strong> Mesh with synthetic overlays<br/><strong>Midsole:</strong> SpEVA foam + Rearfoot GEL<br/><strong>Outsole:</strong> AHAR rubber</p>' },
      { id: "41825", emoji: "👟", name: "Skechers Yellow Shoes", brand: "Skechers", type: "Sports Shoes", colour: "Yellow", price: "₹4,199", desc: '<p>Lightweight sports shoe with Memory Foam insole for step-in comfort. Flexible mesh and synthetic upper, lace-up closure. Shock-absorbing midsole and flexible traction outsole.<br/><br/><strong>Material:</strong> Mesh/Synthetic<br/><strong>Insole:</strong> Air Cooled Memory Foam<br/><strong>Weight:</strong> 198g</p>' },
      { id: "10689", emoji: "👕", name: "Doodle Boy White Tshirt", brand: "Doodle", type: "Tshirts", colour: "White", price: "₹249", desc: '<p>White round neck t-shirt with graphic print on the front. Made of 100% cotton, short sleeves, ribbed neckline. Regular fit for comfortable everyday wear.<br/><br/><strong>Fabric:</strong> 100% Cotton, 160 GSM<br/><strong>Fit:</strong> Regular<br/><strong>Wash:</strong> Machine wash cold</p>' },
      { id: "12418", emoji: "👛", name: "Reid & Taylor Wallet", brand: "Reid & Taylor", type: "Wallets", colour: "Black", price: "₹1,095", desc: '<p>Genuine leather bi-fold wallet in black. Features multiple card slots (6), two bill compartments, coin pocket with snap closure, and ID window. Stitched edges for durability.<br/><br/><strong>Material:</strong> Genuine leather<br/><strong>Dimensions:</strong> 11 × 9 × 2 cm<br/><strong>Closure:</strong> Bi-fold</p>' },
      { id: "30179", emoji: "⌚", name: "Esprit Chrono Night Watch", brand: "Esprit", type: "Watches", colour: "Black", price: "₹7,995", desc: '<p>Chronograph watch with stainless steel case and black ion-plated finish. Features date display, 24-hour sub-dial, and stopwatch function. Mineral crystal glass, leather strap with buckle closure.<br/><br/><strong>Case:</strong> 42mm stainless steel<br/><strong>Movement:</strong> Quartz chronograph<br/><strong>Water resistance:</strong> 50m</p>' },
    ],
};

const DATASETS: DatasetDef[] = [
  {
    id: "movie", name: "Movie Reviews", active: true,
    desc: "IMDB movie reviews with sentiment and metadata",
    tables: [
      { name: "Movies", rows: "2,000", modality: "Text", columns: [
        { name: "movieId", type: "NUM" }, { name: "title", type: "TEXT" }, { name: "genres", type: "TEXT" },
        { name: "year", type: "NUM" }, { name: "director", type: "TEXT" }, { name: "cast", type: "TEXT" },
      ]},
      { name: "Reviews", rows: "20,000", modality: "Text", columns: [
        { name: "reviewId", type: "NUM" }, { name: "movieId", type: "NUM" }, { name: "reviewText", type: "TEXT" },
        { name: "rating", type: "NUM" }, { name: "author", type: "TEXT" },
      ]},
    ],
    samples: [
      { id: "m1", emoji: "🎬", name: "The Dark Knight", brand: "Action, Crime", type: "Movie", colour: "2008", price: "★ 9.0", desc: "When the menace known as the Joker wreaks havoc on Gotham..." },
      { id: "m2", emoji: "🎬", name: "Inception", brand: "Sci-Fi, Thriller", type: "Movie", colour: "2010", price: "★ 8.8", desc: "A thief who steals corporate secrets through dream-sharing technology..." },
      { id: "m3", emoji: "🎬", name: "Parasite", brand: "Thriller, Drama", type: "Movie", colour: "2019", price: "★ 8.5", desc: "Greed and class discrimination threaten the symbiotic relationship..." },
      { id: "m4", emoji: "🎬", name: "Interstellar", brand: "Sci-Fi, Adventure", type: "Movie", colour: "2014", price: "★ 8.7", desc: "A team of explorers travel through a wormhole in space..." },
      { id: "m5", emoji: "🎬", name: "The Godfather", brand: "Crime, Drama", type: "Movie", colour: "1972", price: "★ 9.2", desc: "The aging patriarch of an organized crime dynasty transfers control..." },
      { id: "m6", emoji: "🎬", name: "Pulp Fiction", brand: "Crime, Drama", type: "Movie", colour: "1994", price: "★ 8.9", desc: "The lives of two mob hitmen, a boxer, and a pair of bandits intertwine..." },
      { id: "m7", emoji: "📝", name: "Great movie!", brand: "Positive", type: "Review", colour: "★ 9", price: "user42", desc: "Absolutely stunning cinematography and storytelling..." },
      { id: "m8", emoji: "📝", name: "Disappointing", brand: "Negative", type: "Review", colour: "★ 3", price: "user87", desc: "The plot was predictable and the acting felt forced..." },
      { id: "m9", emoji: "📝", name: "A masterpiece", brand: "Positive", type: "Review", colour: "★ 10", price: "user15", desc: "One of the best films ever made, every scene is perfect..." },
    ],
  },
  {
    id: "wildlife", name: "Wildlife Camera Traps", active: true,
    desc: "Camera-trap images with species labels and geolocation",
    tables: [
      { name: "ImageTable", rows: "4,000", modality: "Image + Text", columns: [
        { name: "imageId", type: "NUM" }, { name: "Image", type: "IMAGE" }, { name: "City", type: "TEXT" },
        { name: "StationID", type: "TEXT" }, { name: "species", type: "TEXT" }, { name: "timestamp", type: "TEXT" },
      ]},
    ],
    samples: [
      { id: "w1", emoji: "🦌", name: "White-tailed Deer", brand: "Cervidae", type: "Herbivore", colour: "Denver", price: "Stn-12", desc: "Adult female deer, nocturnal capture at forest edge..." },
      { id: "w2", emoji: "🐻", name: "Black Bear", brand: "Ursidae", type: "Omnivore", colour: "Boulder", price: "Stn-7", desc: "Large male bear foraging near creek, daytime..." },
      { id: "w3", emoji: "🦅", name: "Bald Eagle", brand: "Accipitridae", type: "Raptor", colour: "Lakewood", price: "Stn-3", desc: "Adult eagle perched on dead tree near lake..." },
      { id: "w4", emoji: "🐺", name: "Gray Wolf", brand: "Canidae", type: "Carnivore", colour: "Estes Park", price: "Stn-19", desc: "Pack of three wolves crossing meadow at dusk..." },
      { id: "w5", emoji: "🦊", name: "Red Fox", brand: "Canidae", type: "Omnivore", colour: "Fort Collins", price: "Stn-5", desc: "Fox hunting in snow-covered field, early morning..." },
      { id: "w6", emoji: "🦉", name: "Great Horned Owl", brand: "Strigidae", type: "Raptor", colour: "Aurora", price: "Stn-14", desc: "Owl on fence post, infrared night capture..." },
      { id: "w7", emoji: "🐇", name: "Cottontail Rabbit", brand: "Leporidae", type: "Herbivore", colour: "Denver", price: "Stn-12", desc: "Rabbit near burrow entrance, motion triggered..." },
      { id: "w8", emoji: "🦃", name: "Wild Turkey", brand: "Phasianidae", type: "Omnivore", colour: "Boulder", price: "Stn-8", desc: "Flock of six turkeys in open grassland..." },
      { id: "w9", emoji: "🐍", name: "Prairie Rattlesnake", brand: "Viperidae", type: "Carnivore", colour: "Pueblo", price: "Stn-22", desc: "Snake basking on rocky outcrop, midday sun..." },
    ],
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
    { id: "10102", productDisplayName: "Reebok Men Premier Verona Supreme 2 Black Sports Shoes", brandName: "Reebok", articleType: "Sports Shoes", baseColour: "Black", price: "₹6,999", productDescriptors: '<p style="text-align: justify;">The reebok Verona Supreme 2 is a running shoe with a difference. It is lightweight and well ventilated, with a spectacular design. Among other spectacular features are the KineticFit sure-Fit panels that accomodate the shift in size and shape of your foot through the foot strike. Added to this is the plush DMX Ride cushioning that makes it an all the more comfortable, smooth and flexible ride.<br /><br /><strong>Upper</strong><br />Breathable mesh upper for ample ventilation and reduced irritation<br />Synthetic overlays for added shoe structure, durability and style<br />KineticFit sure-fit panels to accomodate the shift in size and shape of the foot through the entire foot strike</p>' },
    { id: "10579", productDisplayName: "Puma Men Black Polo Tshirts", brandName: "Puma", articleType: "Tshirts", baseColour: "Black", price: "₹699", productDescriptors: '<p><strong>Composition</strong><br /> Black polo neck t-shirt made of 100% cotton, with short sleeves, ribbed and tipped collar with orange fabric tape inseam, buttoned chest placket, printed Leaping cap logo on left chest and brand badge on right hem<br /><br /><strong>Fitting</strong><br />Regular<br /><br /><strong>Wash care</strong><br />Machine wash separately in cold water using a mild detergent<br />Do not bleach<br />Line dry inside out in shade<br />Warm iron only<br />Do not iron directly on print/embroidery</p>' },
    { id: "14737", productDisplayName: "Arrow Men Stripes Grey Shirts", brandName: "Arrow", articleType: "Shirts", baseColour: "Grey", price: "₹1,899", productDescriptors: '<p><strong>Composition</strong><br /> Grey shirt with purple stripes, made of 100% superfine cotton, has a tipped collar with a buttoned front placket, full sleeves with buttoned cuffs, SPI 16 on the shoulders, patch pocket on the left chest, box pleat at the back and a tailed hem<br /><br /><strong>Fitting</strong><br />Slim<br /><br /><em>Wash care</em><br />Machine wash separately in cold water in a gentle cycle inside out, using a high quality detergent<br />Do not bleach or wring<br />Tumble dry low<br />Line dry inside out in shade</p>' },
  ],
  ImageMapping: [
    { id: "10102", filename: "10102.jpg", images: "📷 10102.jpg" },
    { id: "10579", filename: "10579.jpg", images: "📷 10579.jpg" },
    { id: "14737", filename: "14737.jpg", images: "📷 14737.jpg" },
  ],
  Movies: [
    { movieId: "1", title: "The Dark Knight", genres: "Action, Crime", year: "2008", director: "Christopher Nolan", cast: "Christian Bale, Heath Ledger" },
    { movieId: "2", title: "Inception", genres: "Sci-Fi, Thriller", year: "2010", director: "Christopher Nolan", cast: "Leonardo DiCaprio" },
    { movieId: "3", title: "Parasite", genres: "Thriller, Drama", year: "2019", director: "Bong Joon-ho", cast: "Song Kang-ho, Choi Woo-shik" },
  ],
  Reviews: [
    { reviewId: "101", movieId: "1", reviewText: "Absolutely stunning. Heath Ledger's performance is legendary.", rating: "9", author: "user42" },
    { reviewId: "102", movieId: "2", reviewText: "Mind-bending plot, incredible visuals. A must-see.", rating: "10", author: "user15" },
    { reviewId: "103", movieId: "1", reviewText: "Overlong and pretentious. Not as deep as people think.", rating: "3", author: "user87" },
  ],
  ImageTable: [
    { imageId: "1", Image: "🦌", City: "Denver", StationID: "Stn-12", species: "White-tailed Deer", timestamp: "2024-03-15 02:34" },
    { imageId: "2", Image: "🐻", City: "Boulder", StationID: "Stn-7", species: "Black Bear", timestamp: "2024-03-15 14:22" },
    { imageId: "3", Image: "🦅", City: "Lakewood", StationID: "Stn-3", species: "Bald Eagle", timestamp: "2024-03-16 09:11" },
  ],
};

// Auto-fill steps for the E-Commerce "demo trick"
const AUTOFILL_STEPS = [
  { field: "name", value: "E-Commerce Fashion" },
  { field: "desc", value: "Myntra product catalog — images, descriptions, structured attributes" },
  { field: "table0_name", value: "StyleDetails" },
  { field: "table0_col0", value: "id", type: "NUM" as const },
  { field: "table0_col1", value: "productDisplayName", type: "TEXT" as const },
  { field: "table0_col2", value: "brandName", type: "TEXT" as const },
  { field: "table0_col3", value: "articleType", type: "TEXT" as const },
  { field: "table0_col4", value: "baseColour", type: "TEXT" as const },
  { field: "table0_col5", value: "price", type: "NUM" as const },
  { field: "table0_col6", value: "productDescriptors", type: "TEXT" as const },
  { field: "table0_csv", value: "styles_details.csv" },
  { field: "table1_add", value: "" },
  { field: "table1_name", value: "ImageMapping" },
  { field: "table1_col0", value: "id", type: "NUM" as const },
  { field: "table1_col1", value: "filename", type: "TEXT" as const },
  { field: "table1_col2", value: "images", type: "IMAGE" as const },
  { field: "table1_csv", value: "image_mapping.csv" },
];

export default function D1Data({ onNext }: { onNext?: () => void }) {
  const [datasets, setDatasets] = useState(DATASETS);
  const [selectedDataset, setSelectedDataset] = useState("movie");
  const [selectedProduct, setSelectedProduct] = useState<SampleProduct | null>(null);
  const [selectedTable, setSelectedTable] = useState<TableDef | null>(null);
  const [showCreate, setShowCreate] = useState(false);
  const [creating, setCreating] = useState(false);
  const [autoFillIdx, setAutoFillIdx] = useState(-1);
  const [newName, setNewName] = useState("");
  const [newDesc, setNewDesc] = useState("");
  const [newTables, setNewTables] = useState<{ name: string; columns: ColumnDef[]; csvFile: string | null; rowCount: number }[]>([
    { name: "", columns: [{ name: "", type: "TEXT" }], csvFile: null, rowCount: 0 },
  ]);
  const dataset = datasets.find(d => d.id === selectedDataset) || DATASETS[0];

  // Auto-fill animation
  React.useEffect(() => {
    if (!showCreate || autoFillIdx < 0 || autoFillIdx >= AUTOFILL_STEPS.length) return;
    const step = AUTOFILL_STEPS[autoFillIdx];
    const timer = setTimeout(() => {
      if (step.field === "name") setNewName(step.value);
      else if (step.field === "desc") setNewDesc(step.value);
      else if (step.field === "table1_add") {
        setNewTables(prev => [...prev, { name: "", columns: [{ name: "", type: "TEXT" }], csvFile: null, rowCount: 0 }]);
      }
      else if (step.field.includes("_name")) {
        const ti = parseInt(step.field.split("_")[0].replace("table", ""));
        setNewTables(prev => { const u = [...prev]; u[ti].name = step.value; return u; });
      }
      else if (step.field.includes("_col")) {
        const ti = parseInt(step.field.split("_")[0].replace("table", ""));
        const ci = parseInt(step.field.split("_col")[1]);
        setNewTables(prev => {
          const u = [...prev];
          while (u[ti].columns.length <= ci) u[ti].columns.push({ name: "", type: "TEXT" });
          u[ti].columns[ci] = { name: step.value, type: step.type || "TEXT" };
          return u;
        });
      }
      else if (step.field.includes("_csv")) {
        const ti = parseInt(step.field.split("_")[0].replace("table", ""));
        setNewTables(prev => { const u = [...prev]; u[ti].csvFile = step.value; u[ti].rowCount = ti === 0 ? 5000 : 5000; return u; });
      }
      setAutoFillIdx(prev => prev + 1);
    }, 120);
    return () => clearTimeout(timer);
  }, [showCreate, autoFillIdx]);

  const handleOpenCreate = () => {
    setShowCreate(true);
    setNewName(""); setNewDesc("");
    setNewTables([{ name: "", columns: [{ name: "", type: "TEXT" }], csvFile: null, rowCount: 0 }]);
    // Start auto-fill after a short delay
    setTimeout(() => setAutoFillIdx(0), 500);
  };

  const handleCreate = () => {
    setCreating(true);
    setTimeout(() => {
      // Inject the real E-Commerce dataset
      setDatasets(prev => [ECOMM_DATASET, ...prev]);
      setSelectedDataset("ecomm");
      setShowCreate(false);
      setCreating(false);
      setAutoFillIdx(-1);
    }, 1500);
  };

  return (
    <div className="flex flex-col items-center justify-center h-full px-6">
      <div className="max-w-7xl w-full space-y-4">
        <motion.div {...fade(0)}>
          <h1 className="text-4xl font-bold tracking-tight text-gray-900 text-center">Dataset</h1>
        </motion.div>

        {/* Dataset selector */}
        <motion.div className="flex gap-3 justify-center flex-wrap" {...fade(0.05)}>
          {datasets.map(ds => (
            <button key={ds.id} onClick={() => { if (ds.active) { setSelectedDataset(ds.id); setSelectedProduct(null); } }}
              className={`px-4 py-2 rounded-xl border text-left transition-all w-48 ${
                selectedDataset === ds.id ? "border-[#0071e3]/50 bg-[#0071e3]/5"
                  : ds.active ? "border-gray-200 hover:border-gray-300" : "border-gray-100 opacity-40 cursor-not-allowed"
              }`}>
              <div className={`text-sm font-semibold ${selectedDataset === ds.id ? "text-[#0071e3]" : "text-gray-800"}`}>{ds.name}</div>
              <div className="text-xs text-gray-500 mt-0.5">{ds.desc}</div>
            </button>
          ))}
          <button onClick={handleOpenCreate}
            className="w-48 rounded-xl border-2 border-dashed border-gray-300 flex flex-col items-center justify-center gap-1 hover:border-gray-400 hover:bg-gray-50 transition-all">
            <span className="text-xl text-gray-400">+</span>
            <span className="text-xs text-gray-400">Add Dataset</span>
          </button>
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
                  {selectedDataset === "ecomm" ? (
                    // eslint-disable-next-line @next/next/no-img-element
                    <img src={`/images/${p.id}.jpg`} alt={p.name} className="w-14 h-14 object-cover rounded mx-auto mb-1" />
                  ) : (
                    <div className="w-14 h-14 flex items-center justify-center text-2xl mx-auto mb-1">{p.emoji}</div>
                  )}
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
                    {selectedDataset === "ecomm" ? (
                      // eslint-disable-next-line @next/next/no-img-element
                      <img src={`/images/${selectedProduct.id}.jpg`} alt={selectedProduct.name}
                        className="w-20 h-20 rounded-lg object-cover border border-gray-200" />
                    ) : (
                      <div className="w-20 h-20 rounded-lg border border-gray-200 bg-gray-50 flex items-center justify-center text-4xl">{selectedProduct.emoji}</div>
                    )}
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
                    <div className="text-xs font-mono text-gray-600 bg-gray-50 rounded-lg p-3 border border-gray-100 max-h-40 overflow-y-auto whitespace-pre-wrap break-all">{selectedProduct.desc}</div>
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

        {/* Create Dataset modal */}
        <AnimatePresence>
          {showCreate && (
            <motion.div className="fixed inset-0 z-50 flex items-center justify-center bg-black/20 backdrop-blur-sm"
              initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
              onClick={() => setShowCreate(false)}>
              <motion.div className="bg-white rounded-2xl border border-gray-200 shadow-xl max-w-2xl w-full mx-6 max-h-[80vh] overflow-y-auto"
                initial={{ opacity: 0, scale: 0.95, y: 20 }} animate={{ opacity: 1, scale: 1, y: 0 }} exit={{ opacity: 0, scale: 0.95, y: 20 }}
                onClick={e => e.stopPropagation()}>
                <div className="px-6 py-4 border-b border-gray-100 flex items-center justify-between">
                  <div className="text-lg font-semibold text-gray-900">Create Dataset</div>
                  <button onClick={() => setShowCreate(false)} className="text-gray-400 hover:text-gray-600 text-xl">×</button>
                </div>

                <div className="px-6 py-4 space-y-4">
                  {/* Dataset name + description */}
                  <div className="grid grid-cols-2 gap-3">
                    <div>
                      <label className="text-xs text-gray-500 block mb-1">Dataset Name</label>
                      <input type="text" value={newName} onChange={e => setNewName(e.target.value)}
                        className="w-full px-3 py-1.5 rounded-lg border border-gray-200 text-sm outline-none focus:border-[#0071e3]/50"
                        placeholder="My Dataset" />
                    </div>
                    <div>
                      <label className="text-xs text-gray-500 block mb-1">Description</label>
                      <input type="text" value={newDesc} onChange={e => setNewDesc(e.target.value)}
                        className="w-full px-3 py-1.5 rounded-lg border border-gray-200 text-sm outline-none focus:border-[#0071e3]/50"
                        placeholder="Product reviews with images..." />
                    </div>
                  </div>

                  {/* Tables */}
                  <div>
                    <div className="flex items-center justify-between mb-2">
                      <label className="text-xs text-gray-500">Tables</label>
                      <button onClick={() => setNewTables(prev => [...prev, { name: "", columns: [{ name: "", type: "TEXT" }], csvFile: null, rowCount: 0 }])}
                        className="text-xs text-[#0071e3] hover:underline">+ Add Table</button>
                    </div>
                    {newTables.map((table, ti) => (
                      <div key={ti} className="rounded-lg border border-gray-200 p-3 mb-2 space-y-2">
                        <div className="flex items-center gap-2">
                          <input type="text" value={table.name} onChange={e => {
                            const updated = [...newTables]; updated[ti].name = e.target.value; setNewTables(updated);
                          }}
                            className="flex-1 px-2 py-1 rounded border border-gray-200 text-sm font-mono outline-none focus:border-[#0071e3]/50"
                            placeholder="table_name" />
                          {newTables.length > 1 && (
                            <button onClick={() => setNewTables(prev => prev.filter((_, i) => i !== ti))}
                              className="text-gray-400 hover:text-red-400 text-sm">×</button>
                          )}
                        </div>

                        {/* Columns */}
                        <div className="space-y-1">
                          {table.columns.map((col, ci) => (
                            <div key={ci} className="flex items-center gap-2">
                              <input type="text" value={col.name} onChange={e => {
                                const updated = [...newTables];
                                updated[ti].columns[ci].name = e.target.value;
                                setNewTables(updated);
                              }}
                                className="flex-1 px-2 py-1 rounded border border-gray-200 text-xs font-mono outline-none focus:border-[#0071e3]/50"
                                placeholder="column_name" />
                              <select value={col.type} onChange={e => {
                                const updated = [...newTables];
                                updated[ti].columns[ci].type = e.target.value as "TEXT" | "IMAGE" | "NUM";
                                setNewTables(updated);
                              }}
                                className="px-2 py-1 rounded border border-gray-200 text-xs outline-none bg-white">
                                <option value="TEXT">TEXT</option>
                                <option value="NUM">NUM</option>
                                <option value="IMAGE">IMAGE</option>
                              </select>
                              {table.columns.length > 1 && (
                                <button onClick={() => {
                                  const updated = [...newTables];
                                  updated[ti].columns = updated[ti].columns.filter((_, i) => i !== ci);
                                  setNewTables(updated);
                                }} className="text-gray-300 hover:text-red-400 text-xs">×</button>
                              )}
                            </div>
                          ))}
                          <button onClick={() => {
                            const updated = [...newTables];
                            updated[ti].columns.push({ name: "", type: "TEXT" });
                            setNewTables(updated);
                          }} className="text-xs text-gray-400 hover:text-gray-600">+ Add Column</button>
                        </div>

                        {/* CSV upload */}
                        <div className="flex items-center gap-2 pt-1 border-t border-gray-100">
                          <label className="text-xs text-gray-400 cursor-pointer hover:text-[#0071e3] flex items-center gap-1">
                            <span>📄</span>
                            <span>{table.csvFile || "Upload CSV (optional)"}</span>
                            <input type="file" accept=".csv" className="hidden" onChange={e => {
                              const file = e.target.files?.[0];
                              if (file) {
                                const updated = [...newTables];
                                updated[ti].csvFile = file.name;
                                updated[ti].rowCount = Math.floor(Math.random() * 5000) + 500;
                                setNewTables(updated);
                              }
                            }} />
                          </label>
                          {table.csvFile && <span className="text-xs text-emerald-500">✓ {table.rowCount} rows</span>}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Footer */}
                <div className="px-6 py-3 border-t border-gray-100 flex justify-end gap-2">
                  <button onClick={() => setShowCreate(false)}
                    className="px-4 py-1.5 rounded-lg border border-gray-200 text-sm text-gray-600 hover:text-gray-800">
                    Cancel
                  </button>
                  <button onClick={handleCreate} disabled={creating || !newName.trim()}
                    className="px-4 py-1.5 rounded-lg bg-[#0071e3] text-white text-sm font-medium hover:bg-[#0077ed] disabled:opacity-50">
                    {creating ? (
                      <span className="flex items-center gap-2">
                        <span className="w-3 h-3 rounded-full border-2 border-white/30 border-t-white animate-spin" />
                        Loading data...
                      </span>
                    ) : "Create Dataset"}
                  </button>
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
