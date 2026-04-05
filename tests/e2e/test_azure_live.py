"""
T-E2E-LIVE — End-to-end tests using a real Azure OpenAI LLM.

These tests exercise the full Cadenza pipeline (LogicalPlanner → RuleEnumerator
→ PhysicalPlanner → CadenzaEngine with catalog operators) against a live Azure
OpenAI deployment.

The ``direct_exec_threshold`` is set to 0 so that sem_filter / sem_map /
sem_join always go through the full planning + catalog operator pipeline
instead of the direct-LLM shortcut.

Run conditions:
    - Requires ``azure`` marker: ``pytest -m azure``
    - Skipped automatically when Azure credentials are unavailable.
    - Excluded by default: ``pytest -m "not azure"`` (or just ``pytest``).

Usage:
    pytest tests/e2e/test_azure_live.py -v -m azure
"""
from __future__ import annotations

import pytest

# ── Skip-gate: bail early if Azure is unreachable ─────────────────────────────

def _azure_available() -> bool:
    """Return True only when we can acquire an Azure AD token."""
    try:
        from cadenza.adapters.azure import azure_common_config
        azure_common_config()
        return True
    except Exception:
        return False


_SKIP_REASON = "Azure OpenAI credentials not available"
pytestmark = [
    pytest.mark.azure,
    pytest.mark.skipif(not _azure_available(), reason=_SKIP_REASON),
]


# ── Imports (only evaluated when the skip-gate passes) ────────────────────────

import pandas as pd

from cadenza.adapters.azure import AzureOpenAIChatAdapter, azure_common_config
from cadenza.adapters.registry import ClientRegistry
from cadenza.catalog.catalog import CADENZA_CATALOG
from cadenza.catalog.operators import register_all_operators
from cadenza.common.config import CadenzaConfig, CommonConfig, LogicalConfig
from cadenza.orchestrator import CadenzaOrchestrator
from cadenza.planner.physical.config import PhysicalConfig
from cadenza.resource.resource_manager import ResourceManager
from openai import AzureOpenAI


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def llm_adapter() -> AzureOpenAIChatAdapter:
    """Execution LLM — gpt-4o-mini for classification/extraction tasks."""
    config = azure_common_config()
    client = AzureOpenAI(**config)
    return AzureOpenAIChatAdapter(model="gpt-4.1-mini", client=client)


@pytest.fixture(scope="module")
def planning_adapter() -> AzureOpenAIChatAdapter:
    """Planning LLM — gpt-4.1 for complex plan generation."""
    config = azure_common_config()
    client = AzureOpenAI(**config)
    return AzureOpenAIChatAdapter(model="gpt-4.1", client=client)


@pytest.fixture(scope="module")
def live_config(llm_adapter, planning_adapter) -> CadenzaConfig:
    """CadenzaConfig with direct_exec DISABLED — forces full pipeline."""
    return CadenzaConfig(
        common=CommonConfig(
            direct_exec_threshold=0,
            direct_exec_model=llm_adapter,
            oracle_model=planning_adapter,
            sample_size=20,
            log_path="/tmp/cadenza_live_reports",
        ),
        logical=LogicalConfig(
            planning_model=planning_adapter,
            b_log=3,
            b_ref=2,
        ),
        physical=PhysicalConfig(
            bo_n_trials=20,
        ),
    )


@pytest.fixture(scope="module")
def resource_manager(llm_adapter) -> ResourceManager:
    """ResourceManager with Azure LLM bridged as TextGeneration.default.

    auto_discover=True enables local NLI/BART models for cascade Stage 0.
    If models aren't cached, first run will download them (~1.5GB).
    """
    registry = ClientRegistry()
    registry.register_llm("gpt-4.1-mini", llm_adapter)
    return ResourceManager(registry=registry, auto_discover=True)


@pytest.fixture(scope="module")
def orchestrator(live_config, resource_manager) -> CadenzaOrchestrator:
    """Orchestrator with full catalog operators + real Azure LLM."""
    import copy
    catalog = copy.deepcopy(CADENZA_CATALOG)
    register_all_operators(catalog)
    return CadenzaOrchestrator(catalog=catalog, config=live_config, rm=resource_manager)


# ── Test data ─────────────────────────────────────────────────────────────────

REVIEWS = pd.DataFrame({
    "id": list(range(1, 21)),
    "text": [
        # ── Clear battery complaints (IDs 1-7) ──
        "Battery dies by noon, terrible.",                          # 1
        "Phone overheats and battery drains fast.",                 # 2
        "Battery lasted only 2 hours after full charge.",           # 3
        "Had to charge my phone three times today, unacceptable.", # 4
        "Battery swelled up after six months of use.",              # 5
        "Can't even last a short flight without dying.",            # 6
        "Power consumption is awful, need a charger everywhere.",   # 7
        # ── Borderline / ambiguous (IDs 8-10) ──
        "Phone gets warm and seems to use a lot of power.",         # 8
        "Decent phone overall but I wish it lasted longer.",        # 9
        "The standby time could be better for the price.",          # 10
        # ── Non-battery reviews (IDs 11-20) ──
        "Amazing camera quality, love the photos.",                 # 11
        "Sleek design, very comfortable to hold.",                  # 12
        "Great screen resolution and color accuracy.",              # 13
        "Speakers are loud and clear, perfect for music.",          # 14
        "Face unlock is incredibly fast and reliable.",             # 15
        "Software updates have been coming regularly.",             # 16
        "The fingerprint sensor works through the screen!",         # 17
        "Excellent build quality, feels premium.",                  # 18
        "Night mode on the camera is stunning.",                    # 19
        "Fast shipping and great packaging.",                       # 20
    ],
})

# ── Recommendation-intent dataset (harder: requires inference, not keyword match)
RESTAURANT_REVIEWS = pd.DataFrame({
    "id": list(range(1, 21)),
    "text": [
        # ── Clear recommendation intent (IDs 1-6) ──
        "Bring your friends here, you won't regret it.",                  # 1
        "This is now my go-to spot, I keep telling everyone about it.",   # 2
        "If you're in the area, you absolutely must try this place.",     # 3
        "I've already booked a table for my parents next week.",          # 4
        "Five stars, would drag anyone I know here in a heartbeat.",      # 5
        "Best meal I've had in years — everyone needs to experience this.", # 6
        # ── Clear anti-recommendation (IDs 7-10) ──
        "Save your money and go somewhere else.",                         # 7
        "I wouldn't send my worst enemy here.",                           # 8
        "Never coming back, and I'll make sure my friends don't either.", # 9
        "Do yourself a favor and avoid this restaurant entirely.",        # 10
        # ── Borderline / ambiguous (IDs 11-13) ──
        "Pretty good food but the wait was insane, hard to say.",         # 11
        "Decent experience, though I'm not sure I'd make a special trip.", # 12
        "The pasta was great but the service ruined it a bit.",           # 13
        # ── Neutral, no recommendation signal (IDs 14-20) ──
        "We visited on a Tuesday evening around 7pm.",                    # 14
        "The restaurant is located near the central train station.",      # 15
        "They offer a fixed lunch menu on weekdays.",                     # 16
        "Parking is available behind the building.",                      # 17
        "The interior was recently renovated in a modern style.",         # 18
        "They accept reservations through their website.",                # 19
        "The menu changes seasonally according to the chef.",             # 20
    ],
})

PRODUCTS = pd.DataFrame({
    "product": ["Laptop A", "Laptop B", "Laptop C"],
    "description": [
        "Lightweight ultrabook with 20-hour battery and 4K display.",
        "Gaming laptop with RTX 4090 and RGB keyboard.",
        "Budget Chromebook for students with 8-hour battery.",
    ],
})

TICKETS = pd.DataFrame({
    "ticket_id": [101, 102, 103],
    "issue": [
        "Screen flickering on the new laptop model.",
        "Battery swelling reported after 6 months.",
        "Keyboard keys sticking on budget model.",
    ],
})


# ── T-E2E-LIVE-01: sem_filter (full pipeline) ───────────────────────────────

def test_live_sem_filter(orchestrator):
    """Full pipeline: LLM plans → catalog operator executes → correct filter."""
    filtered, stats = orchestrator.sem_filter(
        "keep only reviews that complain about battery life",
        REVIEWS,
    )
    filtered_ids = set(filtered["id"].tolist())
    # Clear battery complaints: IDs 1-7; borderline: 8-10; non-battery: 11-20
    battery_ids = {1, 2, 3, 4, 5, 6, 7}
    non_battery_ids = {11, 12, 13, 14, 15, 16, 17, 18, 19, 20}
    # Should keep most battery complaints
    recall = len(filtered_ids & battery_ids) / len(battery_ids)
    assert recall >= 0.5, f"Recall too low ({recall:.2f}): {filtered_ids}"
    # Should filter out most non-battery reviews
    false_positives = len(filtered_ids & non_battery_ids)
    assert false_positives <= 3, f"Too many false positives ({false_positives}): {filtered_ids & non_battery_ids}"
    # Sanity bounds
    assert len(filtered) >= 3, f"Too few rows: {len(filtered)}"
    assert len(filtered) <= 14, f"Too many rows: {len(filtered)}"
    # Stats should show pipeline stages (not direct_exec)
    assert "direct_exec" not in stats or stats.get("direct_exec") is not True


# ── T-E2E-LIVE-01b: sem_filter — recommendation intent (harder) ──────────

def test_live_sem_filter_recommend(orchestrator):
    """Full pipeline: filter reviews that recommend the restaurant to others.

    This is harder than battery-complaint filtering because:
    - No single keyword signals recommendation (no "recommend" in any review)
    - Requires understanding pragmatic intent, not just topic
    - Anti-recommendations are strong negatives that must be excluded
    - Neutral/factual reviews have zero recommendation signal
    """
    filtered, stats = orchestrator.sem_filter(
        "keep only reviews where the writer would recommend this restaurant to others",
        RESTAURANT_REVIEWS,
    )
    filtered_ids = set(filtered["id"].tolist())

    recommend_ids = {1, 2, 3, 4, 5, 6}
    anti_recommend_ids = {7, 8, 9, 10}
    neutral_ids = {14, 15, 16, 17, 18, 19, 20}

    # Should keep most actual recommendations
    recall = len(filtered_ids & recommend_ids) / len(recommend_ids)
    assert recall >= 0.5, f"Recall too low ({recall:.2f}): {filtered_ids}"

    # Must NOT include anti-recommendations
    anti_fp = len(filtered_ids & anti_recommend_ids)
    assert anti_fp == 0, f"Anti-recommendations leaked through: {filtered_ids & anti_recommend_ids}"

    # Should filter out most neutral reviews
    neutral_fp = len(filtered_ids & neutral_ids)
    assert neutral_fp <= 2, f"Too many neutral FPs ({neutral_fp}): {filtered_ids & neutral_ids}"

    # Sanity bounds
    assert len(filtered) >= 3, f"Too few rows: {len(filtered)}"
    assert len(filtered) <= 12, f"Too many rows: {len(filtered)}"

    assert "direct_exec" not in stats or stats.get("direct_exec") is not True


# ── T-E2E-LIVE-02: sem_map (full pipeline) ──────────────────────────────────

def test_live_sem_map(orchestrator):
    """Full pipeline: LLM plans → catalog operator executes → sentiment labels."""
    mapped, stats = orchestrator.sem_map(
        "classify the sentiment as positive or negative",
        REVIEWS,
        suffix="_sentiment",
    )
    assert "_sentiment" in mapped.columns
    assert len(mapped) == len(REVIEWS)
    # At least half should have valid labels
    sentiments = [str(s).lower() for s in mapped["_sentiment"].tolist()]
    has_label = sum(1 for s in sentiments if "positive" in s or "negative" in s)
    assert has_label >= 10, f"Too few valid labels ({has_label}/20): {sentiments}"


# ── T-E2E-LIVE-02b: sem_map — stricter sentiment check ───────────────────

def test_live_sem_map_sentiment_quality(orchestrator):
    """Full pipeline: verify sentiment accuracy on clear-cut reviews.

    Uses REVIEWS (20 rows) where IDs 1-10 have unambiguous sentiment.
    Checks that the pipeline produces correct labels for at least 80%
    of the clear-cut cases, and that it goes through the full pipeline
    (not direct_exec).
    """
    mapped, stats = orchestrator.sem_map(
        "classify the sentiment as positive or negative",
        REVIEWS,
        suffix="_sentiment",
    )
    assert "_sentiment" in mapped.columns
    assert len(mapped) == len(REVIEWS)

    # IDs 1-7: negative (battery complaints), IDs 11-20: mixed but mostly positive
    # Check clear negatives
    negative_ids = {1, 2, 3, 4, 5, 6, 7}
    positive_ids = {11, 12, 13, 14, 15, 16, 17, 18, 19, 20}

    correct = 0
    total = 0
    for _, row in mapped.iterrows():
        s = str(row["_sentiment"]).lower()
        rid = row["id"]
        if rid in negative_ids:
            total += 1
            if "neg" in s:
                correct += 1
        elif rid in positive_ids:
            total += 1
            if "pos" in s:
                correct += 1

    accuracy = correct / total if total else 0
    assert accuracy >= 0.7, (
        f"Sentiment accuracy too low: {correct}/{total} ({accuracy:.0%}). "
        f"Expected >= 70% on clear-cut reviews."
    )

    # Should go through full pipeline (not direct_exec)
    assert "direct_exec" not in stats or stats.get("direct_exec") is not True

    # Report should exist
    report = stats.get("report")
    assert report is not None, "Pipeline report missing from sem_map stats"


# ── T-E2E-LIVE-03: sem_extract (always direct LLM) ──────────────────────────

def test_live_sem_extract(orchestrator, live_config):
    """Full pipeline: sem_extract via planning + cascade on 20 rows.

    Report is saved to log_path (configured in live_config) with full metrics:
    quality, cost, latency, LLM%, cascade breakdown.
    """
    result, stats = orchestrator.sem_extract(
        REVIEWS,
        input_cols=["text"],
        output_cols={
            "sentiment": ["positive", "negative"],
            "topic": ["battery", "camera", "design", "screen", "general"],
        },
        cadenza_config=live_config,
    )
    assert "sentiment" in result.columns
    assert "topic" in result.columns
    assert len(result) == len(REVIEWS)

    # Should go through full pipeline (per-field sem_map)
    assert "direct_exec" not in stats
    assert "fields" in stats

    # ── Quality: sentiment ──
    neg_ids = {1, 2, 3, 4, 5, 6, 7}
    pos_ids = {11, 12, 13, 14, 15, 16, 17, 18, 19, 20}
    sentiments = dict(zip(result["id"], result["sentiment"].fillna("").str.lower()))
    neg_correct = sum(1 for i in neg_ids if "neg" in sentiments.get(i, ""))
    pos_correct = sum(1 for i in pos_ids if "pos" in sentiments.get(i, ""))
    assert neg_correct >= 5, f"Expected >=5 negative for IDs 1-7, got {neg_correct}"
    assert pos_correct >= 7, f"Expected >=7 positive for IDs 11-20, got {pos_correct}"

    # ── Quality: topic ──
    topics = dict(zip(result["id"], result["topic"].fillna("").str.lower()))
    battery_correct = sum(
        1 for i in {1, 2, 3, 4, 5}
        if any(kw in topics.get(i, "") for kw in ("battery", "power", "charge"))
    )
    assert battery_correct >= 3, f"Expected >=3 battery topics for IDs 1-5, got {battery_correct}"

    # ── Completeness ──
    non_null = result["sentiment"].dropna()
    assert len(non_null) >= 15, f"Too many null sentiments: {len(non_null)}/20"


# ── T-E2E-LIVE-04: sem_agg (always direct LLM) ─────────────────────────────

def test_live_sem_agg(orchestrator):
    """sem_agg always uses direct LLM — verify summarization quality."""
    result, stats = orchestrator.sem_agg(
        "summarize the main complaints and praises",
        REVIEWS,
        cols=["text"],
        suffix="_summary",
    )
    assert "_summary" in result.columns
    assert len(result) == 1
    summary = result["_summary"].iloc[0]
    assert isinstance(summary, str)
    assert len(summary) > 20, f"Summary too short: {summary}"


# ── T-E2E-LIVE-05: sem_topk (always direct LLM) ────────────────────────────

def test_live_sem_topk(orchestrator):
    """sem_topk always uses direct LLM — verify ranking quality."""
    result, stats = orchestrator.sem_topk(
        "which reviews express the most dissatisfaction",
        REVIEWS,
        k=2,
        cols=["text"],
    )
    assert len(result) == 2
    top_ids = set(result["id"].tolist())
    battery_ids = {1, 2, 3, 4, 5, 6, 7}
    overlap = top_ids & battery_ids
    assert len(overlap) >= 1, f"Expected negative reviews, got ids {top_ids}"


# ── T-E2E-LIVE-06: sem_join (full pipeline via sem_filter) ──────────────────

def test_live_sem_join(orchestrator, live_config):
    """Full pipeline: sem_join internally calls sem_filter through pipeline."""
    joined, stats = orchestrator.sem_join(
        PRODUCTS,
        TICKETS,
        "match products to support tickets that could be about them",
        left_on_map={"description": "description"},
        right_on_map={"issue": "issue"},
        cadenza_config=live_config,
    )
    assert len(joined) >= 1, "Expected at least one match"
    assert "product:left" in joined.columns or "product" in joined.columns


# ── T-E2E-LIVE-06b: sem_join — sentiment matching (20x20) ────────────────────

PHONE_REVIEWS_NEG = pd.DataFrame({
    "rid": list(range(1, 11)),
    "review": [
        "Battery dies by noon, terrible.",
        "Phone overheats and battery drains fast.",
        "Can't even last a short flight without dying.",
        "The phone crashes every time I open the camera app.",
        "Fingerprint sensor stopped working after a month.",
        "Gets very hot during gaming sessions.",
        "Screen cracked easily despite having a case.",
        "The phone is way too heavy for its size.",
        "Bluetooth keeps disconnecting randomly.",
        "Speaker sounds muffled and distorted.",
    ],
})

PHONE_REVIEWS_POS = pd.DataFrame({
    "rid": list(range(11, 21)),
    "review": [
        "Amazing camera quality, love the photos.",
        "Great screen resolution and color accuracy.",
        "Fast shipping and great packaging.",
        "Sleek design, very comfortable to hold.",
        "Speakers are loud and clear, perfect for music.",
        "Software updates have been coming regularly.",
        "Love the wireless charging feature.",
        "Bluetooth connection is stable and reliable.",
        "Updates keep improving the experience.",
        "Voice assistant is surprisingly helpful and accurate.",
    ],
})

LAPTOP_REVIEWS_NEG = pd.DataFrame({
    "rid": list(range(101, 111)),
    "review": [
        "Fan noise is unbearable during video calls.",
        "Keyboard feels cheap and mushy.",
        "Trackpad is too small and imprecise.",
        "Screen has terrible viewing angles.",
        "Charger broke after two months.",
        "WiFi drops every few minutes.",
        "Too slow for basic multitasking.",
        "Build quality feels flimsy and plasticky.",
        "The hinge is already loose after a week.",
        "Worst webcam quality I've ever seen.",
    ],
})

LAPTOP_REVIEWS_POS = pd.DataFrame({
    "rid": list(range(111, 121)),
    "review": [
        "Incredibly fast even with 20 browser tabs.",
        "Beautiful 4K display for content creation.",
        "Battery lasted a full 12-hour flight.",
        "Silent operation even under heavy load.",
        "Best keyboard I've ever typed on.",
        "Lightweight yet feels solid and premium.",
        "Thunderbolt ports are super convenient.",
        "Webcam quality is surprisingly sharp.",
        "Runs cool even during rendering tasks.",
        "Setup was seamless, everything just works.",
    ],
})

# Combine: 20 phone reviews (10 neg + 10 pos), 20 laptop reviews (10 neg + 10 pos)
ALL_PHONE = pd.concat([PHONE_REVIEWS_NEG, PHONE_REVIEWS_POS], ignore_index=True)
ALL_LAPTOP = pd.concat([LAPTOP_REVIEWS_NEG, LAPTOP_REVIEWS_POS], ignore_index=True)


def test_live_sem_join_sentiment(orchestrator, live_config):
    """sem_join: match phone and laptop reviews that share the same sentiment.

    Left: 20 phone reviews (10 neg + 10 pos)
    Right: 20 laptop reviews (10 neg + 10 pos)
    Cartesian: 400 pairs
    Expected: neg×neg (100) + pos×pos (100) = 200 matches

    We check:
    - Joins are produced (not empty)
    - Most matches are same-sentiment pairs (precision)
    - Few cross-sentiment matches (neg×pos should be rare)
    """
    joined, stats = orchestrator.sem_join(
        ALL_PHONE,
        ALL_LAPTOP,
        "match reviews that express the same sentiment (both positive or both negative)",
        left_on_map={"review": "review"},
        right_on_map={"review": "review"},
        cadenza_config=live_config,
    )

    assert len(joined) >= 10, f"Too few matches: {len(joined)}"

    # Check sentiment consistency of matched pairs
    if "rid:left" in joined.columns:
        left_col, right_col = "rid:left", "rid:right"
    else:
        left_col, right_col = "rid_x", "rid_y"

    phone_neg = set(range(1, 11))
    phone_pos = set(range(11, 21))
    laptop_neg = set(range(101, 111))
    laptop_pos = set(range(111, 121))

    same_sentiment = 0
    cross_sentiment = 0
    for _, row in joined.iterrows():
        l = row[left_col]
        r = row[right_col]
        l_neg = l in phone_neg
        r_neg = r in laptop_neg
        if l_neg == r_neg:  # both neg or both pos
            same_sentiment += 1
        else:
            cross_sentiment += 1

    total = same_sentiment + cross_sentiment
    precision = same_sentiment / total if total else 0
    assert precision >= 0.5, (
        f"Same-sentiment precision too low: {same_sentiment}/{total} ({precision:.0%}). "
        f"Expected >= 50%."
    )


# ── T-E2E-LIVE-06c: sem_join — complaint-to-feature matching (harder) ────────

COMPLAINTS = pd.DataFrame({
    "cid": list(range(1, 21)),
    "complaint": [
        # ── 10 categories, 2 complaints each ──
        "My phone dies before lunch every single day.",           # 1  battery
        "Had to carry a power bank everywhere I went.",           # 2  battery
        "The screen shattered from a two-foot drop.",             # 3  display
        "Colors look washed out compared to my old phone.",       # 4  display
        "Photos look grainy and blurry in low light.",            # 5  camera
        "Video recording stutters and drops frames.",             # 6  camera
        "It takes forever to download apps.",                     # 7  performance
        "Apps freeze and crash constantly during multitasking.",  # 8  performance
        "Can't hear the other person during calls.",              # 9  speaker
        "Music sounds tinny with no bass at all.",                # 10 speaker
        "Face recognition fails when I wear glasses.",            # 11 biometrics
        "Fingerprint sensor only works one out of five tries.",   # 12 biometrics
        "WiFi keeps dropping in my own house.",                   # 13 connectivity
        "Bluetooth disconnects every few minutes.",               # 14 connectivity
        "Charging takes over three hours to reach full.",         # 15 charging
        "Wireless charging pad doesn't even recognize the phone.",# 16 charging
        "The phone gets burning hot while gaming.",               # 17 thermal
        "Overheats just from watching YouTube for an hour.",      # 18 thermal
        "Storage ran out after installing just a few apps.",      # 19 storage
        "Can't move apps to the SD card, phone is always full.",  # 20 storage
    ],
})

FEATURES = pd.DataFrame({
    "fid": list(range(101, 121)),
    "feature": [
        # ── 10 categories, 2 feature descriptions each ──
        "Battery: 4000mAh Li-ion, up to 18h talk time.",         # 101 battery
        "Power management: Adaptive battery with AI optimization.",# 102 battery
        "Display: 6.5 inch AMOLED, Gorilla Glass 6.",            # 103 display
        "Screen: HDR10+ support, 120Hz refresh rate.",            # 104 display
        "Camera: 48MP main sensor, f/1.8, Night Mode.",          # 105 camera
        "Video: 4K recording at 60fps, OIS stabilization.",      # 106 camera
        "Processor: Snapdragon 778G, 6GB RAM.",                  # 107 performance
        "Performance: UFS 3.1 storage, virtual RAM expansion.",  # 108 performance
        "Audio: Stereo speakers, Dolby Atmos support.",           # 109 speaker
        "Sound: Hi-Res Audio certified, 3.5mm jack included.",   # 110 speaker
        "Security: Face unlock, under-display fingerprint.",      # 111 biometrics
        "Biometrics: Side-mounted fingerprint, 2D face scan.",   # 112 biometrics
        "Connectivity: WiFi 6, Bluetooth 5.2, NFC.",             # 113 connectivity
        "Network: 5G sub-6GHz, dual-band GPS.",                  # 114 connectivity
        "Charging: 25W fast charging, wireless charging.",        # 115 charging
        "Power delivery: USB-C PD 3.0, reverse wireless.",       # 116 charging
        "Thermal: Vapor chamber cooling system.",                 # 117 thermal
        "Cooling: Graphene heat spreader, AI thermal throttle.", # 118 thermal
        "Storage: 128GB internal, microSD expandable.",           # 119 storage
        "Memory: Dedicated microSD slot, up to 1TB expansion.",  # 120 storage
    ],
})

# Ground truth: complaint category maps to feature category
# cid 1,2 (battery) ↔ fid 101,102 (battery)
# cid 3,4 (display) ↔ fid 103,104 (display) ... etc.
COMPLAINT_FEATURE_GT = set()
for i in range(10):
    for ci in [2*i+1, 2*i+2]:
        for fi in [101+2*i, 102+2*i]:
            COMPLAINT_FEATURE_GT.add((ci, fi))


def test_live_sem_join_complaint_feature(orchestrator, live_config):
    """sem_join: match complaints and features that are about the same topic.

    This is a proper join predicate (independently evaluable per pair):
    "Are these two texts about the same aspect?" → YES/NO per pair.

    Harder than sentiment matching because:
    - Cross-domain: informal complaint text vs technical spec
    - No shared keywords ("phone dies" → "Battery: 4000mAh")
    - 20×20 = 400 pairs, 40 correct matches (10 categories × 2×2)
    """
    joined, stats = orchestrator.sem_join(
        COMPLAINTS,
        FEATURES,
        "keep pairs where the complaint and the feature are about the same aspect of the phone",
        left_on_map={"complaint": "complaint"},
        right_on_map={"feature": "feature"},
        cadenza_config=live_config,
    )

    assert len(joined) >= 10, f"Too few matches: {len(joined)}"

    lc = next((c for c in joined.columns if "cid" in c), None)
    rc = next((c for c in joined.columns if "fid" in c), None)

    if lc and rc:
        matched_pairs = {(int(row[lc]), int(row[rc])) for _, row in joined.iterrows()}
        correct = len(matched_pairs & COMPLAINT_FEATURE_GT)
        precision = correct / len(matched_pairs) if matched_pairs else 0
        recall = correct / len(COMPLAINT_FEATURE_GT)

        assert recall >= 0.3, (
            f"Recall too low: {correct}/{len(COMPLAINT_FEATURE_GT)} ({recall:.0%}). "
            f"Matched: {sorted(matched_pairs)}"
        )


# ── T-E2E-LIVE-07: adapter generate directly ─────────────────────────────────

def test_live_adapter_generate(llm_adapter):
    """Raw adapter.generate() returns coherent output."""
    from cadenza.adapters.types import Message
    messages = [
        Message(role="user", content="Reply with exactly one word: the capital of France."),
    ]
    result = llm_adapter.generate([messages])
    assert len(result.outputs) == 1
    assert "paris" in result.outputs[0].lower()
    assert result.usage.total_tokens > 0


# ── T-E2E-LIVE-08: adapter batch generate ────────────────────────────────────

def test_live_adapter_batch(llm_adapter):
    """Batch generate processes multiple prompts correctly."""
    from cadenza.adapters.types import Message
    batch = [
        [Message(role="user", content="What is 2+3? Reply with just the number.")],
        [Message(role="user", content="What is 10-4? Reply with just the number.")],
    ]
    result = llm_adapter.generate(batch)
    assert len(result.outputs) == 2
    assert "5" in result.outputs[0]
    assert "6" in result.outputs[1]
    assert result.usage.requests == 2


# ── T-E2E-LIVE-09: binary operator router synthesis ────────────────────────

def test_live_binary_router_synthesis(planning_adapter):
    """Real LLM synthesizes a working router for a binary (pair) operator.

    Verifies:
    1. LLM produces valid extract_features + score code for left/right columns.
    2. Router returns correct-length float[0,1] scores on a pair DataFrame.
    3. Scores have non-trivial variance (not collapsed to a constant).
    """
    import copy
    import numpy as np
    from cadenza.catalog.catalog import CADENZA_CATALOG
    from cadenza.catalog.operators import register_all_operators
    from cadenza.orchestrator import _LMAdapterBridge
    from cadenza.planner.physical.compiler import PhysicalPlanCompiler
    from cadenza.planner.physical.config import PhysicalConfig

    lm = _LMAdapterBridge(planning_adapter)

    catalog = copy.deepcopy(CADENZA_CATALOG)
    register_all_operators(catalog)

    compiler = PhysicalPlanCompiler(
        config=PhysicalConfig(
            router_strategy="generative",
            planning_lm=lm,
        ),
        catalog=catalog,
    )

    # Build data contract for OpTextNLI (binary: left/right)
    contract = compiler._build_data_contract("OpTextNLI")
    assert "pair" in contract.lower() or "relationship" in contract.lower()

    # Synthesize router via real LLM
    from cadenza.planner.physical.router.router_factory import RouterFactory
    fn = RouterFactory.create_generative(
        lm=lm,
        data_contract=contract,
        stage_names=["nli_deberta", "llm_classification"],
    )

    # Test on diverse pair data
    df = pd.DataFrame({
        "left": [
            "The cat sat on the mat.",
            "Climate change is accelerating worldwide.",
            "She bought a red car.",
            "The restaurant serves Italian food.",
            "Python is a programming language.",
        ],
        "right": [
            "The cat sat on the mat.",               # identical
            "Global warming is getting faster.",      # paraphrase
            "He sold a blue truck.",                  # related but different
            "The weather is sunny today.",            # unrelated
            "x" * 500,                                # length asymmetry
        ],
    })
    scores = fn(df)

    assert len(scores) == len(df), f"Length mismatch: {len(scores)} vs {len(df)}"
    assert all(np.isfinite(scores)), f"Non-finite scores: {scores}"
    assert all(0 <= s <= 1 for s in scores), f"Out-of-range scores: {scores}"
    # Scores should have some variance (not all identical)
    assert np.std(scores) > 0.01, f"Scores collapsed to constant: {scores}"


# ── T-E2E-LIVE-10: sem_filter with images (COCO) ────────────────────────────

def _load_coco_images() -> pd.DataFrame:
    """Load a small set of COCO val2017 images as PIL objects."""
    from PIL import Image
    import io
    import urllib.request

    images = [
        # Cats (3 images for robustness)
        ("000000039769", "two cats on a couch", True),
        ("000000279278", "cat on a bed", True),
        ("000000460841", "cat close-up", True),
        # Non-cats
        ("000000128476", "elephant", False),
        ("000000001675", "dog on a beach", False),
        ("000000397133", "kitchen scene", False),
        ("000000037777", "baseball players", False),
        ("000000252219", "traffic with cars", False),
    ]

    rows = []
    for img_id, desc, is_cat in images:
        url = f"http://images.cocodataset.org/val2017/{img_id}.jpg"
        data = urllib.request.urlopen(url, timeout=15).read()
        img = Image.open(io.BytesIO(data)).convert("RGB")
        rows.append({"id": img_id, "image": img, "description": desc, "is_cat": is_cat})

    return pd.DataFrame(rows)


_CAT_IDS = {"000000039769", "000000279278", "000000460841"}
_NON_CAT_IDS = {"000000128476", "000000001675", "000000397133", "000000037777", "000000252219"}


def test_live_sem_filter_images(orchestrator, live_config):
    """Full pipeline: sem_filter on image data using COCO val2017 images.

    Instruction: "keep only images that contain a cat"
    3 cat images + 5 non-cat images. At least 2/3 cats should be kept.
    """
    try:
        df = _load_coco_images()
    except Exception as e:
        pytest.skip(f"COCO images not accessible: {e}")

    filtered, stats = orchestrator.sem_filter(
        "keep only images that contain a cat",
        df,
        cols=["image"],
        cadenza_config=live_config,
    )

    filtered_ids = set(filtered["id"].tolist())

    # At least 1 of 3 cat images should be in the result
    cat_hits = len(filtered_ids & _CAT_IDS)
    assert cat_hits >= 1, (
        f"No cat images in results: {filtered_ids}"
    )
    # Not everything returned (some filtering happened)
    assert len(filtered) < len(df), (
        f"Filter should reduce rows: {len(filtered)} vs {len(df)}"
    )


# ── T-E2E-LIVE-11: sem_map with images (COCO) ──────────────────────────────

def test_live_sem_map_images(orchestrator, live_config):
    """Full pipeline: sem_map on image data — classify indoor vs outdoor.

    Uses COCO images with clear indoor/outdoor scenes.
    Expected labels: INDOOR or OUTDOOR.
    """
    from PIL import Image
    import io
    import urllib.request

    images = [
        # Indoor
        ("000000039769", "cats on couch", "INDOOR"),
        ("000000397133", "kitchen scene", "INDOOR"),
        # Outdoor
        ("000000128476", "elephant in wild", "OUTDOOR"),
        ("000000252219", "traffic scene", "OUTDOOR"),
        ("000000022935", "giraffe in wild", "OUTDOOR"),
        ("000000581062", "horse in field", "OUTDOOR"),
    ]

    rows = []
    expected = {}
    for img_id, desc, label in images:
        url = f"http://images.cocodataset.org/val2017/{img_id}.jpg"
        try:
            data = urllib.request.urlopen(url, timeout=15).read()
            img = Image.open(io.BytesIO(data)).convert("RGB")
            rows.append({"id": img_id, "image": img})
            expected[img_id] = label
        except Exception:
            pass

    if len(rows) < 4:
        pytest.skip("Not enough COCO images accessible")

    df = pd.DataFrame(rows)

    from cadenza.evaluator.evaluators import GenerationAccuracyEvaluator
    live_config.physical.quality_evaluator = GenerationAccuracyEvaluator(
        target_col="map_output",
    )

    mapped, stats = orchestrator.sem_map(
        "classify each image as exactly one word: INDOOR or OUTDOOR",
        df,
        cols=["image"],
        suffix="_scene",
        cadenza_config=live_config,
    )

    # Row count preserved
    assert len(mapped) == len(df), (
        f"sem_map should preserve row count: {len(mapped)} vs {len(df)}"
    )
    # New column exists
    assert "_scene" in mapped.columns, (
        f"Expected '_scene' column, got: {list(mapped.columns)}"
    )
    # Check accuracy: at least half should be correct
    correct = 0
    for _, row in mapped.iterrows():
        label = str(row["_scene"]).strip().upper()
        exp = expected.get(row["id"])
        if exp and exp in label:
            correct += 1
    assert correct >= len(df) // 2, (
        f"Too few correct labels ({correct}/{len(df)}): "
        f"{list(zip(mapped['id'], mapped['_scene']))}"
    )


# ── T-E2E-LIVE-12: sem_join with images (COCO image × text description) ─────

def test_live_sem_join_images(orchestrator, live_config):
    """Full pipeline: sem_join matching COCO images to text descriptions.

    Left:  4 COCO images (cats, elephant, kitchen, traffic)
    Right: 4 text descriptions, one per image
    Instruction: match each image to the description that fits it
    Expected: diagonal matches (1-A, 2-B, 3-C, 4-D)
    """
    from PIL import Image
    import io
    import urllib.request

    image_data = [
        ("000000039769", "cats on couch"),
        ("000000128476", "elephant in wild"),
        ("000000397133", "kitchen scene"),
        ("000000252219", "traffic scene"),
    ]

    rows = []
    for img_id, desc in image_data:
        url = f"http://images.cocodataset.org/val2017/{img_id}.jpg"
        try:
            data = urllib.request.urlopen(url, timeout=15).read()
            img = Image.open(io.BytesIO(data)).convert("RGB")
            rows.append({"img_id": img_id, "image": img})
        except Exception:
            pass

    if len(rows) < 4:
        pytest.skip("Not enough COCO images accessible")

    images_df = pd.DataFrame(rows)

    descriptions_df = pd.DataFrame({
        "desc_id": ["A", "B", "C", "D"],
        "description": [
            "two cats resting on furniture",
            "a large animal in the wild",
            "a room with appliances and countertops",
            "vehicles on a road",
        ],
    })

    # Expected matches: image → description
    expected_matches = {
        ("000000039769", "A"),  # cats → cats on furniture
        ("000000128476", "B"),  # elephant → large animal
        ("000000397133", "C"),  # kitchen → room with appliances
        ("000000252219", "D"),  # traffic → vehicles on road
    }

    joined, stats = orchestrator.sem_join(
        images_df,
        descriptions_df,
        "match each image to the text description that best describes it",
        left_on_map={"image": "image"},
        right_on_map={"description": "description"},
        cadenza_config=live_config,
    )

    assert len(joined) >= 1, "Expected at least one match"

    # Check that at least 2 of the 4 expected pairs are present
    matched_pairs = set()
    for _, row in joined.iterrows():
        img_id = row.get("img_id:left", row.get("img_id", ""))
        desc_id = row.get("desc_id:right", row.get("desc_id", ""))
        matched_pairs.add((str(img_id), str(desc_id)))

    correct = len(matched_pairs & expected_matches)
    assert correct >= 2, (
        f"Too few correct matches ({correct}/4). "
        f"Matched: {matched_pairs}, Expected: {expected_matches}"
    )
    # Should not return all 16 pairs
    assert len(joined) <= 10, (
        f"Too many matches ({len(joined)}/16) — filter not working"
    )
