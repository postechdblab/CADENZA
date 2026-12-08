# Extracted from SemBench-CADENZA; see benchmarks/sembench/SOURCE.md.
import os
from pathlib import Path
import pandas as pd
from lotus.dtype_extensions import ImageArray
from cadenza.dtype_extensions import AudioArray


def run(data_dir: str, scale_factor: int = 157376):
    base = os.path.join(data_dir, "data", f"sf_{scale_factor}")
    cars = pd.read_csv(os.path.join(base, f"car_data_{scale_factor}.csv"))
    images = pd.read_csv(os.path.join(base, f"image_car_data_{scale_factor}.csv"))
    audio = pd.read_csv(os.path.join(base, f"audio_car_data_{scale_factor}.csv"))

    root = str(Path(data_dir).resolve().parents[1])
    _small_dir = os.path.join(root, "files", "cars", "data", "all_car_images_small")
    images["image_path"] = images["image_path"].apply(
        lambda p: os.path.join(_small_dir, os.path.basename(p).replace(".jpeg", ".jpg").replace(".png", ".jpg"))
    )
    images = images[images["image_path"].apply(os.path.isfile)]
    audio["audio_path"] = audio["audio_path"].apply(
        lambda p: p if os.path.isabs(p) else os.path.join(root, p)
    )

    # Joint predicates can't be served by a single multimodal LM in our
    # stack (gpt-4.1-mini rejects audio; gpt-audio-mini takes only audio).
    # Mirror animals Q8 / palimpzest pattern: pre-intersect cars that
    # have BOTH modalities up-front (≤audio_count ≈ 871), then run each
    # filter on this small candidate set instead of the full per-modality
    # tables. Without this, the image filter blows up to 19k rows just
    # because the image dataset is 19k × audio's 871 — virtually no
    # cars in the 19k that lack audio can satisfy the AND predicate, so
    # filtering them is wasted work.
    candidate_ids = set(images["car_id"]) & set(audio["car_id"])

    img_set = images[images["car_id"].isin(candidate_ids)][["car_id", "image_path"]].drop_duplicates(subset="car_id").copy()
    img_set["image_path"] = ImageArray(img_set["image_path"])
    img_torn = img_set.sem_filter(
        "You are given an image of a vehicle or its parts. Return true "
        "if the car is torn. Image: {image_path}",
        default=False,
    )[["car_id"]].drop_duplicates()

    aud_set = audio[audio["car_id"].isin(candidate_ids)][["car_id", "audio_path"]].drop_duplicates(subset="car_id").copy()
    aud_set["audio_path"] = AudioArray(aud_set["audio_path"])
    aud_ignition = aud_set.sem_filter(
        "You are given an audio recording of car diagnostics. Return true "
        "if the car has bad ignition. Audio: {audio_path}",
        default=False,
        oracle="audio",
        direct_exec=True,
    )[["car_id"]].drop_duplicates()

    result = img_torn.merge(aud_ignition, on="car_id", how="inner")
    return result[["car_id"]].drop_duplicates().reset_index(drop=True)
