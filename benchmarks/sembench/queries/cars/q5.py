# Extracted from SemBench-CADENZA; see benchmarks/sembench/SOURCE.md.
import os
from pathlib import Path
import pandas as pd
from lotus.dtype_extensions import ImageArray
from cadenza.dtype_extensions import AudioArray


def run(data_dir: str, scale_factor: int = 157376):
    """Q5: count automatic-transmission cars whose audio AND image both
    indicate damage, grouped by transmission.

    Pre-intersect cars × audio × image × (Automatic transmission) at
    the relational layer first — this drops the per-modality sem_filter
    inputs from ~300 (audio) / ~6500 (image) down to <200 each, well
    under ``direct_exec_threshold=300``. Both filters then bypass BO
    entirely and run as straight LLM passes. Mirrors palimpzest Q5,
    which gets the whole thing done in ~30s for the same reason.
    """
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

    auto_ids = set(cars.loc[cars["transmission"] == "Automatic", "car_id"])
    audio_ids = set(audio["car_id"])
    image_ids = set(images["car_id"])
    candidates = auto_ids & audio_ids & image_ids

    aud_set = audio[audio["car_id"].isin(candidates)][["car_id", "audio_path"]].drop_duplicates(subset="car_id")
    img_set = images[images["car_id"].isin(candidates)][["car_id", "image_path"]].drop_duplicates(subset="car_id")

    aud_set = aud_set.copy()
    aud_set["audio_path"] = AudioArray(aud_set["audio_path"])
    aud_dmg = aud_set.sem_filter(
        "You are given an audio recording of car diagnostics. Return true if the recording captures an audio of a damaged car. Audio: {audio_path}",
        default=False,
        oracle="audio",
        direct_exec=True,
    )[["car_id"]].drop_duplicates()

    img_set = img_set.copy()
    img_set["image_path"] = ImageArray(img_set["image_path"])
    img_dmg = img_set.sem_filter(
        "You are given an image of a vehicle or its parts. Return true if car is damaged. Image: {image_path}",
        default=False,
    )[["car_id"]].drop_duplicates()

    both = aud_dmg.merge(img_dmg, on="car_id", how="inner").drop_duplicates()
    return pd.DataFrame([{"transmission": "Automatic", "count": len(both)}])
