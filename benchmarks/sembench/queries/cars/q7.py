# Extracted from SemBench-CADENZA; see benchmarks/sembench/SOURCE.md.
import os
from pathlib import Path
import pandas as pd
from lotus.dtype_extensions import ImageArray
from cadenza.dtype_extensions import AudioArray


def run(data_dir: str, scale_factor: int = 157376):
    """Q7: cars dented (image) OR worn-out brakes (audio) OR electrical
    system problems (text) — UNION across modalities.

    Gold (CarsEvaluator._generate_q7_ground_truth):
        worn_out_brakes_cars = audio[detailed_problem == "worn_out_brakes"].car_id
        electrical_system_cars = text[component_class == "ELECTRICAL SYSTEM"].car_id
        damaged_cars = image[damage_status contains "dented"].car_id
        gold = unique union of the three.
    """
    base = os.path.join(data_dir, "data", f"sf_{scale_factor}")
    cars = pd.read_csv(os.path.join(base, f"car_data_{scale_factor}.csv"))
    images = pd.read_csv(os.path.join(base, f"image_car_data_{scale_factor}.csv"))
    audio = pd.read_csv(os.path.join(base, f"audio_car_data_{scale_factor}.csv"))
    complaints = pd.read_csv(os.path.join(base, f"text_complaints_data_{scale_factor}.csv"))

    root = str(Path(data_dir).resolve().parents[1])
    _small_dir = os.path.join(root, "files", "cars", "data", "all_car_images_small")
    images["image_path"] = images["image_path"].apply(
        lambda p: os.path.join(_small_dir, os.path.basename(p).replace(".jpeg", ".jpg").replace(".png", ".jpg"))
    )
    images = images[images["image_path"].apply(os.path.isfile)]
    audio["audio_path"] = audio["audio_path"].apply(
        lambda p: p if os.path.isabs(p) else os.path.join(root, p)
    )

    # Image: dented vehicle.
    img_join = cars.merge(images, on="car_id", how="inner")
    img_join["image_path"] = ImageArray(img_join["image_path"])
    dented = img_join.sem_filter(
        "You are given an image of a vehicle or its parts. Return true if car is dented. Image: {image_path}",
        default=False,
    )[["car_id"]].drop_duplicates()

    # Audio: worn-out brakes. Sparse audio rows → direct_exec.
    aud_join = cars.merge(audio, on="car_id", how="inner")
    aud_join["audio_path"] = AudioArray(aud_join["audio_path"])
    worn = aud_join.sem_filter(
        "You are given an audio recording of car diagnostics. Return true if the car from the recording has worn out brakes. Audio: {audio_path}",
        default=False,
        oracle="audio",
        direct_exec=True,
    )[["car_id"]].drop_duplicates()

    # Text: electrical system problems.
    txt_join = cars.merge(complaints, on="car_id", how="inner")
    electrical = txt_join.sem_filter(
        "In the complaint, the car has some problems with electrical system / connected to electrical system. Complaint: {summary}.",
        default=False,
    )[["car_id"]].drop_duplicates()

    union = pd.concat([dented, worn, electrical], ignore_index=True).drop_duplicates(subset=["car_id"])
    return union.reset_index(drop=True)
