# Extracted from SemBench-CADENZA; see benchmarks/sembench/SOURCE.md.
import os
from pathlib import Path
import pandas as pd
from lotus.dtype_extensions import ImageArray
from cadenza.dtype_extensions import AudioArray


def run(data_dir: str, scale_factor: int = 157376):
    """Q6: cars where some modality says "damaged" AND some other
    modality says "no_damage".

    Gold (CarsEvaluator._generate_q6_ground_truth):
        Three modality damage signals:
          image: damage_status != "no_damage"  → "damaged"; ==  → "no_damage"
          audio: detailed_problem !startswith "normal_" → "damaged"; else → "no_damage"
          text:  fire == True → "damaged"; else → "no_damage"
        gold = cars whose three-modality status string contains
               BOTH "damaged" AND "no_damage" (XOR-like contrast).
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

    has_image = set(images["car_id"].drop_duplicates())
    has_audio = set(audio["car_id"].drop_duplicates())
    has_text  = set(complaints["car_id"].drop_duplicates())

    # Q6 gold requires a car to have ≥2 modalities (the contrast count
    # is over the modalities it actually has). Cars with only one
    # modality cannot satisfy the "some damaged AND some no_damage"
    # predicate. Pre-compute the eligible set and use it to scope every
    # per-modality sem_filter — this is what palimpzest's Q6 does and
    # the reason its text filter doesn't have to chew through 99k rows.
    eligible = {
        cid for cid in (has_image | has_audio | has_text)
        if (int(cid in has_image) + int(cid in has_audio) + int(cid in has_text)) >= 2
    }

    # Per-modality damage filters, scoped to the eligible (≥2 modalities)
    # candidate set.
    img_data = images[images["car_id"].isin(eligible)].copy()
    img_data["image_path"] = ImageArray(img_data["image_path"])
    sick_img = img_data.sem_filter(
        "You are given an image of a vehicle or its parts. Return true if car is damaged. Image: {image_path}",
        default=False,
    )[["car_id"]].drop_duplicates()

    aud_data = audio[audio["car_id"].isin(eligible)].copy()
    aud_data["audio_path"] = AudioArray(aud_data["audio_path"])
    sick_aud = aud_data.sem_filter(
        "You are given an audio recording of car diagnostics. Return true if the recording captures an audio of a damaged car. Audio: {audio_path}",
        default=False,
        oracle="audio",
        direct_exec=True,
    )[["car_id"]].drop_duplicates()

    txt_data = complaints[complaints["car_id"].isin(eligible)].copy()
    sick_txt = txt_data.sem_filter(
        "You are given a textual complaint entailing that the car was on fire or burned. Complaint: {summary}.",
        default=False,
    )[["car_id"]].drop_duplicates()

    sick_img_set = set(sick_img["car_id"])
    sick_aud_set = set(sick_aud["car_id"])
    sick_txt_set = set(sick_txt["car_id"])

    rows = []
    for car_id in cars["car_id"]:
        sick_states = []
        if car_id in has_image:
            sick_states.append(car_id in sick_img_set)
        if car_id in has_audio:
            sick_states.append(car_id in sick_aud_set)
        if car_id in has_text:
            sick_states.append(car_id in sick_txt_set)
        # Need at least one True (damaged) AND at least one False (no_damage)
        # across the modalities the car *has*.
        if any(sick_states) and not all(sick_states):
            rows.append(car_id)

    return pd.DataFrame({"car_id": rows}).drop_duplicates().reset_index(drop=True)
