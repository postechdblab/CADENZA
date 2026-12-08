# Extracted from SemBench-CADENZA; see benchmarks/sembench/SOURCE.md.
import os
from pathlib import Path
import pandas as pd
from lotus.dtype_extensions import ImageArray


def run(data_dir: str, scale_factor: int = 157376):
    cars = pd.read_csv(os.path.join(data_dir, "data", f"sf_{scale_factor}", f"car_data_{scale_factor}.csv"))
    images = pd.read_csv(os.path.join(data_dir, "data", f"sf_{scale_factor}", f"image_car_data_{scale_factor}.csv"))

    root = str(Path(data_dir).resolve().parents[1])
    _small_dir = os.path.join(root, "files", "cars", "data", "all_car_images_small")
    images["image_path"] = images["image_path"].apply(
        lambda p: os.path.join(_small_dir, os.path.basename(p).replace(".jpeg", ".jpg").replace(".png", ".jpg"))
    )
    images = images[images["image_path"].apply(os.path.isfile)]

    joined = cars.merge(images, on="car_id", how="inner")
    joined = joined[joined["transmission"] == "Manual"]

    joined["image_path"] = ImageArray(joined["image_path"])
    # LIMIT pushdown via the LOTUS fork's lazy path: stop sem_filter once
    # 10 rows have passed, instead of evaluating every Manual-car image
    # (~6.5k) before slicing the head. Same trick palimpzest uses for
    # this query (their .sem_filter(...).limit(10) finishes in ~20 s).
    result = (
        joined.lazy
              .sem_filter(
                  "You are given an image of a vehicle or its parts. Return true if car is not damaged. Image: {image_path}",
                  default=False,
              )
              .limit(10)
              .execute()
    )
    return result[["vin"]]
