from pathlib import Path
import re

from datasets import load_dataset


DATASET_ID = "GVJahnavi/Plant_village_subset"
OUTPUT_ROOT = Path("data/raw/plant_village")


def safe_name(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_")


def export_split(split: str) -> int:
    dataset = load_dataset(DATASET_ID, split=split)
    label_names = dataset.features["label"].names
    count = 0
    output_split = OUTPUT_ROOT / ("validation" if split == "test" else "train")

    for index, record in enumerate(dataset):
        label = safe_name(label_names[int(record["label"])])
        destination = output_split / label
        destination.mkdir(parents=True, exist_ok=True)
        image = record["image"].convert("RGB")
        image.save(destination / f"{split}_{index:06d}.jpg", format="JPEG", quality=95)
        count += 1

    return count


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    train_count = export_split("train")
    validation_count = export_split("test")
    print(
        {
            "dataset": DATASET_ID,
            "train_images": train_count,
            "validation_images": validation_count,
            "output": str(OUTPUT_ROOT),
        }
    )


if __name__ == "__main__":
    main()
