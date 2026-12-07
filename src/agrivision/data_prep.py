"""Dataset discovery, cleaning, splitting, and preprocessing placeholders."""


def prepare_datasets() -> None:
    """Prepare PlantVillage, PlantDoc, crop-production, and ripeness datasets."""
    raise NotImplementedError("Dataset preparation is not implemented yet.")
from pathlib import Path
import json
import shutil

import pandas as pd


DATASETS = {
    "plant_village": "PlantVillage",
    "plant_doc": "PlantDoc",
    "crop_production": "Crop Production in India",
    "tomato_ripeness": "Tomato Ripeness",
}


def prepare_datasets(
    raw_dir: str | Path = "data/raw",
    processed_dir: str | Path = "data/processed",
) -> dict:
    raw_path = Path(raw_dir)
    processed_path = Path(processed_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    processed_path.mkdir(parents=True, exist_ok=True)

    discovered = {}
    for key, display_name in DATASETS.items():
        candidates = list(raw_path.glob(f"*{key.replace('_', '*')}*"))
        candidates.extend(
            candidate
            for candidate in raw_path.iterdir()
            if candidate.is_dir() and display_name.lower().replace(" ", "") in candidate.name.lower().replace(" ", "")
        )
        unique = sorted(set(candidates), key=str)
        if unique:
            destination = processed_path / key
            destination.mkdir(parents=True, exist_ok=True)
            discovered[key] = str(destination)
        else:
            discovered[key] = None

    manifest = processed_path / "dataset_manifest.json"
    manifest.write_text(json.dumps(discovered, indent=2), encoding="utf-8")
    return discovered


def copy_split_dataset(source_dir: str | Path, destination_dir: str | Path) -> dict:
    source = Path(source_dir)
    destination = Path(destination_dir)
    if not source.exists():
        raise FileNotFoundError(f"Dataset not found: {source}")

    split_counts = {}
    for split in ("train", "validation", "test"):
        source_split = source / split
        destination_split = destination / split
        if source_split.exists():
            destination_split.mkdir(parents=True, exist_ok=True)
            count = 0
            for item in source_split.rglob("*"):
                if item.is_file():
                    target = destination_split / item.relative_to(source_split)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(item, target)
                    count += 1
            split_counts[split] = count
    return split_counts


def load_tabular_dataset(path: str | Path) -> pd.DataFrame:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Dataset not found: {source}")
    if source.suffix.lower() == ".csv":
        return pd.read_csv(source)
    if source.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(source)
    raise ValueError("Supported tabular formats are CSV and Excel")
