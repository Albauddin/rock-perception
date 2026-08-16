#!/usr/bin/env python3

from pathlib import Path
import random


PACKAGE_ROOT = Path(__file__).resolve().parents[1]

MESH_DIR = PACKAGE_ROOT / "data" / "meshes"
SPLIT_DIR = PACKAGE_ROOT / "data" / "splits"

SUPPORTED_EXTENSIONS = {
    ".obj",
    ".ply",
    ".stl",
    ".glb",
    ".gltf",
}

RANDOM_SEED = 42

# Explicit validation counts ensure approximately 10% from every category.
VALIDATION_COUNTS = {
    "rock": 5,
    "rounded": 4,
    "angular": 4,
    "layered": 3,
    "weathered": 3,
    "rubble": 2,
}


def identify_category(filename: str) -> str:
    stem = Path(filename).stem.lower()

    for category in VALIDATION_COUNTS:
        if stem.startswith(f"{category}_"):
            return category

    raise ValueError(
        f"Could not determine category from filename: {filename}"
    )


def main():
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)

    mesh_files = sorted(
        path
        for path in MESH_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not mesh_files:
        raise RuntimeError(f"No mesh files found in {MESH_DIR}")

    grouped_meshes = {
        category: []
        for category in VALIDATION_COUNTS
    }

    for mesh_path in mesh_files:
        category = identify_category(mesh_path.name)
        grouped_meshes[category].append(mesh_path.name)

    random_generator = random.Random(RANDOM_SEED)

    train_names = []
    val_names = []

    print("Category split")
    print("-" * 48)

    for category, validation_count in VALIDATION_COUNTS.items():
        names = grouped_meshes[category]
        random_generator.shuffle(names)

        if len(names) <= validation_count:
            raise RuntimeError(
                f"Category '{category}' contains {len(names)} meshes, "
                f"which is insufficient for validation_count="
                f"{validation_count}."
            )

        category_val = names[:validation_count]
        category_train = names[validation_count:]

        val_names.extend(category_val)
        train_names.extend(category_train)

        print(
            f"{category:<12} "
            f"total={len(names):3d} "
            f"train={len(category_train):3d} "
            f"val={len(category_val):3d}"
        )

    # Shuffle the final files so categories are not grouped together.
    random_generator.shuffle(train_names)
    random_generator.shuffle(val_names)

    train_path = SPLIT_DIR / "train.txt"
    val_path = SPLIT_DIR / "val.txt"

    train_path.write_text(
        "\n".join(train_names) + "\n",
        encoding="utf-8",
    )

    val_path.write_text(
        "\n".join(val_names) + "\n",
        encoding="utf-8",
    )

    # Remove the old test split to avoid accidentally using it.
    test_path = SPLIT_DIR / "test.txt"

    if test_path.exists():
        test_path.unlink()
        print(f"\nRemoved old test split: {test_path}")

    print("-" * 48)
    print(f"Training meshes:   {len(train_names)}")
    print(f"Validation meshes: {len(val_names)}")
    print(f"Total meshes:      {len(train_names) + len(val_names)}")
    print(f"Saved: {train_path}")
    print(f"Saved: {val_path}")


if __name__ == "__main__":
    main()