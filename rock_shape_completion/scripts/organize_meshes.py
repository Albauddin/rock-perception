#!/usr/bin/env python3

from pathlib import Path
import hashlib
import shutil


PACKAGE_ROOT = Path(__file__).resolve().parents[1]

MESH_DIR = PACKAGE_ROOT / "data" / "meshes"
INCOMING_DIR = MESH_DIR / "incoming_meshes"

SUPPORTED_EXTENSIONS = {
    ".obj",
    ".ply",
    ".stl",
    ".glb",
    ".gltf",
}

CATEGORIES = [
    "rounded",
    "angular",
    "layered",
    "bulky",
    "weathered",
    "rubble",
]


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def get_existing_indices(category: str) -> list[int]:
    indices = []

    for path in MESH_DIR.iterdir():
        if not path.is_file():
            continue

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        prefix = f"{category}_"

        if not path.stem.startswith(prefix):
            continue

        number = path.stem[len(prefix):]

        if number.isdigit():
            indices.append(int(number))

    return indices


def collect_existing_hashes() -> dict[str, Path]:
    hashes = {}

    for path in MESH_DIR.iterdir():
        if not path.is_file():
            continue

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        hashes[file_hash(path)] = path

    return hashes


def main():
    if not INCOMING_DIR.exists():
        raise FileNotFoundError(
            f"Incoming directory does not exist: {INCOMING_DIR}"
        )

    existing_hashes = collect_existing_hashes()

    renamed_count = 0
    duplicate_count = 0

    for category in CATEGORIES:
        category_dir = INCOMING_DIR / category

        if not category_dir.exists():
            print(f"Missing folder: {category_dir}")
            continue

        files = sorted(
            path
            for path in category_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )

        existing_indices = get_existing_indices(category)
        next_index = max(existing_indices, default=0) + 1

        print(f"\nCategory: {category}")
        print(f"Incoming files: {len(files)}")

        for source in files:
            source_hash = file_hash(source)

            if source_hash in existing_hashes:
                print(
                    f"SKIP duplicate: {source.name} "
                    f"matches {existing_hashes[source_hash].name}"
                )
                duplicate_count += 1
                continue

            extension = source.suffix.lower()

            destination = (
                MESH_DIR
                / f"{category}_{next_index:03d}{extension}"
            )

            while destination.exists():
                next_index += 1
                destination = (
                    MESH_DIR
                    / f"{category}_{next_index:03d}{extension}"
                )

            shutil.copy2(source, destination)

            existing_hashes[source_hash] = destination

            print(f"COPY: {source.name} -> {destination.name}")

            renamed_count += 1
            next_index += 1

    print("\nFinished")
    print(f"New meshes copied: {renamed_count}")
    print(f"Duplicates skipped: {duplicate_count}")


if __name__ == "__main__":
    main()
