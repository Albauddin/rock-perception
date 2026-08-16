#!/usr/bin/env python3

import csv
import json
import shutil
from pathlib import Path


PROJECT_ROOT = Path(
    "/workspaces/isaac_ros-dev/src/rock_perception/rock_shape_completion"
)

INSTANCE_ROOT = (
    PROJECT_ROOT
    / "evaluation"
    / "real"
    / "observations"
    / "_instance_check"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "evaluation"
    / "real"
    / "observations"
)

MANIFEST_CSV = OUTPUT_ROOT / "real_observation_manifest.csv"
MANIFEST_JSON = OUTPUT_ROOT / "real_observation_manifest.json"


# Accepted viewpoints only.
# Mapping:
# view_id -> {instance_index: rock_id}
VIEW_MAPPINGS = {
    "V01": {
        0: "PL",
        1: "IK",
        2: "IT",
    },
    "V03": {
        0: "IT",
        1: "PL",
        2: "IK",
    },
    "V04": {
        0: "PL",
        1: "IK",
        2: "IT",
    },
    "V05": {
        0: "PL",
        1: "IK",
        2: "IT",
    },
    "V06": {
        0: "IT",
        1: "PL",
        2: "IK",
    },
    "V09": {
        0: "IT",
        1: "IK",
        2: "PL",
    },
    "V10": {
        0: "IK",
        1: "PL",
        2: "IT",
    },
    "V11": {
        0: "PL",
        1: "IT",
        2: "IK",
    },
    "V12": {
        0: "IK",
        1: "PL",
        2: "IT",
    },
    "V13": {
        0: "IT",
        1: "PL",
        2: "IK",
    },
}


REJECTED_VIEWS = {
    "V02": "IT not detected at YOLO confidence 0.90",
    "V07": "IT not detected at YOLO confidence 0.90",
    "V08": "IT not detected at YOLO confidence 0.90",
}


def copy_file(source: Path, destination: Path):
    if not source.exists():
        raise FileNotFoundError(
            f"Required source file does not exist:\n{source}"
        )

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    shutil.copy2(
        source,
        destination,
    )


def main():
    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    rows = []

    # --------------------------------------------------
    # Export accepted observations
    # --------------------------------------------------

    for view_id, mapping in VIEW_MAPPINGS.items():
        source_view_dir = INSTANCE_ROOT / view_id

        if not source_view_dir.exists():
            raise FileNotFoundError(
                f"Missing instance-check directory:\n"
                f"{source_view_dir}"
            )

        summary_path = (
            source_view_dir
            / "instances_summary.json"
        )

        if not summary_path.exists():
            raise FileNotFoundError(
                f"Missing summary:\n{summary_path}"
            )

        with open(
            summary_path,
            "r",
            encoding="utf-8",
        ) as f:
            summary = json.load(f)

        summary_instances = {
            int(item["instance_id"]): item
            for item in summary["instances"]
        }

        for instance_id, rock_id in mapping.items():

            if instance_id not in summary_instances:
                raise RuntimeError(
                    f"{view_id}: instance "
                    f"{instance_id:02d} not present "
                    f"in instances_summary.json"
                )

            instance_data = (
                summary_instances[instance_id]
            )

            destination_dir = (
                OUTPUT_ROOT
                / rock_id
                / view_id
            )

            destination_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            prefix = (
                f"instance_{instance_id:02d}"
            )

            source_mask = (
                source_view_dir
                / f"{prefix}_mask.png"
            )

            source_npy = (
                source_view_dir
                / f"{prefix}_partial.npy"
            )

            source_ply = (
                source_view_dir
                / f"{prefix}_partial.ply"
            )

            destination_mask = (
                destination_dir
                / "yolo_mask.png"
            )

            destination_npy = (
                destination_dir
                / "partial_raw.npy"
            )

            destination_ply = (
                destination_dir
                / "partial_raw.ply"
            )

            copy_file(
                source_mask,
                destination_mask,
            )

            copy_file(
                source_npy,
                destination_npy,
            )

            copy_file(
                source_ply,
                destination_ply,
            )

            metadata = {
                "rock_id": rock_id,
                "view_id": view_id,
                "source_instance_id": (
                    instance_id
                ),
                "source_instance_label": (
                    f"instance_{instance_id:02d}"
                ),
                "yolo_confidence": float(
                    instance_data["confidence"]
                ),
                "partial_points": int(
                    instance_data[
                        "partial_points"
                    ]
                ),
                "accepted": True,
                "selection_reason": (
                    "Valid fixed viewpoint with "
                    "PL, IK, and IT detected "
                    "at confidence 0.90."
                ),
                "source_directory": str(
                    source_view_dir
                ),
            }

            metadata_path = (
                destination_dir
                / "observation_metadata.json"
            )

            with open(
                metadata_path,
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(
                    metadata,
                    f,
                    indent=2,
                )

            rows.append(
                {
                    "view_id": view_id,
                    "rock_id": rock_id,
                    "instance_id": (
                        instance_id
                    ),
                    "yolo_confidence": (
                        float(
                            instance_data[
                                "confidence"
                            ]
                        )
                    ),
                    "partial_points": (
                        int(
                            instance_data[
                                "partial_points"
                            ]
                        )
                    ),
                    "accepted": True,
                    "rejection_reason": "",
                    "partial_npy": str(
                        destination_npy
                    ),
                    "partial_ply": str(
                        destination_ply
                    ),
                    "mask_png": str(
                        destination_mask
                    ),
                }
            )

            print(
                f"{view_id}: "
                f"instance_{instance_id:02d} "
                f"-> {rock_id} "
                f"({metadata['partial_points']} points)"
            )

    # --------------------------------------------------
    # Add rejected views to manifest
    # --------------------------------------------------

    for view_id, reason in REJECTED_VIEWS.items():
        rows.append(
            {
                "view_id": view_id,
                "rock_id": "",
                "instance_id": "",
                "yolo_confidence": "",
                "partial_points": "",
                "accepted": False,
                "rejection_reason": reason,
                "partial_npy": "",
                "partial_ply": "",
                "mask_png": "",
            }
        )

    # --------------------------------------------------
    # Write CSV manifest
    # --------------------------------------------------

    fieldnames = [
        "view_id",
        "rock_id",
        "instance_id",
        "yolo_confidence",
        "partial_points",
        "accepted",
        "rejection_reason",
        "partial_npy",
        "partial_ply",
        "mask_png",
    ]

    with open(
        MANIFEST_CSV,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)

    # --------------------------------------------------
    # Write JSON manifest
    # --------------------------------------------------

    manifest_json = {
        "accepted_views": list(
            VIEW_MAPPINGS.keys()
        ),
        "rejected_views": (
            REJECTED_VIEWS
        ),
        "accepted_view_count": len(
            VIEW_MAPPINGS
        ),
        "rocks": [
            "PL",
            "IT",
            "IK",
        ],
        "physical_observation_count": (
            len(VIEW_MAPPINGS) * 3
        ),
        "yolo_confidence_threshold": (
            0.90
        ),
        "view_instance_mapping": {
            view_id: {
                f"instance_{index:02d}": (
                    rock_id
                )
                for index, rock_id
                in mapping.items()
            }
            for view_id, mapping
            in VIEW_MAPPINGS.items()
        },
    }

    with open(
        MANIFEST_JSON,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            manifest_json,
            f,
            indent=2,
        )

    print()
    print("=" * 70)
    print("REAL OBSERVATION EXPORT COMPLETE")
    print("=" * 70)

    print(
        f"Accepted viewpoints : "
        f"{len(VIEW_MAPPINGS)}"
    )

    print(
        f"Physical observations: "
        f"{len(VIEW_MAPPINGS) * 3}"
    )

    print(
        f"Rejected viewpoints : "
        f"{len(REJECTED_VIEWS)}"
    )

    print()
    print(
        f"CSV manifest:\n{MANIFEST_CSV}"
    )

    print()
    print(
        f"JSON manifest:\n{MANIFEST_JSON}"
    )


if __name__ == "__main__":
    main()
