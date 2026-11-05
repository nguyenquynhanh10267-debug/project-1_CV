"""Migrate the legacy project folders into the documented repository layout.

Dry-run is the default. File moves happen only when --yes is provided.
"""

from __future__ import annotations

import argparse
import csv
import json
import ntpath
import re
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

try:
    import yaml
except ImportError as exc:
    raise SystemExit("PyYAML is required: install it with `pip install PyYAML`.") from exc


ROOT = Path(__file__).resolve().parents[2]
LAYOUT_MARKER = "<!-- migrated-project-layout -->"
README_SECTION = """\

## Repository layout

- `configs/`: repository paths and classical computer-vision settings.
- `data/raw/vietnam_traffic_sign/`: immutable source dataset.
- `data/interim/`: reproducible audit and classical-CV intermediate results.
- `data/processed/`: detection, classification, metadata, and flattened features.
- `models/`: inference-time configuration and model artifacts.
- `reports/`: audit, preprocessing, and classical-CV reports.
- `src/traffic_sign/`: importable project package.
- `scripts/maintenance/`: safe project maintenance utilities.
- `archive/`: legacy stage scripts retained for reference.
- `logs/`: local execution and migration logs.

Install the package in editable mode with `pip install -e .` after the importable
modules have been migrated from `archive/` into `src/traffic_sign/`.

"""
GITIGNORE_MARKER = "# migrated-project-layout"
GITIGNORE_SECTION = """\

# migrated-project-layout
data/
models/
logs/
__pycache__/
.pytest_cache/
.mypy_cache/
.ruff_cache/

"""
PATHS_CONFIG = {
    "project_root": ".",
    "raw_data": "data/raw/vietnam_traffic_sign",
    "data_audit": "data/interim/data_audit",
    "classical_cv_interim": "data/interim/classical_cv",
    "processed_data": "data/processed",
    "metadata": "data/processed/metadata",
    "detection": "data/processed/detection",
    "classification": "data/processed/classification",
    "classification_aug": "data/processed/classification_aug",
    "reports": "reports",
    "models": "models",
    "logs": "logs",
}
README_TEMPLATE = """# Vietnam Traffic Sign Recognition

This repository studies Vietnamese traffic-sign classification and detection
using traditional computer vision, classical machine learning, CNNs, and YOLO.

## Repository layout

- `configs/`: shared paths and classical-CV configuration.
- `data/raw/vietnam_traffic_sign/`: immutable source data.
- `data/interim/`: reproducible audits and experiment intermediates.
- `data/processed/`: metadata, detection, classification, augmentation, and
  flattened features.
- `models/`: inference-time configurations and model artifacts.
- `reports/`: audit, preprocessing, and experiment reports.
- `src/traffic_sign/`: importable Python package.
- `scripts/maintenance/`: safe maintenance utilities.
- `archive/`: legacy stage scripts kept for reference.
- `logs/`: local execution logs.

The legacy scripts in `archive/` may require path updates before they can be
run again. Installable package scaffolding is provided with `pip install -e .`.
"""
PYPROJECT_TEMPLATE = """\
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "vn-traffic-sign-recognition"
version = "0.1.0"
description = "Vietnamese traffic sign recognition and detection experiments"
requires-python = ">=3.10"

[tool.setuptools]
package-dir = {"" = "src"}

[tool.setuptools.packages.find]
where = ["src"]
"""

DIRECTORIES = (
    "configs",
    "data/raw/vietnam_traffic_sign",
    "data/interim/data_audit",
    "data/interim/classical_cv/full",
    "data/interim/classical_cv/pilot",
    "data/processed/metadata",
    "data/processed/detection",
    "data/processed/classification",
    "data/processed/classification_aug",
    "data/processed/flatten/full",
    "data/processed/flatten/pilot",
    "models/classical_cv/full",
    "models/classical_cv/pilot",
    "reports/data_audit",
    "reports/preprocessing",
    "reports/classical_cv/full/figures",
    "reports/classical_cv/full/tables",
    "reports/classical_cv/full/manual_review",
    "reports/classical_cv/pilot/figures",
    "reports/classical_cv/pilot/tables",
    "reports/classical_cv/pilot/manual_review",
    "logs",
    "notebooks",
    "scripts/maintenance",
    "scripts/classical_cv",
    "src/traffic_sign/features/classical_cv",
    "src/traffic_sign/evaluation",
    "src/traffic_sign/visualization",
    "archive",
)

PACKAGE_FILES = (
    "src/traffic_sign/__init__.py",
    "src/traffic_sign/features/__init__.py",
    "src/traffic_sign/features/classical_cv/__init__.py",
    "src/traffic_sign/evaluation/__init__.py",
    "src/traffic_sign/visualization/__init__.py",
)

METADATA_FILES = {
    "annotations_fixed.csv",
    "split_manifest.csv",
    "class_mapping.csv",
    "image_groups.csv",
}
STAGE1_ROOT_CODE = {
    "01_clean_and_group.py",
    "02_split.py",
    "03_build_detection.py",
    "04_build_classification.py",
    "05_augment_classification.py",
    "06_ablation_preprocess.py",
    "07_report.py",
    "config.py",
    "run_all.py",
}
STAGE1_AUDIT_TABLES = {
    "annotations_clean.csv",
    "image_metadata.csv",
    "duplicate_groups.csv",
    "class_stats.csv",
    "summary.json",
    "annotation_errors.csv",
    "image_errors.csv",
    "bbox_errors.csv",
    "orphan_labels.csv",
    "tiny_boxes.csv",
    "unlabeled_images.csv",
}


@dataclass(frozen=True)
class Move:
    source: Path
    destination: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Safely migrate project data and reports to the standard layout."
    )
    parser.add_argument(
        "--project_root",
        type=Path,
        default=ROOT,
        help="Project root (defaults to the repository containing this script).",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Execute planned moves. Without this flag the command is a dry-run.",
    )
    parser.add_argument(
        "--rewrite_paths",
        action="store_true",
        help="After moving files, rewrite old absolute paths and create .bak files.",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Print counts instead of one console line per planned action.",
    )
    return parser.parse_args()


def rel(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def files_below(path: Path) -> Iterable[Path]:
    if path.is_file():
        yield path
    elif path.is_dir():
        yield from sorted(item for item in path.rglob("*") if item.is_file())


def read_profile(stage3_outputs: Path) -> str:
    summary = stage3_outputs / "run_summary.json"
    if not summary.is_file():
        return "full"
    try:
        value = json.loads(summary.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return "full"
    return "pilot" if value.get("max_images") is not None else "full"


def add_tree(
    root: Path,
    source: Path,
    target: Path,
    moves: dict[Path, Path],
) -> None:
    for file_path in files_below(source):
        destination = target / file_path.relative_to(source)
        moves[file_path] = destination


def build_move_plan(root: Path) -> tuple[list[Move], str]:
    moves: dict[Path, Path] = {}
    profile = read_profile(root / "stage3" / "outputs")

    raw = root / "dataset" / "raw"
    add_tree(root, raw, root / "data" / "raw" / "vietnam_traffic_sign", moves)

    processed = root / "dataset" / "processed"
    if processed.is_dir():
        for file_path in files_below(processed):
            relative = file_path.relative_to(processed)
            top = relative.parts[0]
            if top in {"detection", "classification", "classification_aug"}:
                target = root / "data" / "processed" / Path(*relative.parts)
            elif len(relative.parts) == 1 and relative.name in METADATA_FILES:
                target = root / "data" / "processed" / "metadata" / relative.name
            elif relative.parts[0] == "logs":
                target = root / "logs" / "stage2" / Path(*relative.parts[1:])
            elif file_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".svg"}:
                target = root / "reports" / "preprocessing" / "figures" / Path(*relative.parts)
            elif file_path.suffix.lower() == ".md":
                target = root / "reports" / "preprocessing" / relative.name
            else:
                target = root / "reports" / "preprocessing" / "tables" / Path(*relative.parts)
            moves[file_path] = target

    for source_rel, target_rel in (
        ("dataset/class_mapping.csv", "data/processed/metadata/class_mapping.csv"),
        ("dataset/data.yaml", "data/processed/detection/data.yaml"),
        ("dataset/stage1_dataset_analysis.ipynb", "notebooks/stage1_dataset_analysis.ipynb"),
    ):
        source = root / Path(source_rel)
        if source.is_file():
            moves[source] = root / Path(target_rel)

    audit = root / "outputs" / "stage1"
    if audit.is_dir():
        for file_path in files_below(audit):
            relative = file_path.relative_to(audit)
            if file_path.suffix.lower() == ".csv" or file_path.name in STAGE1_AUDIT_TABLES:
                target = root / "data" / "interim" / "data_audit" / relative
            else:
                target = root / "reports" / "data_audit" / relative
            moves[file_path] = target

    legacy_stage1 = root / "stage1"
    add_tree(root, legacy_stage1, root / "archive" / "stage1", moves)
    legacy_stage2 = root / "stage2"
    add_tree(root, legacy_stage2, root / "archive" / "stage2", moves)

    root_stage1_files = [
        root / name
        for name in sorted(STAGE1_ROOT_CODE)
        if (root / name).is_file()
    ]
    for source in root_stage1_files:
        moves[source] = root / "archive" / "stage2" / source.name
    stage1_helper = root / "create_stage1_notebook.py"
    if stage1_helper.is_file():
        moves[stage1_helper] = root / "archive" / "stage1" / stage1_helper.name

    stage3_outputs = root / "stage3" / "outputs"
    if stage3_outputs.is_dir():
        for file_path in files_below(stage3_outputs):
            relative = file_path.relative_to(stage3_outputs)
            if relative.parts[0] == "figures":
                target = root / "reports" / "classical_cv" / profile / "figures" / Path(*relative.parts[1:])
            elif relative.parts[0] == "fp_analysis":
                target = root / "reports" / "classical_cv" / profile / "manual_review" / Path(*relative.parts[1:])
            elif file_path.name == "thresholds.yaml":
                target = root / "models" / "classical_cv" / profile / "hsv_thresholds.yaml"
            elif file_path.name == "candidate_config_selected.json":
                target = root / "models" / "classical_cv" / profile / file_path.name
            elif file_path.name.startswith("proposals_") and file_path.suffix.lower() == ".csv":
                target = root / "data" / "interim" / "classical_cv" / profile / file_path.name
            elif file_path.name == "stage3_report.md":
                target = root / "reports" / "classical_cv" / profile / "report.md"
            elif file_path.name.endswith(".log"):
                target = root / "logs" / "classical_cv" / profile / file_path.name
            elif file_path.suffix.lower() == ".csv":
                target = root / "reports" / "classical_cv" / profile / "tables" / file_path.name
            else:
                target = root / "reports" / "classical_cv" / profile / file_path.name
            moves[file_path] = target

    stage3_hog = root / "stage3" / "hog"
    if stage3_hog.is_dir():
        for file_path in files_below(stage3_hog):
            if file_path.name == "hog_config_final.json":
                target = root / "models" / "classical_cv" / profile / file_path.name
            else:
                target = root / "data" / "processed" / "flatten" / profile / file_path.name
            moves[file_path] = target

    stage3_code = root / "stage3"
    if stage3_code.is_dir():
        for file_path in files_below(stage3_code):
            relative = file_path.relative_to(stage3_code)
            if len(relative.parts) == 1 and file_path.suffix.lower() == ".py":
                moves[file_path] = root / "archive" / "stage3" / file_path.name

    return (
        [Move(source, destination) for source, destination in sorted(
            moves.items(), key=lambda item: rel(root, item[0]).casefold()
        )],
        profile,
    )


def scaffold_actions(root: Path) -> list[tuple[str, Path, str]]:
    actions: list[tuple[str, Path, str]] = []
    for relative in DIRECTORIES:
        path = root / relative
        if not path.is_dir():
            actions.append(("directory", path, "would_create_directory"))
    for relative in PACKAGE_FILES:
        path = root / relative
        if not path.exists():
            actions.append(("file", path, "would_create_file"))
    if not (root / "configs" / "paths.yaml").exists():
        actions.append(("file", root / "configs" / "paths.yaml", "would_create_file"))
    if not (root / "pyproject.toml").exists():
        actions.append(("file", root / "pyproject.toml", "would_create_file"))
    for relative, marker in (
        (".gitignore", GITIGNORE_MARKER),
        ("README.md", LAYOUT_MARKER),
    ):
        path = root / relative
        if not path.exists():
            actions.append(("file", path, "would_create_file"))
        elif marker not in path.read_text(encoding="utf-8-sig"):
            backup = path.with_suffix(path.suffix + ".bak")
            status = "conflict_backup_exists_append_skipped" if backup.exists() else "would_append_with_backup"
            actions.append(("file", path, status))
    return actions


def plan_statuses(moves: list[Move], execute: bool) -> list[tuple[Move, str]]:
    seen_targets: set[str] = set()
    statuses = []
    for move in moves:
        if not move.source.exists():
            status = "skipped_source_missing"
        elif move.source.resolve() == move.destination.resolve():
            status = "skipped_unchanged"
        elif move.destination.exists():
            status = "conflict_destination_exists"
        elif ntpath.normcase(str(move.destination)).casefold() in seen_targets:
            status = "conflict_duplicate_destination"
        else:
            status = "moved" if execute else "would_move"
            seen_targets.add(ntpath.normcase(str(move.destination)).casefold())
        statuses.append((move, status))
    return statuses


def write_log(root: Path, rows: list[dict[str, str]]) -> Path:
    log_dir = root / "logs" / "maintenance"
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = log_dir / f"layout_migration_{timestamp}.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=["old_path", "new_path", "status"])
        writer.writeheader()
        writer.writerows(rows)
    return path


def update_yaml_path(data_yaml: Path, root: Path, log_rows: list[dict[str, str]]) -> None:
    if not data_yaml.is_file():
        return
    backup = data_yaml.with_suffix(data_yaml.suffix + ".bak")
    old_display = rel(root, data_yaml)
    if backup.exists():
        log_rows.append({
            "old_path": old_display,
            "new_path": rel(root, backup),
            "status": "conflict_backup_exists_path_field_not_updated",
        })
        return
    try:
        content = yaml.safe_load(data_yaml.read_text(encoding="utf-8-sig")) or {}
    except (OSError, yaml.YAMLError) as exc:
        log_rows.append({
            "old_path": old_display,
            "new_path": old_display,
            "status": f"error_reading_data_yaml:{exc}",
        })
        return
    if not isinstance(content, dict):
        log_rows.append({
            "old_path": old_display,
            "new_path": old_display,
            "status": "error_data_yaml_root_not_mapping",
        })
        return
    if content.get("path") == ".":
        log_rows.append({
            "old_path": old_display,
            "new_path": old_display,
            "status": "skipped_path_already_relative",
        })
        return
    shutil.copy2(data_yaml, backup)
    content["path"] = "."
    data_yaml.write_text(
        yaml.safe_dump(content, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    log_rows.append({
        "old_path": old_display,
        "new_path": old_display,
        "status": "updated_data_yaml_path_with_backup",
    })


def _normalized_path(value: str) -> str:
    return ntpath.normcase(ntpath.normpath(value.replace("/", "\\"))).casefold()


def _old_path_markers(value: str) -> str | None:
    normalized = value.replace("\\", "/").casefold()
    markers = (
        "dataset/raw/",
        "dataset/processed/",
        "dataset/class_mapping.csv",
        "dataset/data.yaml",
        "outputs/stage1/",
        "stage3/outputs/",
        "stage3/hog/",
        "stage1/",
        "stage2/",
    )
    for marker in markers:
        index = normalized.find(marker)
        if index >= 0:
            return value[index:].replace("\\", "/")
    return None


def rewrite_path_text(
    text: str,
    root: Path,
    moved_destinations: dict[str, str],
    suffix_destinations: dict[str, str],
) -> tuple[str, int]:
    absolute_path = re.compile(r"(?P<path>(?:[A-Za-z]:[\\/]|\\\\)[^,\r\n;\"']+)")
    count = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal count
        raw_value = match.group("path").strip()
        destination = moved_destinations.get(_normalized_path(raw_value))
        if destination is None:
            suffix = _old_path_markers(raw_value)
            if suffix is not None:
                destination = suffix_destinations.get(suffix.casefold())
        if destination is None:
            return match.group(0)
        count += 1
        return destination.replace("\\", "/")

    return absolute_path.sub(replace, text), count


def rewrite_structured_files(
    root: Path,
    successful_moves: list[Move],
    log_rows: list[dict[str, str]],
) -> None:
    moved_destinations: dict[str, str] = {}
    suffix_destinations: dict[str, str] = {}
    for move in successful_moves:
        target_relative = rel(root, move.destination)
        moved_destinations[_normalized_path(str(move.source))] = target_relative
        suffix_destinations[rel(root, move.source).casefold()] = target_relative
    structured = sorted({
        move.destination
        for move in successful_moves
        if move.destination.is_file()
        and move.destination.suffix.lower() in {".csv", ".yaml", ".yml", ".json"}
    })
    for path in structured:
        try:
            original = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as exc:
            log_rows.append({
                "old_path": rel(root, path),
                "new_path": rel(root, path),
                "status": f"error_reading_for_path_rewrite:{exc}",
            })
            continue
        rewritten, replacements = rewrite_path_text(
            original, root, moved_destinations, suffix_destinations
        )
        if not replacements:
            continue
        backup = path.with_suffix(path.suffix + ".bak")
        if backup.exists():
            log_rows.append({
                "old_path": rel(root, path),
                "new_path": rel(root, backup),
                "status": "conflict_backup_exists_path_rewrite_skipped",
            })
            continue
        shutil.copy2(path, backup)
        path.write_text(rewritten, encoding="utf-8")
        log_rows.append({
            "old_path": rel(root, path),
            "new_path": rel(root, path),
            "status": f"rewrote_{replacements}_paths_with_backup",
        })


def append_documentation(
    path: Path,
    section: str,
    marker: str,
    root: Path,
    log_rows: list[dict[str, str]],
) -> None:
    relative = rel(root, path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(section.lstrip("\n"), encoding="utf-8")
        log_rows.append({"old_path": "", "new_path": relative, "status": "created_file"})
        return
    current = path.read_text(encoding="utf-8-sig")
    if marker in current:
        log_rows.append({"old_path": relative, "new_path": relative, "status": "skipped_section_exists"})
        return
    backup = path.with_suffix(path.suffix + ".bak")
    if backup.exists():
        log_rows.append({
            "old_path": relative,
            "new_path": rel(root, backup),
            "status": "conflict_backup_exists_append_skipped",
        })
        return
    shutil.copy2(path, backup)
    addition = section
    if path.name == "README.md":
        addition = f"\n{marker}\n" + section
    path.write_text(current.rstrip() + "\n" + addition.lstrip(), encoding="utf-8")
    log_rows.append({"old_path": relative, "new_path": relative, "status": "appended_section_with_backup"})


def create_scaffolding(root: Path, log_rows: list[dict[str, str]]) -> None:
    for relative in DIRECTORIES:
        path = root / relative
        if path.exists():
            continue
        path.mkdir(parents=True, exist_ok=True)
        log_rows.append({"old_path": "", "new_path": relative, "status": "created_directory"})
    for relative in PACKAGE_FILES:
        path = root / relative
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('"""Vietnam traffic-sign recognition package."""\n', encoding="utf-8")
        log_rows.append({"old_path": "", "new_path": relative, "status": "created_package_file"})
    paths_file = root / "configs" / "paths.yaml"
    if not paths_file.exists():
        paths_file.parent.mkdir(parents=True, exist_ok=True)
        paths_file.write_text(
            yaml.safe_dump(PATHS_CONFIG, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        log_rows.append({"old_path": "", "new_path": rel(root, paths_file), "status": "created_file"})
    pyproject = root / "pyproject.toml"
    if not pyproject.exists():
        pyproject.write_text(PYPROJECT_TEMPLATE, encoding="utf-8")
        log_rows.append({"old_path": "", "new_path": "pyproject.toml", "status": "created_file"})

    gitignore = root / ".gitignore"
    append_documentation(gitignore, GITIGNORE_SECTION, GITIGNORE_MARKER, root, log_rows)
    readme = root / "README.md"
    append_documentation(readme, README_SECTION, LAYOUT_MARKER, root, log_rows)


def main() -> int:
    args = parse_args()
    root = args.project_root.expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f"Project root does not exist: {root}")
    moves, profile = build_move_plan(root)
    statuses = plan_statuses(moves, args.yes)
    rows = [
        {
            "old_path": rel(root, move.source),
            "new_path": rel(root, move.destination),
            "status": status,
        }
        for move, status in statuses
    ]
    scaffold = scaffold_actions(root)
    for kind, destination, status in scaffold:
        rows.append({
            "old_path": "",
            "new_path": rel(root, destination),
            "status": status,
        })

    successful_moves: list[Move] = []
    if args.yes:
        for move, status in statuses:
            if status != "moved":
                continue
            move.destination.parent.mkdir(parents=True, exist_ok=True)
            try:
                shutil.move(str(move.source), str(move.destination))
                successful_moves.append(move)
            except OSError as exc:
                for row in rows:
                    if row["old_path"] == rel(root, move.source):
                        row["status"] = f"error_move:{exc}"
                        break
        create_scaffolding(root, rows)
        update_yaml_path(root / "data" / "processed" / "detection" / "data.yaml", root, rows)
        if args.rewrite_paths:
            rewrite_structured_files(root, successful_moves, rows)

    log_path = write_log(root, rows)
    if not args.summary_only:
        for move, status in statuses:
            print(f"{rel(root, move.source)} -> {rel(root, move.destination)} [{status}]")
        for _, destination, status in scaffold:
            print(f"(scaffold) -> {rel(root, destination)} [{status}]")

    moved_count = sum(row["status"] == "moved" for row in rows)
    would_move_count = sum(row["status"] == "would_move" for row in rows)
    skipped_count = sum(
        row["status"].startswith("skipped_") for row in rows
    )
    conflict_count = sum(
        row["status"].startswith("conflict_") for row in rows
    )
    error_count = sum(row["status"].startswith("error_") for row in rows)
    action = "Migration complete" if args.yes else "Dry-run complete"
    print(
        f"{action} (profile={profile}): "
        f"moved={moved_count}, planned={would_move_count}, "
        f"skipped={skipped_count}, conflicts={conflict_count}, errors={error_count}"
    )
    if not args.yes:
        print("No files were moved. Run with --yes to execute the plan.")
    if args.yes and not args.rewrite_paths:
        print("Absolute paths were not rewritten; rerun with --rewrite_paths to update moved manifests.")
    print(f"Migration log: {log_path}")
    return 1 if error_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
