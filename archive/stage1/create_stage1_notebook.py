from pathlib import Path
import nbformat


cells = []


def markdown(source):
    cells.append(nbformat.v4.new_markdown_cell(source.strip()))


def code(source):
    cells.append(nbformat.v4.new_code_cell(source.strip()))


markdown(
    """
# Giai đoạn 1 — Khảo sát và phân tích dataset Vietnam Traffic Sign

Notebook khảo sát dữ liệu cho ba hướng: HOG+SVC, CNN classification và YOLO object detection. Các bước gồm kiểm kê cấu trúc, đọc nhãn, kiểm tra chất lượng, phân tích phân bố, trực quan hóa mẫu và đưa ra khuyến nghị dựa trên số liệu thực tế.

**Cách chạy:** mở notebook từ thư mục gốc dự án và chạy lần lượt từ trên xuống. Mặc định notebook tự tìm `dataset/raw`; nếu dữ liệu nằm nơi khác, sửa `DATASET_DIR` trong cell cấu hình. Mọi báo cáo và hình sinh ra nằm trong `outputs/stage1/`.
"""
)

markdown("## 0. Cấu hình, thư viện và khả năng tái lập")
code(
    r"""
from pathlib import Path
import os
import re
import json
import csv
import hashlib
import random
import warnings
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
from tqdm.auto import tqdm

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# Sửa thành đường dẫn tuyệt đối nếu dữ liệu không nằm ở dataset/raw.
DATASET_DIR = None

if DATASET_DIR is None:
    candidates = [Path.cwd(), *Path.cwd().parents]
    project_root = next(
        (p for p in candidates if (p / "dataset" / "raw").is_dir()),
        None,
    )
    if project_root is None:
        raise FileNotFoundError(
            "Không tìm thấy dataset/raw từ thư mục hiện tại. "
            "Hãy gán DATASET_DIR bằng đường dẫn dataset đã giải nén."
        )
    DATASET_DIR = project_root / "dataset" / "raw"
else:
    DATASET_DIR = Path(DATASET_DIR).expanduser().resolve()
    project_root = DATASET_DIR.parent.parent if DATASET_DIR.name == "raw" else DATASET_DIR.parent

DATASET_DIR = Path(DATASET_DIR).resolve()
OUTPUT_DIR = project_root / "outputs" / "stage1"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / "samples_per_class").mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / "hard_cases").mkdir(parents=True, exist_ok=True)

# Ưu tiên font phổ biến có hỗ trợ tiếng Việt; matplotlib tự dùng font sẵn có.
plt.rcParams["font.family"] = ["DejaVu Sans", "Arial", "Segoe UI"]
plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid")

print(f"Thư mục dự án: {project_root}")
print(f"Thư mục dataset: {DATASET_DIR}")
print(f"Thư mục output: {OUTPUT_DIR}")
print(f"Seed: {SEED}")
"""
)

markdown("## 1. Khảo sát cây thư mục và tài liệu mô tả")
code(
    r"""
def print_directory_tree(root, max_depth=3, max_files_per_folder=30):
    # Giới hạn độ sâu và số file in mỗi thư mục để tránh tràn output.
    root = Path(root)
    lines = [f"{root.name}/"]

    def walk(folder, depth, prefix=""):
        if depth >= max_depth:
            return
        try:
            entries = sorted(folder.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
        except OSError as exc:
            lines.append(f"{prefix}└── [Không đọc được thư mục: {exc}]")
            return
        dirs = [p for p in entries if p.is_dir()]
        files = [p for p in entries if p.is_file()]
        shown = dirs + files[:max_files_per_folder]
        for index, item in enumerate(shown):
            last = index == len(shown) - 1 and len(files) <= max_files_per_folder
            branch = "└── " if last else "├── "
            lines.append(f"{prefix}{branch}{item.name}{'/' if item.is_dir() else ''}")
            if item.is_dir():
                walk(item, depth + 1, prefix + ("    " if last else "│   "))
        if len(files) > max_files_per_folder:
            lines.append(f"{prefix}└── ... ({len(files) - max_files_per_folder} file khác)")

    walk(root, 0)
    return "\n".join(lines)


tree_text = print_directory_tree(DATASET_DIR, max_depth=3)
print(tree_text)
(OUTPUT_DIR / "dataset_structure.txt").write_text(tree_text, encoding="utf-8")

description_names = re.compile(
    r"^(readme|metadata|data\.yaml|classes(?:_[^.]+)?\.txt|[^/\\]+\.names)$",
    re.IGNORECASE,
)
description_files = []
for search_root in dict.fromkeys([DATASET_DIR, project_root]):
    for current, dirs, files in os.walk(search_root):
        dirs[:] = [
            d for d in dirs
            if d.lower() not in {"images", "labels", "outputs", ".git", ".venv", "weights"}
        ]
        for filename in files:
            if description_names.match(filename):
                path = Path(current) / filename
                if path not in description_files:
                    description_files.append(path)

print("\n--- Các file mô tả được tìm thấy ---")
for path in sorted(description_files):
    try:
        content = path.read_text(encoding="utf-8", errors="replace")
        print(f"\n### {path}")
        print(content[:40000])
        if path.suffix.lower() in {".yaml", ".yml"}:
            try:
                print("Nội dung YAML đã parse:")
                print(yaml.safe_load(content))
            except Exception as exc:
                print(f"Không parse được YAML: {exc}")
        if len(content) > 40000:
            print("\n[Đã lược bớt phần còn lại]")
    except Exception as exc:
        print(f"Không đọc được {path}: {exc}")
"""
)

markdown("## 2. Phát hiện split, danh sách lớp và định dạng annotation")
code(
    r"""
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
split_by_name = {}
split_manifest_files = []

for manifest in DATASET_DIR.rglob("*"):
    if not manifest.is_file() or manifest.suffix.lower() not in {".txt", ".csv"}:
        continue
    if not re.search(r"(train|val|valid|test)", manifest.stem, re.IGNORECASE):
        continue
    try:
        lines = manifest.read_text(encoding="utf-8", errors="replace").splitlines()
        names = []
        for line in lines:
            value = line.strip().split(",")[0].strip().strip('"').strip("'")
            if value and not value.startswith("#"):
                names.append(Path(value.replace("\\", "/")).name.lower())
        split_name = manifest.stem.lower()
        split_name = "val" if "val" in split_name or "valid" in split_name else (
            "train" if "train" in split_name else "test"
        )
        for name in names:
            previous = split_by_name.get(name)
            if previous and previous != split_name:
                warnings.warn(f"{name} xuất hiện ở cả split {previous} và {split_name}.")
            split_by_name[name] = split_name
        split_manifest_files.append(str(manifest))
    except Exception as exc:
        warnings.warn(f"Không đọc được split manifest {manifest}: {exc}")

class_names = []
class_file = None
for preferred in ("classes_vie.txt", "classes.txt", "classes_en.txt"):
    found = list(DATASET_DIR.rglob(preferred))
    if found:
        class_file = found[0]
        try:
            class_names = [
                line.strip() for line in class_file.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines() if line.strip()
            ]
        except Exception as exc:
            warnings.warn(f"Không đọc được danh sách lớp {class_file}: {exc}")
        break

print(f"Số tên lớp đọc được: {len(class_names)} ({class_file})")
print(f"Số tên ảnh có split: {len(split_by_name)}")
print(f"Split manifest: {split_manifest_files or 'Không tìm thấy'}")


def detect_annotation_format(root):
    # Ưu tiên định dạng có cấu trúc; chỉ nhận diện TXT là YOLO khi có dòng 5 số.
    xml_files = list(root.rglob("*.xml"))
    if xml_files:
        return "pascal_voc_xml", xml_files
    json_files = list(root.rglob("*.json"))
    for path in json_files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if all(key in data for key in ("images", "annotations", "categories")):
                return "coco_json", [path]
        except Exception:
            continue
    csv_files = list(root.rglob("*.csv"))
    for path in csv_files:
        if "split" in path.stem.lower():
            continue
        try:
            header = {c.strip().lower() for c in pd.read_csv(path, nrows=0).columns}
            has_class = bool(header & {"class_id", "class", "label", "category_id"})
            has_image = bool(header & {"image_path", "image", "filename", "file_name"})
            if has_image and has_class:
                return "csv", [path]
        except Exception:
            continue
    txt_files = [
        p for p in root.rglob("*.txt")
        if p.name.lower() not in {"classes.txt", "classes_en.txt", "classes_vie.txt"}
        and "split" not in p.stem.lower()
    ]
    valid_yolo = []
    for path in txt_files:
        try:
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                values = line.split()
                if len(values) == 5:
                    [float(value) for value in values]
                    valid_yolo.append(path)
                    break
        except Exception:
            continue
    if valid_yolo:
        image_stems = {
            image_path.stem.lower()
            for image_path in root.rglob("*")
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS
        }
        paired_txt_files = [p for p in txt_files if p.stem.lower() in image_stems]
        return "yolo_txt", paired_txt_files or valid_yolo
    if txt_files:
        return "class_only_txt_or_unknown", txt_files
    return "unknown", []


ANNOTATION_FORMAT, annotation_files = detect_annotation_format(DATASET_DIR)
print(f"Định dạng nhãn tự phát hiện: {ANNOTATION_FORMAT}")
print(f"Số file annotation ứng viên: {len(annotation_files)}")
if ANNOTATION_FORMAT == "unknown":
    warnings.warn("Không tìm thấy annotation định dạng YOLO, Pascal VOC, COCO hoặc CSV.")
(OUTPUT_DIR / "dataset_structure.txt").write_text(
    tree_text + f"\n\nĐịnh dạng annotation tự phát hiện: {ANNOTATION_FORMAT}\n"
    + f"Số file annotation ứng viên: {len(annotation_files)}\n",
    encoding="utf-8",
)
"""
)

markdown("## 3. Hàm đọc annotation và chuẩn hóa tọa độ về pixel")
code(
    r"""
ANNOTATION_COLUMNS = [
    "image_path", "split", "class_id", "class_name",
    "xmin", "ymin", "xmax", "ymax", "img_w", "img_h",
]
annotation_errors = []
orphan_label_files = []
class_only_rows = []


def class_label(class_id):
    try:
        value = int(class_id)
        return class_names[value] if 0 <= value < len(class_names) else f"class_{value}"
    except (TypeError, ValueError):
        return str(class_id)


def make_annotation(image_path, split, class_id, box, width, height):
    return {
        "image_path": str(image_path),
        "split": split,
        "class_id": int(class_id),
        "class_name": class_label(class_id),
        "xmin": box[0], "ymin": box[1], "xmax": box[2], "ymax": box[3],
        "img_w": width, "img_h": height,
    }


def parse_yolo_file(path, image_record):
    rows = []
    width, height = image_record["width"], image_record["height"]
    try:
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8", errors="replace").splitlines(), start=1
        ):
            values = line.split()
            if not values:
                continue
            try:
                if len(values) == 1:
                    class_only_rows.append(str(path))
                    class_id = int(float(values[0]))
                    rows.append(make_annotation(
                        image_record["image_path"], image_record["split"],
                        class_id, (np.nan, np.nan, np.nan, np.nan), width, height,
                    ))
                    continue
                if len(values) != 5:
                    raise ValueError(f"Cần 5 giá trị YOLO, nhận {len(values)}")
                class_id = int(float(values[0]))
                xc, yc, box_w, box_h = map(float, values[1:])
                box = (
                    (xc - box_w / 2) * width, (yc - box_h / 2) * height,
                    (xc + box_w / 2) * width, (yc + box_h / 2) * height,
                )
                rows.append(make_annotation(
                    image_record["image_path"], image_record["split"],
                    class_id, box, width, height,
                ))
            except Exception as exc:
                annotation_errors.append({
                    "label_path": str(path), "line": line_number, "error": str(exc)
                })
    except Exception as exc:
        annotation_errors.append({"label_path": str(path), "line": None, "error": str(exc)})
    return rows


def parse_voc_xml(path, image_lookup):
    rows = []
    try:
        root = ET.parse(path).getroot()
        filename = root.findtext("filename") or f"{path.stem}.jpg"
        record = image_lookup.get(Path(filename).name.lower())
        if record is None:
            orphan_label_files.append(str(path))
            return rows
        width, height = record["width"], record["height"]
        for obj in root.findall("object"):
            name = (obj.findtext("name") or "unknown").strip()
            try:
                class_id = class_names.index(name)
            except ValueError:
                class_id = len(class_names) + len({r["class_name"] for r in rows})
            box_node = obj.find("bndbox")
            if box_node is None:
                raise ValueError("Thiếu thẻ bndbox")
            box = tuple(float(box_node.findtext(key)) for key in ("xmin", "ymin", "xmax", "ymax"))
            row = make_annotation(
                record["image_path"], record["split"], class_id, box, width, height
            )
            if class_id >= len(class_names):
                row["class_name"] = name
            rows.append(row)
    except Exception as exc:
        annotation_errors.append({"label_path": str(path), "line": None, "error": str(exc)})
    return rows


def parse_coco_json(path, image_lookup):
    rows = []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        categories = {item["id"]: item["name"] for item in data["categories"]}
        image_map = {item["id"]: item for item in data["images"]}
        for annotation in data["annotations"]:
            try:
                image = image_map[annotation["image_id"]]
                record = image_lookup.get(Path(image["file_name"]).name.lower())
                if record is None:
                    orphan_label_files.append(f"{path}::{image['file_name']}")
                    continue
                x, y, box_w, box_h = map(float, annotation["bbox"])
                class_id = int(annotation["category_id"])
                row = make_annotation(
                    record["image_path"], record["split"],
                    class_id, (x, y, x + box_w, y + box_h),
                    record["width"], record["height"],
                )
                row["class_name"] = categories.get(class_id, row["class_name"])
                rows.append(row)
            except Exception as exc:
                annotation_errors.append({
                    "label_path": str(path), "line": annotation.get("id"), "error": str(exc)
                })
    except Exception as exc:
        annotation_errors.append({"label_path": str(path), "line": None, "error": str(exc)})
    return rows


def parse_csv_annotations(path, image_lookup):
    rows = []
    try:
        frame = pd.read_csv(path)
        columns = {column.lower().strip(): column for column in frame.columns}
        image_col = next((columns[k] for k in ("image_path", "image", "filename", "file_name") if k in columns), None)
        class_col = next((columns[k] for k in ("class_id", "class", "label", "category_id") if k in columns), None)
        if not image_col or not class_col:
            raise ValueError("CSV cần cột ảnh và cột class")
        for index, item in frame.iterrows():
            try:
                record = image_lookup.get(Path(str(item[image_col])).name.lower())
                if record is None:
                    orphan_label_files.append(f"{path}::{item[image_col]}")
                    continue
                class_value = item[class_col]
                try:
                    class_id = int(class_value)
                except (ValueError, TypeError):
                    class_id = class_names.index(str(class_value))
                box_keys = ("xmin", "ymin", "xmax", "ymax")
                if not all(key in columns for key in box_keys):
                    class_only_rows.append(f"{path}:{index + 2}")
                    rows.append(make_annotation(
                        record["image_path"], record["split"], class_id,
                        (np.nan, np.nan, np.nan, np.nan),
                        record["width"], record["height"],
                    ))
                    continue
                box = tuple(float(item[columns[key]]) for key in box_keys)
                if all(0 <= value <= 1 for value in box):
                    box = (
                        box[0] * record["width"], box[1] * record["height"],
                        box[2] * record["width"], box[3] * record["height"],
                    )
                rows.append(make_annotation(
                    record["image_path"], record["split"], class_id, box,
                    record["width"], record["height"],
                ))
            except Exception as exc:
                annotation_errors.append({"label_path": str(path), "line": index + 2, "error": str(exc)})
    except Exception as exc:
        annotation_errors.append({"label_path": str(path), "line": None, "error": str(exc)})
    return rows


print("Đã định nghĩa parser riêng cho YOLO TXT, Pascal VOC XML, COCO JSON và CSV.")
"""
)

markdown("## 4. Đọc ảnh an toàn, đo thuộc tính và phát hiện ảnh trùng")
code(
    r"""
def compute_phash(image):
    # Perceptual hash 64-bit dùng DCT OpenCV; không cần cài thêm imagehash.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(resized)
    low = dct[:8, :8].flatten()
    median = np.median(low[1:])
    bits = low > median
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return f"{value:016x}"


image_paths = sorted(
    p for p in DATASET_DIR.rglob("*")
    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
)
print(f"Tìm thấy {len(image_paths)} file ảnh.")
image_records = []
image_errors = []
image_lookup = {}

for path in tqdm(image_paths, desc="Đọc ảnh và tính thuộc tính"):
    try:
        if path.stat().st_size == 0:
            image_errors.append({"image_path": str(path), "error": "File có kích thước 0 byte"})
            continue
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None or image.size == 0:
            image_errors.append({"image_path": str(path), "error": "cv2.imread trả về None hoặc ảnh rỗng"})
            continue
        height, width = image.shape[:2]
        if width <= 0 or height <= 0:
            image_errors.append({"image_path": str(path), "error": "Kích thước ảnh không hợp lệ"})
            continue
        if image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1):
            gray = image if image.ndim == 2 else image[:, :, 0]
            mean_rgb = (float(np.mean(image)),) * 3
            channels = 1
        else:
            bgr = image[:, :, :3]
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            mean_bgr = cv2.mean(bgr)[:3]
            mean_rgb = (mean_bgr[2], mean_bgr[1], mean_bgr[0])
            channels = int(bgr.shape[2])
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        residual = gray.astype(np.float32) - blurred.astype(np.float32)
        digest = hashlib.md5(path.read_bytes()).hexdigest()
        record = {
            "image_path": str(path),
            "filename": path.name,
            "split": split_by_name.get(path.name.lower(), "unknown"),
            "extension": path.suffix.lower(),
            "width": int(width), "height": int(height),
            "aspect_ratio": float(width / height),
            "color_channels": channels,
            "color_mode": "gray" if channels == 1 else "RGB",
            "mean_r": mean_rgb[0], "mean_g": mean_rgb[1], "mean_b": mean_rgb[2],
            "mean_brightness": float(np.mean(gray)),
            "contrast_std": float(np.std(gray)),
            "blur_variance": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
            "noise_std": float(np.std(residual)),
            "md5": digest,
            "phash": compute_phash(bgr if channels == 3 else gray),
        }
        image_records.append(record)
        image_lookup[path.name.lower()] = record
        image_lookup[path.stem.lower()] = record
    except Exception as exc:
        image_errors.append({"image_path": str(path), "error": f"{type(exc).__name__}: {exc}"})

images_df = pd.DataFrame(image_records)
if images_df.empty:
    raise RuntimeError("Không đọc được ảnh nào; không thể tiếp tục phân tích.")

print(f"Ảnh đọc được: {len(images_df)}; ảnh lỗi: {len(image_errors)}")
print("Số ảnh theo split:")
display(images_df["split"].value_counts(dropna=False).rename_axis("split").to_frame("image_count"))
print("Định dạng ảnh:")
display(images_df["extension"].value_counts().rename_axis("extension").to_frame("image_count"))
"""
)

markdown("## 5. Parse nhãn, thống kê bbox và kiểm tra chất lượng")
code(
    r"""
annotation_rows = []
labeled_image_paths = set()
if ANNOTATION_FORMAT == "yolo_txt":
    for label_path in tqdm(annotation_files, desc="Đọc nhãn YOLO"):
        image_record = image_lookup.get(label_path.stem.lower())
        if image_record is None:
            orphan_label_files.append(str(label_path))
            continue
        labeled_image_paths.add(image_record["image_path"])
        annotation_rows.extend(parse_yolo_file(label_path, image_record))
elif ANNOTATION_FORMAT == "pascal_voc_xml":
    for label_path in tqdm(annotation_files, desc="Đọc nhãn Pascal VOC"):
        image_record = image_lookup.get(label_path.stem.lower())
        if image_record is not None:
            labeled_image_paths.add(image_record["image_path"])
        annotation_rows.extend(parse_voc_xml(label_path, image_lookup))
elif ANNOTATION_FORMAT == "coco_json":
    for label_path in annotation_files:
        try:
            coco_data = json.loads(label_path.read_text(encoding="utf-8"))
            for image_entry in coco_data.get("images", []):
                image_record = image_lookup.get(Path(image_entry["file_name"]).name.lower())
                if image_record is not None:
                    labeled_image_paths.add(image_record["image_path"])
        except Exception as exc:
            annotation_errors.append({"label_path": str(label_path), "line": None, "error": str(exc)})
        annotation_rows.extend(parse_coco_json(label_path, image_lookup))
elif ANNOTATION_FORMAT == "csv":
    for label_path in annotation_files:
        annotation_rows.extend(parse_csv_annotations(label_path, image_lookup))
    labeled_image_paths.update(row["image_path"] for row in annotation_rows)
elif ANNOTATION_FORMAT == "class_only_txt_or_unknown":
    for label_path in tqdm(annotation_files, desc="Đọc nhãn class-only"):
        image_record = image_lookup.get(label_path.stem.lower())
        if image_record is None:
            orphan_label_files.append(str(label_path))
            continue
        labeled_image_paths.add(image_record["image_path"])
        try:
            for line in label_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.strip():
                    class_id = int(line.split()[0])
                    class_only_rows.append(str(label_path))
                    annotation_rows.append(make_annotation(
                        image_record["image_path"], image_record["split"], class_id,
                        (np.nan, np.nan, np.nan, np.nan),
                        image_record["width"], image_record["height"],
                    ))
        except Exception as exc:
            annotation_errors.append({"label_path": str(label_path), "line": None, "error": str(exc)})

annotations_df = pd.DataFrame(annotation_rows, columns=ANNOTATION_COLUMNS)
if not annotations_df.empty:
    annotations_df["class_id"] = pd.to_numeric(annotations_df["class_id"], errors="coerce")
    for column in ("xmin", "ymin", "xmax", "ymax", "img_w", "img_h"):
        annotations_df[column] = pd.to_numeric(annotations_df[column], errors="coerce")

image_keys_with_boxes = (
    set(annotations_df["image_path"]) | labeled_image_paths
    if not annotations_df.empty else labeled_image_paths
)
image_paths_set = set(images_df["image_path"])
unlabeled_images = sorted(image_paths_set - image_keys_with_boxes)

if not annotations_df.empty:
    annotations_df["bbox_width"] = annotations_df["xmax"] - annotations_df["xmin"]
    annotations_df["bbox_height"] = annotations_df["ymax"] - annotations_df["ymin"]
    annotations_df["bbox_area"] = annotations_df["bbox_width"] * annotations_df["bbox_height"]
    annotations_df["bbox_area_ratio"] = (
        annotations_df["bbox_area"]
        / (annotations_df["img_w"] * annotations_df["img_h"])
    )
    annotations_df["bbox_aspect_ratio"] = annotations_df["bbox_width"] / annotations_df["bbox_height"]
    bbox_rows_mask = annotations_df[["xmin", "ymin", "xmax", "ymax"]].notna().all(axis=1)
    invalid_bbox = (
        (annotations_df["xmin"] < 0) | (annotations_df["ymin"] < 0)
        | (annotations_df["xmax"] > annotations_df["img_w"])
        | (annotations_df["ymax"] > annotations_df["img_h"])
        | (annotations_df["bbox_width"] <= 0)
        | (annotations_df["bbox_height"] <= 0)
    ) & bbox_rows_mask
    tiny_bbox = (
        (annotations_df["bbox_width"] < 4)
        | (annotations_df["bbox_height"] < 4)
        | (annotations_df["bbox_area_ratio"] < 0.0001)
    ) & bbox_rows_mask
    bbox_errors_df = annotations_df.loc[invalid_bbox].copy()
    tiny_boxes_df = annotations_df.loc[tiny_bbox & ~invalid_bbox].copy()
    valid_box_mask = bbox_rows_mask & ~invalid_bbox
else:
    bbox_rows_mask = pd.Series(False, index=annotations_df.index)
    invalid_bbox = pd.Series(False, index=annotations_df.index)
    valid_box_mask = pd.Series(False, index=annotations_df.index)
    bbox_errors_df = pd.DataFrame(columns=ANNOTATION_COLUMNS)
    tiny_boxes_df = pd.DataFrame(columns=ANNOTATION_COLUMNS)

print(f"Định dạng nhãn: {ANNOTATION_FORMAT}")
print(f"Số nhãn parse được: {len(annotations_df)}")
print(f"Số bounding box: {int(bbox_rows_mask.sum())}")
print(f"Ảnh không có bbox: {len(unlabeled_images)}")
print(f"File nhãn không có ảnh tương ứng: {len(orphan_label_files)}")
print(f"Dòng nhãn lỗi: {len(annotation_errors)}")
print(f"Bbox lỗi: {len(bbox_errors_df)}; bbox rất nhỏ: {len(tiny_boxes_df)}")
print("Số ảnh theo split (unknown nghĩa là chưa có manifest):")
display(images_df["split"].value_counts(dropna=False).rename_axis("split").to_frame("image_count"))
"""
)

markdown("### 5.1. Tìm ảnh trùng chính xác và ảnh gần trùng")
code(
    r"""
def collect_duplicate_groups(frame, column, max_hamming=None):
    groups = []
    if column == "md5":
        for value, group in frame.groupby(column):
            if len(group) > 1:
                groups.append(group["image_path"].tolist())
        return groups

    # Union-find gom các ảnh có pHash cách nhau không quá ngưỡng Hamming.
    values = frame[column].tolist()
    parent = list(range(len(values)))

    def find(item):
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(first, second):
        root_a, root_b = find(first), find(second)
        if root_a != root_b:
            parent[root_b] = root_a

    hashes = [int(value, 16) for value in values]
    for i in tqdm(range(len(hashes)), desc="So sánh perceptual hash"):
        for j in range(i + 1, len(hashes)):
            if (hashes[i] ^ hashes[j]).bit_count() <= max_hamming:
                union(i, j)
    components = {}
    for index in range(len(values)):
        components.setdefault(find(index), []).append(index)
    for indices in components.values():
        if len(indices) > 1:
            groups.append(frame.iloc[indices]["image_path"].tolist())
    return groups


exact_duplicate_groups = collect_duplicate_groups(images_df, "md5")
near_duplicate_groups = collect_duplicate_groups(images_df, "phash", max_hamming=6)

def duplicate_group_rows(groups, kind):
    rows = []
    for group_id, paths in enumerate(groups, start=1):
        subsets = images_df[images_df["image_path"].isin(paths)]
        splits = sorted(set(subsets["split"].astype(str)))
        for path in paths:
            rows.append({
                "duplicate_type": kind, "group_id": group_id,
                "image_path": path, "split": images_df.loc[
                    images_df["image_path"] == path, "split"
                ].iloc[0],
                "cross_split": len([s for s in splits if s != "unknown"]) > 1,
            })
    return rows


duplicate_rows = (
    duplicate_group_rows(exact_duplicate_groups, "md5_exact")
    + duplicate_group_rows(near_duplicate_groups, "phash_near")
)
duplicates_df = pd.DataFrame(
    duplicate_rows,
    columns=["duplicate_type", "group_id", "image_path", "split", "cross_split"],
)
cross_split_duplicates = (
    int(duplicates_df.drop_duplicates(["duplicate_type", "group_id"])["cross_split"].sum())
    if not duplicates_df.empty else 0
)
print(f"Nhóm trùng MD5: {len(exact_duplicate_groups)}")
print(f"Nhóm gần trùng pHash (khoảng cách <= 6): {len(near_duplicate_groups)}")
print(f"Nhóm trùng/gần trùng có nguy cơ giao split: {cross_split_duplicates}")
"""
)

markdown("## 6. Phân bố lớp, kích thước và thống kê ảnh")
code(
    r"""
box_counts = (
    annotations_df.loc[bbox_rows_mask].groupby("class_id").size()
    if not annotations_df.empty else pd.Series(dtype=int)
)
image_counts = (
    annotations_df.groupby("class_id")["image_path"].nunique()
    if not annotations_df.empty else pd.Series(dtype=int)
)
all_class_ids = sorted(set(box_counts.index.tolist()) | set(range(len(class_names))))
class_stats = pd.DataFrame({"class_id": all_class_ids})
class_stats["class_name"] = class_stats["class_id"].map(class_label)
class_stats["image_count"] = class_stats["class_id"].map(image_counts).fillna(0).astype(int)
class_stats["bbox_count"] = class_stats["class_id"].map(box_counts).fillna(0).astype(int)
class_stats["bbox_percent"] = (
    class_stats["bbox_count"] / max(int(class_stats["bbox_count"].sum()), 1) * 100
)
class_stats["data_level"] = pd.cut(
    class_stats["image_count"],
    bins=[-1, 29, 99, np.inf],
    labels=["Rất ít (<30)", "Ít (30-99)", "Đủ dữ liệu (>=100)"],
)

if not annotations_df.empty and bbox_rows_mask.any():
    crop_color_records = []
    for row in tqdm(
        annotations_df.loc[bbox_rows_mask].itertuples(index=False),
        total=int(bbox_rows_mask.sum()),
        desc="Tính mean RGB crop theo lớp",
    ):
        try:
            image = cv2.imread(row.image_path, cv2.IMREAD_COLOR)
            if image is None:
                continue
            x1 = max(0, int(np.floor(row.xmin)))
            y1 = max(0, int(np.floor(row.ymin)))
            x2 = min(image.shape[1], int(np.ceil(row.xmax)))
            y2 = min(image.shape[0], int(np.ceil(row.ymax)))
            crop = image[y1:y2, x1:x2]
            if crop.size:
                mean_b, mean_g, mean_r = cv2.mean(crop)[:3]
                crop_color_records.append({
                    "class_id": row.class_id,
                    "mean_r": mean_r, "mean_g": mean_g, "mean_b": mean_b,
                })
        except Exception as exc:
            annotation_errors.append({
                "label_path": row.image_path, "line": None,
                "error": f"Không tính được mean RGB crop: {exc}",
            })
    color_by_class = pd.DataFrame(crop_color_records).groupby("class_id")[
        ["mean_r", "mean_g", "mean_b"]
    ].mean()
    class_stats = class_stats.merge(color_by_class, on="class_id", how="left")
else:
    class_stats[["mean_r", "mean_g", "mean_b"]] = np.nan

class_stats = class_stats.sort_values("bbox_count", ascending=False)
class_stats.to_csv(OUTPUT_DIR / "class_stats.csv", index=False, encoding="utf-8-sig")
images_df.to_csv(OUTPUT_DIR / "image_metadata.csv", index=False, encoding="utf-8-sig")
annotations_df[ANNOTATION_COLUMNS].to_csv(
    OUTPUT_DIR / "annotations_clean.csv", index=False, encoding="utf-8-sig"
)

print("Thống kê số bbox / ảnh theo lớp:")
display(class_stats.head(20))
print("Kích thước ảnh:")
display(images_df[["width", "height", "aspect_ratio"]].describe().T)
print("Kích thước phổ biến nhất:")
display(
    images_df.groupby(["width", "height"]).size()
    .sort_values(ascending=False).head(10).rename("image_count").reset_index()
)

valid_counts = class_stats.loc[class_stats["image_count"] > 0, "image_count"]
imbalance_ratio = (
    float(valid_counts.max() / valid_counts.min()) if len(valid_counts) > 1 else np.nan
)
rarest_classes = class_stats[class_stats["image_count"] > 0].nsmallest(10, "image_count")
print(f"Imbalance ratio (ảnh/lớp): {imbalance_ratio:.2f}" if np.isfinite(imbalance_ratio) else "Chưa đủ dữ liệu để tính imbalance ratio.")
display(rarest_classes[["class_id", "class_name", "image_count", "bbox_count", "data_level"]])
"""
)

markdown("## 7. Biểu đồ phân tích phân bố")
code(
    r"""
def save_figure(filename):
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()


plt.figure(figsize=(16, 7))
ordered = class_stats.sort_values("bbox_count", ascending=False)
colors = ["#d9534f" if count < 30 else "#4c78a8" for count in ordered["image_count"]]
sns.barplot(data=ordered, x="class_name", y="bbox_count", hue="class_name",
            palette=colors, legend=False)
plt.title("Phân bố số bounding box theo lớp (đỏ: lớp dưới 30 ảnh)")
plt.xlabel("Lớp biển báo")
plt.ylabel("Số bounding box")
plt.xticks(rotation=90, fontsize=8)
save_figure("class_distribution.png")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.histplot(images_df["width"], bins=30, ax=axes[0], color="#4c78a8")
axes[0].set(title="Phân bố chiều rộng ảnh", xlabel="Chiều rộng (pixel)", ylabel="Số ảnh")
sns.histplot(images_df["height"], bins=30, ax=axes[1], color="#f58518")
axes[1].set(title="Phân bố chiều cao ảnh", xlabel="Chiều cao (pixel)", ylabel="Số ảnh")
save_figure("image_dimensions_histogram.png")

plt.figure(figsize=(8, 6))
sns.scatterplot(data=images_df, x="width", y="height", hue="split", alpha=0.65)
plt.title("Chiều rộng và chiều cao ảnh")
plt.xlabel("Chiều rộng (pixel)")
plt.ylabel("Chiều cao (pixel)")
save_figure("image_width_height_scatter.png")

if valid_box_mask.any():
    plt.figure(figsize=(9, 6))
    sns.histplot(
        annotations_df.loc[valid_box_mask, "bbox_area_ratio"].clip(lower=0),
        bins=40, log_scale=(True, False),
    )
    plt.title("Tỉ lệ diện tích biển báo trên diện tích ảnh")
    plt.xlabel("Diện tích bbox / diện tích ảnh (thang log)")
    plt.ylabel("Số bounding box")
    save_figure("bbox_area_ratio_histogram.png")

    bbox_per_image = annotations_df.loc[bbox_rows_mask].groupby("image_path").size().reindex(
        images_df["image_path"], fill_value=0
    )
    plt.figure(figsize=(8, 5))
    sns.histplot(bbox_per_image, bins=np.arange(0, max(2, bbox_per_image.max() + 2)) - 0.5)
    plt.title("Số biển báo trên mỗi ảnh")
    plt.xlabel("Số bounding box")
    plt.ylabel("Số ảnh")
    save_figure("boxes_per_image_histogram.png")

    centers = annotations_df.loc[valid_box_mask].assign(
        center_x=(annotations_df["xmin"] + annotations_df["xmax"]) / (2 * annotations_df["img_w"]),
        center_y=(annotations_df["ymin"] + annotations_df["ymax"]) / (2 * annotations_df["img_h"]),
    )
    plt.figure(figsize=(8, 6))
    sns.histplot(data=centers, x="center_x", y="center_y", bins=25, pmax=0.95, cmap="mako")
    plt.title("Mật độ vị trí tâm biển báo")
    plt.xlabel("Tâm ngang (chuẩn hóa)")
    plt.ylabel("Tâm dọc (chuẩn hóa)")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    save_figure("bbox_center_heatmap.png")

for column, title, filename, color in [
    ("mean_brightness", "Độ sáng ảnh", "brightness_distribution.png", "#f2cf5b"),
    ("contrast_std", "Độ tương phản ảnh", "contrast_distribution.png", "#b279a2"),
    ("blur_variance", "Độ nét ảnh (variance Laplacian)", "blur_distribution.png", "#54a24b"),
]:
    plt.figure(figsize=(8, 5))
    sns.histplot(images_df[column].dropna(), bins=40, color=color)
    plt.title(f"Phân bố {title.lower()}")
    plt.xlabel(title)
    plt.ylabel("Số ảnh")
    save_figure(filename)

plt.figure(figsize=(8, 5))
sns.histplot(images_df["noise_std"].dropna(), bins=40, color="#e45756")
plt.title("Ước lượng nhiễu ảnh")
plt.xlabel("Độ lệch chuẩn phần dư sau Gaussian blur")
plt.ylabel("Số ảnh")
save_figure("noise_distribution.png")
"""
)

markdown("## 8. Trực quan hóa crop theo lớp, ảnh gốc và kích thước bbox")
code(
    r"""
def safe_image(path):
    try:
        return cv2.imread(str(path), cv2.IMREAD_COLOR)
    except Exception:
        return None


def safe_filename(value):
    cleaned = re.sub(r"[^\w.-]+", "_", str(value), flags=re.UNICODE).strip("_.")
    return cleaned[:100] or "unknown_class"


sampled_rows = []
for class_id, group in tqdm(annotations_df.groupby("class_id"), desc="Tạo crop từng lớp"):
    valid = group[
        (group["bbox_width"] > 0) & (group["bbox_height"] > 0)
        & (group["xmin"] >= 0) & (group["ymin"] >= 0)
        & (group["xmax"] <= group["img_w"]) & (group["ymax"] <= group["img_h"])
    ]
    if valid.empty:
        continue
    samples = valid.sample(n=min(6, len(valid)), random_state=SEED)
    sampled_rows.append(samples)
    fig, axes = plt.subplots(1, len(samples), figsize=(3 * len(samples), 3.5))
    axes = np.atleast_1d(axes)
    for axis, (_, row) in zip(axes, samples.iterrows()):
        image = safe_image(row["image_path"])
        if image is None:
            axis.set_title("Không đọc được ảnh")
            axis.axis("off")
            continue
        x1, y1, x2, y2 = [int(round(row[k])) for k in ("xmin", "ymin", "xmax", "ymax")]
        crop = image[max(0, y1):min(image.shape[0], y2), max(0, x1):min(image.shape[1], x2)]
        if crop.size == 0:
            axis.set_title("Crop rỗng")
        else:
            axis.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            axis.set_title(f"{crop.shape[1]}×{crop.shape[0]} px")
        axis.axis("off")
    class_name = class_label(class_id)
    fig.suptitle(f"Mẫu crop — {class_name}")
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "samples_per_class" / f"{int(class_id):03d}_{safe_filename(class_name)}.png",
        dpi=150, bbox_inches="tight",
    )
    plt.close(fig)

# Ảnh tổng hợp: mỗi lớp một hàng, tối đa sáu crop trên một hàng.
if sampled_rows:
    columns = 6
    fig, axes = plt.subplots(
        len(sampled_rows), columns,
        figsize=(columns * 2.2, max(3, len(sampled_rows) * 1.8)),
        squeeze=False,
    )
    for row_index, samples in enumerate(sampled_rows):
        for column_index, (_, row) in enumerate(samples.iterrows()):
            axis = axes[row_index, column_index]
            image = safe_image(row["image_path"])
            if image is not None:
                x1, y1, x2, y2 = [int(round(row[k])) for k in ("xmin", "ymin", "xmax", "ymax")]
                crop = image[max(0, y1):min(image.shape[0], y2), max(0, x1):min(image.shape[1], x2)]
                if crop.size:
                    axis.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                    axis.set_title(f"{crop.shape[1]}×{crop.shape[0]} px", fontsize=7)
            if column_index == 0:
                axis.set_ylabel(class_label(samples.iloc[0]["class_id"]), fontsize=7)
            axis.axis("off")
        for column_index in range(len(samples), columns):
            axes[row_index, column_index].axis("off")
    fig.suptitle("Ảnh tổng hợp — mỗi hàng là một lớp, tối đa sáu crop")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "class_samples_overview.png", dpi=100, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def draw_box(ax, row):
    image = safe_image(row["image_path"])
    if image is None:
        ax.set_title("Không đọc được ảnh")
        ax.axis("off")
        return
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    ax.imshow(rgb)
    x1, y1, x2, y2 = [row[k] for k in ("xmin", "ymin", "xmax", "ymax")]
    ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color="red", linewidth=2))
    ax.set_title(class_label(row["class_id"]), fontsize=8)
    ax.axis("off")


if valid_box_mask.any():
    box_annotations = annotations_df.loc[valid_box_mask]
    random_images = box_annotations["image_path"].drop_duplicates().sample(
        n=min(20, box_annotations["image_path"].nunique()), random_state=SEED
    )
    selected_paths = list(random_images)
    fig, axes = plt.subplots(4, 5, figsize=(18, 13))
    for ax, path in zip(axes.ravel(), selected_paths):
        image = safe_image(path)
        if image is None:
            ax.set_title("Không đọc được ảnh")
            ax.axis("off")
            continue
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        rows = box_annotations[box_annotations["image_path"] == path]
        for _, row in rows.iterrows():
            x1, y1, x2, y2 = [row[k] for k in ("xmin", "ymin", "xmax", "ymax")]
            ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color="red", linewidth=1.5))
            ax.text(x1, y1, class_label(row["class_id"]), color="white", fontsize=6,
                    bbox={"facecolor": "red", "alpha": 0.7, "pad": 1})
        ax.axis("off")
    for ax in axes.ravel()[len(selected_paths):]:
        ax.axis("off")
    fig.suptitle("20 ảnh ngẫu nhiên có bounding box")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "random_images_with_boxes.png", dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    valid_boxes = annotations_df.loc[bbox_rows_mask & ~invalid_bbox].copy()
    smallest = valid_boxes.nsmallest(10, "bbox_area")
    largest = valid_boxes.nlargest(10, "bbox_area")
    fig, axes = plt.subplots(2, 10, figsize=(20, 6))
    for ax, (_, row) in zip(axes[0], smallest.iterrows()):
        draw_box(ax, row)
        ax.set_title(f"Nhỏ: {row['bbox_width']:.0f}×{row['bbox_height']:.0f}px", fontsize=7)
    for ax, (_, row) in zip(axes[1], largest.iterrows()):
        draw_box(ax, row)
        ax.set_title(f"Lớn: {row['bbox_width']:.0f}×{row['bbox_height']:.0f}px", fontsize=7)
    for ax in list(axes[0])[len(smallest):] + list(axes[1])[len(largest):]:
        ax.axis("off")
    fig.suptitle("So sánh 10 bbox nhỏ nhất và 10 bbox lớn nhất theo diện tích")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "bbox_size_extremes.png", dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)
"""
)

markdown("## 9. Tự động tìm các trường hợp khó")
code(
    r"""
def show_hard_images(frame, title, filename, label_column=None, ascending=True, limit=9):
    chosen = frame.sort_values(label_column, ascending=ascending).head(limit) if label_column else frame.head(limit)
    if chosen.empty:
        print(f"Không có mẫu cho: {title}")
        return
    columns = 3
    rows = int(np.ceil(len(chosen) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(12, rows * 3.6))
    axes = np.atleast_1d(axes).ravel()
    for ax, (_, record) in zip(axes, chosen.iterrows()):
        image = safe_image(record["image_path"])
        if image is not None:
            ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            ax.set_title(
                f"{Path(record['image_path']).name}\n"
                f"{label_column}: {record[label_column]:.2f}" if label_column else Path(record["image_path"]).name,
                fontsize=8,
            )
        else:
            ax.set_title("Không đọc được ảnh")
        ax.axis("off")
    for ax in axes[len(chosen):]:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "hard_cases" / filename, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)


show_hard_images(images_df, "Ảnh mờ nhất (variance of Laplacian thấp)", "blurriest.png", "blur_variance", True)
show_hard_images(images_df, "Ảnh thiếu sáng nhất", "darkest.png", "mean_brightness", True)
show_hard_images(images_df, "Ảnh sáng nhất", "brightest.png", "mean_brightness", False)
show_hard_images(images_df, "Ảnh nhiễu nhất (ước lượng Gaussian residual)", "noisiest.png", "noise_std", False)

if not annotations_df.empty:
    # Tỉ lệ bbox bất thường chỉ là proxy hình học, không phải ước lượng trực tiếp góc nghiêng.
    tilted_proxy = annotations_df[
        annotations_df["bbox_aspect_ratio"].notna()
        & ((annotations_df["bbox_aspect_ratio"] < 0.5) | (annotations_df["bbox_aspect_ratio"] > 2.0))
    ].copy()
    show_hard_images(
        tilted_proxy, "BBox có tỉ lệ khung hình bất thường (proxy; không đo góc nghiêng)",
        "unusual_bbox_aspect_proxy.png", "bbox_aspect_ratio", True,
    )
    counts_per_image = annotations_df.loc[bbox_rows_mask].groupby("image_path").size()
    multi_paths = counts_per_image[counts_per_image >= 3].index
    multi_df = images_df[images_df["image_path"].isin(multi_paths)].copy()
    multi_df["bbox_count"] = multi_df["image_path"].map(counts_per_image)
    show_hard_images(multi_df, "Ảnh có từ 3 biển báo trở lên", "multiple_signs.png", "bbox_count", False)
"""
)

markdown("## 10. Kết luận mức độ phù hợp cho YOLO, CNN và HOG+SVC")
code(
    r"""
total_images = len(images_df)
total_boxes = int(bbox_rows_mask.sum())
has_boxes = total_boxes > 0
box_image_coverage = (
annotations_df.loc[bbox_rows_mask, "image_path"].nunique() / max(total_images, 1)
if has_boxes else 0.0
)
invalid_count = len(bbox_errors_df)
small_count = len(tiny_boxes_df)
classes_below_30 = int((class_stats["image_count"] < 30).sum())
classes_below_100 = int(
    ((class_stats["image_count"] > 0) & (class_stats["image_count"] < 100)).sum()
)
minimum_crop_side = (
    float(min(
        annotations_df.loc[valid_box_mask, "bbox_width"].min(),
        annotations_df.loc[valid_box_mask, "bbox_height"].min(),
    ))
    if valid_box_mask.any() else 0.0
)

conclusions = []
if has_boxes:
    conclusions.append(
        f"- **YOLO:** tìm thấy {total_boxes:,} bbox trên {annotations_df['image_path'].nunique():,} ảnh "
        f"(độ phủ ảnh {box_image_coverage:.1%}); bbox có thể chuyển sang định dạng YOLO chuẩn hóa "
        f"từ tọa độ pixel. Bbox lỗi: {invalid_count:,}; bbox rất nhỏ: {small_count:,}. "
        + ("Cần sửa/loại bbox lỗi trước huấn luyện." if invalid_count else "Không phát hiện bbox lỗi theo các kiểm tra cơ bản.")
    )
else:
    conclusions.append(
        "- **YOLO:** chưa tìm thấy bounding box hợp lệ. Nếu nhãn chỉ có class, chưa đủ dữ liệu cho detection; "
        "cần bổ sung bbox trước khi huấn luyện YOLO."
    )

conclusions.append(
    f"- **CNN classification:** "
    + (f"có thể crop biển báo từ bbox để tạo tập phân loại ({total_boxes:,} crop tiềm năng). "
       if has_boxes else "chưa thể crop biển báo từ bbox vì nhãn bbox chưa được xác nhận. ")
    + f"{classes_below_100} lớp có dưới 100 ảnh và {classes_below_30} lớp có dưới 30 ảnh; "
    "cân nhắc augmentation có kiểm soát hoặc class weighting."
)
conclusions.append(
    f"- **HOG+SVC:** "
    + (f"cạnh bbox nhỏ nhất khoảng {minimum_crop_side:.1f}px; " if has_boxes else "chưa có bbox để đánh giá crop; ")
    + ("resize crop về 64×64 grayscale là cấu hình khởi đầu hợp lý; "
       "crop quá nhỏ cần kiểm tra chất lượng trước khi phóng to. "
       if has_boxes else "chưa thể đánh giá kích thước crop.")
    + f"{classes_below_30} lớp có ít hơn 30 ảnh. HOG+SVC chỉ phân loại crop; để phát hiện trên ảnh gốc cần thêm sliding window hoặc selective search."
)
conclusions.append(
    "- **Chia dữ liệu:** dùng train/val/test theo stratified split trên class khi phù hợp; "
    "gom ảnh trùng MD5 và gần trùng pHash vào cùng một split trước khi chia để giảm leakage. "
    "Không dùng test để chọn mô hình/siêu tham số."
)

for conclusion in conclusions:
    print(conclusion)
"""
)

markdown("## 11. Xuất báo cáo Markdown/JSON và các bảng chất lượng dữ liệu")
code(
    r'''
def markdown_table(frame, index=False):
    # Tự dựng bảng Markdown để notebook không cần phụ thuộc gói tabulate.
    if frame.empty:
        return "_Không có dữ liệu._"
    values = frame.copy()
    if index:
        values.insert(0, "index", values.index)
    values = values.fillna("").astype(str).apply(
        lambda column: column.str.replace("|", r"\|", regex=False)
    )
    headers = list(values.columns)
    rows = values.values.tolist()
    return "\n".join(
        ["| " + " | ".join(headers) + " |",
         "| " + " | ".join("---" for _ in headers) + " |"]
        + ["| " + " | ".join(row) + " |" for row in rows]
    )


common_sizes = (
    images_df.groupby(["width", "height"]).size()
    .sort_values(ascending=False).head(10).rename("image_count").reset_index()
)
dataset_report = f"""# Báo cáo khảo sát dataset

## Tóm tắt
- Dataset: `{DATASET_DIR}`
- Định dạng annotation phát hiện: **{ANNOTATION_FORMAT}**
- Tổng số file ảnh: **{len(image_paths):,}**
- Ảnh đọc được: **{len(images_df):,}**; ảnh lỗi: **{len(image_errors):,}**
- Số lớp trong danh sách lớp: **{len(class_names):,}**; số lớp có bbox: **{annotations_df['class_id'].nunique() if not annotations_df.empty else 0:,}**
- Tổng số bbox: **{len(annotations_df):,}**
- Dataset có bbox: **{'Có' if has_boxes else 'Không xác nhận được'}**
- Tỉ lệ ảnh có bbox: **{box_image_coverage:.1%}**

## Split và định dạng ảnh

{markdown_table(images_df['split'].value_counts(dropna=False).rename_axis('split').reset_index(name='image_count'))}

{markdown_table(images_df['extension'].value_counts().rename_axis('extension').reset_index(name='image_count'))}

## Kích thước ảnh

{markdown_table(images_df[['width', 'height', 'aspect_ratio']].describe().round(2), index=True)}

### 10 kích thước phổ biến nhất

{markdown_table(common_sizes)}

## Đánh giá mô hình

{chr(10).join(conclusions)}
"""

quality_report = f"""# Báo cáo chất lượng dữ liệu

## Nhãn và ảnh
- Ảnh không có bbox: **{len(unlabeled_images):,}**
- Nhãn không có ảnh tương ứng: **{len(orphan_label_files):,}**
- Dòng nhãn lỗi khi parse: **{len(annotation_errors):,}**
- Bbox ngoài biên/không hợp lệ: **{len(bbox_errors_df):,}**
- Bbox rất nhỏ (cạnh < 4 px hoặc diện tích < 0.01% ảnh): **{len(tiny_boxes_df):,}**
- Ảnh lỗi/không đọc được: **{len(image_errors):,}**

## Ảnh trùng và rò rỉ dữ liệu
- Nhóm trùng chính xác MD5: **{len(exact_duplicate_groups):,}**
- Nhóm gần trùng pHash (Hamming <= 6): **{len(near_duplicate_groups):,}**
- Nhóm trùng/gần trùng giao nhiều split: **{cross_split_duplicates:,}**
- Cảnh báo: các nhóm trùng cần được gom vào cùng split để tránh leakage.

## Mất cân bằng lớp
- Imbalance ratio theo số ảnh/lớp: **{f'{imbalance_ratio:.2f}' if np.isfinite(imbalance_ratio) else 'Không đủ dữ liệu'}**
- Lớp dưới 100 ảnh: **{classes_below_100}**
- Lớp dưới 30 ảnh: **{classes_below_30}**

### 10 lớp ít mẫu nhất (trong các lớp có mẫu)

{markdown_table(rarest_classes[['class_id', 'class_name', 'image_count', 'bbox_count']], index=False)}

## Các tệp chi tiết
- `image_errors.csv`: danh sách ảnh lỗi.
- `annotation_errors.csv`: lỗi parser annotation.
- `orphan_labels.csv`: nhãn không ghép được với ảnh.
- `unlabeled_images.csv`: ảnh không có annotation bbox.
- `bbox_errors.csv`: bbox ngoài ảnh hoặc không hợp lệ.
- `tiny_boxes.csv`: bbox nhỏ cần rà soát.
- `duplicate_groups.csv`: nhóm ảnh trùng/gần trùng và split liên quan.
"""

(OUTPUT_DIR / "dataset_report.md").write_text(dataset_report, encoding="utf-8")
(OUTPUT_DIR / "data_quality_report.md").write_text(quality_report, encoding="utf-8")

pd.DataFrame(image_errors, columns=["image_path", "error"]).to_csv(
    OUTPUT_DIR / "image_errors.csv", index=False, encoding="utf-8-sig"
)
pd.DataFrame(annotation_errors, columns=["label_path", "line", "error"]).to_csv(
    OUTPUT_DIR / "annotation_errors.csv", index=False, encoding="utf-8-sig"
)
pd.DataFrame({"label_path": orphan_label_files}).to_csv(
    OUTPUT_DIR / "orphan_labels.csv", index=False, encoding="utf-8-sig"
)
pd.DataFrame({"image_path": unlabeled_images}).to_csv(
    OUTPUT_DIR / "unlabeled_images.csv", index=False, encoding="utf-8-sig"
)
bbox_errors_df.to_csv(OUTPUT_DIR / "bbox_errors.csv", index=False, encoding="utf-8-sig")
tiny_boxes_df.to_csv(OUTPUT_DIR / "tiny_boxes.csv", index=False, encoding="utf-8-sig")
duplicates_df.to_csv(OUTPUT_DIR / "duplicate_groups.csv", index=False, encoding="utf-8-sig")

summary = {
    "dataset_dir": str(DATASET_DIR),
    "annotation_format": ANNOTATION_FORMAT,
    "image_file_count": len(image_paths),
    "readable_image_count": len(images_df),
    "image_error_count": len(image_errors),
    "class_count_from_names": len(class_names),
    "bbox_count": len(annotations_df),
    "bbox_image_coverage": box_image_coverage,
    "unlabeled_image_count": len(unlabeled_images),
    "orphan_label_count": len(orphan_label_files),
    "invalid_bbox_count": len(bbox_errors_df),
    "tiny_bbox_count": len(tiny_boxes_df),
    "md5_duplicate_groups": len(exact_duplicate_groups),
    "phash_near_duplicate_groups": len(near_duplicate_groups),
    "cross_split_duplicate_groups": cross_split_duplicates,
    "imbalance_ratio": imbalance_ratio if np.isfinite(imbalance_ratio) else None,
    "conclusions": conclusions,
}
(OUTPUT_DIR / "summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
)

print(dataset_report)
print(f"\nHoàn tất. Tất cả kết quả được lưu tại: {OUTPUT_DIR}")
'''
)

notebook = nbformat.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.10+"},
    },
)
nbformat.validate(notebook)
destination = Path(__file__).parent / "dataset" / "stage1_dataset_analysis.ipynb"
nbformat.write(notebook, destination)
print(f"Created {destination} with {len(cells)} cells.")
