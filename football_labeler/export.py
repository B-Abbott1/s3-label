"""Export annotations to YOLO and COCO formats."""

from __future__ import annotations

import json
import os
import shutil
from typing import Any

from annotation_store import CLASS_LABELS


def export_yolo(
    annotations: dict[str, list[dict[str, Any]]],
    input_dir: str,
    output_dir: str,
) -> dict[str, Any]:
    """Export YOLO dataset: images/, labels/, classes.txt."""
    images_dir = os.path.join(output_dir, "images")
    labels_dir = os.path.join(output_dir, "labels")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)

    classes_path = os.path.join(output_dir, "classes.txt")
    with open(classes_path, "w", encoding="utf-8") as f:
        f.write("\n".join(CLASS_LABELS) + "\n")

    exported_frames = 0
    exported_boxes = 0

    for filename, anns in sorted(annotations.items()):
        src = os.path.join(input_dir, filename)
        if not os.path.isfile(src):
            continue

        shutil.copy2(src, os.path.join(images_dir, filename))

        stem, _ = os.path.splitext(filename)
        label_path = os.path.join(labels_dir, f"{stem}.txt")
        lines = []
        for ann in anns:
            class_id = ann.get("class_id", CLASS_LABELS.index(ann.get("class_label", "Unknown")))
            cx, cy, w, h = ann["bbox_yolo"]
            lines.append(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            exported_boxes += 1

        with open(label_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        exported_frames += 1

    return {
        "format": "yolo",
        "output_dir": output_dir,
        "exported_frames": exported_frames,
        "exported_boxes": exported_boxes,
        "classes_file": classes_path,
    }


def export_coco(
    annotations: dict[str, list[dict[str, Any]]],
    input_dir: str,
    output_path: str,
) -> dict[str, Any]:
    """Export standard COCO JSON with RLE segmentation."""
    images = []
    coco_annotations = []
    categories = [
        {"id": i, "name": name, "supercategory": "player"}
        for i, name in enumerate(CLASS_LABELS)
    ]

    ann_id = 1
    for image_id, (filename, anns) in enumerate(sorted(annotations.items()), start=1):
        src = os.path.join(input_dir, filename)
        if not os.path.isfile(src):
            continue

        from PIL import Image

        with Image.open(src) as img:
            width, height = img.size

        images.append(
            {
                "id": image_id,
                "file_name": filename,
                "width": width,
                "height": height,
            }
        )

        for ann in anns:
            x_min, y_min, x_max, y_max = ann["bbox_xyxy"]
            class_id = ann.get("class_id", CLASS_LABELS.index(ann.get("class_label", "Unknown")))
            bbox_w = x_max - x_min
            bbox_h = y_max - y_min
            area = float(bbox_w * bbox_h)

            coco_annotations.append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": class_id,
                    "bbox": [x_min, y_min, bbox_w, bbox_h],
                    "area": area,
                    "segmentation": ann["mask_rle"],
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    coco = {
        "info": {
            "description": "Football sideline player annotations",
            "version": "1.0",
        },
        "licenses": [],
        "images": images,
        "annotations": coco_annotations,
        "categories": categories,
    }

    parent = os.path.dirname(os.path.abspath(output_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(coco, f, indent=2)

    return {
        "format": "coco",
        "output_path": output_path,
        "exported_images": len(images),
        "exported_annotations": len(coco_annotations),
    }


if __name__ == "__main__":
    import tempfile

    import numpy as np
    from PIL import Image

    from mask_utils import mask_to_bbox_xyxy, mask_to_rle, bbox_to_yolo

    with tempfile.TemporaryDirectory() as tmp:
        input_dir = os.path.join(tmp, "frames")
        os.makedirs(input_dir)

        mask = np.zeros((80, 120), dtype=bool)
        mask[10:50, 20:70] = True
        x_min, y_min, x_max, y_max = mask_to_bbox_xyxy(mask)
        yolo = bbox_to_yolo(x_min, y_min, x_max, y_max, 120, 80)
        rle = mask_to_rle(mask)

        img = Image.new("RGB", (120, 80), color=(30, 30, 30))
        img.save(os.path.join(input_dir, "frame_0001.jpg"))

        annotations = {
            "frame_0001.jpg": [
                {
                    "id": "1",
                    "bbox_xyxy": [x_min, y_min, x_max, y_max],
                    "bbox_yolo": list(yolo),
                    "class_label": "WR",
                    "class_id": 1,
                    "mask_rle": rle,
                }
            ]
        }

        yolo_dir = os.path.join(tmp, "yolo")
        yolo_summary = export_yolo(annotations, input_dir, yolo_dir)
        assert yolo_summary["exported_frames"] == 1
        assert yolo_summary["exported_boxes"] == 1
        assert os.path.isfile(os.path.join(yolo_dir, "classes.txt"))
        assert os.path.isfile(os.path.join(yolo_dir, "labels", "frame_0001.txt"))

        coco_path = os.path.join(tmp, "coco.json")
        coco_summary = export_coco(annotations, input_dir, coco_path)
        assert coco_summary["exported_images"] == 1
        assert coco_summary["exported_annotations"] == 1

        with open(coco_path, "r", encoding="utf-8") as f:
            coco = json.load(f)
        assert coco["annotations"][0]["segmentation"]["counts"]

        print("export: all tests passed")
