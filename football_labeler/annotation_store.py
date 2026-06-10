"""JSON-backed annotation storage for per-frame labels."""

from __future__ import annotations

import json
import os
import uuid
from typing import Any, Optional

CLASS_LABELS = ["QB", "WR", "RB", "TE", "OL", "DL", "LB", "DB", "K", "P", "Unknown"]


class AnnotationStore:
    """In-memory annotation store with auto-save to JSON."""

    def __init__(self, path: str, frame_filenames: Optional[list[str]] = None) -> None:
        self.path = path
        self.frame_filenames = sorted(frame_filenames or [])
        self.annotations: dict[str, list[dict[str, Any]]] = {}
        if os.path.isfile(path):
            self.annotations = load_annotations(path)

    def load(self) -> dict[str, list[dict[str, Any]]]:
        if os.path.isfile(self.path):
            self.annotations = load_annotations(self.path)
        return self.annotations

    def save(self) -> None:
        save_annotations(self.path, self.annotations)

    def add_annotation(self, filename: str, annotation_dict: dict[str, Any]) -> dict[str, Any]:
        if filename not in self.annotations:
            self.annotations[filename] = []

        ann = dict(annotation_dict)
        if "id" not in ann:
            ann["id"] = str(uuid.uuid4())[:8]
        if "class_label" in ann and "class_id" not in ann:
            ann["class_id"] = CLASS_LABELS.index(ann["class_label"])

        self.annotations[filename].append(ann)
        self.save()
        return ann

    def delete_annotation(self, filename: str, annotation_id: str) -> bool:
        items = self.annotations.get(filename, [])
        new_items = [a for a in items if a.get("id") != annotation_id]
        if len(new_items) == len(items):
            return False
        if new_items:
            self.annotations[filename] = new_items
        else:
            self.annotations.pop(filename, None)
        self.save()
        return True

    def get_annotations(self, filename: str) -> list[dict[str, Any]]:
        return list(self.annotations.get(filename, []))

    def get_progress(self) -> dict[str, int]:
        labeled_frames = sum(1 for f in self.frame_filenames if self.annotations.get(f))
        total_annotations = sum(len(v) for v in self.annotations.values())
        return {
            "labeled_frames": labeled_frames,
            "total_frames": len(self.frame_filenames),
            "total_annotations": total_annotations,
        }

    def frame_label(self, filename: str) -> str:
        count = len(self.annotations.get(filename, []))
        return f"{filename} ({count})" if count else filename


def load_annotations(path: str) -> dict[str, list[dict[str, Any]]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict in {path}")
    return data


def save_annotations(path: str, annotations: dict[str, list[dict[str, Any]]]) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(annotations, f, indent=2)


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "annotations.json")
        store = AnnotationStore(path, frame_filenames=["a.jpg", "b.jpg", "c.jpg"])

        ann1 = store.add_annotation(
            "a.jpg",
            {
                "bbox_xyxy": [10, 20, 50, 80],
                "bbox_yolo": [0.15, 0.25, 0.2, 0.3],
                "class_label": "WR",
                "mask_rle": {"size": [100, 100], "counts": "f0:"},
            },
        )
        assert ann1["class_id"] == 1
        assert len(store.get_annotations("a.jpg")) == 1

        store.add_annotation(
            "b.jpg",
            {
                "id": "custom",
                "bbox_xyxy": [0, 0, 10, 10],
                "bbox_yolo": [0.05, 0.05, 0.1, 0.1],
                "class_label": "QB",
                "mask_rle": {"size": [100, 100], "counts": "f1:"},
            },
        )

        progress = store.get_progress()
        assert progress == {"labeled_frames": 2, "total_frames": 3, "total_annotations": 2}

        assert store.delete_annotation("a.jpg", ann1["id"])
        assert store.get_annotations("a.jpg") == []

        reloaded = AnnotationStore(path, frame_filenames=["a.jpg", "b.jpg", "c.jpg"])
        assert len(reloaded.get_annotations("b.jpg")) == 1

        print("annotation_store: all tests passed")
