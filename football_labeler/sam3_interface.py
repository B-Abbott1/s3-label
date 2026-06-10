"""SAM3 model load and inference wrapper for football frame labeling."""

from __future__ import annotations

import copy
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image

from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


class Sam3Interface:
    """Thin wrapper around SAM3 image processor and interactive predictor."""

    def __init__(self) -> None:
        self.model = None
        self.processor: Optional[Sam3Processor] = None
        self.device = "cuda"
        self._current_filename: Optional[str] = None
        self._inference_state: Optional[dict] = None
        self._current_frame_rgb: Optional[np.ndarray] = None
        self._embedding_cache: dict[str, dict] = {}

    def load_model(self, checkpoint_path: str, device: str = "cuda") -> None:
        """Load sam3.pt (or sam3.1) once at startup."""
        self.device = device if device == "cuda" and torch.cuda.is_available() else "cpu"
        self.model = build_sam3_image_model(
            checkpoint_path=checkpoint_path,
            load_from_HF=False,
            device=self.device,
            enable_inst_interactivity=True,
        )
        self.processor = Sam3Processor(self.model, device=self.device)
        self._embedding_cache.clear()
        self._current_filename = None
        self._inference_state = None
        self._current_frame_rgb = None

    def set_image(self, frame_bgr: np.ndarray, filename: Optional[str] = None) -> None:
        """Cache image embeddings for the current frame (BGR -> RGB)."""
        if filename is not None and filename == self._current_filename:
            return

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self._current_frame_rgb = frame_rgb
        self._current_filename = filename

        if filename is not None and filename in self._embedding_cache:
            self._inference_state = copy.deepcopy(self._embedding_cache[filename])
        else:
            pil_image = Image.fromarray(frame_rgb)
            self._inference_state = self.processor.set_image(pil_image)
            if filename is not None:
                self._embedding_cache[filename] = copy.deepcopy(self._inference_state)

        if self.model.inst_interactive_predictor is not None:
            self.model.inst_interactive_predictor.set_image(frame_rgb)

    def predict_from_text(self, text_prompt: str) -> list[np.ndarray]:
        """Segment all instances matching a text prompt."""
        self._ensure_image_set()
        self.processor.reset_all_prompts(self._inference_state)
        state = self.processor.set_text_prompt(text_prompt, self._inference_state)
        return self._masks_tensor_to_list(state.get("masks"))

    def predict_from_box(self, box_xyxy: tuple[int, int, int, int]) -> np.ndarray:
        """Refine a rough box prompt into a single mask."""
        self._ensure_image_set()
        predictor = self.model.inst_interactive_predictor
        if predictor is None:
            raise RuntimeError("Interactive predictor not available; enable_inst_interactivity required")

        x0, y0, x1, y1 = box_xyxy
        masks, scores, _ = predictor.predict(
            box=np.array([x0, y0, x1, y1], dtype=np.float32),
            multimask_output=False,
        )
        return self._select_best_mask(masks, scores)

    def predict_from_points(
        self,
        points: list[tuple[int, int]],
        labels: list[int],
    ) -> np.ndarray:
        """Segment from positive/negative point clicks."""
        self._ensure_image_set()
        predictor = self.model.inst_interactive_predictor
        if predictor is None:
            raise RuntimeError("Interactive predictor not available; enable_inst_interactivity required")

        point_coords = np.array(points, dtype=np.float32)
        point_labels = np.array(labels, dtype=np.int32)
        multimask = len(points) == 1
        masks, scores, _ = predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            multimask_output=multimask,
        )
        return self._select_best_mask(masks, scores)

    def _ensure_image_set(self) -> None:
        if self._inference_state is None or self._current_frame_rgb is None:
            raise RuntimeError("Call set_image() before running inference")

    @staticmethod
    def _select_best_mask(masks: np.ndarray, scores: np.ndarray) -> np.ndarray:
        if masks.ndim == 2:
            return masks.astype(bool)
        best_idx = int(np.argmax(scores))
        return masks[best_idx].astype(bool)

    @staticmethod
    def _masks_tensor_to_list(masks_tensor) -> list[np.ndarray]:
        if masks_tensor is None:
            return []
        if isinstance(masks_tensor, torch.Tensor):
            masks_np = masks_tensor.detach().cpu().numpy()
        else:
            masks_np = np.asarray(masks_tensor)

        if masks_np.ndim == 2:
            return [masks_np.astype(bool)]
        if masks_np.ndim == 3 and masks_np.shape[0] == 0:
            return []
        return [masks_np[i].astype(bool) for i in range(masks_np.shape[0])]


if __name__ == "__main__":
    import argparse
    import os
    import sys

    parser = argparse.ArgumentParser(description="Test SAM3 interface on a sample frame")
    parser.add_argument("--checkpoint", default="./sam3.pt")
    parser.add_argument("--image", default="./frames")
    parser.add_argument("--prompt", default="football player")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if not os.path.isfile(args.checkpoint):
        print(f"Checkpoint not found: {args.checkpoint}")
        print("Skipping live inference test (install SAM3 and download checkpoint to run).")
        sys.exit(0)

    image_path = args.image
    if os.path.isdir(image_path):
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        candidates = sorted(
            f for f in os.listdir(image_path) if os.path.splitext(f.lower())[1] in exts
        )
        if not candidates:
            print(f"No images found in {image_path}")
            sys.exit(1)
        image_path = os.path.join(image_path, candidates[0])

    if not os.path.isfile(image_path):
        print(f"Image not found: {image_path}")
        sys.exit(1)

    frame = cv2.imread(image_path)
    if frame is None:
        print(f"Failed to read image: {image_path}")
        sys.exit(1)

    sam = Sam3Interface()
    print(f"Loading model from {args.checkpoint} on {args.device}...")
    sam.load_model(args.checkpoint, device=args.device)

    filename = os.path.basename(image_path)
    print(f"Setting image: {filename}")
    sam.set_image(frame, filename=filename)

    print(f"Running text prompt: {args.prompt!r}")
    masks = sam.predict_from_text(args.prompt)
    print(f"Found {len(masks)} mask(s)")
    for i, mask in enumerate(masks):
        print(f"  mask {i}: shape={mask.shape}, pixels={mask.sum()}")

    h, w = frame.shape[:2]
    box = (w // 4, h // 4, 3 * w // 4, 3 * h // 4)
    box_mask = sam.predict_from_box(box)
    print(f"Box prompt mask: shape={box_mask.shape}, pixels={box_mask.sum()}")

    point_mask = sam.predict_from_points([(w // 2, h // 2)], [1])
    print(f"Point prompt mask: shape={point_mask.shape}, pixels={point_mask.sum()}")

    print("sam3_interface: test completed")
