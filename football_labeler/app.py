"""Gradio UI for football sideline frame labeling with SAM3."""

from __future__ import annotations

import os
from typing import Any, Optional

import cv2
import gradio as gr
import numpy as np
import yaml

from annotation_store import CLASS_LABELS, AnnotationStore
from export import export_coco, export_yolo
from mask_utils import bbox_to_yolo, mask_to_bbox_xyxy, mask_to_rle, rle_to_mask
from sam3_interface import Sam3Interface

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_config(path: str = "config.yaml") -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def list_frames(input_dir: str) -> list[str]:
    if not os.path.isdir(input_dir):
        return []
    return sorted(
        f
        for f in os.listdir(input_dir)
        if os.path.splitext(f.lower())[1] in IMAGE_EXTENSIONS
    )


def _scale_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    if mask.shape[0] == height and mask.shape[1] == width:
        return mask
    resized = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
    return resized.astype(bool)


def render_canvas(
    frame_bgr: np.ndarray,
    annotations: list[dict],
    preview_masks: list[np.ndarray],
    selected_id: Optional[str],
    mask_colors: list[list[int]],
    opacity: float,
    display_width: int,
) -> tuple[np.ndarray, float]:
    """Composite masks and boxes onto a display-sized RGB image."""
    orig_h, orig_w = frame_bgr.shape[:2]
    scale = display_width / orig_w
    disp_h = max(1, int(orig_h * scale))
    display = cv2.resize(frame_bgr, (display_width, disp_h))
    overlay = display.copy()

    def _apply_mask(mask: np.ndarray, color: tuple[int, int, int]) -> None:
        m = _scale_mask(mask, display_width, disp_h)
        colored = np.zeros_like(overlay)
        colored[m] = color
        cv2.addWeighted(colored, opacity, overlay, 1 - opacity, 0, overlay)

    for idx, ann in enumerate(annotations):
        color = tuple(mask_colors[idx % len(mask_colors)])
        _apply_mask(rle_to_mask(ann["mask_rle"]), color)

    for idx, mask in enumerate(preview_masks):
        color = tuple(mask_colors[(len(annotations) + idx) % len(mask_colors)])
        _apply_mask(mask, color)

    result = cv2.addWeighted(overlay, 1.0, display, 0.0, 0)

    for ann in annotations:
        x0, y0, x1, y1 = ann["bbox_xyxy"]
        sx0, sy0, sx1, sy1 = int(x0 * scale), int(y0 * scale), int(x1 * scale), int(y1 * scale)
        is_selected = ann.get("id") == selected_id
        color = (0, 255, 255) if is_selected else (255, 255, 0)
        thickness = 3 if is_selected else 2
        cv2.rectangle(result, (sx0, sy0), (sx1, sy1), color, thickness)
        label = ann.get("class_label", "Unknown")
        cv2.putText(
            result,
            label,
            (sx0, max(15, sy0 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )

    return cv2.cvtColor(result, cv2.COLOR_BGR2RGB), scale


def _display_to_orig(x: int, y: int, scale: float) -> tuple[int, int]:
    return int(x / scale), int(y / scale)


def _find_annotation_at(
    annotations: list[dict], x: int, y: int
) -> Optional[str]:
    for ann in reversed(annotations):
        x0, y0, x1, y1 = ann["bbox_xyxy"]
        if x0 <= x <= x1 and y0 <= y <= y1:
            return ann.get("id")
    return None


def _format_annotation_list(annotations: list[dict]) -> str:
    if not annotations:
        return "_No annotations on this frame._"
    lines = []
    for ann in annotations:
        x0, y0, x1, y1 = ann["bbox_xyxy"]
        lines.append(
            f"- **{ann.get('class_label', 'Unknown')}** "
            f"`{ann.get('id', '?')}` bbox=({x0},{y0},{x1},{y1})"
        )
    return "\n".join(lines)


def build_app(config: dict[str, Any]) -> gr.Blocks:
    input_dir = config["input_dir"]
    annotations_file = config["annotations_file"]
    output_dir = config["output_dir"]
    mask_colors = config.get("mask_colors", [[255, 80, 80]])
    ui_cfg = config.get("ui", {})
    display_width = int(ui_cfg.get("image_display_width", 900))
    mask_opacity = float(ui_cfg.get("mask_opacity", 0.4))
    default_prompt = ui_cfg.get("default_text_prompt", "football player")
    default_mode = ui_cfg.get("default_prompt_mode", "text")

    frame_files = list_frames(input_dir)
    store = AnnotationStore(annotations_file, frame_filenames=frame_files)
    sam = Sam3Interface()

    checkpoint = config["model"]["checkpoint"]
    device = config["model"].get("device", "cuda")
    model_loaded = False
    if os.path.isfile(checkpoint):
        try:
            sam.load_model(checkpoint, device=device)
            model_loaded = True
        except Exception as exc:
            print(f"Warning: failed to load SAM3 model: {exc}")

    def _filtered_frames(filter_mode: str) -> list[str]:
        if filter_mode == "Labeled":
            return [f for f in frame_files if store.get_annotations(f)]
        if filter_mode == "Unlabeled":
            return [f for f in frame_files if not store.get_annotations(f)]
        return frame_files

    def _frame_choices(filter_mode: str) -> list[str]:
        return [store.frame_label(f) for f in _filtered_frames(filter_mode)]

    def _filename_from_label(label: str) -> str:
        if " (" in label and label.endswith(")"):
            return label.rsplit(" (", 1)[0]
        return label

    def _progress_text() -> str:
        p = store.get_progress()
        return f"{p['labeled_frames']} / {p['total_frames']} frames labeled ({p['total_annotations']} annotations)"

    def _load_frame_bgr(filename: str) -> Optional[np.ndarray]:
        path = os.path.join(input_dir, filename)
        if not os.path.isfile(path):
            return None
        return cv2.imread(path)

    def _pack_ui(
        filename: str,
        ui_state: dict,
        filter_mode: str,
        message: str = "",
    ) -> tuple:
        frame = _load_frame_bgr(filename)
        if frame is None:
            empty = np.zeros((480, display_width, 3), dtype=np.uint8)
            return (
                empty,
                ui_state,
                _format_annotation_list([]),
                gr.Dropdown(choices=_frame_choices(filter_mode), value=None),
                _progress_text(),
                message or f"Frame not found: {filename}",
            )

        anns = store.get_annotations(filename)
        image, scale = render_canvas(
            frame,
            anns,
            ui_state.get("preview_masks", []),
            ui_state.get("selected_id"),
            mask_colors,
            mask_opacity,
            display_width,
        )
        ui_state["scale"] = scale
        ui_state["current_filename"] = filename
        return (
            image,
            ui_state,
            _format_annotation_list(anns),
            gr.Dropdown(choices=_frame_choices(filter_mode), value=store.frame_label(filename)),
            _progress_text(),
            message,
        )

    def on_startup(filter_mode: str):
        if not frame_files:
            ui_state = {
                "preview_masks": [],
                "box_start": None,
                "points": [],
                "point_labels": [],
                "selected_id": None,
                "scale": 1.0,
                "current_filename": None,
            }
            empty = np.zeros((480, display_width, 3), dtype=np.uint8)
            return (
                empty,
                ui_state,
                "_No frames found in input_dir._",
                gr.Dropdown(choices=[], value=None),
                _progress_text(),
                f"No frames in {input_dir}. Add images to ./frames and restart.",
                "",
            )
        first = _filtered_frames(filter_mode)[0] if _filtered_frames(filter_mode) else frame_files[0]
        frame = _load_frame_bgr(first)
        if frame is not None and model_loaded:
            sam.set_image(frame, filename=first)
        ui_state = {
            "preview_masks": [],
            "box_start": None,
            "points": [],
            "point_labels": [],
            "selected_id": None,
            "scale": 1.0,
            "current_filename": first,
        }
        packed = _pack_ui(first, ui_state, filter_mode)
        return packed + (first,)

    def on_filter_change(filter_mode: str, ui_state: dict):
        frames = _filtered_frames(filter_mode)
        if not frames:
            return (
                gr.update(choices=_frame_choices(filter_mode), value=None),
                ui_state,
                _progress_text(),
                "No frames match this filter.",
            )
        current = ui_state.get("current_filename")
        if current not in frames:
            current = frames[0]
            frame = _load_frame_bgr(current)
            if frame is not None and model_loaded:
                sam.set_image(frame, filename=current)
            ui_state["preview_masks"] = []
            ui_state["box_start"] = None
            ui_state["points"] = []
            ui_state["point_labels"] = []
            ui_state["selected_id"] = None
        return (
            gr.update(choices=_frame_choices(filter_mode), value=store.frame_label(current)),
            ui_state,
            _progress_text(),
            "",
        )

    def on_frame_select(frame_label: str, filter_mode: str, ui_state: dict):
        if not frame_label:
            return on_startup(filter_mode)[:6]
        filename = _filename_from_label(frame_label)
        frame = _load_frame_bgr(filename)
        if frame is not None and model_loaded:
            sam.set_image(frame, filename=filename)
        ui_state["preview_masks"] = []
        ui_state["box_start"] = None
        ui_state["points"] = []
        ui_state["point_labels"] = []
        ui_state["selected_id"] = None
        return _pack_ui(filename, ui_state, filter_mode)

    def on_segment_text(text_prompt: str, filename: str, filter_mode: str, ui_state: dict):
        if not model_loaded:
            return _pack_ui(filename, ui_state, filter_mode, "SAM3 model not loaded. Check checkpoint path.")
        frame = _load_frame_bgr(filename)
        if frame is None:
            return _pack_ui(filename, ui_state, filter_mode, "Frame missing.")
        sam.set_image(frame, filename=filename)
        try:
            masks = sam.predict_from_text(text_prompt or default_prompt)
        except Exception as exc:
            return _pack_ui(filename, ui_state, filter_mode, f"Segmentation failed: {exc}")
        ui_state["preview_masks"] = masks
        ui_state["box_start"] = None
        ui_state["points"] = []
        ui_state["point_labels"] = []
        return _pack_ui(filename, ui_state, filter_mode, f"Preview: {len(masks)} mask(s)")

    def on_clear_preview(filename: str, filter_mode: str, ui_state: dict):
        ui_state["preview_masks"] = []
        ui_state["box_start"] = None
        ui_state["points"] = []
        ui_state["point_labels"] = []
        return _pack_ui(filename, ui_state, filter_mode, "Preview cleared.")

    def on_add_annotations(class_label: str, filename: str, filter_mode: str, ui_state: dict):
        previews = ui_state.get("preview_masks", [])
        if not previews:
            return _pack_ui(filename, ui_state, filter_mode, "No preview masks to add.")
        frame = _load_frame_bgr(filename)
        if frame is None:
            return _pack_ui(filename, ui_state, filter_mode, "Frame missing.")
        h, w = frame.shape[:2]
        for mask in previews:
            x_min, y_min, x_max, y_max = mask_to_bbox_xyxy(mask)
            store.add_annotation(
                filename,
                {
                    "bbox_xyxy": [x_min, y_min, x_max, y_max],
                    "bbox_yolo": list(bbox_to_yolo(x_min, y_min, x_max, y_max, w, h)),
                    "class_label": class_label,
                    "mask_rle": mask_to_rle(mask),
                },
            )
        ui_state["preview_masks"] = []
        ui_state["selected_id"] = None
        return _pack_ui(filename, ui_state, filter_mode, f"Added {len(previews)} annotation(s).")

    def on_delete_selected(filename: str, filter_mode: str, ui_state: dict):
        selected = ui_state.get("selected_id")
        if not selected:
            return _pack_ui(filename, ui_state, filter_mode, "No annotation selected.")
        if store.delete_annotation(filename, selected):
            ui_state["selected_id"] = None
            return _pack_ui(filename, ui_state, filter_mode, f"Deleted annotation {selected}.")
        return _pack_ui(filename, ui_state, filter_mode, "Delete failed.")

    def on_delete_by_id(ann_id: str, filename: str, filter_mode: str, ui_state: dict):
        if not ann_id.strip():
            return _pack_ui(filename, ui_state, filter_mode, "Enter an annotation id.")
        if store.delete_annotation(filename, ann_id.strip()):
            if ui_state.get("selected_id") == ann_id.strip():
                ui_state["selected_id"] = None
            return _pack_ui(filename, ui_state, filter_mode, f"Deleted annotation {ann_id.strip()}.")
        return _pack_ui(filename, ui_state, filter_mode, "Annotation id not found.")

    def on_canvas_select(
        evt: gr.SelectData,
        prompt_mode: str,
        point_polarity: str,
        text_prompt: str,
        filename: str,
        filter_mode: str,
        ui_state: dict,
    ):
        if not filename:
            return _pack_ui(filename or "", ui_state, filter_mode)
        frame = _load_frame_bgr(filename)
        if frame is None:
            return _pack_ui(filename, ui_state, filter_mode, "Frame missing.")

        scale = ui_state.get("scale", 1.0)
        x_disp, y_disp = evt.index[0], evt.index[1]
        x, y = _display_to_orig(x_disp, y_disp, scale)

        anns = store.get_annotations(filename)
        hit = _find_annotation_at(anns, x, y)
        if hit and prompt_mode != "Points":
            ui_state["selected_id"] = hit
            return _pack_ui(filename, ui_state, filter_mode, f"Selected annotation {hit}.")

        if not model_loaded:
            return _pack_ui(filename, ui_state, filter_mode, "SAM3 model not loaded.")

        sam.set_image(frame, filename=filename)

        if prompt_mode == "Box":
            if ui_state.get("box_start") is None:
                ui_state["box_start"] = (x, y)
                return _pack_ui(filename, ui_state, filter_mode, f"Box corner 1: ({x},{y}). Click opposite corner.")
            x0, y0 = ui_state["box_start"]
            box = (min(x0, x), min(y0, y), max(x0, x), max(y0, y))
            ui_state["box_start"] = None
            try:
                mask = sam.predict_from_box(box)
                ui_state["preview_masks"] = [mask]
            except Exception as exc:
                return _pack_ui(filename, ui_state, filter_mode, f"Box segmentation failed: {exc}")
            return _pack_ui(filename, ui_state, filter_mode, "Box mask preview ready.")

        if prompt_mode == "Points":
            label = 1 if point_polarity == "Positive" else 0
            ui_state.setdefault("points", []).append((x, y))
            ui_state.setdefault("point_labels", []).append(label)
            try:
                mask = sam.predict_from_points(ui_state["points"], ui_state["point_labels"])
                ui_state["preview_masks"] = [mask]
            except Exception as exc:
                return _pack_ui(filename, ui_state, filter_mode, f"Point segmentation failed: {exc}")
            n_pos = sum(1 for l in ui_state["point_labels"] if l == 1)
            n_neg = len(ui_state["point_labels"]) - n_pos
            return _pack_ui(
                filename,
                ui_state,
                filter_mode,
                f"Points: {n_pos} positive, {n_neg} negative. Add more or save.",
            )

        return _pack_ui(filename, ui_state, filter_mode)

    def on_export_yolo(filter_mode: str, ui_state: dict):
        yolo_dir = os.path.join(output_dir, "yolo")
        summary = export_yolo(store.annotations, input_dir, yolo_dir)
        return _pack_ui(
            ui_state.get("current_filename", frame_files[0] if frame_files else ""),
            ui_state,
            filter_mode,
            f"YOLO export: {summary['exported_frames']} frames, {summary['exported_boxes']} boxes → {yolo_dir}",
        )[5]

    def on_export_coco(filter_mode: str, ui_state: dict):
        coco_path = os.path.join(output_dir, "coco.json")
        summary = export_coco(store.annotations, input_dir, coco_path)
        return _pack_ui(
            ui_state.get("current_filename", frame_files[0] if frame_files else ""),
            ui_state,
            filter_mode,
            f"COCO export: {summary['exported_images']} images, "
            f"{summary['exported_annotations']} annotations → {coco_path}",
        )[5]

    with gr.Blocks(title="Football Sideline Labeler", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# Football Sideline Film Labeler")
        gr.Markdown(
            "SAM3-powered player segmentation. Primary workflow: **Text** mode → "
            "`Segment All` with *football player* → assign class → **Add annotation(s)**."
        )

        ui_state = gr.State(
            {
                "preview_masks": [],
                "box_start": None,
                "points": [],
                "point_labels": [],
                "selected_id": None,
                "scale": 1.0,
                "current_filename": None,
            }
        )
        current_filename = gr.State(frame_files[0] if frame_files else "")

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Frame Browser")
                filter_mode = gr.Radio(
                    ["All", "Labeled", "Unlabeled"],
                    value="All",
                    label="Filter",
                )
                frame_dropdown = gr.Dropdown(
                    choices=_frame_choices("All"),
                    label="Frames",
                    value=_frame_choices("All")[0] if _frame_choices("All") else None,
                )
                progress_text = gr.Textbox(label="Progress", interactive=False)
                model_status = gr.Textbox(
                    label="Model",
                    value="Loaded" if model_loaded else f"Not loaded — place checkpoint at {checkpoint}",
                    interactive=False,
                )

            with gr.Column(scale=2):
                gr.Markdown("### Labeling Canvas")
                canvas = gr.Image(
                    label="Frame",
                    interactive=True,
                    type="numpy",
                    width=display_width,
                )
                prompt_mode = gr.State(
                    default_mode.capitalize() if default_mode else "Text"
                )
                with gr.Tabs() as prompt_tabs:
                    with gr.Tab("Text"):
                        text_prompt = gr.Textbox(
                            label="Text prompt",
                            value=default_prompt,
                        )
                        segment_btn = gr.Button("Segment All", variant="primary")
                    with gr.Tab("Box"):
                        gr.Markdown(
                            "Click two opposite corners on the frame to draw a rough box. "
                            "SAM3 refines it into a mask preview."
                        )
                    with gr.Tab("Points"):
                        point_polarity = gr.Radio(
                            ["Positive", "Negative"],
                            value="Positive",
                            label="Next click type (use Negative for background)",
                        )
                        gr.Markdown(
                            "Left-click to add points. Toggle Positive/Negative before each click."
                        )
                prompt_tabs.select(
                    fn=lambda e: e.value,
                    outputs=[prompt_mode],
                )
                class_selector = gr.Dropdown(CLASS_LABELS, value="Unknown", label="Class")
                with gr.Row():
                    add_btn = gr.Button("Add annotation(s)", variant="primary")
                    clear_btn = gr.Button("Clear preview")
                status_msg = gr.Textbox(label="Status", interactive=False)

            with gr.Column(scale=1):
                gr.Markdown("### Annotations")
                ann_list = gr.Markdown()
                delete_selected_btn = gr.Button("Delete selected")
                delete_id = gr.Textbox(label="Delete by id")
                delete_id_btn = gr.Button("Delete id")
                export_yolo_btn = gr.Button("Export YOLO")
                export_coco_btn = gr.Button("Export COCO")

        outputs = [canvas, ui_state, ann_list, frame_dropdown, progress_text, status_msg]

        demo.load(
            fn=on_startup,
            inputs=[filter_mode],
            outputs=outputs + [current_filename],
        ).then(
            fn=lambda ui, f: ui.get("current_filename", f),
            inputs=[ui_state, current_filename],
            outputs=[current_filename],
        )

        filter_mode.change(
            fn=on_filter_change,
            inputs=[filter_mode, ui_state],
            outputs=[frame_dropdown, ui_state, progress_text, status_msg],
        ).then(
            fn=lambda label, fm, us: on_frame_select(label, fm, us),
            inputs=[frame_dropdown, filter_mode, ui_state],
            outputs=outputs,
        ).then(
            fn=lambda ui: ui.get("current_filename"),
            inputs=[ui_state],
            outputs=[current_filename],
        )

        frame_dropdown.change(
            fn=on_frame_select,
            inputs=[frame_dropdown, filter_mode, ui_state],
            outputs=outputs,
        ).then(
            fn=lambda ui: ui.get("current_filename"),
            inputs=[ui_state],
            outputs=[current_filename],
        )

        segment_btn.click(
            fn=on_segment_text,
            inputs=[text_prompt, current_filename, filter_mode, ui_state],
            outputs=outputs,
        )

        clear_btn.click(
            fn=on_clear_preview,
            inputs=[current_filename, filter_mode, ui_state],
            outputs=outputs,
        )

        add_btn.click(
            fn=on_add_annotations,
            inputs=[class_selector, current_filename, filter_mode, ui_state],
            outputs=outputs,
        )

        delete_selected_btn.click(
            fn=on_delete_selected,
            inputs=[current_filename, filter_mode, ui_state],
            outputs=outputs,
        )

        delete_id_btn.click(
            fn=on_delete_by_id,
            inputs=[delete_id, current_filename, filter_mode, ui_state],
            outputs=outputs,
        )

        export_yolo_btn.click(
            fn=on_export_yolo,
            inputs=[filter_mode, ui_state],
            outputs=[status_msg],
        )

        export_coco_btn.click(
            fn=on_export_coco,
            inputs=[filter_mode, ui_state],
            outputs=[status_msg],
        )

        canvas.select(
            fn=on_canvas_select,
            inputs=[
                prompt_mode,
                point_polarity,
                text_prompt,
                current_filename,
                filter_mode,
                ui_state,
            ],
            outputs=outputs,
        )

    return demo


def main() -> None:
    config_path = os.path.join(os.path.dirname(__file__), "config.yaml")
    config = load_config(config_path)
    os.chdir(os.path.dirname(__file__))
    demo = build_app(config)
    demo.launch()


if __name__ == "__main__":
    main()
