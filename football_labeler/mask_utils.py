import numpy as np


def mask_to_bbox_xyxy(mask: np.ndarray) -> tuple[int, int, int, int]:
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    y_min, y_max = np.where(rows)[0][[0, -1]]
    x_min, x_max = np.where(cols)[0][[0, -1]]
    return int(x_min), int(y_min), int(x_max), int(y_max)


def bbox_to_yolo(
    x_min, y_min, x_max, y_max, img_w, img_h
) -> tuple[float, ...]:
    cx = ((x_min + x_max) / 2) / img_w
    cy = ((y_min + y_max) / 2) / img_h
    w = (x_max - x_min) / img_w
    h = (y_max - y_min) / img_h
    return cx, cy, w, h


def mask_to_rle(mask: np.ndarray) -> dict:
    from pycocotools import mask as mask_util

    rle = mask_util.encode(np.asfortranarray(mask.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("utf-8")
    return rle


def rle_to_mask(rle: dict) -> np.ndarray:
    from pycocotools import mask as mask_util

    rle_copy = dict(rle)
    if isinstance(rle_copy["counts"], str):
        rle_copy["counts"] = rle_copy["counts"].encode("utf-8")
    return mask_util.decode(rle_copy).astype(bool)


if __name__ == "__main__":
    mask = np.zeros((100, 200), dtype=bool)
    mask[20:60, 30:120] = True

    x_min, y_min, x_max, y_max = mask_to_bbox_xyxy(mask)
    assert (x_min, y_min, x_max, y_max) == (30, 20, 119, 59), (
        f"bbox mismatch: {(x_min, y_min, x_max, y_max)}"
    )

    cx, cy, w, h = bbox_to_yolo(x_min, y_min, x_max, y_max, 200, 100)
    assert abs(cx - 0.3725) < 1e-4
    assert abs(cy - 0.395) < 1e-4
    assert abs(w - 0.445) < 1e-4
    assert abs(h - 0.39) < 1e-4

    rle = mask_to_rle(mask)
    decoded = rle_to_mask(rle)
    assert decoded.shape == mask.shape
    assert np.array_equal(decoded, mask)

    print("mask_utils: all tests passed")
