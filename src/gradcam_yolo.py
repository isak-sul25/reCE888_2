"""True gradient-based, detection-specific multi-scale Grad-CAM for Ultralytics YOLO11.

Implements Selvaraju et al. (ICCV 2017) directly on the PyTorch DetectionModel:
  - Hooks neck/FPN feature maps P3 (stride 8), P4 (stride 16), P5 (stride 32)
    resolved dynamically from `model.model[-1].f`.
  - Runs a differentiable forward pass bypassing Ultralytics' `no_grad`/NMS wrapper.
  - Matches each target detection to its responsible raw anchor/grid cell i*
    (highest IoU with target box & matching class c) and backpropagates the
    PRE-SIGMOID class logit y^c_{i*} (via `cv3[s](feat_s)`) to avoid sigmoid
    gradient saturation (optional `use_logit=False` enables saturation ablation).
  - Un-letterboxes heatmaps cleanly back to original image dimensions (640x480).
  - Provides quantitative reliability metrics: Energy-in-Box, Pointing Game,
    weight-randomization sanity check, and pixel-deletion faithfulness check.
"""

from __future__ import annotations

import copy
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def letterbox_image(
    img_rgb: np.ndarray, new_shape: int = 640, color: Tuple[int, int, int] = (114, 114, 114)
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """Resize & pad image identically to Ultralytics letterbox (returns img, ratio, (pad_left, pad_top))."""
    h, w = img_rgb.shape[:2]
    r = min(new_shape / h, new_shape / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw = new_shape - new_unpad[0]
    dh = new_shape - new_unpad[1]
    pad_left = int(round(dw / 2.0 - 0.1))
    pad_right = dw - pad_left
    pad_top = int(round(dh / 2.0 - 0.1))
    pad_bottom = dh - pad_top

    resized = cv2.resize(img_rgb, new_unpad, interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(resized, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=color)
    return padded, r, (pad_left, pad_top)


def _xywh_to_xyxy_np(boxes: np.ndarray) -> np.ndarray:
    out = np.empty_like(boxes)
    out[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.0
    out[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.0
    out[:, 2] = boxes[:, 0] + boxes[:, 2] / 2.0
    out[:, 3] = boxes[:, 1] + boxes[:, 3] / 2.0
    return out


def _iou_one_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area1 = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    area2 = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area1 + area2 - inter, 1e-9)


class YOLODetectionGradCAM:
    """Multi-scale Grad-CAM wrapper around an Ultralytics YOLO11 DetectionModel."""

    def __init__(self, weights_path: str, device: Optional[str] = None):
        from ultralytics import YOLO

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.yolo = YOLO(weights_path)
        self.model = self.yolo.model.to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(True)

        self.detect_head = self.model.model[-1]
        if not hasattr(self.detect_head, "f") or not isinstance(self.detect_head.f, (list, tuple)):
            raise ValueError("Expected YOLO Detect head with multi-scale input layer indices `.f`.")
        self.layer_indices: List[int] = [int(i) for i in self.detect_head.f]
        self.scale_names: List[str] = [f"P{3 + k}" for k in range(len(self.layer_indices))]

        self._activations: Dict[str, torch.Tensor] = {}
        self._handles = []
        for name, idx in zip(self.scale_names, self.layer_indices):
            handle = self.model.model[idx].register_forward_hook(self._make_hook(name))
            self._handles.append(handle)

    def _make_hook(self, name: str):
        def hook(_module, _inp, output):
            # Retain gradient on non-leaf activation tensor for true Grad-CAM
            if output.requires_grad:
                output.retain_grad()
            self._activations[name] = output
        return hook

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def _preprocess(self, img_path: str, imgsz: int) -> Tuple[torch.Tensor, np.ndarray, float, Tuple[int, int]]:
        img_rgb = np.asarray(Image.open(img_path).convert("RGB"))
        lb_img, ratio, pad = letterbox_image(img_rgb, new_shape=imgsz)
        tensor = torch.from_numpy(lb_img).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(self.device)
        tensor.requires_grad_(True)
        return tensor, img_rgb, ratio, pad

    def _match_anchor(
        self,
        raw_preds: torch.Tensor,
        scale_shapes: List[Tuple[int, int]],
        target_box_xyxy_lb: np.ndarray,
        target_class: int,
    ) -> Tuple[int, int, int, int, float]:
        """Find anchor index i* with highest score-weighted IoU to target box for target_class.

        Returns: (anchor_idx, scale_idx, row_y, col_x, matched_prob)
        """
        arr = raw_preds[0].detach().cpu().numpy()  # (4+nc, N)
        boxes_xyxy = _xywh_to_xyxy_np(arr[:4, :].T)
        cls_probs = arr[4 + target_class, :]
        ious = _iou_one_to_many(target_box_xyxy_lb, boxes_xyxy)

        # Restrict to anchors with meaningful spatial overlap, tie-breaking by class probability
        best_iou = float(ious.max())
        if best_iou >= 0.2:
            score = ious * np.sqrt(np.clip(cls_probs, 1e-8, 1.0))
            anchor_idx = int(np.argmax(score))
        else:
            # Fallback for FN / forced GT probe: closest overlapping anchor regardless of prob
            anchor_idx = int(np.argmax(ious))

        offset = 0
        for s_idx, (h, w) in enumerate(scale_shapes):
            count = h * w
            if anchor_idx < offset + count:
                local = anchor_idx - offset
                row_y = local // w
                col_x = local % w
                return anchor_idx, s_idx, row_y, col_x, float(cls_probs[anchor_idx])
            offset += count
        raise RuntimeError(f"Anchor index {anchor_idx} out of range for scale shapes {scale_shapes}.")

    def _unletterbox_cam(
        self, cam_lb: np.ndarray, orig_hw: Tuple[int, int], imgsz: int, pad: Tuple[int, int]
    ) -> np.ndarray:
        oh, ow = orig_hw
        pad_left, pad_top = pad
        pad_right = imgsz - pad_left - int(round(ow * min(imgsz / oh, imgsz / ow)))
        pad_bottom = imgsz - pad_top - int(round(oh * min(imgsz / oh, imgsz / ow)))
        y2 = imgsz - pad_bottom if pad_bottom > 0 else imgsz
        x2 = imgsz - pad_right if pad_right > 0 else imgsz
        cropped = cam_lb[pad_top:y2, pad_left:x2]
        if cropped.size == 0:
            cropped = cam_lb
        cam_orig = cv2.resize(cropped, (ow, oh), interpolation=cv2.INTER_LINEAR)
        cam_orig = np.maximum(cam_orig, 0.0)
        denom = float(cam_orig.max())
        if denom > 1e-12:
            cam_orig /= denom
        return cam_orig.astype(np.float32)

    def explain(
        self,
        img_path: str,
        target_box_xyxy_norm: Sequence[float],
        target_class: int,
        imgsz: int = 640,
        layer_name: Optional[str] = None,
        use_logit: bool = True,
        force_anchor: Optional[Tuple[int, int, int]] = None,
    ) -> Dict[str, object]:
        """Compute Grad-CAM heatmap for a specific (box, class) prediction.

        If `layer_name` is None, automatically selects the scale (P3/P4/P5)
        responsible for the matched anchor i*.
        If `force_anchor`=(scale_idx, row_y, col_x) is given, skips anchor
        matching so randomized-weight sanity checks always probe the exact same cell.
        """
        self.model.zero_grad(set_to_none=True)
        self._activations.clear()

        x, img_rgb, ratio, pad = self._preprocess(img_path, imgsz=imgsz)
        oh, ow = img_rgb.shape[:2]
        pad_left, pad_top = pad
        box_lb = np.array(
            [
                target_box_xyxy_norm[0] * ow * ratio + pad_left,
                target_box_xyxy_norm[1] * oh * ratio + pad_top,
                target_box_xyxy_norm[2] * ow * ratio + pad_left,
                target_box_xyxy_norm[3] * oh * ratio + pad_top,
            ],
            dtype=np.float32,
        )

        with torch.enable_grad():
            outputs = self.model(x)
            raw_preds = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
            scale_shapes = [tuple(self._activations[n].shape[-2:]) for n in self.scale_names]
            if force_anchor is not None:
                scale_idx, row_y, col_x = (int(force_anchor[0]), int(force_anchor[1]), int(force_anchor[2]))
                offset = sum(h * w for h, w in scale_shapes[:scale_idx])
                anchor_idx = offset + row_y * scale_shapes[scale_idx][1] + col_x
                matched_prob = float(raw_preds[0, 4 + int(target_class), anchor_idx].detach().cpu().item())
            else:
                anchor_idx, scale_idx, row_y, col_x, matched_prob = self._match_anchor(
                    raw_preds, scale_shapes, box_lb, int(target_class)
                )
            chosen_layer = layer_name or self.scale_names[scale_idx]

            # Detection-specific scalar target: pre-sigmoid logit y^c_{i*} (avoids saturation)
            feat_resp = self._activations[self.scale_names[scale_idx]]
            if use_logit and hasattr(self.detect_head, "cv3"):
                logit_map = self.detect_head.cv3[scale_idx](feat_resp)
                target_score = logit_map[0, int(target_class), row_y, col_x]
            else:
                prob_score = raw_preds[0, 4 + int(target_class), anchor_idx]
                target_score = torch.logit(prob_score.clamp(1e-6, 1.0 - 1e-6)) if use_logit else prob_score

            target_score.backward(retain_graph=False)

        act = self._activations[chosen_layer]
        grad = act.grad
        if grad is None:
            raise RuntimeError(
                f"Gradient for layer '{chosen_layer}' is None. Ensure target anchor connects to that scale."
            )

        # Standard Grad-CAM weighting: alpha_k = GAP(dScore / dA^k)
        weights = grad.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = (weights * act).sum(dim=1, keepdim=True)  # (1, 1, H_s, W_s)
        cam = F.relu(cam)
        cam_lb = F.interpolate(cam, size=(imgsz, imgsz), mode="bilinear", align_corners=False)[0, 0]
        cam_lb_np = cam_lb.detach().cpu().numpy()
        cam_orig = self._unletterbox_cam(cam_lb_np, (oh, ow), imgsz, pad)

        return {
            "cam": cam_orig,
            "img_rgb": img_rgb,
            "layer": chosen_layer,
            "scale_idx": int(scale_idx),
            "responsible_scale": self.scale_names[scale_idx],
            "anchor_idx": anchor_idx,
            "grid_xy": (int(col_x), int(row_y)),
            "matched_prob": float(matched_prob),
            "target_score": float(target_score.detach().cpu().item()),
            "grad_l2": float(grad.detach().float().norm().item()),
            "cam_max_raw": float(cam.detach().max().item()),
            "use_logit": bool(use_logit),
        }

    def explain_multiscale(
        self,
        img_path: str,
        target_box_xyxy_norm: Sequence[float],
        target_class: int,
        imgsz: int = 640,
        use_logit: bool = True,
    ) -> Dict[str, Dict[str, object]]:
        """Generate Grad-CAM across all hooked neck scales (note: only responsible scale has non-zero grad)."""
        results = {}
        for name in self.scale_names:
            try:
                results[name] = self.explain(
                    img_path, target_box_xyxy_norm, target_class, imgsz=imgsz, layer_name=name, use_logit=use_logit
                )
            except RuntimeError as exc:
                results[name] = {"error": str(exc), "layer": name}
        return results


def energy_in_box(cam: np.ndarray, box_xyxy_norm: Sequence[float]) -> float:
    """Fraction of total Grad-CAM activation energy falling inside the target bounding box."""
    h, w = cam.shape
    x1 = int(np.clip(np.floor(box_xyxy_norm[0] * w), 0, w - 1))
    y1 = int(np.clip(np.floor(box_xyxy_norm[1] * h), 0, h - 1))
    x2 = int(np.clip(np.ceil(box_xyxy_norm[2] * w), x1 + 1, w))
    y2 = int(np.clip(np.ceil(box_xyxy_norm[3] * h), y1 + 1, h))
    total = float(cam.sum())
    if total <= 1e-12:
        return 0.0
    return float(cam[y1:y2, x1:x2].sum() / total)


def pointing_game_hit(cam: np.ndarray, box_xyxy_norm: Sequence[float]) -> bool:
    """Return True if global peak activation falls inside the target bounding box."""
    h, w = cam.shape
    flat_idx = int(np.argmax(cam))
    py, px = divmod(flat_idx, w)
    x1, y1, x2, y2 = box_xyxy_norm[0] * w, box_xyxy_norm[1] * h, box_xyxy_norm[2] * w, box_xyxy_norm[3] * h
    return bool(x1 <= px <= x2 and y1 <= py <= y2)


def overlay_heatmap(img_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend jet colormap Grad-CAM heatmap over RGB image."""
    heatmap = cv2.applyColorMap(np.uint8(255 * np.clip(cam, 0.0, 1.0)), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * img_rgb.astype(np.float32) + alpha * heatmap.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def deletion_faithfulness_curve(
    explainer: YOLODetectionGradCAM,
    img_path: str,
    target_box_xyxy_norm: Sequence[float],
    target_class: int,
    cam: np.ndarray,
    imgsz: int = 640,
    fractions: Sequence[float] = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5),
    seed: int = 42,
) -> Dict[str, List[float]]:
    """Measure target class score drop when progressively masking top-CAM vs random pixels."""
    img_rgb = np.asarray(Image.open(img_path).convert("RGB"))
    fill_val = int(round(float(img_rgb.mean())))
    flat_order = np.argsort(cam.flatten())[::-1]
    rng = np.random.RandomState(seed)
    rand_order = rng.permutation(cam.size)

    cam_scores = []
    rand_scores = []

    def _score(arr_rgb: np.ndarray) -> float:
        lb, ratio, pad = letterbox_image(arr_rgb, new_shape=imgsz)
        t = torch.from_numpy(lb).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(explainer.device)
        oh, ow = arr_rgb.shape[:2]
        box_lb = np.array(
            [
                target_box_xyxy_norm[0] * ow * ratio + pad[0],
                target_box_xyxy_norm[1] * oh * ratio + pad[1],
                target_box_xyxy_norm[2] * ow * ratio + pad[0],
                target_box_xyxy_norm[3] * oh * ratio + pad[1],
            ],
            dtype=np.float32,
        )
        with torch.no_grad():
            out = explainer.model(t)
            raw = (out[0] if isinstance(out, (list, tuple)) else out)[0].detach().cpu().numpy()
        boxes_xyxy = _xywh_to_xyxy_np(raw[:4, :].T)
        ious = _iou_one_to_many(box_lb, boxes_xyxy)
        probs = raw[4 + int(target_class), :]
        mask = ious >= 0.3
        if np.any(mask):
            return float(probs[mask].max())
        return float(probs[int(np.argmax(ious))])

    for frac in fractions:
        k = int(round(frac * cam.size))
        for order, out_list in ((flat_order, cam_scores), (rand_order, rand_scores)):
            perturbed = img_rgb.copy().reshape(-1, 3)
            if k > 0:
                perturbed[order[:k]] = fill_val
            out_list.append(_score(perturbed.reshape(img_rgb.shape)))

    _trapz = getattr(np, "trapezoid", None) or np.trapz
    return {
        "fractions": [float(f) for f in fractions],
        "cam_deletion_scores": cam_scores,
        "random_deletion_scores": rand_scores,
        "cam_auc": float(_trapz(cam_scores, fractions)),
        "random_auc": float(_trapz(rand_scores, fractions)),
    }


def head_randomization_sanity_check(
    weights_path: str,
    img_path: str,
    target_box_xyxy_norm: Sequence[float],
    target_class: int,
    imgsz: int = 640,
    seed: int = 42,
) -> Dict[str, float]:
    """Adebayo et al.-style cascading sanity check: randomize Detect head cv3 weights & measure CAM correlation."""
    from scipy.stats import spearmanr

    exp_trained = YOLODetectionGradCAM(weights_path)
    trained_res = exp_trained.explain(img_path, target_box_xyxy_norm, target_class, imgsz=imgsz)
    cam_trained = trained_res["cam"]

    # Randomize detection classification head weights in-place on a copy
    torch.manual_seed(seed)
    with torch.no_grad():
        for m in exp_trained.detect_head.cv3.modules():
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()

    rand_res = exp_trained.explain(
        img_path,
        target_box_xyxy_norm,
        target_class,
        imgsz=imgsz,
        layer_name=trained_res["layer"],
        force_anchor=(int(trained_res["scale_idx"]), int(trained_res["grid_xy"][1]), int(trained_res["grid_xy"][0])),
    )
    cam_rand = rand_res["cam"]
    exp_trained.close()

    rho, pval = spearmanr(cam_trained.flatten(), cam_rand.flatten())
    return {
        "spearman_rho": float(0.0 if np.isnan(rho) else rho),
        "p_value": float(1.0 if np.isnan(pval) else pval),
        "layer": str(trained_res["layer"]),
    }
