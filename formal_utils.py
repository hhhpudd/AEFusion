"""Shared deterministic seeding, moment-ellipse fitting, and segmentation/boundary metrics."""

import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import torch


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False


def seed_worker(worker_id):
    s = (torch.initial_seed() + worker_id) % (2 ** 32)
    random.seed(s)
    np.random.seed(s)


def fit_moment_ellipse_ordered(mask_01):
    """Fit ordered moment ellipse (a >= b, phi in (-pi/2, pi/2]) in [-1, 1]^2."""
    h, w = mask_01.shape
    m = (mask_01 > 0.5).astype(np.float32)
    total = float(m.sum())
    if total < 4.0:
        return np.array([0.0, 0.0, 0.5, 0.5, 0.0], dtype=np.float32), 0.0
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    cx = float((xs * m).sum() / total)
    cy = float((ys * m).sum() / total)
    dx = xs - cx
    dy = ys - cy
    xx = float((dx * dx * m).sum() / total)
    yy = float((dy * dy * m).sum() / total)
    xy = float((dx * dy * m).sum() / total)
    trace = xx + yy
    det = xx * yy - xy * xy
    disc = math.sqrt(max(trace * trace - 4.0 * det, 0.0))
    lam1 = max(0.5 * (trace + disc), 1e-6)
    lam2 = max(0.5 * (trace - disc), 1e-6)
    phi = 0.0 if (abs(xx - yy) < 1e-12 and abs(xy) < 1e-12) else 0.5 * math.atan2(2.0 * xy, xx - yy)
    a = float(np.clip(2.0 * math.sqrt(lam1), 0.05, 0.95))
    b = float(np.clip(2.0 * math.sqrt(lam2), 0.05, 0.95))
    if b > a:
        a, b = b, a
    cos_p, sin_p = math.cos(phi), math.sin(phi)
    u = cos_p * dx + sin_p * dy
    v = -sin_p * dx + cos_p * dy
    em = ((u / a) ** 2 + (v / b) ** 2 <= 1.0).astype(np.float32)
    inter = float((em * m).sum())
    union = float(em.sum() + total - inter)
    conf = inter / (union + 1e-6)
    return np.array([cx, cy, a, b, phi], dtype=np.float32), float(conf)


def seg_and_boundary_metrics(gt_bool, pred_bool, band=3):
    inter = float(np.logical_and(gt_bool, pred_bool).sum())
    gt_s, pr_s = float(gt_bool.sum()), float(pred_bool.sum())
    union = gt_s + pr_s - inter
    dice = 2.0 * (inter + 1e-15) / (gt_s + pr_s + 1e-15)
    iou = (inter + 1e-15) / (union + 1e-15)
    rec = (inter + 1e-15) / (gt_s + 1e-15)
    prec = (inter + 1e-15) / (pr_s + 1e-15)

    struct = ndi.generate_binary_structure(2, 2)
    gt_edge = gt_bool & ~ndi.binary_erosion(gt_bool, structure=struct)
    pr_edge = pred_bool & ~ndi.binary_erosion(pred_bool, structure=struct)
    diag = math.hypot(gt_bool.shape[0], gt_bool.shape[1])
    if not gt_edge.any() or not pr_edge.any():
        hd95, assd, bf1 = diag, diag, 0.0
    else:
        gt_d = ndi.distance_transform_edt(~gt_edge)
        pr_d = ndi.distance_transform_edt(~pr_edge)
        dists = np.concatenate((gt_d[pr_edge], pr_d[gt_edge]))
        hd95 = float(np.percentile(dists, 95))
        assd = float(dists.mean())
        gt_b = ndi.binary_dilation(gt_bool, structure=struct, iterations=band) & ~ndi.binary_erosion(gt_bool, structure=struct, iterations=band)
        pr_b = ndi.binary_dilation(pred_bool, structure=struct, iterations=band) & ~ndi.binary_erosion(pred_bool, structure=struct, iterations=band)
        ov = float(np.logical_and(gt_b, pr_b).sum())
        bp = ov / (float(pr_b.sum()) + 1e-15)
        br = ov / (float(gt_b.sum()) + 1e-15)
        bf1 = 2.0 * bp * br / (bp + br + 1e-15)
    return {"dice": dice, "iou": iou, "recall": rec, "precision": prec, "hd95": hd95, "assd": assd, "bf1": bf1}


def summarize_dapa_geometry(stage_ell_stats):
    geom = {}
    for st_num in (4, 3, 2, 1):
        items = stage_ell_stats[st_num]
        elong = [x["angle_err_deg"] for x in items if x["elongated"]]
        geom[f"stage{st_num}"] = {
            "ell_gt_iou_mean": float(np.mean([x["ell_gt_iou"] for x in items])),
            "center_err_mean": float(np.mean([x["center_err"] for x in items])),
            "angle_err_deg_elongated": float(np.mean(elong)) if elong else None,
            "a_mean": float(np.mean([x["a"] for x in items])),
            "b_mean": float(np.mean([x["b"] for x in items])),
            "ar_mean": float(np.mean([x["ar"] for x in items])),
            "cx_std": float(np.std([x["cx"] for x in items])),
            "cy_std": float(np.std([x["cy"] for x in items])),
            "a_std": float(np.std([x["a"] for x in items])),
            "b_std": float(np.std([x["b"] for x in items])),
            "phi_std": float(np.std([x["phi"] for x in items])),
        }
    return geom
