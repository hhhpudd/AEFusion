"""Formal Kvasir-SEG Controlled Ablation Runner (V0 Concat, V1 w/o DAPA, V3 DAPA-Circle, etc.)."""

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["v0_concat", "v1_no_dapa", "v3_dapa_circle", "aefusion_v2", "cafnet_ring"], required=True)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--data-root", type=str, default="./data/kvasir352")
    p.add_argument("--split-manifest", type=str, default="./data/kvasir_split_manifest.csv")
    p.add_argument("--pretrained-dir", type=str, default="./pretrained")
    p.add_argument("--data-root", type=str, default="./data/kvasir352")
    p.add_argument("--split-manifest", type=str, default="./data/kvasir_split_manifest.csv")
    p.add_argument("--pretrained-dir", type=str, default="./pretrained")
    p.add_argument("--preflight-only", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"

    ROOT = Path(__file__).resolve().parent
    DATA_DIR = Path(args.data_root)
    SPLIT_MANIFEST = Path(args.split_manifest)
    PRE_DIR = Path(args.pretrained_dir)
    RESNET_CKPT = PRE_DIR / "resnet34-43635321.pth"
    VMAMBA_CKPT = PRE_DIR / "vssmtiny_dp01_ckpt_epoch_292.pth"

    run_dir = ROOT / "runs" / "kvasir_ablation" / f"{args.mode}_seed{args.seed}"
    if not args.preflight_only and (run_dir / "final_report.json").exists():
        try:
            if json.loads((run_dir / "final_report.json").read_text()).get("state") == "complete":
                print(f"SKIP_ALREADY_COMPLETE: {run_dir}", flush=True)
                return
        except Exception:
            pass

    sys.path.insert(0, str(ROOT))

    import cv2
    import numpy as np
    import albumentations as A
    import torch
    import torchvision.transforms as T

    from lib.vmamba_official.vmamba import Backbone_VSSM
    from formal_models import FormalDualBranchNet, structure_loss, compute_clean_shape_reg, compute_v2_ellipse_loss
    from formal_utils import utc_now, write_json, set_seed, seed_worker, fit_moment_ellipse_ordered, seg_and_boundary_metrics, summarize_dapa_geometry

    need_ellipse = args.mode in ("aefusion_v2", "v3_dapa_circle")
    is_circle = (args.mode == "v3_dapa_circle")

    class KvasirDS(torch.utils.data.Dataset):
        def __init__(self, img_npy, msk_npy, indices, is_train=True, fit_ell=False):
            self.images = np.load(str(img_npy), mmap_mode="r")
            self.masks = np.load(str(msk_npy), mmap_mode="r")
            self.indices = np.asarray(indices, dtype=np.int64)
            self.fit_ell = fit_ell
            self.norm = T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
            self.aug = A.Compose([
                A.ShiftScaleRotate(shift_limit=0.15, scale_limit=0.15, rotate_limit=25, p=0.5, border_mode=0),
                A.ColorJitter(), A.HorizontalFlip(), A.VerticalFlip(),
            ]) if is_train else None

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, pos):
            idx = int(self.indices[pos])
            img = np.array(self.images[idx], copy=True)
            gt = np.array(self.masks[idx], copy=True).astype(np.float32) / 255.0
            if self.aug is not None:
                out = self.aug(image=img, mask=gt)
                img, gt = out["image"], out["mask"]
            img_t = self.norm(img)
            gt_t = torch.from_numpy(gt).float().unsqueeze(0)
            if self.fit_ell:
                th, cf = fit_moment_ellipse_ordered(gt)
                return img_t, gt_t, torch.from_numpy(th), torch.tensor(cf, dtype=torch.float32)
            return img_t, gt_t

    @torch.no_grad()
    def eval_val(model, loader):
        model.eval()
        dices, ious = [], []
        for imgs, gts in loader:
            probs = torch.sigmoid(model(imgs.cuda(non_blocking=True))[2]).cpu().numpy()[:, 0]
            gts_np = gts.numpy()[:, 0] > 0.5
            preds_np = probs > 0.5
            for g, p in zip(gts_np, preds_np):
                inter = float(np.logical_and(g, p).sum())
                gs, ps = float(g.sum()), float(p.sum())
                dices.append(2.0 * (inter + 1e-15) / (gs + ps + 1e-15))
                ious.append((inter + 1e-15) / (gs + ps - inter + 1e-15))
        return float(np.mean(dices)), float(np.mean(ious))

    @torch.no_grad()
    def eval_test(model):
        model.eval()
        imgs = np.load(str(DATA_DIR / "data_test.npy"), mmap_mode="r")
        msks = np.load(str(DATA_DIR / "mask_test.npy"), mmap_mode="r")
        manifest = [r for r in csv.DictReader(SPLIT_MANIFEST.open(encoding="utf-8")) if r["split"] == "test"]
        manifest.sort(key=lambda r: int(r["index"]))
        norm = T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        rows_352, rows_nat = [], []
        stage_ell = {4: [], 3: [], 2: [], 1: []}
        for idx in range(120):
            inp = norm(np.array(imgs[idx], copy=True)).unsqueeze(0).cuda()
            prob_352 = torch.sigmoid(model(inp)[2])[0, 0].cpu().numpy()
            gt_352 = np.array(msks[idx], copy=False) > 127
            m352 = seg_and_boundary_metrics(gt_352, prob_352 > 0.5)
            m352["index"], m352["sample_id"] = idx, manifest[idx]["sample_id"]
            gt_nat = cv2.imread(str(manifest[idx]["mask_path"]), cv2.IMREAD_GRAYSCALE) > 127
            prob_nat = cv2.resize(prob_352, (gt_nat.shape[1], gt_nat.shape[0]), interpolation=cv2.INTER_LINEAR)
            mnat = seg_and_boundary_metrics(gt_nat, prob_nat > 0.5)
            gt_th, _ = fit_moment_ellipse_ordered(gt_352.astype(np.float32))
            m352["gt_aspect_ratio"] = float(gt_th[2] / max(gt_th[3], 1e-6))
            m352["native_dice"], m352["native_iou"], m352["native_hd95"] = mnat["dice"], mnat["iou"], mnat["hd95"]
            rows_352.append(m352)
            rows_nat.append(mnat)
            if need_ellipse:
                ys = np.linspace(-1.0, 1.0, 352, dtype=np.float32)[:, None]
                xs = np.linspace(-1.0, 1.0, 352, dtype=np.float32)[None, :]
                dx_g, dy_g = xs - gt_th[0], ys - gt_th[1]
                cg, sg = math.cos(gt_th[4]), math.sin(gt_th[4])
                em_gt = (((cg * dx_g + sg * dy_g) / gt_th[2]) ** 2 + ((-sg * dx_g + cg * dy_g) / gt_th[3]) ** 2) <= 1.0
                for st_num, dm in zip((4, 3, 2, 1), model.get_dapa_stages()):
                    p = dm.current_params[0].cpu().numpy()
                    dx_p, dy_p = xs - p[0], ys - p[1]
                    cp, sp = math.cos(p[4]), math.sin(p[4])
                    em_pr = (((cp * dx_p + sp * dy_p) / max(p[2], 0.02)) ** 2 + ((-sp * dx_p + cp * dy_p) / max(p[3], 0.02)) ** 2) <= 1.0
                    inter_e = float(np.logical_and(em_gt, em_pr).sum())
                    union_e = float(np.logical_or(em_gt, em_pr).sum())
                    dphi = 0.5 * math.atan2(math.sin(2.0 * (p[4] - gt_th[4])), math.cos(2.0 * (p[4] - gt_th[4])))
                    stage_ell[st_num].append({
                        "cx": float(p[0]), "cy": float(p[1]), "a": float(p[2]), "b": float(p[3]), "phi": float(p[4]),
                        "ar": float(p[2] / max(p[3], 1e-6)), "ell_gt_iou": inter_e / max(union_e, 1.0),
                        "center_err": math.hypot(float(p[0] - gt_th[0]), float(p[1] - gt_th[1])),
                        "angle_err_deg": abs(math.degrees(dphi)), "elongated": bool(m352["gt_aspect_ratio"] >= 1.35),
                    })
        agg_352 = {k: float(np.mean([r[k] for r in rows_352])) for k in ("dice", "iou", "recall", "precision", "hd95", "assd", "bf1")}
        agg_nat = {k: float(np.mean([r[k] for r in rows_nat])) for k in ("dice", "iou", "recall", "precision", "hd95", "assd", "bf1")}
        return agg_352, agg_nat, (summarize_dapa_geometry(stage_ell) if need_ellipse else None), rows_352

    perm = np.random.RandomState(20261001).permutation(880)
    val_idx, train_idx = perm[:88], perm[88:]
    set_seed(args.seed)
    train_ds = KvasirDS(DATA_DIR / "data_train.npy", DATA_DIR / "mask_train.npy", train_idx, is_train=True, fit_ell=need_ellipse)
    val_ds = KvasirDS(DATA_DIR / "data_train.npy", DATA_DIR / "mask_train.npy", val_idx, is_train=False, fit_ell=False)
    gen = torch.Generator().manual_seed(args.seed)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, worker_init_fn=seed_worker, generator=gen)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    model = FormalDualBranchNet(Backbone_VSSM, mode=args.mode, input_size=352, resnet_ckpt=RESNET_CKPT, vmamba_ckpt=VMAMBA_CKPT).cuda()

    def batch_loss(pack):
        if need_ellipse:
            imgs, gts, ep, ec = [t.cuda(non_blocking=True) for t in pack]
        else:
            imgs, gts = [t.cuda(non_blocking=True) for t in pack]
        z_x, z_m, z_o = model(imgs)
        seg = 0.6 * structure_loss(z_o, gts) + 0.3 * structure_loss(z_m, gts) + 0.1 * structure_loss(z_x, gts)
        if need_ellipse:
            stages = model.get_dapa_stages()
            ls = compute_clean_shape_reg(stages)
            le = compute_v2_ellipse_loss(stages, ep, ec, param_w=0.25, circle_only=is_circle)
            return seg + 0.02 * ls + 0.20 * le, {"seg": float(seg.detach()), "shape": float(ls.detach()), "ell": float(le.detach())}
        return seg, {"seg": float(seg.detach()), "shape": 0.0, "ell": 0.0}

    # Preflight
    model.train()
    torch.cuda.reset_peak_memory_stats()
    loss, parts = batch_loss(next(iter(train_loader)))
    loss.backward()
    torch.cuda.synchronize()
    reg_p = sum(p.numel() for p in model.parameters())
    act_p = sum(p.numel() for p in model.parameters() if p.grad is not None)
    dead = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    peak_mib = torch.cuda.max_memory_allocated() / 1048576.0
    pf = {"mode": args.mode, "gpu": args.gpu, "registered_params": reg_p, "active_params": act_p, "dead": dead, "peak_vram_mib": round(peak_mib, 1)}
    write_json(run_dir / "preflight.json", pf)
    print("PREFLIGHT_KVASIR:", json.dumps(pf), flush=True)
    assert len(dead) == 0, f"Dead params: {dead}"
    if args.preflight_only:
        return

    set_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, worker_init_fn=seed_worker, generator=gen)
    model = FormalDualBranchNet(Backbone_VSSM, mode=args.mode, input_size=352, resnet_ckpt=RESNET_CKPT, vmamba_ckpt=VMAMBA_CKPT).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0.5, 0.999), weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)

    best_all_val, best_all_ep, best_all_state = -1.0, 0, None
    best_conv_val, best_conv_ep, best_conv_state = -1.0, 0, None
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.monotonic()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        sums = {"seg": 0.0, "shape": 0.0, "ell": 0.0}
        nb = len(train_loader)
        for step, pack in enumerate(train_loader, 1):
            l, pt = batch_loss(pack)
            (l / args.grad_accum).backward()
            for k in sums:
                sums[k] += pt[k]
            if step % args.grad_accum == 0 or step == nb:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        lr_now = optimizer.param_groups[0]["lr"]
        scheduler.step()
        vd, vi = eval_val(model, val_loader)
        if vd > best_all_val:
            best_all_val, best_all_ep = vd, epoch
            best_all_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch >= 60 and vd > best_conv_val:
            best_conv_val, best_conv_ep = vd, epoch
            best_conv_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        row = {"epoch": epoch, "lr": lr_now, "seg_loss": round(sums["seg"]/nb, 5), "ell_loss": round(sums["ell"]/nb, 5),
               "val_dice": round(vd, 5), "val_iou": round(vi, 5), "best_all": round(best_all_val, 5), "best_all_ep": best_all_ep,
               "sec": round(time.monotonic() - t0, 2)}
        history.append(row)
        if epoch % 10 == 0 or epoch == 1 or epoch == args.epochs:
            print(f"[KVASIR/{args.mode}] ep={epoch:03d}/{args.epochs} val={vd:.4f} best_all={best_all_val:.4f}@ep{best_all_ep}", flush=True)

    with (run_dir / "val_history.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)

    fn352, fnnat, fngeom, _ = eval_test(model)
    model.load_state_dict(best_conv_state, strict=True)
    cv352, cvnat, cvgeom, _ = eval_test(model)
    model.load_state_dict(best_all_state, strict=True)
    torch.save(best_all_state, str(run_dir / "best_val.pth"))
    ba352, banat, bageom, rows_best = eval_test(model)

    with (run_dir / "per_image_test.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_best[0].keys()))
        w.writeheader()
        w.writerows(rows_best)

    rep = {
        "state": "complete", "task": "kvasir_ablation", "mode": args.mode, "seed": args.seed, "gpu": args.gpu,
        "registered_params": reg_p, "active_params": act_p,
        "best_val_all_epoch": best_all_ep, "best_val_all_dice": best_all_val,
        "val_selected_all_test_352": ba352, "val_selected_all_test_native": banat, "val_selected_all_geometry": bageom,
        "best_val_conv_epoch": best_conv_ep, "best_val_conv_dice": best_conv_val,
        "val_selected_conv_test_352": cv352, "val_selected_conv_test_native": cvnat, "val_selected_conv_geometry": cvgeom,
        "final_epoch_test_352": fn352, "final_epoch_test_native": fnnat, "final_epoch_geometry": fngeom,
        "finished": utc_now(),
    }
    write_json(run_dir / "final_report.json", rep)
    print(f"DONE_KVASIR_{args.mode}: best_all={ba352['dice']:.4f}@ep{best_all_ep} best_conv={cv352['dice']:.4f}@ep{best_conv_ep} ep150={fn352['dice']:.4f}", flush=True)


if __name__ == "__main__":
    main()
