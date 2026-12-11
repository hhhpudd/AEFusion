"""Formal PraNet 5-Dataset Full-1450 Joint Training Runner (900 Kvasir + 550 ClinicDB -> 798 Test Images).

Trains AEFusion_v2 on all 1,450 training images without a held-out validation split,
and evaluates the fixed final Epoch-150 checkpoint at native resolution across all 798 test images.
"""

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
    p.add_argument("--mode", choices=["aefusion_v2"], default="aefusion_v2")
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--data-dir", type=str, default="./data/polyp352")
    p.add_argument("--gt-root", type=str, default="./data/gt798/GT")
    p.add_argument("--mapping-json", type=str, default="./data/mapping_798.json")
    p.add_argument("--pretrained-dir", type=str, default="./pretrained")
    p.add_argument("--data-dir", type=str, default="./data/polyp352")
    p.add_argument("--gt-root", type=str, default="./data/gt798/GT")
    p.add_argument("--mapping-json", type=str, default="./data/mapping_798.json")
    p.add_argument("--pretrained-dir", type=str, default="./pretrained")
    p.add_argument("--preflight-only", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"

    ROOT = Path(__file__).resolve().parent
    DATA_DIR = Path(args.data_dir)
    PRE_DIR = Path(args.pretrained_dir)
    RESNET_CKPT = PRE_DIR / "resnet34-43635321.pth"
    VMAMBA_CKPT = PRE_DIR / "vssmtiny_dp01_ckpt_epoch_292.pth"

    run_dir = ROOT / "runs" / "joint5_full1450" / f"{args.mode}_seed{args.seed}"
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

    from formal_models import FormalDualBranchNet, structure_loss, compute_clean_shape_reg, compute_v2_ellipse_loss
    from formal_utils import utc_now, write_json, set_seed, seed_worker, fit_moment_ellipse_ordered, seg_and_boundary_metrics, summarize_dapa_geometry

    TEST_SETS = ["kvasir", "clinicdb", "colondb", "cvc300", "etis"]

    def build_model():
        from lib.vmamba_official.vmamba import Backbone_VSSM
        return FormalDualBranchNet(Backbone_VSSM, mode="aefusion_v2", input_size=352, resnet_ckpt=RESNET_CKPT, vmamba_ckpt=VMAMBA_CKPT).cuda()

    def forward_prob(model, imgs):
        out = model(imgs)
        return torch.sigmoid(out[2])

    class JointDS(torch.utils.data.Dataset):
        def __init__(self, img_npy, msk_npy, indices, is_train=True, fit_ell=True):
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

    GT_ROOT = Path(args.gt_root)
    MAPPING_798 = json.loads(Path(args.mapping_json).read_text(encoding="utf-8"))
    DS_FOLDER = {
        "kvasir": "Kvasir",
        "clinicdb": "CVC-ClinicDB",
        "colondb": "CVC-ColonDB",
        "cvc300": "CVC-300",
        "etis": "ETIS-LaribPolypDB",
    }
    test_meta = {}
    for ds in TEST_SETS:
        ds_map = MAPPING_798[ds]
        items = []
        for idx in range(len(ds_map)):
            fname = ds_map[str(idx)]
            mpath = GT_ROOT / DS_FOLDER[ds] / fname
            assert mpath.exists(), f"Missing native GT mask: {mpath}"
            items.append({"index": idx, "sample_id": f"{ds}/{fname}", "raw_mask_path": str(mpath)})
        test_meta[ds] = items

    for ds in TEST_SETS:
        for check_i in (0, len(test_meta[ds]) - 1):
            arr = cv2.imread(test_meta[ds][check_i]["raw_mask_path"], cv2.IMREAD_GRAYSCALE)
            assert arr is not None and arr.ndim == 2, f"Unreadable GT mask: {test_meta[ds][check_i]['raw_mask_path']}"

    @torch.no_grad()
    def eval_all5(model, collect_geometry=False):
        model.eval()
        norm = T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        ds_summary = {}
        all_rows = []
        stage_ell = {4: [], 3: [], 2: [], 1: []}

        for ds in TEST_SETS:
            imgs = np.load(str(DATA_DIR / f"data_{ds}.npy"), mmap_mode="r")
            msks = np.load(str(DATA_DIR / f"mask_{ds}.npy"), mmap_mode="r")
            meta = test_meta[ds]
            assert len(imgs) == len(meta)
            ds_rows = []
            for idx in range(len(imgs)):
                inp = norm(np.array(imgs[idx], copy=True)).unsqueeze(0).cuda()
                prob_352 = forward_prob(model, inp)[0, 0].cpu().numpy()
                gt_nat = cv2.imread(str(meta[idx]["raw_mask_path"]), cv2.IMREAD_GRAYSCALE) > 127
                prob_nat = cv2.resize(prob_352, (gt_nat.shape[1], gt_nat.shape[0]), interpolation=cv2.INTER_LINEAR)
                mnat = seg_and_boundary_metrics(gt_nat, prob_nat > 0.5)
                gt_352 = np.array(msks[idx], copy=False) > 127
                gt_th, _ = fit_moment_ellipse_ordered(gt_352.astype(np.float32))
                ar = float(gt_th[2] / max(gt_th[3], 1e-6))
                mnat["dataset"] = ds
                mnat["index"] = idx
                mnat["sample_id"] = meta[idx]["sample_id"]
                mnat["gt_aspect_ratio"] = ar
                ds_rows.append(mnat)
                all_rows.append(mnat)

                if collect_geometry:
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
                            "angle_err_deg": abs(math.degrees(dphi)), "elongated": bool(ar >= 1.35),
                        })

            ds_summary[ds] = {k: float(np.mean([r[k] for r in ds_rows])) for k in ("dice", "iou", "recall", "precision", "hd95", "assd", "bf1")}

        macro5 = {k: float(np.mean([ds_summary[ds][k] for ds in TEST_SETS])) for k in ("dice", "iou", "recall", "precision", "hd95", "assd", "bf1")}
        geom = summarize_dapa_geometry(stage_ell) if collect_geometry else None
        return ds_summary, macro5, geom, all_rows

    # Full 1,450 training images (900 Kvasir-SEG + 550 CVC-ClinicDB) under Standard PraNet Protocol
    train_idx = np.arange(1450)
    set_seed(args.seed)
    train_ds = JointDS(DATA_DIR / "data_train.npy", DATA_DIR / "mask_train.npy", train_idx, is_train=True, fit_ell=True)
    gen = torch.Generator().manual_seed(args.seed)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, worker_init_fn=seed_worker, generator=gen)

    model = build_model()

    def batch_loss(pack):
        imgs, gts, ep, ec = [t.cuda(non_blocking=True) for t in pack]
        z_x, z_m, z_o = model(imgs)
        seg = 0.6 * structure_loss(z_o, gts) + 0.3 * structure_loss(z_m, gts) + 0.1 * structure_loss(z_x, gts)
        stages = model.get_dapa_stages()
        return seg + 0.02 * compute_clean_shape_reg(stages) + 0.20 * compute_v2_ellipse_loss(stages, ep, ec, param_w=0.25)

    # Preflight
    model.train()
    torch.cuda.reset_peak_memory_stats()
    loss = batch_loss(next(iter(train_loader)))
    loss.backward()
    torch.cuda.synchronize()
    reg_p = sum(p.numel() for p in model.parameters())
    dead = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    peak_mib = torch.cuda.max_memory_allocated() / 1048576.0
    pf = {"mode": args.mode, "protocol": "full_1450", "gpu": args.gpu, "params": reg_p, "dead_count": len(dead), "peak_vram_mib": round(peak_mib, 1), "init_loss": round(float(loss.detach()), 4)}
    write_json(run_dir / "preflight.json", pf)
    print("PREFLIGHT_JOINT_FULL1450:", json.dumps(pf), flush=True)
    assert len(dead) == 0, f"Dead params: {dead}"
    if args.preflight_only:
        return

    set_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, worker_init_fn=seed_worker, generator=gen)
    model = build_model()

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0.5, 0.999), weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)

    history = []
    for epoch in range(1, args.epochs + 1):
        t0 = time.monotonic()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        tot_l, nb = 0.0, len(train_loader)
        for step, pack in enumerate(train_loader, 1):
            l = batch_loss(pack)
            (l / args.grad_accum).backward()
            tot_l += float(l.detach())
            if step % args.grad_accum == 0 or step == nb:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        lr_now = optimizer.param_groups[0]["lr"]
        scheduler.step()
        history.append({"epoch": epoch, "lr": lr_now, "loss": round(tot_l / nb, 5), "sec": round(time.monotonic() - t0, 2)})
        if epoch % 10 == 0 or epoch == 1 or epoch == args.epochs:
            print(f"[JOINT_FULL1450/{args.mode}_s{args.seed}] ep={epoch:03d}/{args.epochs} loss={tot_l/nb:.4f} lr={lr_now:.2e} sec={time.monotonic()-t0:.1f}", flush=True)

    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, str(run_dir / "epoch150.pth"))

    with (run_dir / "train_history.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)

    fn_ds, fn_m5, fn_geom, rows_fn = eval_all5(model, collect_geometry=True)

    with (run_dir / "per_image_test798_ep150.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_fn[0].keys()))
        w.writeheader()
        w.writerows(rows_fn)

    rep = {
        "state": "complete",
        "task": "joint5_full1450",
        "protocol": "Standard PraNet 1450 (fixed Epoch 150)",
        "mode": args.mode,
        "seed": args.seed,
        "gpu": args.gpu,
        "registered_params": reg_p,
        "final_epoch": args.epochs,
        "final_epoch_datasets": fn_ds,
        "final_epoch_macro5": fn_m5,
        "final_epoch_geometry": fn_geom,
        "finished": utc_now(),
    }
    write_json(run_dir / "final_report.json", rep)
    print(f"DONE_JOINT_FULL1450_{args.mode}_s{args.seed}: ep150_macro5_dice={fn_m5['dice']:.4f} ep150_macro5_iou={fn_m5['iou']:.4f}", flush=True)


if __name__ == "__main__":
    main()
