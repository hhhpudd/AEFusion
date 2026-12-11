"""Formal FAR-POLYP-SEG Official Patient-Level 5-Fold Cross-Validation Runner (256x256, Native Eval)."""

import argparse
import csv
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["aefusion_v2", "cafnet_ring"], required=True)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--archive", type=str, default="./data/far_polyp_seg/Dataset.zip")
    p.add_argument("--split-dir", type=str, default="./data/far_polyp_seg")
    p.add_argument("--pretrained-dir", type=str, default="./pretrained")
    p.add_argument("--archive", type=str, default="./data/far_polyp_seg/Dataset.zip")
    p.add_argument("--split-dir", type=str, default="./data/far_polyp_seg")
    p.add_argument("--pretrained-dir", type=str, default="./pretrained")
    p.add_argument("--preflight-only", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"

    ROOT = Path(__file__).resolve().parent
    FAR_REF = Path(args.split_dir)
    ARCHIVE = Path(args.archive)
    PRE_DIR = Path(args.pretrained_dir)
    RESNET_CKPT = PRE_DIR / "resnet34-43635321.pth"
    VMAMBA_CKPT = PRE_DIR / "vssmtiny_dp01_ckpt_epoch_292.pth"

    out_root = ROOT / "runs" / "far_cv5" / f"{args.mode}_seed{args.seed}"
    if not args.preflight_only and (out_root / "results_summary.json").exists():
        try:
            if json.loads((out_root / "results_summary.json").read_text()).get("complete"):
                print(f"SKIP_ALREADY_COMPLETE: {out_root}", flush=True)
                return
        except Exception:
            pass

    sys.path.insert(0, str(ROOT))

    import cv2
    import numpy as np
    from PIL import Image
    import albumentations as A
    import torch
    import torchvision.transforms as T

    from lib.vmamba_official.vmamba import Backbone_VSSM
    from formal_models import FormalDualBranchNet, structure_loss, compute_clean_shape_reg, compute_v2_ellipse_loss
    from formal_utils import utc_now, write_json, set_seed, seed_worker, fit_moment_ellipse_ordered, seg_and_boundary_metrics

    need_ellipse = (args.mode == "aefusion_v2")
    IMG_SIZE = 256

    # Load all 432 images/masks into RAM once (~80 MB total, super fast & zero disk copies!)
    with zipfile.ZipFile(str(ARCHIVE)) as zf:
        img_map, msk_map = {}, {}
        for name in zf.namelist():
            parts = Path(name).parts
            if len(parts) < 4 or not parts[1].startswith("Patient"):
                continue
            key = (parts[1], Path(name).stem.lower())
            if parts[2] == "Polyp":
                img_map[key] = name
            elif parts[2] == "BinaryMask":
                msk_map[key] = name
        by_id = {}
        for key in sorted(img_map):
            fid = key[0] + "/" + Path(img_map[key]).name
            im = np.array(Image.open(io.BytesIO(zf.read(img_map[key]))).convert("RGB"))
            mk = (np.array(Image.open(io.BytesIO(zf.read(msk_map[key]))).convert("L")) > 127).astype(np.uint8)
            by_id[fid] = (im, mk, key[0])
    assert len(by_id) == 432

    class FarDS(torch.utils.data.Dataset):
        def __init__(self, fids, is_train=True, fit_ell=False):
            self.fids = list(fids)
            self.is_train = is_train
            self.fit_ell = fit_ell
            self.norm = T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
            self.aug = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.Rotate(limit=15, p=0.3, border_mode=0),
            ]) if is_train else None

        def __len__(self):
            return len(self.fids)

        def __getitem__(self, i):
            fid = self.fids[i]
            im_raw, mk_raw, _ = by_id[fid]
            im = cv2.resize(im_raw, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
            mk = cv2.resize(mk_raw, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST).astype(np.float32)
            if self.aug is not None:
                out = self.aug(image=im, mask=mk)
                im, mk = out["image"], out["mask"]
            im_t = self.norm(im)
            mk_t = torch.from_numpy(mk).float().unsqueeze(0)
            if self.fit_ell:
                th, cf = fit_moment_ellipse_ordered(mk)
                return im_t, mk_t, torch.from_numpy(th), torch.tensor(cf, dtype=torch.float32)
            return im_t, mk_t, fid

    @torch.no_grad()
    def eval_native_fids(model, fids, full_metrics=False):
        model.eval()
        norm = T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        rows = []
        for fid in fids:
            im_raw, mk_raw, pat = by_id[fid]
            im_in = cv2.resize(im_raw, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
            inp = norm(im_in).unsqueeze(0).cuda()
            prob_256 = torch.sigmoid(model(inp)[2])[0, 0].cpu().numpy()
            prob_nat = cv2.resize(prob_256, (mk_raw.shape[1], mk_raw.shape[0]), interpolation=cv2.INTER_LINEAR)
            gt_b, pr_b = (mk_raw > 0), (prob_nat > 0.5)
            if full_metrics:
                m = seg_and_boundary_metrics(gt_b, pr_b)
                m["frame_id"], m["patient"] = fid, pat
                rows.append(m)
            else:
                inter = float(np.logical_and(gt_b, pr_b).sum())
                gs, ps = float(gt_b.sum()), float(pr_b.sum())
                d = 2.0 * inter / (gs + ps) if (gs + ps) > 0 else 0.0
                io_v = inter / (gs + ps - inter) if (gs + ps - inter) > 0 else 0.0
                rows.append({"dice": d, "iou": io_v})
        if full_metrics:
            agg = {k: float(np.mean([r[k] for r in rows])) for k in ("dice", "iou", "recall", "precision", "hd95", "assd", "bf1")}
            return agg, rows
        return float(np.mean([r["dice"] for r in rows])), float(np.mean([r["iou"] for r in rows]))

    fold_summaries = []
    oof_rows = []
    folds_to_run = [0] if args.preflight_only else [0, 1, 2, 3, 4]

    for fold in folds_to_run:
        split = json.loads((FAR_REF / "official_splits" / f"fold{fold}.json").read_text(encoding="utf-8"))
        fdir = out_root / f"fold{fold}"
        if not args.preflight_only and (fdir / "summary.json").exists():
            s_prev = json.loads((fdir / "summary.json").read_text())
            if s_prev.get("state") == "complete":
                fold_summaries.append(s_prev)
                oof_rows.extend(list(csv.DictReader((fdir / "test_per_image.csv").open(encoding="utf-8"))))
                print(f"[FAR/{args.mode}] fold{fold} already complete, skipping.", flush=True)
                continue

        set_seed(args.seed + fold * 100)
        tr_ds = FarDS(split["train"], is_train=True, fit_ell=need_ellipse)
        gen = torch.Generator().manual_seed(args.seed + fold * 100)
        tr_loader = torch.utils.data.DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True, worker_init_fn=seed_worker, generator=gen)

        model = FormalDualBranchNet(Backbone_VSSM, mode=args.mode, input_size=IMG_SIZE, resnet_ckpt=RESNET_CKPT, vmamba_ckpt=VMAMBA_CKPT).cuda()

        def batch_loss(pack):
            if need_ellipse:
                imgs, gts, ep, ec = [t.cuda(non_blocking=True) for t in pack]
            else:
                imgs, gts = pack[0].cuda(non_blocking=True), pack[1].cuda(non_blocking=True)
            z_x, z_m, z_o = model(imgs)
            seg = 0.6 * structure_loss(z_o, gts) + 0.3 * structure_loss(z_m, gts) + 0.1 * structure_loss(z_x, gts)
            if need_ellipse:
                stages = model.get_dapa_stages()
                return seg + 0.02 * compute_clean_shape_reg(stages) + 0.20 * compute_v2_ellipse_loss(stages, ep, ec, param_w=0.25)
            return seg

        if args.preflight_only:
            model.train()
            loss = batch_loss(next(iter(tr_loader)))
            loss.backward()
            torch.cuda.synchronize()
            dead = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
            print("PREFLIGHT_FAR:", json.dumps({"mode": args.mode, "gpu": args.gpu, "params": sum(p.numel() for p in model.parameters()), "dead": dead}), flush=True)
            assert len(dead) == 0
            return

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0.9, 0.999), weight_decay=0.0)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
        best_val, best_ep, best_state = -1.0, 0, None
        t_fold = time.monotonic()

        for ep in range(1, args.epochs + 1):
            model.train()
            for pack in tr_loader:
                optimizer.zero_grad(set_to_none=True)
                loss = batch_loss(pack)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
            scheduler.step()
            vd, vi = eval_native_fids(model, split["val"], full_metrics=False)
            if vd > best_val:
                best_val, best_ep = vd, ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ep % 30 == 0 or ep == args.epochs:
                print(f"[FAR/{args.mode} f{fold}] ep={ep:03d}/{args.epochs} val={vd:.4f} best={best_val:.4f}@ep{best_ep}", flush=True)

        fdir.mkdir(parents=True, exist_ok=True)
        model.load_state_dict(best_state, strict=True)
        torch.save(best_state, str(fdir / "best_val.pth"))
        test_agg, test_rows = eval_native_fids(model, split["test"], full_metrics=True)
        for r in test_rows:
            r["fold"] = fold
        with (fdir / "test_per_image.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(test_rows[0].keys()))
            w.writeheader()
            w.writerows(test_rows)

        s_fold = {
            "state": "complete", "fold": fold, "mode": args.mode, "seed": args.seed,
            "best_val_epoch": best_ep, "best_val_dice": best_val, "test_native": test_agg,
            "elapsed_sec": round(time.monotonic() - t_fold, 1), "finished": utc_now(),
        }
        write_json(fdir / "summary.json", s_fold)
        fold_summaries.append(s_fold)
        oof_rows.extend(test_rows)
        print(f"DONE_FAR_{args.mode}_f{fold}: test_dice={test_agg['dice']:.4f} test_iou={test_agg['iou']:.4f} (best_val={best_val:.4f}@ep{best_ep})", flush=True)

    dices = [f["test_native"]["dice"] for f in fold_summaries]
    ious = [f["test_native"]["iou"] for f in fold_summaries]
    hd95s = [f["test_native"]["hd95"] for f in fold_summaries]
    with (out_root / "out_of_fold_per_image.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(oof_rows[0].keys()))
        w.writeheader()
        w.writerows(oof_rows)

    final_sum = {
        "complete": True, "mode": args.mode, "seed": args.seed, "gpu": args.gpu,
        "fold_mean_dice": float(np.mean(dices)),
        "fold_std_ddof1_dice": float(np.std(dices, ddof=1)),
        "fold_std_ddof0_dice": float(np.std(dices, ddof=0)),
        "fold_mean_iou": float(np.mean(ious)),
        "fold_std_ddof1_iou": float(np.std(ious, ddof=1)),
        "fold_mean_hd95": float(np.mean(hd95s)),
        "oof_all432_dice": float(np.mean([float(r["dice"]) for r in oof_rows])),
        "oof_all432_iou": float(np.mean([float(r["iou"]) for r in oof_rows])),
        "folds": fold_summaries,
        "finished": utc_now(),
    }
    write_json(out_root / "results_summary.json", final_sum)
    print(f"DONE_FAR_ALL_{args.mode}: mean_dice={final_sum['fold_mean_dice']:.4f}±{final_sum['fold_std_ddof1_dice']:.4f} mean_iou={final_sum['fold_mean_iou']:.4f}±{final_sum['fold_std_ddof1_iou']:.4f}", flush=True)


if __name__ == "__main__":
    main()
