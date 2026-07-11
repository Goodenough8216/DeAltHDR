#!/usr/bin/env python3
"""
Test DeAltHDR on DeepHDRVideo real benchmark dataset (2-exposure mode).
Computes: PSNR/SSIM (mu-law domain), LPIPS (gamma→clip domain), HDR-VDP-2.
"""
import argparse
import csv
import math
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[0]))

from basicsr.data.real_benchmark_dataset import Real_Benchmark_Dataset
from basicsr.models import create_model
from basicsr.utils.options import parse as parse_options

_LOG_DENOM = math.log(1.0 + 5000.0)


def mu_law(x):
    return torch.log1p(5000.0 * x.clamp(min=0)) / _LOG_DENOM


def compute_psnr_torch(pred, target, data_range=1.0):
    mse = torch.mean((pred - target) ** 2)
    if mse.item() == 0:
        return 100.0
    return float(20 * math.log10(data_range) - 10 * math.log10(mse.item()))


def compute_ssim_torch(pred, target, data_range=1.0):
    from skimage.metrics import structural_similarity
    p = pred.permute(1, 2, 0).cpu().numpy()
    t = target.permute(1, 2, 0).cpu().numpy()
    return float(structural_similarity(p, t, data_range=data_range, channel_axis=2))


def load_lpips(device):
    import lpips
    return lpips.LPIPS(net='alex', verbose=False).to(device)


def compute_lpips(lpips_fn, pred, target):
    p = pred.unsqueeze(0).clamp(0, 1).to(next(lpips_fn.parameters()).device)
    t = target.unsqueeze(0).clamp(0, 1).to(p.device)
    return float(lpips_fn(p, t, normalize=False).item())


def load_hdrvdp():
    try:
        import hdrvdp
        return hdrvdp
    except ImportError:
        print("[WARN] hdrvdp not installed. Run: pip install hdrvdp")
        return None


def compute_hdrvdp(hdrvdp_fn, pred, target, luminance=1000.0):
    p = pred.permute(1, 2, 0).cpu().numpy().astype(np.float64).clip(min=0)
    t = target.permute(1, 2, 0).cpu().numpy().astype(np.float64).clip(min=0)
    try:
        res = hdrvdp_fn.compute(p * luminance, t * luminance, display_max_lum=luminance)
        return float(res['Q_JOD']), float(res['P_det']), float(res['Q'])
    except Exception as e:
        print(f"  HDR-VDP-2 error: {e}")
        return float('nan'), float('nan'), float('nan')


def parse_args():
    p = argparse.ArgumentParser(description='Test DeAltHDR on DeepHDRVideo benchmark')
    p.add_argument('--opt', type=str, required=True, help='Path to model config YAML')
    p.add_argument('--weights', type=str, required=True, help='Path to pretrained weights (.pth)')
    p.add_argument('--dataset_root', type=str, required=True, help='DeepHDRVideo dataset root dir')
    p.add_argument('--nframes', type=int, default=9, help='Frames per sequence')
    p.add_argument('--sensitivity', type=float, default=15.0, help='FGMA sensitivity param')
    p.add_argument('--device', type=str, default='cuda:0', help='Device')
    p.add_argument('--output_dir', type=str, default=None, help='Output dir for results (default: results/<timestamp>)')
    p.add_argument('--save_vis', action='store_true', help='Save visualization images')
    p.add_argument('--skip_lpips', action='store_true', help='Skip LPIPS computation')
    p.add_argument('--skip_hdrvdp', action='store_true', help='Skip HDR-VDP-2 computation')
    p.add_argument('--hdrvdp_luminance', type=float, default=1000.0, help='Peak luminance for HDR-VDP-2 (cd/m2)')
    p.add_argument('--limit', type=int, default=0, help='Limit number of sequences (0 = all)')
    return p.parse_args()


def main():
    args = parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = args.output_dir or os.path.join('results', f'deephdrvideo_{timestamp}')
    os.makedirs(output_dir, exist_ok=True)
    print(f'Results saved to: {output_dir}')

    vis_dir = None
    if args.save_vis:
        vis_dir = os.path.join(output_dir, 'visualization')
        os.makedirs(vis_dir, exist_ok=True)

    print('Loading model config and weights...')
    opt = parse_options(args.opt, is_train=False)
    opt['is_train'] = False
    opt['dist'] = False
    opt['num_gpu'] = 1
    opt['path']['pretrain_network_g'] = args.weights
    opt['path']['strict_load_g'] = True
    opt['path']['param_key'] = opt['path'].get('param_key', 'params')

    model = create_model(opt)
    model.device = device
    model.net_g = model.get_bare_model(model.net_g).to(device)
    model.net_g.eval()
    print('Model loaded.')

    print('Loading dataset...')
    dataset = Real_Benchmark_Dataset(
        root_dir=args.dataset_root,
        nframes=args.nframes,
        nexps=2
    )
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    n_total = args.limit or len(dataloader)
    print(f'Dataset: {len(dataloader)} sequences, evaluating {n_total}')

    lpips_fn = None
    if not args.skip_lpips:
        lpips_fn = load_lpips(device)
        print('LPIPS loaded.')

    hdrvdp_module = None
    if not args.skip_hdrvdp:
        hdrvdp_module = load_hdrvdp()
        if hdrvdp_module:
            print('HDR-VDP-2 loaded.')

    csv_path = os.path.join(output_dir, 'metrics.csv')
    csv_file = open(csv_path, 'w', newline='')
    csv_writer = csv.writer(csv_file)
    header = ['seq_idx', 'frame_idx', 'scene_frame', 'psnr_mu', 'ssim_mu']
    if lpips_fn:
        header.append('lpips_gamma')
    if hdrvdp_module:
        header += ['hdrvdp_Q_JOD', 'hdrvdp_P_det', 'hdrvdp_Q']
    csv_writer.writerow(header)

    all_psnr = []
    all_ssim = []
    all_lpips = []
    all_hdrvdp_q = []

    half_win = model.half_window

    for idx, data in enumerate(tqdm(dataloader, desc='Evaluating', total=n_total)):
        if args.limit and idx >= args.limit:
            break

        inputs, gts, filenames_prompts, filenames, expos = data

        fn_list = filenames[0] if isinstance(filenames, (tuple, list)) and isinstance(filenames[0], list) else filenames

        inputs = inputs.to(device)
        gts = gts.to(device)
        expos = expos.to(device)

        model.feed_data((inputs, gts, None, None, expos))
        model.test(sensitivity=args.sensitivity)

        seq_idx = idx
        n_outputs = len(model.outputs_list)

        for fi in range(n_outputs):
            out_hdr = model.outputs_list[fi].cpu()
            gt_hdr = model.gt_lists[fi].cpu()

            if gt_hdr.max() <= 0:
                continue

            out_f = out_hdr.squeeze(0)
            gt_f = gt_hdr.squeeze(0)

            out_mu = mu_law(out_f)
            gt_mu = mu_law(gt_f)
            psnr_mu = compute_psnr_torch(out_mu, gt_mu, 1.0)
            ssim_mu = compute_ssim_torch(out_mu, gt_mu, 1.0)

            all_psnr.append(psnr_mu)
            all_ssim.append(ssim_mu)

            frame_name = fn_list[fi] if fi < len(fn_list) else f'f{fi:03d}'
            row = [seq_idx, fi, frame_name, psnr_mu, ssim_mu]

            # LPIPS (gamma domain)
            if lpips_fn:
                out_gamma = torch.pow(out_f.clamp(min=0), 1.0 / 2.2).clamp(0, 1)
                gt_gamma = torch.pow(gt_f.clamp(min=0), 1.0 / 2.2).clamp(0, 1)
                lp_val = compute_lpips(lpips_fn, out_gamma, gt_gamma)
                all_lpips.append(lp_val)
                row.append(lp_val)

            # HDR-VDP-2
            if hdrvdp_module:
                q_jod, p_det, q = compute_hdrvdp(hdrvdp_module, out_f, gt_f, args.hdrvdp_luminance)
                all_hdrvdp_q.append(q) if not math.isnan(q) else None
                row += [q_jod, p_det, q]

            csv_writer.writerow(row)

            if args.save_vis and fi == n_outputs // 2:
                from basicsr.utils import tensor2img, imwrite
                scene_dir = os.path.join(vis_dir, f'{seq_idx:03d}')
                os.makedirs(scene_dir, exist_ok=True)
                imwrite(tensor2img(out_mu.clamp(0, 1)), os.path.join(scene_dir, f'{frame_name}_res.png'))
                imwrite(tensor2img(gt_mu.clamp(0, 1)), os.path.join(scene_dir, f'{frame_name}_gt.png'))
                lq_vis = model.lq_lists[fi].cpu()[:, :3, :, :].clamp(0, 1)
                imwrite(tensor2img(lq_vis), os.path.join(scene_dir, f'{frame_name}_lq.png'))

    csv_file.close()

    print(f'\n{"=" * 60}')
    print(f'Results (n={len(all_psnr)} frames)')
    if all_psnr:
        print(f'  PSNR (mu-law)    : {np.mean(all_psnr):.4f} dB')
        print(f'  SSIM (mu-law)    : {np.mean(all_ssim):.4f}')
    if all_lpips:
        print(f'  LPIPS (gamma)    : {np.mean(all_lpips):.4f}')
    if all_hdrvdp_q:
        print(f'  HDR-VDP-2 (Q)    : {np.mean(all_hdrvdp_q):.4f}')
    print(f'{"=" * 60}')

    summary_path = os.path.join(output_dir, 'summary.txt')
    with open(summary_path, 'w') as f:
        f.write(f'Arguments: {vars(args)}\n')
        f.write(f'Total frames evaluated: {len(all_psnr)}\n')
        if all_psnr:
            f.write(f'PSNR  (mu-law): {np.mean(all_psnr):.4f} +/- {np.std(all_psnr):.4f}\n')
            f.write(f'SSIM  (mu-law): {np.mean(all_ssim):.4f} +/- {np.std(all_ssim):.4f}\n')
        if all_lpips:
            f.write(f'LPIPS (gamma) : {np.mean(all_lpips):.4f} +/- {np.std(all_lpips):.4f}\n')
        if all_hdrvdp_q:
            f.write(f'HDR-VDP-2 (Q) : {np.mean(all_hdrvdp_q):.4f} +/- {np.std(all_hdrvdp_q):.4f}\n')
    print(f'Summary saved to: {summary_path}')
    print(f'Metrics CSV: {csv_path}')


if __name__ == '__main__':
    main()
