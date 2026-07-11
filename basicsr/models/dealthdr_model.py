import importlib
import math
import torch
import torchvision
from collections import OrderedDict
from copy import deepcopy
import os
from os import path as osp
from tqdm import tqdm
from torch.nn.parallel import DataParallel, DistributedDataParallel
from basicsr.utils.dist_util import get_dist_info
from basicsr.models.base_model import BaseModel
from basicsr.utils import get_root_logger, imwrite, tensor2img
from importlib import import_module
from basicsr.models.archs.dealthdr_arch import SPyNet, warp
import basicsr.loss as loss
import numpy as np
import matplotlib.pyplot as plt
import random

_LOG_DENOM = math.log(1.0 + 5000.0)  # precomputed for mu-law tone mapping

import json

def create_video_model(opt):
    module = import_module('basicsr.models.archs.dealthdr_arch')
    model = module.make_model(opt)
    return model

metric_module = importlib.import_module('basicsr.metrics')

class DeAltHDRModel(BaseModel):
    def __init__(self, opt):
        super(DeAltHDRModel, self).__init__(opt)
        self.net_g = create_video_model(opt)
        # torch.compile: JIT 编译加速（kernel fusion）
        # mode="default" 避免 CUDA graphs 的显存开销（动态 batch size 不适用 reduce-overhead）
        try:
            self.net_g = torch.compile(self.net_g, mode="default")
            print("[INFO] torch.compile enabled (mode=default)")
        except Exception as e:
            print(f"[WARN] torch.compile failed: {e}, falling back to eager mode")
        self.net_g = self.model_to_device(self.net_g)
        self.n_sequence = opt['n_sequence']
        load_path = self.opt['path'].get('pretrain_network_g', None)
        if load_path is not None:
            self.load_network(self.net_g, load_path,
                              self.opt['path'].get('strict_load_g', True), param_key=self.opt['path'].get('param_key', 'params'))
            print("load_model", load_path)
        if self.is_train:
            self.init_training_settings()
        self.loss = loss.L1BaseLoss()
        self.vggloss = loss.VGGPerceptualLoss(self.device)
        self.rankloss = loss.L1RankLoss()
        device = self.device
        
        # bfloat16 mixed precision training (A6000 optimal settings)
        # Note: bfloat16 does NOT need GradScaler
        print("[INFO] Using bfloat16 mixed precision training (A6000 optimal)")
        # 诊断：确认优化是否生效
        print(f"[DIAG] TF32 matmul: {torch.backends.cuda.matmul.allow_tf32}")
        print(f"[DIAG] TF32 cudnn:  {torch.backends.cudnn.allow_tf32}")
        print(f"[DIAG] Flash SDP:  {torch.backends.cuda.flash_sdp_enabled()}")
        print(f"[DIAG] MemEff SDP: {torch.backends.cuda.mem_efficient_sdp_enabled()}")
        self.temporal_spynet = SPyNet().to(self.device)
        self.lambda_temporal = opt.get("lambda_temporal", 0.1)
        self.lambda_temporal_warmup_iters = opt.get("lambda_temporal_warmup_iters", 10000)
        self.lambda_temporal_start_iter = opt.get("lambda_temporal_start_iter", 0)
        self.lambda_temporal_start_iter = opt.get("lambda_temporal_start_iter", 0)
        
        # Training mode configuration
        self.training_mode = opt.get('training_mode', 'mixed')
        self.use_dual_encoder = opt.get('use_dual_encoder', True)
        self.exposure_types = ['long', 'short']  # Alternating exposure types

        # Sliding window configuration
        self.window_size = opt.get('window_size', 5)
        assert self.window_size % 2 == 1 and self.window_size >= 3, \
            f"window_size must be odd and >=3, got {self.window_size}"
        self.half_window = self.window_size // 2

    def init_training_settings(self):
        self.net_g.train()
        # set up optimizers and schedulers
        self.setup_optimizers()
        self.setup_schedulers()
        
    def model_to_device(self, net):
        net = net.to(self.device)
        if self.opt['dist']:
            net = DistributedDataParallel(
                net,
                device_ids=[torch.cuda.current_device()],
                find_unused_parameters=False)
        elif self.opt['num_gpu'] > 1:
            net = DataParallel(net)
        return net

    def setup_optimizers(self):
        train_opt = self.opt['train']
        optim_params = []
        for k, v in self.net_g.named_parameters():
            if v.requires_grad:
                optim_params.append(v)
            else:
                logger = get_root_logger()
                logger.warning(f'Params {k} will not be optimized.')
        train_opt['optim_g'].pop('type')
        self.optimizer_g = torch.optim.AdamW([{'params': optim_params}],
                                            **train_opt['optim_g'])
        self.optimizers.append(self.optimizer_g)
    
    def get_training_mode_for_batch(self, batch_size):
        """Determine training mode for each sample in the batch"""
        # 30% optical flow, 30% attention, 40% FGMA (mixed)
        optical_flow_count = int(0.3 * batch_size)
        attention_count = int(0.3 * batch_size)
        mixed_count = batch_size - optical_flow_count - attention_count
        
        modes = ['optical_flow'] * optical_flow_count + \
                ['attention'] * attention_count + \
                ['mixed'] * mixed_count
        
        # Shuffle the modes
        random.shuffle(modes)
        return modes
    
    def get_exposure_types_for_batch(self, batch_size):
        """Get exposure types for each sample in the batch"""
        # Alternating between long and short exposure
        types = []
        for i in range(batch_size):
            types.append(self.exposure_types[i % len(self.exposure_types)])
        return types
    
    # method to feed the data to the model.
    def feed_data(self, data):
        lq, gt, _, _, expos = data
        self.lq = lq.to(self.device)   # keep FP32; autocast handles precision internally
        self.gt = gt.to(self.device)
        self.expos = expos.to(self.device)  # [B, n_seq] exposure values per frame
 
         # PyTorch 2.x fix
        if torch.isnan(self.lq).any() or torch.isinf(self.lq).any():
            print("[WARN] NaN/Inf detected in input LQ, replacing with zeros")
            self.lq = torch.nan_to_num(self.lq, nan=0.0, posinf=1.0, neginf=0.0)
        if torch.isnan(self.gt).any() or torch.isinf(self.gt).any():
            print("[WARN] NaN/Inf detected in input GT, replacing with zeros")
            self.gt = torch.nan_to_num(self.gt, nan=0.0, posinf=1.0, neginf=0.0)

    def get_sensitivity_for_sample(self, mode):
        """
        Get sensitivity parameter based on training mode.
        Paper uses 16 sampling points: s=0, 6 points in (0,1], 6 points in (1,100), s=15, s=100, s=∞
        """
        if mode == 'optical_flow':
            return 0.0  # Pure optical flow (no attention)
        elif mode == 'attention':
            return 1000.0  # Full mask; float('inf') overflows FP16 softmax → NaN
        else:  # mixed - use FGMA with random sensitivity
            # Sample from the 16 key points (cap at 1000 to avoid FP16 overflow)
            points_0_to_1 = [i * 1.0/6 for i in range(1, 7)]  # 6 points in (0, 1]
            points_1_to_100 = [1 + i * 99.0/6 for i in range(1, 7)]  # 6 points in (1, 100)
            sample_points = [0] + points_0_to_1 + points_1_to_100 + [15, 100, 1000.0]
            return random.choice(sample_points)
    
    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()

        loss_dict = OrderedDict()
        loss_dict['l_pix'] = torch.tensor(0.0, device=self.device)
        loss_dict['l_temporal'] = torch.tensor(0.0, device=self.device)

        frame_num = self.lq.shape[1]
        B = self.lq.shape[0]

        batch_mode = random.choice(['optical_flow', 'attention', 'mixed', 'mixed'])
        batch_sensitivity = self.get_sensitivity_for_sample(batch_mode)

        half_win = self.half_window
        num_windows = frame_num - 2 * half_win  # e.g., 7 - 2*1 = 5

        # ====== Step 1: 收集所有滑动窗口的输入 ======
        window_inputs = []
        window_targets = []
        for j in range(half_win, frame_num - half_win):
            target = self.gt[:, j, :, :, :]
            input_frames = torch.stack(
                [self.lq[:, j + offset, :, :, :] for offset in range(-half_win, half_win + 1)],
                dim=1
            )
            window_inputs.append(input_frames)
            window_targets.append(target)

        # ====== Step 2: 合并为大 batch，一次前向（dual_encoder=False 时 exposure_type 被忽略） ======
        batched_input = torch.cat(window_inputs, dim=0)  # [B*num_windows, T, C, H, W]
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            batched_out, _, _ = self.net_g(
                batched_input, None, None,
                exposure_type='long',
                training_mode=batch_mode,
                sensitivity=batch_sensitivity
            )

        # ====== Step 3: 恢复为 [num_windows, B, C, H, W] ======
        batched_out = batched_out.view(num_windows, B, *batched_out.shape[1:])

        # ====== Step 4: 随机选一个窗口算 VGG loss（其他窗口只算 L1） ======
        vgg_window_idx = random.randint(0, num_windows - 1)

        prev_out_g = None
        for j in range(num_windows):
            out_g = batched_out[j]         # [B, C, H, W]
            target = window_targets[j]      # [B, C, H, W]
            actual_j = half_win + j         # 原始帧索引

            out_g_fp32 = out_g.float()
            out_g_tm = torch.log1p(5000.0 * out_g_fp32.clamp(min=0)) / _LOG_DENOM

            # Temporal loss
            if j > 0 and prev_out_g is not None:
                cur_lq  = self.lq[:, actual_j,     :, :, :].float()
                prev_lq = self.lq[:, actual_j - 1, :, :, :].float()
                flow_ch = min(3, cur_lq.shape[1])
                with torch.no_grad():
                    flow = self.temporal_spynet(cur_lq[:, :flow_ch], prev_lq[:, :flow_ch])
                warped_prev = warp(prev_out_g.detach().float(), flow)
                warped_prev_tm = torch.log1p(5000.0 * warped_prev.clamp(min=0)) / _LOG_DENOM
                loss_dict['l_temporal'] = loss_dict['l_temporal'] + self.loss(out_g_tm, warped_prev_tm)

            prev_out_g = out_g

            # L1 loss（所有窗口）
            tgt_tm = torch.log1p(5000.0 * target.float().clamp(min=0)) / _LOG_DENOM
            l_pix = self.loss(out_g_tm, tgt_tm)

            # VGG loss（仅随机选中窗口）
            if j == vgg_window_idx:
                vgg_pix = self.vggloss(out_g_tm, tgt_tm)
            else:
                vgg_pix = torch.tensor(0.0, device=self.device)

            loss_dict['l_pix'] = loss_dict['l_pix'] + l_pix + 0.5 * vgg_pix

        # Debug 信息（用最后一个窗口）
        if current_iter % 100 == 0:
            last_out = batched_out[-1].float()
            last_tm  = torch.log1p(5000.0 * last_out.clamp(min=0)) / _LOG_DENOM
            last_tgt = window_targets[-1]
            last_gt_tm = torch.log1p(5000.0 * last_tgt.float().clamp(min=0)) / _LOG_DENOM
            print(f"DEBUG iter={current_iter}: out_g raw [mean={last_out.mean().item():.4f} max={last_out.max().item():.3f} min={last_out.min().item():.4f}], "
                  f"GT raw max={last_tgt.max().item():.3f}, "
                  f"mu(out)={last_tm.mean().item():.3f} mu(gt)={last_gt_tm.mean().item():.3f}, "
                  f"l_pix={loss_dict['l_pix'].item():.4f} l_temporal={loss_dict['l_temporal'].item():.6f}")

        loss_dict['l_pix'] = loss_dict['l_pix'] / num_windows
        loss_dict['l_temporal'] = loss_dict['l_temporal'] / max(num_windows - 1, 1)

        # Temporal loss warmup with start delay:
        #   iter <  start_iter  → lambda_t = 0  (no temporal loss)
        #   iter >= start_iter  → lambda_t = λ * min(1, (iter - start) / warmup_iters)
        if current_iter < self.lambda_temporal_start_iter:
            lambda_t = 0.0
        else:
            elapsed = current_iter - self.lambda_temporal_start_iter
            lambda_t = self.lambda_temporal * min(1.0, elapsed / max(1, self.lambda_temporal_warmup_iters))
        l_total = loss_dict['l_pix'] + lambda_t * loss_dict['l_temporal']

        # Skip batch if loss is NaN/Inf to avoid weight corruption
        if torch.isnan(l_total) or torch.isinf(l_total):
            self.optimizer_g.zero_grad()
            print(f"[WARN] NaN/Inf loss detected, skipping batch")
            self.log_dict = self.reduce_loss_dict(loss_dict)
            return

        # FP32 training: direct backward without GradScaler
        l_total.backward()
        torch.nn.utils.clip_grad_norm_(self.net_g.parameters(), max_norm=5.0)
        self.optimizer_g.step()
        self.log_dict = self.reduce_loss_dict(loss_dict)

    def test(self, sensitivity=15.0):
        self.net_g.eval()
        with torch.no_grad():
            self.outputs_list = []
            self.gt_lists = []
            self.lq_lists = []
            frame_num = self.lq.shape[1]
            k_cache, v_cache = None, None
            has_expos = hasattr(self, 'expos') and self.expos is not None

            half_win = self.half_window

            for j in range(half_win, frame_num - half_win):
                target_g_images = self.gt[:, j, :, :, :]    
                if has_expos:
                    is_long = self.expos[:, j] > 1.0

                # Build input window: [j-half_win, ..., j, ..., j+half_win]
                input_frames = torch.stack(
                    [self.lq[:, j + offset, :, :, :] for offset in range(-half_win, half_win + 1)],
                    dim=1
                )  # [B, window_size, C, H, W]

                # Use mixed mode for testing with specified sensitivity
                if has_expos and not (is_long.all() or (~is_long).all()):
                    B = target_g_images.shape[0]
                    if is_long.any():
                        out_long, _, _ = self.net_g(
                            input_frames[is_long].float(),
                            None, None,
                            exposure_type='long',
                            training_mode='mixed',
                            sensitivity=sensitivity
                        )
                    if (~is_long).any():
                        out_short, _, _ = self.net_g(
                            input_frames[~is_long].float(),
                            None, None,
                            exposure_type='short',
                            training_mode='mixed',
                            sensitivity=sensitivity
                        )
                    out_g = torch.empty(B, *out_long.shape[1:], device=target_g_images.device, dtype=out_long.dtype)
                    if is_long.any():
                        out_g[is_long] = out_long
                    if (~is_long).any():
                        out_g[~is_long] = out_short
                    k_cache, v_cache = None, None
                else:
                    exp_type = 'long' if (not has_expos or is_long.all()) else 'short'
                    out_g, k_cache, v_cache = self.net_g(
                        input_frames.float(), 
                        k_cache, 
                        v_cache,
                        exposure_type=exp_type,
                        training_mode='mixed',
                        sensitivity=sensitivity
                    )

                self.outputs_list.append(out_g)
                self.gt_lists.append(target_g_images)
                self.lq_lists.append(self.lq[:, j,:, :, :])
        self.net_g.train()
    
    def non_cached_test(self):
        # proxy to the actual scores to save time.
        self.net_g.eval()
        with torch.no_grad():
            k_cache, v_cache = None, None
            pred, _, _ = self.net_g(self.lq.float(), k_cache, v_cache)
            if isinstance(pred, list):
                pred = pred[-1]
            self.output = pred
        self.net_g.train()

    def dist_validation(self, dataloader, current_iter, tb_logger, save_img, rgb2bgr, use_image):
        logger = get_root_logger()
        import os
        return self.nondist_validation(dataloader, current_iter, 
                                       tb_logger, save_img, 
                                       rgb2bgr, use_image)
    
    @staticmethod
    def _tonemap(t):
        """Apply mu-law tone mapping for display (same as training loss domain)."""
        return torch.log1p(5000.0 * t.clamp(min=0)) / _LOG_DENOM

    def nondist_validation(self, dataloader, current_iter, tb_logger,
                           save_img, rgb2bgr, use_image):
        with_metrics = self.opt['val'].get('metrics') is not None
        if with_metrics:
            self.metric_results = {
                metric: 0
                for metric in self.opt['val']['metrics'].keys()
            }
        rank, world_size = get_dist_info()
        if rank == 0:
            pbar = tqdm(total=len(dataloader), unit='image')
        cnt = 0
        max_save = self.opt['val'].get('max_save_imgs', 20)
        # Limit validation samples for speed; full eval can be done offline
        max_val_samples = self.opt['val'].get('max_val_samples', 2000)

        for idx, val_data in enumerate(dataloader):
            if idx % world_size != rank:
                continue
            if max_val_samples is not None and cnt >= max_val_samples:
                break

            try:
                folder_name, img_name = val_data[len(val_data)-1][0][0].split('.')
            except Exception:
                folder_name = f'folder_{idx:04d}'
                img_name    = f'img_{idx:04d}'

            self.feed_data(val_data)
            self.test()

            for temp_i in range(len(self.outputs_list)):
                # Tone-map HDR output — same domain as training loss (mu-law, mu=5000)
                sr_tm = self._tonemap(self.outputs_list[temp_i]).clamp(0, 1)  # [1,3,H,W] float [0,1]
                gt_tm = self._tonemap(self.gt_lists[temp_i]).clamp(0, 1)

                if save_img and idx < max_save:
                    sr_img = tensor2img(sr_tm, rgb2bgr=rgb2bgr)
                    gt_img = tensor2img(gt_tm, rgb2bgr=rgb2bgr)
                    lq_img = tensor2img(self.lq_lists[temp_i][:, :3, :, :].clamp(0, 1), rgb2bgr=rgb2bgr)
                    save_dir = osp.join(self.opt['path']['visualization'], folder_name)
                    os.makedirs(save_dir, exist_ok=True)
                    imwrite(sr_img, osp.join(save_dir, f'{img_name}_frame{temp_i}_res.png'))
                    imwrite(gt_img, osp.join(save_dir, f'{img_name}_frame{temp_i}_gt.png'))
                    imwrite(lq_img, osp.join(save_dir, f'{img_name}_frame{temp_i}_lq.png'))

                if with_metrics:
                    # Compute PSNR directly on float [0,1] tone-mapped tensors to avoid
                    # the calculate_psnr max_value=1vs255 ambiguity bug with uint8 images.
                    sr_np = sr_tm.squeeze(0).permute(1, 2, 0).cpu().float().numpy()  # HWC [0,1]
                    gt_np = gt_tm.squeeze(0).permute(1, 2, 0).cpu().float().numpy()
                    for name, opt_ in deepcopy(self.opt['val']['metrics']).items():
                        metric_type = opt_.pop('type')
                        self.metric_results[name] += getattr(
                            metric_module, metric_type)(sr_np, gt_np, **opt_)

                cnt += 1
                if rank == 0:
                    for _ in range(world_size):
                        pbar.update(1)
                        pbar.set_description(f'Test {img_name}')
        
        if rank == 0:
            pbar.close()
            
        current_metric = 0.
        if with_metrics:
            for metric in self.metric_results.keys():
                self.metric_results[metric] /= cnt

            self._log_validation_metric_values(current_iter,
                                               tb_logger)
        return current_metric

    def _log_validation_metric_values(self, current_iter, tb_logger):
        log_str = f'Validation,\t'
        for metric, value in self.metric_results.items():
            log_str += f'\t # {metric}: {value:.4f}'
        logger = get_root_logger()
        logger.info(log_str)
        if tb_logger:
            for metric, value in self.metric_results.items():
                tb_logger.add_scalar(f'metrics/{metric}', value, current_iter)

    def get_current_visuals(self):
        # pick the current frame.
        out_dict = OrderedDict()
        out_dict['lq'] = self.lq[:,1,:,:,:].detach().cpu()
        out_dict['result'] = self.output.detach().cpu()
        if hasattr(self, 'gt'):
            out_dict['gt'] = self.gt[:,1,:,:,:].detach().cpu()
        return out_dict

    def save(self, epoch, current_iter):
        self.save_network(self.net_g, 'net_g', current_iter)
        self.save_training_state(epoch, current_iter)


