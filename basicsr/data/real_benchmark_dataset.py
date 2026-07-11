"""
Dataloader for real-world alternating-exposure LDR videos (DeepHDRVideo benchmark).
Return format aligned with RenderFlowVideoAdapter in syn_S2RHDR_dataset.py.
"""
import os
import numpy as np
from imageio import imread
import sys
sys.path.append('..')
import torch
from torch.utils.data import Dataset
from basicsr.utils.utils import read_list, read_hdr, read_16bit_tif


class Real_Benchmark_Dataset(Dataset):
    def __init__(self, root_dir, nframes, nexps):
        self.root_dir = root_dir
        self.nframes = nframes
        self.nexps = nexps
        self.scene_list = read_list(os.path.join(self.root_dir, 'scene_all.txt'))

        self.expos_list = []
        self.img_list = []
        self.hdrs_list = []

        for si in range(len(self.scene_list)):
            img_dir = os.path.join(self.root_dir, self.scene_list[si])
            img_list, hdr_list = self._load_img_hdr_list(img_dir)
            e_list = self._load_exposure_list(os.path.join(img_dir, 'Exposures.txt'), img_num=len(img_list))

            for fi in range(0, len(img_list) - self.nframes + 1):
                sub_img_list = img_list[fi:fi + self.nframes]
                sub_hdr_list = hdr_list[fi:fi + self.nframes]
                sub_e_list = e_list[fi:fi + self.nframes]

                self.expos_list.append(sub_e_list)
                self.img_list.append(sub_img_list)
                self.hdrs_list.append(sub_hdr_list)

        print('[%s] totaling  %d sequences' % (self.__class__.__name__, len(self.img_list)))

    def _load_img_hdr_list(self, img_dir):
        if os.path.exists(os.path.join(img_dir, 'img_hdr_list.txt')):
            img_hdr_list = np.genfromtxt(os.path.join(img_dir, 'img_hdr_list.txt'), dtype='str')
            img_list = img_hdr_list[:, 0]
            hdr_list = img_hdr_list[:, 1]
        else:
            img_list = np.genfromtxt(os.path.join(img_dir, 'img_list.txt'), dtype='str')
            hdr_list = ['None'] * len(img_list)
        img_list = [os.path.join(img_dir, img_path) for img_path in img_list]
        hdr_list = [os.path.join(img_dir, hdr_path) for hdr_path in hdr_list]
        return img_list, hdr_list

    def _load_exposure_list(self, expos_path, img_num):
        expos = np.genfromtxt(expos_path, dtype='float')
        expos = np.power(2, expos - expos.min()).astype(np.float32)
        expo_list = np.tile(expos, int(img_num / len(expos) + 1))[:img_num]
        return expo_list

    def __getitem__(self, index):
        img_paths = self.img_list[index]
        hdr_paths = self.hdrs_list[index]
        exposures_all = np.array(self.expos_list[index]).astype(np.float32)

        n_frames = len(img_paths)

        ldrs = []
        for i in range(n_frames):
            if img_paths[i].endswith('.tif'):
                img = read_16bit_tif(img_paths[i])
            else:
                img = imread(img_paths[i]) / 255.0
            ldrs.append(img)

        expos = [exposures_all[i] for i in range(n_frames)]

        hdrs = []
        for i in range(n_frames):
            if hdr_paths[i] != 'None' and os.path.exists(hdr_paths[i]):
                hdr = read_hdr(hdr_paths[i])
                if hdr.max() > 1:
                    hdr = hdr / hdr.max()
                hdr = hdr.astype(np.float32)
            else:
                hdr = np.zeros_like(ldrs[i], dtype=np.float32)
            hdrs.append(hdr)

        inputs = []
        for i in range(n_frames):
            ldr = ldrs[i].astype(np.float32)
            expo = max(float(expos[i]), 1e-8)
            pseudo_linear = np.power(ldr, 2.2) / expo
            frame = np.concatenate([pseudo_linear, ldr], axis=-1)
            inputs.append(frame)

        inputs_np = np.stack(inputs, axis=0)
        hdrs_np = np.stack(hdrs, axis=0)

        inputs_t = torch.from_numpy(np.ascontiguousarray(inputs_np.transpose(0, 3, 1, 2)))
        gts_t = torch.from_numpy(np.ascontiguousarray(hdrs_np.transpose(0, 3, 1, 2)))
        expos_t = torch.from_numpy(np.array(expos, dtype=np.float32))

        filenames_prompts = [os.path.basename(p) for p in img_paths]
        filenames = [os.path.splitext(os.path.basename(p))[0] for p in img_paths]

        return inputs_t, gts_t, filenames_prompts, filenames, expos_t

    def __len__(self):
        return len(self.img_list)
