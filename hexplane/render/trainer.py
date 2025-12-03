#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Mar 16 22:30:48 2025

@author: huzhe
"""

import math
import sys

import numpy as np
import torch
from tqdm.auto import tqdm
import torch.nn as nn
import os

from hexplane.render.render import OctreeRender_trilinear_fast as renderer
from hexplane.render.render import evaluation, save_tensor_plot
from hexplane.render.util.Reg import TVLoss, compute_dist_loss
from hexplane.render.util.Sampling import GM_Resi, cal_n_samples
from hexplane.render.util.util import N_to_reso
from torchvision.models.inception import Inception_V3_Weights
import torch.nn.functional as F
import torch.optim.lr_scheduler as lr_scheduler
import torchvision.models as models
from pytorch_msssim import SSIM


def external_mask_fn_factory(mask_2d: torch.Tensor):
    """
    Returns a function that checks (x, y) validity based on 2D mask.
    Now expects (B, 3) input, i.e., one (x,y,z) per ray origin.

    Args:
        mask_2d: (H, W) boolean tensor, mask on 2D projection plane.

    Returns:
        external_mask_fn: callable(xyz_sampled) -> (B,) boolean tensor
    """
    H, W = mask_2d.shape

    def external_mask_fn(xyz_sampled: torch.Tensor) -> torch.Tensor:
        """
        Args:
            xyz_sampled: (B, 3), ray origins

        Returns:
            valid_mask: (B,) boolean, whether each ray is valid
        """
        xy = xyz_sampled[..., :2]  # (B, 2)

        xy_normalized = (xy + 1.0) / 2.0

        x_pixel = torch.round(xy_normalized[..., 0] * (W - 1)).long()
        y_pixel = torch.round(xy_normalized[..., 1] * (H - 1)).long()

        x_pixel = x_pixel.clamp(0, W - 1)
        y_pixel = y_pixel.clamp(0, H - 1)

        valid_mask = mask_2d[y_pixel, x_pixel]  # (B,)

        return valid_mask

    return external_mask_fn


def get_radial_weight_map(h, w, mode='linear', scale=1.0, eps=1e-8):


    y, x = torch.meshgrid(torch.arange(h), torch.arange(w))
    center = torch.tensor([h//2, w//2], dtype=torch.float32)
    
    # 计算每个像素到中心的归一化距离 (范围 [0, 1])
    r = torch.sqrt((x - center[1])**2 + (y - center[0])**2)
    r_norm = r / r.max()
    

    if mode == 'linear':
        weights = r_norm * scale + 1.0  # 线性增长
    elif mode == 'exp':
        weights = torch.exp(r_norm * scale)
    elif mode == 'inverse_gaussian':
        sigma = 0.3  # 控制高斯衰减速度
        gaussian = torch.exp(-r_norm**2 / (2 * sigma**2))
        weights = 1.0 / (gaussian + eps)  # 取倒数增强外围
    else:
        raise ValueError(f"Unsupported mode: {mode}")
    

    weights = (weights - weights.min()) / (weights.max() - weights.min() + eps)
    weights = weights * (scale - 1.0) + 1.0  # 保证最小权重为1
    
    return weights

class WeightedL1Loss(torch.nn.Module):
    def __init__(self, weight_map, reduction='mean'):
        super().__init__()
        self.weight_map = weight_map.unsqueeze(0)  # 扩展为 (1, H, W)
        self.reduction = reduction
        
    def forward(self, pred, target):
        loss = torch.abs(pred - target)
        weighted_loss = loss * self.weight_map.to(pred.device)
        
        if self.reduction == 'mean':
            return weighted_loss.mean()
        elif self.reduction == 'sum':
            return weighted_loss.sum()
        else:
            return weighted_loss

class PoissonLoss(nn.Module):
    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, D, I, reduction='mean',threshold=2):
        if D.shape != I.shape:
            raise ValueError(f"Shape mismatch: D {D.shape} vs I {I.shape}")
        if (I < 0).any():
            raise ValueError("I contains negative values")
        
        # 使用Softplus确保D非负，避免梯度截断
        D = nn.functional.softplus(D)
        D = torch.clamp(D, min=self.eps)  # 额外确保数值稳定

        # 处理I=0时的log计算
        log_I = torch.zeros_like(I)
        non_zero_mask = I > threshold
        log_I[non_zero_mask] = torch.log(I[non_zero_mask])

        # 计算损失项
        term = I * (log_I - torch.log(D))
        loss = D - I + term

        # 按需进行Reduction
        if reduction == 'mean':
            return loss.mean()
        elif reduction == 'sum':
            return loss.sum()
        elif reduction == 'none':
            return loss
        else:
            raise ValueError("Invalid reduction")



def threshold_image(image, threshold):

    thresholded_image = torch.threshold(image, threshold, 1e-8)
    return thresholded_image




class PerceptualLoss(nn.Module):
    def __init__(self):
        super(PerceptualLoss, self).__init__()
        self.vgg = models.vgg16(weights = models.vgg.VGG16_Weights.DEFAULT).features[:5]
        self.vgg.to('cuda')
        for param in self.vgg.parameters():
            param.requires_grad = False

    def forward(self, x, y):
        x_vgg, y_vgg = self.vgg(x), self.vgg(y)
        loss = nn.functional.huber_loss(x_vgg, y_vgg)
        return loss


class HuberLoss(nn.Module):
    def __init__(self, delta=1.0):
        super(HuberLoss, self).__init__()
        self.delta = delta

    def forward(self, predicted, target):
        residual = torch.abs(target - predicted)
        loss = torch.where(residual < self.delta, 0.5 * residual**2, self.delta * (residual - 0.5 * self.delta))
        return torch.mean(loss)



class SimpleSampler:
    """
    A sampler that samples a batch of ids randomly.
    """

    def __init__(self, total, batch):
        self.total = total
        self.batch = batch
        self.curr = total
        self.ids = None
        self.nums = int(self.total/self.batch)
    def nextids(self):
        #self.curr += self.batch
        #if self.curr + self.batch > self.total:
            #self.ids = torch.LongTensor(np.random.permutation(self.total))
            #self.ids = torch.LongTensor(np.linspace(0,self.total-1,self.total))
            #self.curr = 0
        self.ids = torch.LongTensor(np.linspace(0,self.total-1,self.total))
        num = np.random.randint(self.nums)
        return self.ids[num * self.batch : (num+1) * self.batch]


class Trainer:
    def __init__(
        self,
        model,
        cfg,
        reso_cur,
        train_dataset,
        test_dataset,
        summary_writer,
        logfolder,
        device,
        threshold=0.1,
        loss_func = 'huber',
        use_external_mask = False
    ):
        self.model = model
        self.cfg = cfg
        self.reso_cur = reso_cur
        self.train_dataset = train_dataset
        self.test_dataset = test_dataset
        self.summary_writer = summary_writer
        self.logfolder = logfolder
        self.device = device
        self.threshold = threshold
        self.loss_func = loss_func
        #self.support_mask = np.load('/data/staff/tomograms/users/zhehu/dataset/AuNP_mask.npy')
        self.support_mask = np.load(cfg.model.support_path)
        self.support_mask = torch.tensor(self.support_mask).to(self.device).to(bool)
        #self.support_mask = torch.rot90(self.support_mask, k=2, dims=(0, 1))
        self.external_mask_fn = external_mask_fn_factory(self.support_mask)

        self.size = cfg.data.size
        
        self.n_iters = cfg.optim.n_iters
        self.use_external_mask = use_external_mask

    def get_lr_decay_factor(self, step):
        """
        Calculate the learning rate decay factor = current_lr / initial_lr.
        """
        if self.cfg.optim.lr_decay_step == -1:
            self.cfg.optim.lr_decay_step = self.n_iters

        if self.cfg.optim.lr_decay_type == "exp":  # exponential decay
            lr_factor = self.cfg.optim.lr_decay_target_ratio ** (
                step / self.cfg.optim.lr_decay_step
            )
        elif self.cfg.optim.lr_decay_type == "linear":  # linear decay
            lr_factor = self.cfg.optim.lr_decay_target_ratio + (
                1 - self.cfg.optim.lr_decay_target_ratio
            ) * (1 - step / self.cfg.optim.lr_decay_step)
        elif self.cfg.optim.lr_decay_type == "cosine":  # consine decay
            lr_factor = self.cfg.optim.lr_decay_target_ratio + (
                1 - self.cfg.optim.lr_decay_target_ratio
            ) * 0.5 * (1 + math.cos(math.pi * step / self.cfg.optim.lr_decay_step))

        return lr_factor

    def get_voxel_upsample_list(self):
        """
        Precompute  spatial and temporal grid upsampling sizes.
        """
        upsample_list = self.cfg.model.upsample_list
        if (
            self.cfg.model.upsampling_type == "unaligned"
        ):  # logaritmic upsampling. See explation of "unaligned" in model/__init__.py.
            N_voxel_list = (
                torch.round(
                    torch.exp(
                        torch.linspace(
                            np.log(self.cfg.model.N_voxel_init),
                            np.log(self.cfg.model.N_voxel_final),
                            len(upsample_list) + 1,
                        )
                    )
                ).long()
            ).tolist()[1:]
        elif (
            self.cfg.model.upsampling_type == "aligned"
        ):  # aligned upsampling doesn't need precompute N_voxel_list.
            N_voxel_list = None
        # logaritmic upsampling for time grid.
        Time_grid_list = (
            torch.round(
                torch.exp(
                    torch.linspace(
                        np.log(self.cfg.model.time_grid_init),
                        np.log(self.cfg.model.time_grid_final),
                        len(upsample_list) + 1,
                    )
                )
            ).long()
        ).tolist()[1:]
        self.N_voxel_list = N_voxel_list
        self.Time_grid_list = Time_grid_list


    def sample_data(self, train_dataset, iteration):
        """
        Sample a batch of data from the dataset.
        """
        train_depth = None
        # sample rays: shuffle all the rays of training dataset and sampled a batch of rays from them.
        if self.cfg.data.datasampler_type == "rays":
            ray_idx = self.sampler.nextids()
            data = train_dataset[ray_idx]
            rays_train, img_train, frame_time = (
                data["rays"],
                data["imgs"].to(self.device),
                data["time"],
            )
            if self.depth_data:
                train_depth = data["depths"].to(self.device)
        # sample images: randomly pick one image from the training dataset and sample a batch of rays from all the rays of the image.
        elif self.cfg.data.datasampler_type == "images":
            img_i = self.sampler.nextids()
            data = train_dataset[img_i]
            rays_train, img_train, frame_time = (
                data["rays"],
                data["imgs"].to(self.device).view(-1, 1),
                data["time"],
            )
            select_inds = torch.randperm(rays_train.shape[0])[
                : self.cfg.optim.batch_size
            ]
            rays_train = rays_train[select_inds]
            img_train = img_train[select_inds]
            frame_time = frame_time[select_inds]
            if self.depth_data:
                train_depth = data["depths"].to(self.device).view(-1, 1)[select_inds]
        # hierarchical sampling from dyNeRF: hierachical sampling involves three stages of samplings.
        elif self.cfg.data.datasampler_type == "hierach":
            # Stage 1: randomly sample a single image from an arbitrary camera.
            # And sample a batch of rays from all the rays of the image based on the difference of global median and local values.
            # Stage 1 only samples key-frames, which is the frame every self.cfg.data.key_f_num frames.
            if iteration <= self.cfg.data.stage_1_iteration:
                cam_i = np.random.choice(train_dataset.all_imgs.shape[0])
                index_i = np.random.choice(
                    train_dataset.all_imgs.shape[1] // self.cfg.data.key_f_num
                )
                img_train = (
                    train_dataset.all_imgs[cam_i, index_i * self.cfg.data.key_f_num]
                    .view(-1, 3)
                    .to(self.device)
                )
                rays_train = train_dataset.all_rays[cam_i].view(-1, 6)
                frame_time = train_dataset.all_times[
                    cam_i, index_i * self.cfg.data.key_f_num
                ]
                # Calcualte the probability of sampling each ray based on the difference of global median and local values.
                probability = GM_Resi(
                    img_train, self.global_mean[cam_i], self.cfg.data.stage_1_gamma
                )
                select_inds = torch.multinomial(
                    probability, self.cfg.optim.batch_size
                ).to(rays_train.device)
                rays_train = rays_train[select_inds]
                img_train = img_train[select_inds]
                frame_time = torch.ones_like(rays_train[:, 0:1]) * frame_time
            elif (
                iteration
                <= self.cfg.data.stage_2_iteration + self.cfg.data.stage_1_iteration
            ):
                # Stage 2: basically the same as stage 1, but samples all the frames instead of only key-frames.
                cam_i = np.random.choice(train_dataset.all_imgs.shape[0])
                index_i = np.random.choice(train_dataset.all_imgs.shape[1])
                img_train = (
                    train_dataset.all_imgs[cam_i, index_i].view(-1, 3).to(self.device)
                )
                rays_train = train_dataset.all_rays[cam_i].view(-1, 6)
                frame_time = train_dataset.all_times[cam_i, index_i]
                probability = GM_Resi(
                    img_train, self.global_mean[cam_i], self.cfg.data.stage_2_gamma
                )
                select_inds = torch.multinomial(
                    probability, self.cfg.optim.batch_size
                ).to(rays_train.device)
                rays_train = rays_train[select_inds]
                img_train = img_train[select_inds]
                frame_time = torch.ones_like(rays_train[:, 0:1]) * frame_time
            else:
                # Stage 3: randomly sample one frame and sample a batch of rays from the sampled frame.
                # TO sample a batch of rays from this frame, we calcualate the value changes of rays compared to nearby timesteps, and sample based on the value changes.
                cam_i = np.random.choice(train_dataset.all_imgs.shape[0])
                N_time = train_dataset.all_imgs.shape[1]
                # Sample two adjacent time steps within a range of 25 frames.
                index_i = np.random.choice(N_time)
                index_2 = np.random.choice(
                    min(N_time, index_i + 25) - max(index_i - 25, 0)
                ) + max(index_i - 25, 0)
                img_train = (
                    train_dataset.all_imgs[cam_i, index_i].view(-1, 3).to(self.device)
                )
                img_ref = (
                    train_dataset.all_imgs[cam_i, index_2].view(-1, 3).to(self.device)
                )
                rays_train = train_dataset.all_rays[cam_i].view(-1, 6)
                frame_time = train_dataset.all_times[cam_i, index_i]
                # Calcualte the temporal difference between the two frames as sampling probability.
                probability = torch.clamp(
                    1 / 3 * torch.norm(img_train - img_ref, p=1, dim=-1),
                    min=self.cfg.data.stage_3_alpha,
                )
                select_inds = torch.multinomial(
                    probability, self.cfg.optim.batch_size
                ).to(rays_train.device)
                rays_train = rays_train[select_inds]
                img_train = img_train[select_inds]
                frame_time = torch.ones_like(rays_train[:, 0:1]) * frame_time
        return rays_train, img_train, frame_time, train_depth

    def init_sampler(self, train_dataset):
        """
        Initialize the sampler for the training dataset.
        """
        if self.cfg.data.datasampler_type == "rays":
            self.sampler = SimpleSampler(len(train_dataset), self.cfg.optim.batch_size)
        elif self.cfg.data.datasampler_type == "images":
            self.sampler = SimpleSampler(len(train_dataset), 1)
        elif self.cfg.data.datasampler_type == "hierach":
            self.global_mean = train_dataset.global_mean_img.to(self.device)

    def train(self):
        torch.cuda.empty_cache()
        savePath = self.logfolder+'/diff'
        os.makedirs(savePath, exist_ok=True)
        # load the training and testing dataset and other settings.
        train_dataset = self.train_dataset
        
        print(f'train_dataset:{train_dataset.all_imgs.shape}')
        test_dataset = self.test_dataset
        w,h = test_dataset.img_wh
        model = self.model
        mask = torch.ones((w,h)).to(self.device)
        
        #mask[60:68,60:68] = 0
        #mask[63:65,:] = 0
        mask = mask.to(bool)

        self.depth_data = test_dataset.depth_data
        summary_writer = self.summary_writer
        reso_cur = self.reso_cur

        ndc_ray = train_dataset.ndc_ray  # if the rays are in NDC
        white_bg = test_dataset.white_bg  # if the background is white

        # Calculate the number of samples for each ray based on the current resolution.
        nSamples = min(
            self.cfg.model.nSamples,
            cal_n_samples(reso_cur, self.cfg.model.step_ratio),
        )

         #Filter the rays based on the bbox
        if (self.cfg.data.datasampler_type == "rays") and (ndc_ray is False):
            allrays, allimgs, alltimes = (
                train_dataset.all_rays,
                train_dataset.all_imgs,
                train_dataset.all_times,
            )
            if self.depth_data:
                alldepths = train_dataset.all_depths
            else:
                alldepths = None

            allrays, allimgs, alltimes, alldepths = model.filtering_rays(
                allrays, allimgs, alltimes, alldepths, bbox_only=True
            )
            train_dataset.all_rays = allrays
            train_dataset.all_imgs = allimgs
            train_dataset.all_times = alltimes
            train_dataset.all_depths = alldepths

        # initialize the data sampler
        self.init_sampler(train_dataset)
        # precompute the voxel upsample list
        self.get_voxel_upsample_list()

        # Initialiaze TV loss on planse
        tvreg_s = TVLoss()  # TV loss on the spatial planes
        tvreg_s_t = TVLoss(
            1.0, self.cfg.model.TV_t_s_ratio
        )  # TV loss on the spatial-temporal planes

        pbar = tqdm(
            range(self.n_iters),
            miniters=self.cfg.systems.progress_refresh_rate,
            file=sys.stdout,
        )

        PSNRs, PSNRs_test = [], [0]
        self.LOSS = []
        torch.cuda.empty_cache()

        # Initialize the optimizer
        grad_vars = model.get_optparam_groups(self.cfg.optim)
        self.optimizer = torch.optim.Adam(
            grad_vars, betas=(self.cfg.optim.beta1, self.cfg.optim.beta2)
        )
        
        weight_map = get_radial_weight_map(
            h, w, mode='inverse_gaussian', scale=self.cfg.optim.weight_map_scale,
            )
        if self.loss_func == 'huber':
            criterion = torch.nn.HuberLoss(delta=1)
        elif self.loss_func == 'l1':
            criterion = torch.nn.L1Loss()
        elif self.loss_func == 'poisson':
            criterion = PoissonLoss()
        else:
            criterion = WeightedL1Loss(weight_map)
        
        #criterion = WeightedL1Loss(weight_map)
        perceptual_loss = PerceptualLoss()


        for iteration in pbar:
            #grad_factor = grad_factor_start - (grad_factor_start - grad_factor_end) * iteration / (self.cfg.optim.n_iters//10)
            # Sample dat
            model.update_a()
            rays_train, img_train, frame_time, depth = self.sample_data(
                train_dataset, iteration
            )
            
            img_train = img_train.to(torch.float32)
            # Render the img values of rays
            amp_map, phase_map, z_val_a_map, z_val_p_map = renderer(
                rays_train,
                frame_time,
                model,
                chunk=self.cfg.optim.batch_size,
                N_samples=-1,
                white_bg=white_bg,
                ndc_ray=ndc_ray,
                device=self.device,
                is_train=True,
                use_external_mask = self.use_external_mask,
                external_mask_fn = self.external_mask_fn,
            )


            amp_map = amp_map[:,None].reshape(w,h)
            phase_map = phase_map[:,None].reshape(w,h)

            
            comp_map = amp_map * torch.exp(1j*phase_map)
            
            
            if self.cfg.model.probe == 'single':
                diff_c = torch.fft.fftshift(torch.fft.fft2(comp_map))
                diff = torch.abs(diff_c)** 2
            elif self.cfg.model.probe == 'multi':
                # probe: (n, H, W)
                # comp_map: (H, W)
                probe = torch.from_numpy(
                    np.load(self.cfg.model.probe_path)
                    ).to(torch.complex64).to(comp_map.device)  # ensure same device
                
                comp_map = comp_map.unsqueeze(0)  # shape: (1, H, W)
                
                exit_wave = probe * comp_map  # shape: (n, H, W), broadcasting 
            
                diff_c = torch.fft.fftshift(torch.fft.fft2(exit_wave, norm='ortho'), dim=(-2, -1))  # (n, H, W)  
                diff = torch.sum(torch.abs(diff_c) ** 2, dim=0)  # shape: (H, W)
                
            else:
                raise ValueError(f"Invalid probe mode: '{self.cfg.model.probe}'. Expected 'single' or 'multi'.")
            
            if iteration % 100 == 0:
                img_plot1 = phase_map.cpu().detach().numpy()
                save_tensor_plot(img_plot1,savePath,idx=iteration)
            img_train_r = img_train.reshape(w,h)
            diff_mask = diff * mask
            img_train_mask = img_train_r * mask
            
            diff_p = diff_mask[None,None,...]
            img_train_p = img_train_mask[None,None,...]
            assert torch.isfinite(diff_p).all(), "diff_p has NaN or Inf!"
            assert torch.isfinite(img_train_p).all(), "img_train_p has NaN or Inf!"

            diff_p = diff_p.float()  
            img_train_p = img_train_p.float()  
            loss = criterion(diff_mask, img_train_mask)
            self.total_loss = loss
    
            if self.cfg.optim.use_p>0:
                p_loss = perceptual_loss(diff_p.repeat(1,3,1,1), img_train_p.repeat(1,3,1,1))
                self.total_loss += self.cfg.optim.use_p * p_loss

            # Calculate the learning rate decay factor
            lr_factor = self.get_lr_decay_factor(iteration)

            # regularization
            # TV loss on the density planes
            if self.cfg.model.TV_weight_density > 0:
                TV_weight_density = lr_factor * self.cfg.model.TV_weight_density
                loss_tv = model.TV_loss_density(tvreg_s, tvreg_s_t) * TV_weight_density
                self.total_loss += loss_tv
                summary_writer.add_scalar(
                    "train/reg_tv_density",
                    loss_tv.detach().item(),
                    global_step=iteration,
                )


            # L1 loss on the density planes
            if self.cfg.model.L1_weight_density > 0:
                L1_weight_density = lr_factor * self.cfg.model.L1_weight_density
                loss_l1 = model.L1_loss_density() * L1_weight_density
                self.total_loss += loss_l1
                summary_writer.add_scalar(
                    "train/reg_l1_density",
                    loss_l1.detach().item(),
                    global_step=iteration,
                )

            self.optimizer.zero_grad()
            self.total_loss.backward()
            self.optimizer.step()

            
            loss = self.total_loss.detach().item()
   
            self.LOSS.append(loss)
            PSNRs.append(-10.0 * np.log(loss) / np.log(10.0))
            summary_writer.add_scalar("train/PSNR", PSNRs[-1], global_step=iteration)
            summary_writer.add_scalar("train/mse", loss, global_step=iteration)

            # Print the current values of the losses.
            if iteration % self.cfg.systems.progress_refresh_rate == 0:
                pbar.set_description(
                    f"Iteration {iteration:05d}:"
                    + f' Loss = {loss:.3f}'

                )
                PSNRs = []

            # Decay the learning rate.
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = param_group["lr_org"] * lr_factor

            # Evaluation for every self.cfg.systems.vis_every steps.
            if (
                iteration % self.cfg.systems.vis_every == self.cfg.systems.vis_every - 1
                and self.cfg.data.N_vis != 0
            ):
                PSNRs_test, LOSS_test = evaluation(
                    test_dataset,
                    model,
                    self.cfg,
                    f"{self.logfolder}/imgs_vis/",
                    prefix=f"{iteration:06d}_",
                    white_bg=white_bg,
                    N_samples=nSamples,
                    ndc_ray=ndc_ray,
                    device=self.device,
                    compute_extra_metrics=False,
                    use_external_mask = self.use_external_mask,
                    external_mask_fn = self.external_mask_fn,
                    probe = self.cfg.model.probe, # choose from 'single' and 'multi',
                    probe_path = self.cfg.model.probe_path,
                )
                summary_writer.add_scalar(
                    "test/psnr", np.mean(PSNRs_test), global_step=iteration
                )

                torch.cuda.synchronize()

            # Upsample the volume grid.
            if iteration in self.cfg.model.upsample_list:
                if self.cfg.model.upsampling_type == "aligned":
                    reso_cur = [reso_cur[i] * 2 - 1 for i in range(len(reso_cur))]
                else:
                    N_voxel = self.N_voxel_list.pop(0)
                    reso_cur = N_to_reso(
                        N_voxel, model.aabb, self.cfg.model.nonsquare_voxel
                    )
                time_grid = self.Time_grid_list.pop(0)
                nSamples = min(
                    self.cfg.model.nSamples,
                    cal_n_samples(reso_cur, self.cfg.model.step_ratio),
                )
                model.upsample_volume_grid(reso_cur, time_grid)

                grad_vars = model.get_optparam_groups(self.cfg.optim, 1.0)
                self.optimizer = torch.optim.Adam(
                    grad_vars, betas=(self.cfg.optim.beta1, self.cfg.optim.beta2)
                )
