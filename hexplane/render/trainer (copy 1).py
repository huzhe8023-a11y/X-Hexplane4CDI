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
from hexplane.model.discriminator import Discriminator
import torch.nn.functional as F
import torch.optim.lr_scheduler as lr_scheduler
import torchvision.models as models
from pytorch_msssim import SSIM
from hexplane.model.ffc_discriminator import FFCResNet, BasicBlock


def ffc_resnet18(l, pretrained=False,  **kwargs):
    """Constructs a FFT ResNet-18 model.

    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
    """
    model = FFCResNet(BasicBlock, layers = l, **kwargs)
    return model

def set_requires_grad(nets, requires_grad=False):
    if not isinstance(nets, list):
        nets = [nets]
    for net in nets:
        if net is not None:
            for param in net.parameters():
                param.requires_grad = requires_grad

def create_mask(size, grad_factor):
    mask = torch.ones((size,size))
    center_size = size // 2
    mask *= grad_factor
    mask[size//4:size//4+size//2,size//4:size//4+size//2] = 1
    return mask

def threshold_image(image, threshold):

    thresholded_image = torch.threshold(image, threshold, 0)
    return thresholded_image


def place_matrix_in_center(big_matrix, small_matrix):
    # 获取大矩阵和小矩阵的形状
    big_rows, big_cols = big_matrix.shape
    small_rows, small_cols = small_matrix.shape

    # 计算放置的起始位置
    start_x = (big_rows - small_rows) // 2
    start_y = (big_cols - small_cols) // 2

    # 将小矩阵放置到大矩阵中心
    big_matrix[start_x:start_x + small_rows, start_y:start_y + small_cols] = small_matrix

    return big_matrix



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
        thershold=0.1,
        loss_func = 'huber'
    ):
        self.model = model
        self.cfg = cfg
        self.reso_cur = reso_cur
        self.train_dataset = train_dataset
        self.test_dataset = test_dataset
        self.summary_writer = summary_writer
        self.logfolder = logfolder
        self.device = device
        self.thershold = thershold
        self.loss_func = loss_func
        self.num_c = cfg.optim.num_c
        

        if self.cfg.optim.dis == 'conv':
            self.dis = Discriminator().to(self.device)
        else:
            self.dis = ffc_resnet18(l = self.cfg.model.ffc_list).to(self.device)
        
        self.n_iters = cfg.optim.n_iters
        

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



    def backward_D1(self, netD, real, fake):
        att = fake[:,0:1]
        ph = fake[:,1:]
        bs = self.randnums
        y = torch.zeros(bs)
        pred_real = netD(real)
        
        loss_D_real = self.compute_loss(pred_real, 1)
        pred_att = netD(att.detach())
        loss_D_att = self.compute_loss(pred_att, 0)

        pred_ph = netD(ph.detach())
        loss_D_ph = self.compute_loss(pred_ph, 0)
        loss_D = (loss_D_real + (loss_D_att + loss_D_ph)*0.5) * 0.5
        loss_D.backward()
        return loss_D
    
    
    def backward_D(self, netD, real, fake):
        att = fake[:,0:1]
        ph = fake[:,1:]
        bs = self.randnums
        y = torch.zeros(bs)
        
        pred_real = netD(real)
        loss_D_real = self.compute_loss(pred_real, 1)
        
        pred_fake = netD(fake.detach())
        loss_D_fake = self.compute_loss(pred_fake, 0)


        loss_D = loss_D_real + loss_D_fake
        loss_D.backward()
        return loss_D
    
    def compute_loss(self, d_outs, target):

        d_outs = [d_outs] if not isinstance(d_outs, list) else d_outs
        loss = 0  
        for d_out in d_outs:  
            targets = d_out.new_full(size=d_out.size(), fill_value=target)
            loss += F.binary_cross_entropy_with_logits(d_out, targets)
        return loss / len(d_outs)

    def update_gan(self,net_D,imgs_real,imgs_fake):

        set_requires_grad(net_D, True)
        self.optimizer_D.zero_grad()
        self.D_loss = self.backward_D(net_D, imgs_real, imgs_fake)
        self.optimizer_D.step()

        set_requires_grad(net_D, False)
        self.optimizer.zero_grad()
        self.G_loss = self.compute_loss(net_D(imgs_fake), 1)
        # self.G_coarse_loss = gan_loss(self.netD(x_fake), True) * self.opt.lambda_generator
        self.G_total_loss = self.G_loss*self.cfg.optim.gan_weight + self.total_loss
        self.G_total_loss.backward()
        self.optimizer.step()
    
    def update_gan1(self,net_D,imgs_real,imgs_fake):
        att = imgs_fake[:,0:1]
        ph = imgs_fake[:,1:]
        set_requires_grad(net_D, True)
        self.optimizer_D.zero_grad()
        self.D_loss = self.backward_D1(net_D, imgs_real, imgs_fake)
        self.optimizer_D.step()
        
        set_requires_grad(net_D, False)
        self.optimizer.zero_grad()
        self.att_loss = self.compute_loss(net_D(att), 1)
        self.ph_loss = self.compute_loss(net_D(ph), 1)
        # self.G_coarse_loss = gan_loss(self.netD(x_fake), True) * self.opt.lambda_generator
        self.G_total_loss = (self.att_loss +self.ph_loss)*self.cfg.optim.gan_weight + self.total_loss
        self.G_total_loss.backward()

        self.optimizer.step()
    
    def pick_real(self, dataset, n = 30):
        l = []
        for _ in range(n):
            ray_idx = self.sampler.nextids()
            img = dataset.all_imgs[ray_idx]
            #img = data['imgs'].to(self.device)

            
            img = img.view((-1, dataset.img_wh[0], dataset.img_wh[1]))
            l.append(img)
        imgs = np.concatenate(l,0)
        imgs_real = torch.from_numpy(imgs).to(self.device)
        imgs_real = torch.unsqueeze(imgs_real,1).to(torch.float32)
        return imgs_real
    

    def pick_real1(self, dataset, nummms = 30):
        l = []
        for i in range(nummms):
            ray_idx = np.random.randint(len(dataset))
            img = dataset[ray_idx]
            #img = data['imgs'].to(self.device)
            l.append(img)

        imgs = np.stack(l,0)
        imgs_real = torch.from_numpy(imgs).to(self.device)
        #imgs_real = torch.log(torch.unsqueeze(imgs_real,1).to(torch.float32))
        imgs_real = torch.unsqueeze(imgs_real,1).repeat(1,3,1,1).to(torch.float32)
        #imgs_real = imgs_real.expand(-1,2,-1,-1)
        return imgs_real
    
    
    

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
        savePath = self.logfolder+'/gan'
        # load the training and testing dataset and other settings.
        train_dataset = self.train_dataset
        
        print(f'train_dataset:{train_dataset.all_imgs.shape}')
        test_dataset = self.test_dataset
        w,h = test_dataset.img_wh
        origin_imgs = train_dataset.origin_imgs.reshape(-1,w,h)
        origin_dimgs = train_dataset.origin_dimgs.reshape(-1,w,h)
        
        
        self.randnums = train_dataset.N_random_pose
        mask = torch.ones((w,h)).to('cuda')
        mask[w//2-self.num_c:w//2+self.num_c,h//2-self.num_c:h//2+self.num_c] = 0
        mask_b = mask.to(bool)
        support_mask = torch.zeros((w,h)).to('cuda')
        support_mask[w//4:w//4+w//2,h//4:h//4+h//2] = 1
        support_mask = support_mask.to(bool)
        
        
        model = self.model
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
        
        self.optimizer_D = torch.optim.SGD(self.dis.parameters(), lr = self.cfg.optim.dis_learning_rate)
        scheduler = lr_scheduler.StepLR(self.optimizer_D, step_size=20000, gamma=0.9)
        if self.loss_func == 'huber':
            criterion = torch.nn.HuberLoss(delta=1)
        elif self.loss_func == 'l1':
            criterion = torch.nn.L1Loss()
        else:
            criterion = torch.nn.MSELoss()
        
        perceptual_loss = PerceptualLoss()
        #grad_factor_start = 1.0
        #grad_factor_end = 0.0
        for iteration in pbar:
            #grad_factor = grad_factor_start - (grad_factor_start - grad_factor_end) * iteration / (self.cfg.optim.n_iters//10)
            # Sample dat
            rays_train, img_train, frame_time, depth = self.sample_data(
                train_dataset, iteration
            )
            
            img_train = img_train.to(torch.float32)
            # Render the img values of rays
            atten_map, phase_map, z_val_a_map, z_val_p_map = renderer(
                rays_train,
                frame_time,
                model,
                chunk=self.cfg.optim.batch_size,
                N_samples=nSamples,
                white_bg=white_bg,
                ndc_ray=ndc_ray,
                device=self.device,
                is_train=True,
            )
            #print(f'atten_map.shape:{atten_map.shape}, img_train.shape:{img_train.shape}')
            # Calculate the loss

            atten_map = atten_map[:,None].reshape(w,h)
            phase_map = phase_map[:,None].reshape(w,h)
            atten_map = threshold_image(atten_map, self.thershold)
            phase_map = threshold_image(phase_map, self.thershold)
            comp_map = atten_map+1j*phase_map
            
            
            diff_c = torch.fft.fftshift(torch.fft.fft2(comp_map))
            phase = torch.angle(diff_c)
            diff = torch.abs(diff_c)
            img_train_r = torch.sqrt(img_train.reshape(w,h))
            img_train_r = torch.where(mask_b,img_train_r,diff)
            diff_i = torch.fft.ifftshift(diff*mask)
            #diff_e = torch.fft.ifftshift(diff)
            diff_e = diff_i[None,None,...].expand(-1,3,-1,-1)
            img_train_i = torch.fft.ifftshift(img_train_r)
            img_train_e = img_train_i[None,None,...].expand(-1,3,-1,-1)
            
            #c_mask = create_mask(h, grad_factor).to(self.device)
            loss = criterion(diff_i, img_train_i)
            self.total_loss = 0.7*loss
            
            
            output_fft = torch.fft.ifft2(torch.fft.ifftshift(img_train_r*torch.exp(1j*phase)))
            o_r = torch.abs(output_fft)
            o_i = torch.angle(output_fft)
            o_r = torch.where(support_mask, o_r, 0)
            obj = o_r * torch.exp(1j*o_i)
            diff2 = torch.abs(torch.fft.fftshift(torch.fft.fft2(obj)))
            
            diff_i2 = torch.fft.ifftshift(diff2*mask)
            loss2 = criterion(diff_i2,img_train_i)
            self.total_loss += 0.3*loss2
            
            
            if self.cfg.optim.use_p>0:
                p_loss = perceptual_loss(diff_e, img_train_e)
                self.total_loss += p_loss
            
            
            
            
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
            
            
                       
            # Calculate GAN loss
            N_random_pose = self.cfg.data.N_random_pose
            
            if N_random_pose>0:
                os.makedirs(savePath, exist_ok=True)
                imgs_real = self.pick_real1(origin_dimgs)
                imgs_real = torch.sqrt(imgs_real)
                #imgs_real = self.pick_real(train_dataset)
                #print(f'imgs_real shape: {imgs_real.shape}')
                random_rays, random_times = train_dataset.init_random_pose()
                random_rays, random_times = random_rays.to(torch.float32), random_times.to(torch.float32)
                
                atten_map1, phase_map1, z_val_a_map1, z_val_p_map1 = renderer(
                    random_rays,
                    random_times,
                    model,
                    chunk=self.cfg.optim.batch_size,
                    N_samples=nSamples,
                    white_bg=white_bg,
                    ndc_ray=ndc_ray,
                    device=self.device,
                    is_train=True,
                )
                
                
                # Calculate the loss
                atten_map1 = atten_map1.reshape(N_random_pose,w,h)
                #print(f'atten_map1:{atten_map1.shape}')
                phase_map1 = phase_map1.reshape(N_random_pose,w,h)
                atten_map1 = threshold_image(atten_map1, self.thershold)
                phase_map1 = threshold_image(phase_map1, self.thershold)
                comp_map1 = atten_map1+1j*phase_map1
                fft_result1 = torch.fft.fftn(comp_map1, dim=(-2, -1))
                img_plot = atten_map1[0].cpu().detach().numpy()
                if iteration % 100 == 0:
                    save_tensor_plot(img_plot,savePath,idx=iteration)
                #'
                diff_cn = diff[None,...]
                imgs_fake = torch.abs(torch.fft.fftshift(fft_result1, dim=(-2, -1)))
                imgs_fake = torch.cat((imgs_fake,diff_cn),0)
                imgs_fake = torch.where(mask_b, imgs_fake, 0)
                #print(f'imgs_fake:{imgs_fake.shape}')
                imgs_fake = torch.unsqueeze(imgs_fake, dim = 1).repeat(1,3,1,1)
                self.update_gan(self.dis, imgs_real, imgs_fake)
                #'

                
                #'
                #atten_map1 = atten_map1[:,None]
                #phase_map1 = phase_map1[:,None]
                #atten_map2 = atten_map[None,None,...]
                #phase_map2 = phase_map[None,None,...]
                #att = torch.cat((atten_map2,atten_map1),0)
                #ph = torch.cat((phase_map2,phase_map1),0)
                #imgs_fake = torch.cat((att,ph),1)
                #self.update_gan1(self.dis, imgs_real, imgs_fake)
                #'
                
                
                scheduler.step()

            
            
            
            
            else:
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
                    #+ f' gloss = {self.G_loss:.6f}'
                    #+ f' p_loss = {p_loss:.6f}'
                    #+ f" train_psnr = {float(np.mean(PSNRs)):.6f}"
                    #+ f" test_psnr = {float(np.mean(PSNRs_test)):.6f}"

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
