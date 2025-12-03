import time
from typing import List, Optional, Tuple, Union, Callable

import numpy as np
import torch
import torch.nn
from torch.nn import functional as F
from math import prod

from hexplane.model.mlp import General_MLP, General_SirenMLP
from hexplane.model.sh import eval_sh_bases


def raw2alpha(sigma: torch.Tensor, dist: torch.Tensor) -> torch.Tensor:
    alpha = 1.0 - torch.exp(-sigma * dist)

    T = torch.cumprod(
        torch.cat(
            [torch.ones(alpha.shape[0], 1).to(alpha.device), 1.0 - alpha + 1e-10], -1
        ),
        -1,
    )

    weights = alpha * T[:, :-1]  # [N_rays, N_samples]
    return alpha, weights, T[:, -1:]


def SHRender(
    xyz_sampled: torch.Tensor,
    viewdirs: torch.Tensor,
    features: torch.Tensor,
    time: torch.Tensor,
) -> torch.Tensor:
    sh_mult = eval_sh_bases(2, viewdirs)[:, None]
    rgb_sh = features.view(-1, 3, sh_mult.shape[-1])
    rgb = torch.relu(torch.sum(sh_mult * rgb_sh, dim=-1) + 0.5)
    return rgb


def RGBRender(
    xyz_sampled: torch.Tensor,
    viewdirs: torch.Tensor,
    features: torch.Tensor,
    time: torch.Tensor,
) -> torch.Tensor:
    rgb = features
    return rgb


def DensityRender(
    xyz_sampled: torch.Tensor,
    viewdirs: torch.Tensor,
    features: torch.Tensor,
    time: torch.Tensor,
) -> torch.Tensor:
    density = features
    return density

class EmptyGridMask(torch.nn.Module):
    def __init__(
        self, device: torch.device, aabb: torch.Tensor, empty_volume: torch.Tensor
    ):
        super().__init__()
        self.device = device

        self.aabb = aabb.to(self.device)
        self.aabbSize = self.aabb[1] - self.aabb[0]
        self.invgridSize = 1.0 / self.aabbSize * 2
        self.empty_volume = empty_volume.view(1, 1, *empty_volume.shape[-3:])
        self.gridSize = torch.LongTensor(
            [empty_volume.shape[-1], empty_volume.shape[-2], empty_volume.shape[-3]]
        ).to(self.device)

    def sample_empty(self, xyz_sampled):
        empty_vals = F.grid_sample(
            self.empty_volume, xyz_sampled.view(1, -1, 1, 1, 3), align_corners=True
        ).view(-1)
        return empty_vals


class HexPlane_Base(torch.nn.Module):
    """
    HexPlane Base Class.
    """

    def __init__(
        self,
        aabb: torch.Tensor,
        gridSize: List[int],
        device: torch.device,
        time_grid: int,
        near_far: List[float],
        density_n_comp: Union[int, List[int]] = 8,
        app_n_comp: Union[int, List[int]] = 24,
        density_dim: int = 1,
        app_dim: int = 27,
        DensityMode: str = "general_MLP",
        AppMode: str = "general_MLP",
        emptyMask: Optional[EmptyGridMask] = None,
        fusion_one: str = "multiply",
        fusion_two: str = "concat",
        fea2denseAct: str = "softplus",
        init_scale: float = 0.1,
        init_shift: float = 0.0,
        normalize_type: str = "normal",
        **kwargs,
    ):
        super().__init__()
        # For progressive growing of 'a'
        self.a_start = kwargs.get("a_start", 2.0)
        self.a_end = kwargs.get("a_end", 2.0)
        self.a_max_steps = kwargs.get("a_max_steps", 2.0)
        self.register_buffer("cur_step", torch.tensor(0))
        self.a = self.a_start  # current 'a' value
        self.a_update_interval = 100
        self.aabb = aabb
        self.device = device
        self.time_grid = time_grid
        self.near_far = near_far
        self.near_far_org = near_far

        self.step_ratio = kwargs.get("step_ratio", 2.0)
        self.update_stepSize(gridSize)
        #####################################################
        self.datasampler_type = kwargs.get(
            "datasampler_type",
        ) 
        #####################################################
        # Density and Appearance HexPlane components numbers and value regression mode.
        self.density_n_comp = density_n_comp
        self.app_n_comp = app_n_comp
        self.density_dim = density_dim
        self.app_dim = app_dim
        self.align_corners = kwargs.get(
            "align_corners", True
        )  # align_corners for grid_sample

        # HexPlane weights initialization: scale and shift for uniform distribution.
        self.init_scale = init_scale
        self.init_shift = init_shift

        # HexPlane fusion mode.
        self.fusion_one = fusion_one
        self.fusion_two = fusion_two

        # Plane Index
        self.matMode = [[0, 1], [0, 2], [1, 2]]
        self.vecMode = [2, 1, 0]

        # Coordinate normalization type.
        self.normalize_type = normalize_type

        # Plane initialization.
        self.init_planes(gridSize[0], device)

        # Density calculation settings.
        self.fea2denseAct = fea2denseAct  # feature to density activation function
        self.density_shift = kwargs.get(
            "density_shift", 0
        )  # density shift for density activation function.
        self.distance_scale = kwargs.get(
            "distance_scale", 25.0
        )  # distance scale for density activation function.
        self.DensityMode = DensityMode
        self.density_t_pe = kwargs.get("density_t_pe", -1)
        self.density_pos_pe = kwargs.get("density_pos_pe", -1)
        self.density_view_pe = kwargs.get("density_view_pe", -1)
        self.density_fea_pe = kwargs.get("density_fea_pe", 2)
        self.density_featureC = kwargs.get("density_featureC", 128)
        self.density_n_layers = kwargs.get("density_n_layers", 3)
        self.w0 = kwargs.get("w0", 10)
        self.w0_initial = kwargs.get("w0_initial", 3)
        self.init_density_func(
            self.DensityMode,
            self.density_t_pe,
            self.density_pos_pe,
            self.density_view_pe,
            self.density_fea_pe,
            self.density_featureC,
            self.density_n_layers,
            self.w0,
            self.w0_initial,
            self.device,
        )


        # Regulartization settings.
        self.random_background = kwargs.get("random_background", False)
        self.depth_loss = kwargs.get("depth_loss", False)
    def update_a(self):
        """
        Linearly update 'a' from a_start to a_end over a_max_steps.
        """
        step = self.cur_step.item()
        ratio = min(step / self.a_max_steps, 1.0)
        self.a = self.a_start + (self.a_end - self.a_start) * ratio
        self.cur_step += 1
    #def update_a(self):

        #step = self.cur_step.item()
        #if step % self.a_update_interval == 0:
            #ratio = min(step / self.a_max_steps, 1.0)
            #self.a = self.a_start + (self.a_end - self.a_start) * ratio
        #self.cur_step += 1


    def init_density_func(
        self, DensityMode, t_pe, pos_pe, view_pe, fea_pe, featureC, n_layers, w0, w0_initial, device
    ):
        """
        Initialize density regression function.
        """
        if (
            DensityMode == "plain"
        ):  # Use extracted features directly from HexPlane as density.
            assert self.density_dim == 1  # Assert the extracted features are scalers.
            self.density_regressor = DensityRender
        elif DensityMode == "general_MLP":  # Use general MLP to regress density.
            assert (
                view_pe < 0
            )  # Assert no view position encoding. Density should not depend on view direction.
            self.density_regressor = General_MLP(
                self.density_dim,
                2,
                t_pe,
                fea_pe,
                pos_pe,
                view_pe,
                featureC,
                n_layers,
                use_sigmoid=False,
                zero_init=False,
            ).to(device)
        else:
            self.density_regressor = General_SirenMLP(
                self.density_dim,
                2,
                t_pe,
                fea_pe,
                pos_pe,
                view_pe,
                featureC,
                n_layers,
                use_sigmoid=False,
                zero_init=False,
                w0 = self.w0,
                w0_initial = self.w0_initial
            ).to(device)
            print("w0", self.w0, "w0_initial", self.w0_initial)
        print("DENSITY REGRESSOR:")
        print(self.density_regressor)
        print("t_pe", t_pe, "pos_pe", pos_pe, "view_pe", view_pe, "fea_pe", fea_pe)
        


    def update_stepSize(self, gridSize):
        print("aabb", self.aabb.view(-1))
        print("grid size", gridSize)
        self.aabbSize = self.aabb[1] - self.aabb[0]
        self.invaabbSize = 2.0 / self.aabbSize
        self.gridSize = torch.LongTensor(gridSize).to(self.device)
        self.units = self.aabbSize / (self.gridSize - 1)
        self.stepSize = torch.mean(self.units) * self.step_ratio
        self.aabbDiag = torch.sqrt(torch.sum(torch.square(self.aabbSize)))
        self.nSamples = int((self.aabbDiag / self.stepSize).item()) + 1
        print("sampling step size: ", self.stepSize)
        print("sampling number: ", self.nSamples)

    def init_planes(self, res, device):
        pass

    def compute_features(self, xyz_sampled):
        pass

    def compute_densityfeature(self, xyz_sampled, frame_time):
        pass

    def compute_appfeature(self, xyz_sampled, frame_time):
        pass

    def normalize_coord(self, xyz_sampled):
        """
        Normalize the sampled coordinates to [-1, 1] range.
        """
        if self.normalize_type == "normal":
            return (xyz_sampled - self.aabb[0]) * self.invaabbSize - 1

    def feature2density(self, density_features: torch.Tensor) -> torch.Tensor:
        if self.fea2denseAct == "softplus":
            return F.softplus(density_features+self.density_shift)
        elif self.fea2denseAct == "relu":
            return F.relu(density_features)
        else:
            raise NotImplementedError("No such activation function for density feature")

    def sample_rays(
        self,
        rays_o: torch.Tensor,
        rays_d: torch.Tensor,
        is_train: bool = True,
        N_samples: int = -1,
        use_external_mask: bool = False,
        external_mask_fn: Optional[Callable] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample points along rays with optional external mask filtering.
    
        Args:
            rays_o: (B, 3) tensor, ray origin.
            rays_d: (B, 3) tensor, ray direction.
            is_train: bool, whether in training mode.
            N_samples: int, number of samples along each ray.
            use_external_mask: bool, if True use external_mask_fn for filtering.
            external_mask_fn: callable, function(xyz) -> mask.
    
        Returns:
            rays_pts: (B, N_samples, 3)
            valid_mask: (B, N_samples)
            z_vals: (B, N_samples)
        """
        N_samples = N_samples if N_samples > 0 else self.nSamples
        near, far = self.near_far
        z_near = near * torch.ones_like(rays_d[..., :1])
        z_far = far * torch.ones_like(rays_d[..., :1])
    
        interpx = torch.linspace(0, 1, N_samples).unsqueeze(0).to(rays_o)
        z_vals = z_near * (1.0 - interpx) + z_far * interpx
    
        if is_train:
            mids = 0.5 * (z_vals[..., 1:] + z_vals[..., :-1])
            upper = torch.cat((mids, z_vals[..., -1:]), dim=-1)
            lower = torch.cat((z_vals[..., :1], mids), dim=-1)
            t_rand = torch.rand(z_vals.shape, dtype=torch.float, device=self.device)
            z_vals = lower + (upper - lower) * t_rand
    
        rays_pts = rays_o[..., None, :] + rays_d[..., None, :] * z_vals[..., None]
        mask_out_aabb = ((self.aabb[0] > rays_pts) | (rays_pts > self.aabb[1])).any(dim=-1)
        if use_external_mask:
            assert external_mask_fn is not None, "External mask function must be provided when use_external_mask=True."
            
            rays_o_mask = external_mask_fn(rays_o)  # (B,) 判断每条光线起点是否有效
        
            rays_o_mask = rays_o_mask.unsqueeze(-1).expand(-1, z_vals.shape[1])  # (B, N_samples)
        
            valid_mask = rays_o_mask & ~mask_out_aabb
            z = rays_pts[..., 2]
            z_valid = (z >= -0.2) & (z <= 0.2)
            valid_mask = valid_mask & z_valid  # (B, N_samples)
        else:
            xyz_center_min = -self.a
            xyz_center_max = self.a
            mask_out_xy = (
                (rays_pts[..., 0] < xyz_center_min) |
                (rays_pts[..., 0] > xyz_center_max) |
                (rays_pts[..., 1] < xyz_center_min) |
                (rays_pts[..., 1] > xyz_center_max) |
                (rays_pts[..., 2] < xyz_center_min) |
                (rays_pts[..., 2] > xyz_center_max)
            )
            #mask_out_aabb = ((self.aabb[0] > rays_pts) | (rays_pts > self.aabb[1])).any(dim=-1)
            valid_mask = ~(mask_out_aabb | mask_out_xy)
    
        return rays_pts, valid_mask, z_vals


    @torch.no_grad()
    def filtering_rays(
        self,
        all_rays: torch.Tensor,
        all_rgbs: torch.Tensor,
        all_times: torch.Tensor,
        all_depths: Optional[torch.Tensor] = None,
        N_samples: int = 256,
        chunk: int = 10240 * 5,
        bbox_only: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Filter out rays that are not within the bounding box.

        Args:
            all_rays: (N_rays, N_samples, 6) tensor, rays [rays_o, rays_d].
            all_rgbs: (N_rays, N_samples, 3) tensor, rgb values.
            all_times: (N_rays, N_samples) tensor, time values.
            all_depths: (N_rays, N_samples) tensor, depth values.
            N_samples: int, number of samples along each ray.

        Returns:
            all_rays: (N_rays, N_samples, 6) tensor, filtered rays [rays_o, rays_d].
            all_rgbs: (N_rays, N_samples, 3) tensor, filtered rgb values.
            all_times: (N_rays, N_samples) tensor, filtered time values.
            all_depths: Optional, (N_rays, N_samples) tensor, filtered depth values.
        """
        print("========> filtering rays ...")
        tt = time.time()
        N = torch.tensor(all_rays.shape[:-1]).prod()
        mask_filtered = []
        idx_chunks = torch.split(torch.arange(N), chunk)
        for idx_chunk in idx_chunks:
            rays_chunk = all_rays[idx_chunk].to(self.device)
            rays_o, rays_d = rays_chunk[..., :3], rays_chunk[..., 3:6]
            # Filter based on bounding box.
            if bbox_only:
                vec = torch.where(rays_d == 0, torch.full_like(rays_d, 1e-6), rays_d)
                rate_a = (self.aabb[1] - rays_o) / vec
                rate_b = (self.aabb[0] - rays_o) / vec
                t_min = torch.minimum(rate_a, rate_b).amax(
                    -1
                )  # clamp(min=near, max=far)
                t_max = torch.maximum(rate_a, rate_b).amin(
                    -1
                )  # clamp(min=near, max=far)
                mask_inbbox = t_max > t_min
            # Filter based on emptiness mask.
            else:
                xyz_sampled, _, _ = self.sample_ray(
                    rays_o, rays_d, N_samples=N_samples, is_train=False
                )
                #xyz_sampled = self.normalize_coord(xyz_sampled)
                mask_inbbox = (
                    self.emptyMask.sample_empty(xyz_sampled).view(
                        xyz_sampled.shape[:-1]
                    )
                    > 0
                ).any(-1)

            mask_filtered.append(mask_inbbox.cpu())

        mask_filtered = torch.cat(mask_filtered).view(all_rgbs.shape[:-1])

        print(
            f"Ray filtering done! takes {time.time()-tt} s. ray mask ratio: {torch.sum(mask_filtered) / N}"
        )
        if all_depths is not None:
            return (
                all_rays[mask_filtered],
                all_rgbs[mask_filtered],
                all_times[mask_filtered],
                all_depths[mask_filtered],
            )
        else:
            return (
                all_rays[mask_filtered],
                all_rgbs[mask_filtered],
                all_times[mask_filtered],
                None,
            )

    def forward(
        self,
        rays_chunk,
        frame_time,
        white_bg,
        is_train,
        ndc_ray,
        N_samples = -1,
        use_external_mask = False,
        external_mask_fn = None,
    ):
        """
        Forward pass of the HexPlane.

        Args:
            rays_chunk: (B, 6) tensor, rays [rays_o, rays_d].
            frame_time: (B, 1) tensor, time values.
            white_bg: bool, whether to use white background.
            is_train: bool, whether in training mode.
            ndc_ray: bool, whether to use normalized device coordinates.
            N_samples: int, number of samples along each ray.

        Returns:
            rgb: (B, 3) tensor, rgb values.
            depth: (B, 1) tensor, depth values.
            alpha: (B, 1) tensor, accumulated weights.
            z_vals: (B, N_samples) tensor, z values.
        """
        # Prepare rays.

        #self.update_a()
        viewdirs = rays_chunk[:, 3:6]
        xyz_sampled, ray_valid, z_vals_s = self.sample_rays(
            rays_chunk[:, :3], viewdirs, is_train=is_train, N_samples=N_samples, use_external_mask=use_external_mask, external_mask_fn = external_mask_fn,
        )
        #s_ray_valid = torch.sum(ray_valid)
        #num_ray_valid = torch.tensor(ray_valid.shape).prod()
        #print(f's_ray_valid:{s_ray_valid}, {num_ray_valid}')
        #np.save('/gpfs/offline1/staff/tomograms/users/zhehu/Hexplane/ray_o/xyz_sampled.npy',xyz_sampled.cpu().numpy())
        dists = torch.cat(
            (z_vals_s[:, 1:] - z_vals_s[:, :-1], torch.zeros_like(z_vals_s[:, :1])), dim=-1
        )
        rays_norm = torch.norm(viewdirs, dim=-1, keepdim=True)
        if ndc_ray:
            dists = dists * rays_norm

        viewdirs = viewdirs.view(-1, 1, 3).expand(xyz_sampled.shape)
        frame_time = frame_time.view(-1, 1, 1).expand(
            xyz_sampled.shape[0], xyz_sampled.shape[1], 1
        )

        # Normalize coordinates.
        #xyz_sampled = self.normalize_coord(xyz_sampled)

        # Initialize sigma 
        sigma_a = torch.zeros(xyz_sampled.shape[:-1], device=xyz_sampled.device)
        sigma_p = torch.zeros(xyz_sampled.shape[:-1], device=xyz_sampled.device)
        
        atten_map = torch.zeros(xyz_sampled.shape[:-1], device=xyz_sampled.device)
        phase_map = torch.zeros(xyz_sampled.shape[:-1], device=xyz_sampled.device)
        # Compute density feature and density if there are valid rays.
        if ray_valid.any():
            
            density_feature = self.compute_densityfeature(
                xyz_sampled[ray_valid], frame_time[ray_valid]
            )
            #print(f'density_feature1:{density_feature.shape}')
            density_feature = self.density_regressor(
                xyz_sampled[ray_valid],
                viewdirs[ray_valid],
                density_feature,
                frame_time[ray_valid],
            )
            #print(f'density_feature2:{density_feature.shape}')
            validsigma = self.feature2density(density_feature)
            #print(f'validsigma:{validsigma.shape}')
            
            sigma_a[ray_valid] = validsigma[:,0].view(-1)
            sigma_p[ray_valid] = validsigma[:,1].view(-1)


        dists = dists * rays_norm
        #print(f'z_vals_s shape: {z_vals_s.shape}, dists shape:{dists.shape},viewdirs shape:{viewdirs.shape}, sigma shape:{sigma.shape},dists_s shape:{dists_s.shape},')
        atten_map = (sigma_a*dists).sum(-1)
        phase_map = (sigma_p*dists).sum(-1)
        # Compute appearance feature and rgb if there are valid rays (whose weight are above a threshold).
        return atten_map, phase_map, sigma_a*dists, sigma_p*dists

