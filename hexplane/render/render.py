import os
import math
import imageio
import numpy as np
import torch
from pytorch_msssim import ms_ssim as MS_SSIM
from tqdm.auto import tqdm
from matplotlib import pyplot as plt

from hexplane.render.util.metric import rgb_lpips, rgb_ssim
from hexplane.render.util.util import visualize_depth_numpy
def threshold_image(image, threshold):

    thresholded_image = torch.threshold(image, threshold, 1e-8)
    return thresholded_image
def save_tensor_plot(data, savePath=0, prefix=0, idx=0, gt=False, t_log = False,c_bar = False):
    plt.rcParams.update({"font.size": 22})
    plt.figure(figsize=(20, 20))
    if t_log:
        data = np.log10(data)
        plt.imshow(data, cmap = 'jet')
    else:
        plt.imshow(data, cmap = 'gray')
    plt.axis("off")
    if c_bar:
        plt.colorbar()
    if gt:
        plt.savefig(f"{savePath}/{prefix}{idx:03d}_gt.png")
    else:
        plt.savefig(f"{savePath}/{prefix}{idx:03d}.png")

    plt.cla()
    plt.close()
        
        
def OctreeRender_trilinear_fast(
    rays,
    time,
    model,
    chunk=4096,
    N_samples=-1,
    ndc_ray=False,
    white_bg=False,
    is_train=False,
    device="cuda",
    use_external_mask = False,
    external_mask_fn = None,
):
    """
    Batched rendering function.
    """
    amp_maps, phase_maps, z_vals_as, z_vals_ps = [], [], [], []
    N_rays_all = rays.shape[0]
    
    if model.datasampler_type == 'images':
        rays = rays.reshape(-1, rays.shape[-1])
        print(f'rays.shape: {rays.shape}')
    

    for chunk_idx in range(N_rays_all // chunk + int(N_rays_all % chunk > 0)):
        rays_chunk = rays[chunk_idx * chunk : (chunk_idx + 1) * chunk].to(device)
        time_chunk = time[chunk_idx * chunk : (chunk_idx + 1) * chunk].to(device)
    

        sub_chunk_size = 256 * 256
        amp_maps_sub, phase_maps_sub, z_vals_as_sub, z_vals_ps_sub = [], [], [], []
    
        for sub_idx in range(rays_chunk.shape[0] // sub_chunk_size + int(rays_chunk.shape[0] % sub_chunk_size > 0)):
            rays_sub = rays_chunk[sub_idx * sub_chunk_size : (sub_idx + 1) * sub_chunk_size]
            time_sub = time_chunk[sub_idx * sub_chunk_size : (sub_idx + 1) * sub_chunk_size]
    
            amp_map, phase_map, z_val_a_map, z_val_p_map = model(
                rays_sub,
                time_sub,
                is_train=is_train,
                white_bg=white_bg,
                ndc_ray=ndc_ray,
                N_samples=N_samples,
                use_external_mask=use_external_mask,
                external_mask_fn=external_mask_fn
            )
    
            amp_maps_sub.append(amp_map)
            phase_maps_sub.append(phase_map)
            z_vals_as_sub.append(z_val_a_map)
            z_vals_ps_sub.append(z_val_p_map)

        amp_maps.append(torch.cat(amp_maps_sub, dim=0))
        phase_maps.append(torch.cat(phase_maps_sub, dim=0))
        z_vals_as.append(torch.cat(z_vals_as_sub, dim=0))
        z_vals_ps.append(torch.cat(z_vals_ps_sub, dim=0))
    return (
        torch.cat(amp_maps),
        torch.cat(phase_maps),
        torch.cat(z_vals_as),
        torch.cat(z_vals_ps),
    )


@torch.no_grad()
def evaluation(
    test_dataset,
    model,
    cfg,
    savePath=None,
    N_vis=5,
    prefix="",
    N_samples=-1,
    white_bg=False,
    ndc_ray=False,
    compute_extra_metrics=False,
    device="cuda",
    use_external_mask = False,
    external_mask_fn = None,
    probe = 'multi', # choose from 'single' and 'multi',
    probe_path = '/data/staff/tomograms/users/zhehu/dataset/12144981/AuNP/probe_function_AuNP.npy'
):
    """
    Evaluate the model on the test rays and compute metrics.
    """
    PSNRs, amp_maps, phase_maps, LOSS, diffs, thD_a_list, thD_p_list = [], [], [], [], [], [], []

    os.makedirs(savePath, exist_ok=True)
    os.makedirs(savePath + "/atten", exist_ok=True)
    os.makedirs(savePath + "/phase", exist_ok=True)
    try:
        tqdm._instances.clear()
    except Exception:
        pass

    w,h = test_dataset.img_wh
    lenth = len(test_dataset.theta_y)
    img_eval_interval = 1 if N_vis < 0 else max(len(test_dataset) // N_vis, 1)
    idxs = list(range(0, len(test_dataset), lenth))

    for idx in tqdm(idxs):
        data = test_dataset[idx]
        samples, gt_img, sample_times = data["rays"], data["imgs"], data["time"]

        W, H = test_dataset.img_wh
        rays = samples.view(-1, samples.shape[-1])
        times = sample_times.view(-1, sample_times.shape[-1])
        amp_map, phase_map, z_val_a_map, z_val_p_map = OctreeRender_trilinear_fast(
            rays,
            times,
            model,
            chunk=4096,
            N_samples=N_samples,
            ndc_ray=ndc_ray,
            white_bg=white_bg,
            device=device,
            use_external_mask = use_external_mask,
            external_mask_fn = external_mask_fn,
        )

        amp_map, phase_map = (
            amp_map.reshape(H, W).cpu(),
            phase_map.reshape(H, W).cpu(),
        )
        comp_map = amp_map*np.exp(1j*phase_map)
        
        if probe == 'single':
            diff_c = torch.fft.fftshift(torch.fft.fft2(comp_map))
            diff = torch.abs(diff_c) ** 2
        elif probe == 'multi':
            probe = torch.from_numpy(np.load(probe_path)).to(dtype=torch.complex64).to(comp_map.device)
            comp_map = comp_map.to(dtype=torch.complex64)  # 假设 comp_map 是 PyTorch 张量
            exit_wave = probe * comp_map[None, ...]  # shape: (n, H, W)
            diff_c = torch.fft.fftshift(torch.fft.fft2(exit_wave, norm='ortho'), dim=(-2, -1))  # (n, H, W)
            diff = torch.sum(torch.abs(diff_c) ** 2, dim=0) # shape: (H, W)
                    
        if len(test_dataset):
            gt_img = gt_img.view(H, W)
            
            loss = torch.mean((torch.tensor(diff) - gt_img) ** 2)
            LOSS.append(loss)
            PSNRs.append(-10.0 * np.log(loss.item()) / np.log(10.0))

        amp_map = amp_map.numpy()
        phase_map = phase_map.numpy()
        gt_img_map = gt_img.numpy()
        #diff = diff.numpy()
        diff = np.where(diff<1, 0, diff)

        amp_maps.append(amp_map)
        phase_maps.append(phase_map)
        #diffs.append(diff)
        #if savePath is not None:
            #save_tensor_plot(diff,savePath,prefix,idx,t_log = True)
            #save_tensor_plot(gt_img_map,savePath,prefix,idx,gt=True,t_log = True)

    fourda = np.stack(amp_maps)
    fourdp = np.stack(phase_maps)
    fourda = fourda[::lenth]
    #fourda = np.sum(fourda,axis = -1)
    fourdp = fourdp[::lenth]
    #diffs = np.stack(diffs)
    #fourdp = np.sum(fourdp,axis = -1)
    np.save(f"{savePath}/atten/{prefix}4d_att.npy", fourda)
    np.save(f"{savePath}/phase/{prefix}4d_ph.npy", fourdp)
    #np.save(f"{savePath}/phase/{prefix}4d_diff.npy", diffs)
    if PSNRs:
        psnr = np.mean(np.asarray(PSNRs))
        if compute_extra_metrics:
            pass
                
        else:
            with open(f"{savePath}/{prefix}mean.txt", "w") as f:
                f.write(f"PSNR: {psnr} \n")
                print(f"PSNR: {psnr} \n")
                for i in range(len(PSNRs)):
                    f.write(f"Index {i}, PSNR: {PSNRs[i]}\n")

    return PSNRs, LOSS



