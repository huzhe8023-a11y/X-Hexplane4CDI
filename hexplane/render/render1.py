import os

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
        data = np.log(data)
    plt.imshow(data)
    plt.axis("off")
    if c_bar:
        plt.colorbar()
    if gt:
        plt.savefig(f"{savePath}/{prefix}{idx:03d}_gt.png")
    else:
        plt.savefig(f"{savePath}/{prefix}{idx:03d}.png")

    plt.cla()
    plt.close()
        

def spiralize_indices(N):
    """Return spiral indices from center outward for N items, padded to square."""
    size = int(np.ceil(np.sqrt(N)))
    total = size * size
    idx_grid = np.arange(total).reshape(size, size)

    spiral_order = []
    cx, cy = size // 2, size // 2
    if size % 2 == 0:
        cx -= 1
        cy -= 1
    x, y = cx, cy
    spiral_order.append((x, y))
    dx = [0, 1, 0, -1]
    dy = [-1, 0, 1, 0]
    steps = 1
    dir_idx = 0
    while len(spiral_order) < total:
        for _ in range(2):
            for _ in range(steps):
                x += dx[dir_idx]
                y += dy[dir_idx]
                if 0 <= x < size and 0 <= y < size:
                    spiral_order.append((x, y))
            dir_idx = (dir_idx + 1) % 4
        steps += 1

    flat_idx = [i * size + j for j, i in spiral_order]
    return np.array(flat_idx, dtype=np.int64)  # 1D spiral indices

def to_spiral_and_indices(tensor):
    """
    Rearrange tensor along the first dimension using spiral indices, padding if necessary.
    Returns: spiral_tensor, indices_used, original_length
    """
    N = tensor.shape[0]
    spiral_idx = spiralize_indices(N)
    N_pad = spiral_idx.shape[0]

    pad_shape = (N_pad,) + tensor.shape[1:]
    padded = torch.zeros(pad_shape, dtype=tensor.dtype, device=tensor.device)
    padded[:N] = tensor

    spiral_tensor = padded[spiral_idx]
    return spiral_tensor, spiral_idx, N

def recover_from_spiral(tensor, spiral_idx, orig_len):
    """
    Recover original tensor order from spiral-rearranged tensor.
    Supports any shape with first dimension = len(spiral_idx)
    """
    recovered = torch.zeros_like(tensor)
    recovered[spiral_idx] = tensor
    return recovered[:orig_len]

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
):
    """
    Batched rendering function with spiral ordering and spiral-batch rendering.
    """
    atten_maps, phase_maps, z_vals_as, z_vals_ps = [], [], [], []
    N_rays_all = rays.shape[0]
    spiral_batch=1024
    if model.datasampler_type == 'images':
        rays = rays.reshape(-1, rays.shape[-1])
        print(f'rays.shape: {rays.shape}')

    for chunk_idx in range(N_rays_all // chunk + int(N_rays_all % chunk > 0)):
        # 当前 chunk
        rays_chunk = rays[chunk_idx * chunk : (chunk_idx + 1) * chunk].to(device)
        time_chunk = time[chunk_idx * chunk : (chunk_idx + 1) * chunk].to(device)

        # 🌀 螺旋重排
        rays_spiral, spiral_idx, valid_len = to_spiral_and_indices(rays_chunk)
        time_spiral, _, _ = to_spiral_and_indices(time_chunk)

        atten_chunk, phase_chunk, zval_a_chunk, zval_p_chunk = [], [], [], []

        N_spiral = rays_spiral.shape[0]
        for s_idx in range(0, N_spiral, spiral_batch):
            rays_sub = rays_spiral[s_idx : s_idx + spiral_batch]
            time_sub = time_spiral[s_idx : s_idx + spiral_batch]

            a_map, p_map, zva_map, zvp_map = model(
                rays_sub,
                time_sub,
                is_train=is_train,
                white_bg=white_bg,
                ndc_ray=ndc_ray,
                N_samples=N_samples,
            )

            atten_chunk.append(a_map)
            phase_chunk.append(p_map)
            zval_a_chunk.append(zva_map)
            zval_p_chunk.append(zvp_map)

        # 拼接这个 chunk 所有 spiral 子批次结果
        atten_map = torch.cat(atten_chunk)
        phase_map = torch.cat(phase_chunk)
        z_val_a_map = torch.cat(zval_a_chunk)
        z_val_p_map = torch.cat(zval_p_chunk)

        # 🧩 恢复原始顺序（按螺旋索引）
        atten_map = recover_from_spiral(atten_map, spiral_idx, valid_len)
        phase_map = recover_from_spiral(phase_map, spiral_idx, valid_len)
        z_val_a_map = recover_from_spiral(z_val_a_map, spiral_idx, valid_len)
        z_val_p_map = recover_from_spiral(z_val_p_map, spiral_idx, valid_len)

        # 🔗 加入全局输出
        atten_maps.append(atten_map)
        phase_maps.append(phase_map)
        z_vals_as.append(z_val_a_map)
        z_vals_ps.append(z_val_p_map)

    return (
        torch.cat(atten_maps),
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
):
    """
    Evaluate the model on the test rays and compute metrics.
    """
    PSNRs, atten_maps, phase_maps, LOSS, diffs, thD_a_list, thD_p_list = [], [], [], [], [], [], []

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
    idxs = list(range(0, 20, 1))

    for idx in tqdm(idxs):
        data = test_dataset[idx]
        samples, gt_img, sample_times = data["rays"], data["imgs"], data["time"]

        W, H = test_dataset.img_wh
        rays = samples.view(-1, samples.shape[-1])
        times = sample_times.view(-1, sample_times.shape[-1])
        atten_map, phase_map, z_val_a_map, z_val_p_map = OctreeRender_trilinear_fast(
            rays,
            times,
            model,
            chunk=4096,
            N_samples=N_samples,
            ndc_ray=ndc_ray,
            white_bg=white_bg,
            device=device,
        )

        atten_map, phase_map = (
            atten_map.reshape(H, W).cpu(),
            phase_map.reshape(H, W).cpu(),
        )
        z_val_a_map = z_val_a_map.reshape(H,W,N_samples).cpu().numpy()
        z_val_p_map = z_val_p_map.reshape(H,W,N_samples).cpu().numpy()
        z_val_a_map = z_val_a_map[...,N_samples//4:N_samples//4+N_samples//2]
        z_val_p_map = z_val_p_map[...,N_samples//4:N_samples//4+N_samples//2]
        
        thD_a_list.append(z_val_a_map)
        thD_p_list.append(z_val_p_map)
        atten_map = atten_map[:,None].reshape(w,h)
        phase_map = phase_map[:,None].reshape(w,h)
        comp_map = atten_map #!!!!!!!!!!!!!!!!!!!
        diff = (torch.abs(torch.fft.fftshift(torch.fft.fft2(comp_map))))**2
        if len(test_dataset):
            gt_img = gt_img.view(H, W)
            
            loss = torch.mean((diff - gt_img) ** 2)
            LOSS.append(loss)
            PSNRs.append(-10.0 * np.log(loss.item()) / np.log(10.0))




        atten_map = atten_map.numpy()
        phase_map = phase_map.numpy()
        gt_img_map = gt_img.numpy()
        diff = diff.numpy()
        diff = np.where(diff<1, 0, diff)

        atten_maps.append(atten_map)
        phase_maps.append(phase_map)
        diffs.append(diff)
        if savePath is not None:
            save_tensor_plot(diff,savePath,prefix,idx,t_log = True)
            save_tensor_plot(gt_img_map,savePath,prefix,idx,gt=True,t_log = True)
            #imageio.imwrite(f"{savePath}/atten/{prefix}{idx:03d}.png", atten_map)
            #imageio.imwrite(f"{savePath}/phase/{prefix}{idx:03d}.png", phase_map)
            #imageio.mimwrite(
                #f"{savePath}/atten/{prefix}attenvideo.gif",
                #np.stack(atten_maps),
                #fps=2,
            #)
            #imageio.mimwrite(
                #f"{savePath}/phase/{prefix}phasevideo.gif",
                #np.stack(phase_maps),
                #fps=2,
            #)


    #imageio.mimwrite(
        #f"{savePath}/{prefix}attenvideo.gif",
        #np.stack(atten_maps),
        #fps=2,
    #) 
    #imageio.mimwrite(
        #f"{savePath}/{prefix}phasevideo.gif",
        #np.stack(phase_maps),
        #fps=2,
    #) 
    fourda = np.stack(thD_a_list)
    fourdp = np.stack(thD_p_list)
    fourda = fourda[::lenth]
    fourdp = fourdp[::lenth]
    np.save(f"{savePath}/atten/{prefix}4d_att.npy", np.sum(fourda, axis=-1))
    np.save(f"{savePath}/phase/{prefix}4d_ph.npy", np.sum(fourdp, axis=-1))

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



