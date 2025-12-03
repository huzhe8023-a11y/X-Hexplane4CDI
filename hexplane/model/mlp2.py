from typing import Callable, Collection, Dict, Iterable, List, Optional, Sequence, Union

import torch
import torch.nn as nn
import math
import torch.nn.functional as F
def positional_encoding(positions, freqs):
    """
    Return positional encoding with linear frequency bands suitable for SIREN.
    
    Args:
        positions (torch.Tensor): Input positions, shape (..., D)
        freqs (int): Number of frequency bands
    
    Returns:
        torch.Tensor: Positional encoding, shape (..., D * freqs * 2)
    """
    # Linear frequency bands for SIREN
    freq_bands = 2 ** torch.arange(freqs).float().to(positions.device) * math.pi
    pts = (positions[..., None] * freq_bands).reshape(
        positions.shape[:-1] + (freqs * positions.shape[-1],)
    )
    pts = torch.cat([torch.sin(pts), torch.cos(pts)], dim=-1)
    return pts

def positional_encoding_siren(positions, freqs):

    # Linear frequency bands for SIREN
    freq_bands = 2 * torch.arange(freqs).float().to(positions.device) * math.pi
    pts = (positions[..., None] * freq_bands).reshape(
        positions.shape[:-1] + (freqs * positions.shape[-1],)
    )
    pts = torch.cat([pts, pts], dim=-1)
    return pts

class SirenLayer(nn.Module):
    def __init__(self, in_features, out_features, w0=1.0, is_first=False):
        super().__init__()
        self.in_features = in_features
        self.is_first = is_first
        self.linear = nn.Linear(in_features, out_features)
        self.w0 = w0
        self.init_weights()

    def init_weights(self):
        with torch.no_grad():
            bound = 1 / self.in_features if self.is_first else math.sqrt(6 / self.in_features) / self.w0
            self.linear.weight.uniform_(-bound, bound)

    def forward(self, x):
        return torch.sin(self.w0 * self.linear(x))


class General_SirenMLP(torch.nn.Module):

    def __init__(
        self,
        inChanel: int,
        outChanel: int,
        t_pe: int = 6,
        fea_pe: int = 6,
        pos_pe: int = 6,
        view_pe: int = 6,
        featureC: int = 128,
        n_layers: int = 3,
        use_sigmoid: bool = False,
        zero_init: bool = True,
        w0: float = 3.0,
        w0_initial: float = 3.0,
    ):
        super().__init__()

        self.in_mlpC = inChanel
        self.use_t = t_pe >= 0
        self.use_fea = fea_pe >= 0
        self.use_pos = pos_pe >= 0
        self.use_view = view_pe >= 0
        self.t_pe = t_pe
        self.fea_pe = fea_pe
        self.pos_pe = pos_pe
        self.view_pe = view_pe

        # Calculate input dimension
        if self.use_t:
            self.in_mlpC += 1 + 2 * t_pe * 1
        if self.use_fea:
            self.in_mlpC += 2 * fea_pe * inChanel
        if self.use_pos:
            self.in_mlpC += 3 + 2 * pos_pe * 3
        if self.use_view:
            self.in_mlpC += 3 + 2 * view_pe * 3

        assert n_layers >= 2, "At least two layers are required for MLP"

        # Build shared SIREN body
        self.mlp_layers = nn.ModuleList()
        self.mlp_layers.append(SirenLayer(self.in_mlpC, featureC, w0=w0_initial, is_first=True))
        for _ in range(n_layers - 2):
            self.mlp_layers.append(SirenLayer(featureC, featureC, w0=w0, is_first=False))

        # Output heads
        self.amp_head = nn.Linear(featureC, 1)                     # 输出幅度
        self.phase_head = SirenLayer(featureC, 1, w0=w0)           # phase 再过一层 SIREN

        # 可选初始化
        if zero_init:
            torch.nn.init.constant_(self.amp_head.bias, 0)
            torch.nn.init.constant_(self.amp_head.weight, 0)

    def forward(
        self,
        pts: torch.Tensor,         # (B, 3)
        viewdirs: torch.Tensor,    # (B, 3)
        features: torch.Tensor,    # (B, inChanel)
        frame_time: torch.Tensor,  # (B, 1)
    ) -> torch.Tensor:
        # 输入拼接
        indata = [features]
        if self.use_t:
            indata += [frame_time]
            if self.t_pe > 0:
                indata += [positional_encoding_siren(frame_time, self.t_pe)]
        if self.use_fea and self.fea_pe > 0:
            indata += [positional_encoding_siren(features, self.fea_pe)]
        if self.use_pos:
            indata += [pts]
            if self.pos_pe > 0:
                indata += [positional_encoding_siren(pts, self.pos_pe)]
        if self.use_view:
            indata += [viewdirs]
            if self.view_pe > 0:
                indata += [positional_encoding_siren(viewdirs, self.view_pe)]

        mlp_in = torch.cat(indata, dim=-1)

        # SIREN body
        x = mlp_in
        for layer in self.mlp_layers:
            x = layer(x)  # feature: (B, featureC)

        # 单通道输出 + 额外 phase 分支
        amp = self.amp_head(x)         # (B, 1)
        phase = self.phase_head(x)     # (B, 1)

        # 激活
        amp = F.softplus(amp)
        phase = F.softplus(phase)

        return torch.cat([amp, phase], dim=-1)  # (B, 2)


    
    
    
class General_MLP(torch.nn.Module):
    """
    A general MLP module with potential input including time position encoding(PE): t_pe, feature PE: fea_pe, 3D position PE: pos_pe,
    view direction PE: view_pe.

    pe > 0: use PE with frequency = pe.
    pe < 0: not use this feautre.
    pe = 0: only use original value.
    """

    def __init__(
        self,
        inChanel: int,
        outChanel: int,
        t_pe: int = 6,
        fea_pe: int = 6,
        pos_pe: int = 6,
        view_pe: int = 6,
        featureC: int = 128,
        n_layers: int = 3,
        use_sigmoid: bool = True,
        zero_init: bool = True,
    ):
        super().__init__()

        self.in_mlpC = inChanel
        self.use_t = t_pe >= 0
        self.use_fea = fea_pe >= 0
        self.use_pos = pos_pe >= 0
        self.use_view = view_pe >= 0
        self.t_pe = t_pe
        self.fea_pe = fea_pe
        self.pos_pe = pos_pe
        self.view_pe = view_pe
        self.use_sigmoid = use_sigmoid

        # Whether use these features as inputs
        if self.use_t:
            self.in_mlpC += 1 + 2 * t_pe * 1
        if self.use_fea:
            self.in_mlpC += 2 * fea_pe * inChanel
        if self.use_pos:
            self.in_mlpC += 3 + 2 * pos_pe * 3
        if self.use_view:
            self.in_mlpC += 3 + 2 * view_pe * 3

        assert n_layers >= 2  # Assert at least two layers of MLP
        layers = [torch.nn.Linear(self.in_mlpC, featureC), torch.nn.LeakyReLU(0.2, inplace=True)]
        
        for _ in range(n_layers - 2):
            layers += [torch.nn.Linear(featureC, featureC), torch.nn.LeakyReLU(0.2, inplace=True)]

        layers += [torch.nn.Linear(featureC, outChanel)]
        self.mlp = torch.nn.Sequential(*layers)

        if zero_init:
            torch.nn.init.constant_(self.mlp[-1].bias, 0)

    def forward(
        self,
        pts: torch.Tensor,
        viewdirs: torch.Tensor,
        features: torch.Tensor,
        frame_time: torch.Tensor,
    ) -> torch.Tensor:
        """
        MLP forward.
        """
        # Collect input data
        indata = [features]
        if self.use_t:
            indata += [frame_time]
            if self.t_pe > 0:
                indata += [positional_encoding(frame_time, self.t_pe)]
        if self.use_fea:
            if self.fea_pe > 0:
                indata += [positional_encoding(features, self.fea_pe)]
        if self.use_pos:
            indata += [pts]
            if self.pos_pe > 0:
                indata += [positional_encoding(pts, self.pos_pe)]
        if self.use_view:
            indata += [viewdirs]
            if self.view_pe > 0:
                indata += [positional_encoding(viewdirs, self.view_pe)]
        mlp_in = torch.cat(indata, dim=-1)

        obj = self.mlp(mlp_in)



        return obj