import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScaleTemporalStem(nn.Module):
   
    def __init__(self, in_channels: int = 1, d_model: int = 128,
                 scales: tuple = (3, 5, 7, 9, 11), dropout: float = 0.1):
        super().__init__()
        n_scales = len(scales)
        base_ch = d_model // n_scales
        ch_per_scale = [base_ch] * (n_scales - 1) + [d_model - base_ch * (n_scales - 1)]

        self.branches = nn.ModuleList()
        for k, ch in zip(scales, ch_per_scale):
            branch = nn.Sequential(
                # Depthwise: independent conv per group, no channel mixing
                nn.Conv1d(in_channels, ch, kernel_size=k, padding=k // 2,
                          groups=in_channels, bias=False),
                nn.BatchNorm1d(ch),
                nn.GELU(),
                # Pointwise: 1x1 cross-group fusion
                nn.Conv1d(ch, ch, kernel_size=1, bias=False),
                nn.BatchNorm1d(ch),
                nn.GELU(),
            )
            self.branches.append(branch)

        # Channel fusion: already concatenated, but a 1x1 conv adds cross-channel interaction
        self.fusion = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=1, bias=False),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Residual shortcut: project the raw single-channel signal into d_model space
        self.shortcut_proj = nn.Conv1d(in_channels, d_model, kernel_size=1, bias=False)

        # Output layer normalization
        self.out_norm = nn.LayerNorm(d_model)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Light input normalization: remove the DC offset only, keep PPG amplitude
        # x: (B, L, 1)
        x = x - x.mean(dim=1, keepdim=True)

        # x: (B, L, 1) → (B, 1, L) for Conv1d
        x = x.transpose(1, 2)

        # Multi-scale parallel extraction
        branch_outs = []
        for branch in self.branches:
            branch_outs.append(branch(x))  # each: (B, ch_i, L)

        # Concat along channels → (B, d_model, L)
        fused = torch.cat(branch_outs, dim=1)

        # 1x1 fusion → (B, d_model, L)
        fused = self.fusion(fused)

        # Residual shortcut: 1x1 Conv projects the raw signal into d_model space
        shortcut = self.shortcut_proj(x)
        out = fused + shortcut

        # Back to (B, L, d_model)
        return self.out_norm(out.transpose(1, 2))
