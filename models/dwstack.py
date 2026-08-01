# durian-quant -- Copyright (C) 2026 Lin Ding Shan
# Licensed under the GNU Affero General Public License v3.0 or later.
# See LICENSE and NOTICE in the repository root.

import torch.nn as nn

class DWBlock(nn.Module):
    def __init__(self, c1, c2, shortcut=True, e=1.0):
        super().__init__()
        self.use_skip = shortcut and (c1 == c2)
        self.dw = nn.Sequential(nn.Conv2d(c1, c1, 3, 1, 1, groups=c1, bias=False), nn.BatchNorm2d(c1), nn.SiLU())
        self.pw = nn.Sequential(nn.Conv2d(c1, c2, 1, bias=False), nn.BatchNorm2d(c2), nn.SiLU())
    def forward(self, x):
        out = self.pw(self.dw(x))
        return out + x if self.use_skip else out

class DWStack(nn.Module):
    def __init__(self, c1, c2, n=2, shortcut=True, e=1.0):
        super().__init__()
        self.align = nn.Sequential(nn.Conv2d(c1, c2, 1, bias=False), nn.BatchNorm2d(c2), nn.SiLU()) if c1 != c2 else nn.Identity()
        self.blocks = nn.Sequential(*[DWBlock(c2, c2, shortcut=shortcut) for _ in range(n)])
    def forward(self, x):
        return self.blocks(self.align(x))
