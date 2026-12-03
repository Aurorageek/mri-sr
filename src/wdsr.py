"""WDSR-B-inspired blocks for the same-grid SMORE residual network."""

from functools import partial

from torch import nn

from src.edsr import EDSR


class WideActivationBlock(nn.Module):
    def __init__(self, width, residual_scale, *, expansion, bottleneck):
        super().__init__()
        expanded = width * expansion
        self.body = nn.Sequential(
            nn.Conv2d(width, expanded, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(expanded, bottleneck, 1),
            nn.Conv2d(bottleneck, width, 3, padding=1),
        )
        self.residual_scale = residual_scale

    def forward(self, image):
        return image + self.residual_scale * self.body(image)


def build_wdsr(*, n_resblocks, n_feats, res_scale, n_channels, expansion, bottleneck):
    return EDSR(n_resblocks, n_feats, res_scale, n_channels,
                block_factory=partial(WideActivationBlock, expansion=expansion, bottleneck=bottleneck))
