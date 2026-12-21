"""DDF-Net for iris segmentation. The forward pass returns two-class pixel logits."""

import math

import dgl
import dgl.function as fn
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


class WeightedMeanSAGE(nn.Module):
    """Combine the node itself with the weighted mean of its incoming neighbors."""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.fc_self = nn.Linear(in_dim, out_dim)
        self.fc_neigh = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, graph, x):
        with graph.local_scope():
            graph.ndata["x"] = x
            graph.edata["weight"] = graph.edata["w"].float().reshape(-1, 1)
            graph.update_all(fn.u_mul_e("x", "weight", "m"), fn.sum("m", "total"))
            graph.update_all(fn.copy_e("weight", "m"), fn.sum("m", "mass"))
            mean = graph.ndata["total"] / graph.ndata["mass"].clamp_min(1e-6)
            return self.fc_self(x) + self.fc_neigh(mean)


class GraphEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        dims = (3, 128, 128, 256)
        self.layers = nn.ModuleList(WeightedMeanSAGE(a, b) for a, b in zip(dims, dims[1:]))
        self.norms = nn.ModuleList(nn.LayerNorm(d) for d in dims[1:])

    def forward(self, graph):
        x = graph.ndata["feat"].float()
        for layer, norm in zip(self.layers, self.norms):
            x = F.relu(norm(layer(graph, x)))
        with graph.local_scope():
            graph.ndata["h"] = x
            pooled = dgl.mean_nodes(graph, "h")
        return x, F.layer_norm(pooled, (x.size(-1),))


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_ch),
            nn.ReLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_ch),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class Downsample(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.mix = nn.Conv2d(4 * in_ch, out_ch, 1, bias=False)
        self.norm = nn.GroupNorm(8, out_ch)

    def forward(self, x):
        return F.relu(self.norm(self.mix(F.pixel_unshuffle(x, 2))))


class Upsample(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv_pre = nn.Conv2d(in_ch, out_ch * 4, 3, padding=1, bias=False)
        self.norm = nn.GroupNorm(8, out_ch)
        self.conv_out = DoubleConv(skip_ch + out_ch, out_ch)

    def forward(self, x, skip):
        x = F.relu(self.norm(F.pixel_shuffle(self.conv_pre(x), 2)))
        return self.conv_out(torch.cat((skip, x), dim=1))


def pixel_priors(logits, grid):
    """Sample uncertainty and normalized Sobel magnitude at graph nodes."""
    p = logits.float().softmax(dim=1)[:, 1:2]
    uncertainty = (4 * p * (1 - p)).clamp(0, 1)
    ky = p.new_tensor([[1, 2, 1], [0, 0, 0], [-1, -2, -1]]).view(1, 1, 3, 3)
    gx = F.conv2d(p, ky.transpose(2, 3), padding=1)
    gy = F.conv2d(p, ky, padding=1)
    boundary = torch.sqrt(gx * gx + gy * gy)
    boundary = boundary / (boundary.amax(dim=(2, 3), keepdim=True) + 1e-6)
    maps = torch.cat((uncertainty, boundary), dim=1)
    prior = F.grid_sample(maps, grid, align_corners=True)
    return prior.squeeze(-1).transpose(1, 2)


def score_mlp(in_dim):
    return nn.Sequential(
        nn.LayerNorm(in_dim), nn.Linear(in_dim, 128), nn.GELU(),
        nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1),
    )


class NodeSelector(nn.Module):
    """Rank nodes by graph semantics, image context and the two pixel priors."""

    def __init__(self, k):
        super().__init__()
        self.k = k
        self.score_node = score_mlp(256)
        self.score_ctx = score_mlp(256 + 128)
        self.score_prior = nn.Sequential(
            nn.LayerNorm(2), nn.Linear(2, 32), nn.GELU(), nn.Linear(32, 1)
        )
        self.alpha_ctx = nn.Parameter(torch.zeros(()))
        self.alpha_prior = nn.Parameter(torch.zeros(()))

    def forward(self, nodes, valid, pixels, prior):
        context = F.adaptive_avg_pool2d(pixels, 1).flatten(1)
        context = context[:, None, :].expand(-1, nodes.size(1), -1)
        scores = self.score_node(nodes).squeeze(-1)
        scores = scores + F.softplus(self.alpha_ctx) * self.score_ctx(
            torch.cat((nodes, context), dim=-1)
        ).squeeze(-1)
        scores = scores + F.softplus(self.alpha_prior) * self.score_prior(prior).squeeze(-1)
        scores = scores.float().masked_fill(~valid, -1e9)
        indices = scores.topk(min(self.k, nodes.size(1)), dim=1).indices
        batch = torch.arange(nodes.size(0), device=nodes.device)[:, None]
        return nodes[batch, indices], valid[batch, indices]


class LocalFusion(nn.Module):
    """Four-head pixel-to-node cross-attention with a channel-wise residual gate."""

    def __init__(self):
        super().__init__()
        self.to_q = nn.Conv2d(128, 64, 1, bias=False)
        self.to_k = nn.Linear(256, 64, bias=False)
        self.to_v = nn.Linear(256, 64, bias=False)
        self.proj = nn.Conv2d(64, 128, 1, bias=False)
        self.gate = nn.Parameter(torch.zeros(1, 128, 1, 1))
        self.norm = nn.GroupNorm(8, 128)

    def forward(self, pixels, nodes, valid):
        b, _, h, w = pixels.shape
        q = self.to_q(pixels).view(b, 4, 16, h * w).transpose(2, 3).float()
        k = self.to_k(nodes).view(b, -1, 4, 16).transpose(1, 2).float()
        v = self.to_v(nodes).view(b, -1, 4, 16).transpose(1, 2).float()
        logits = torch.matmul(q, k.transpose(2, 3)) / (0.7 * math.sqrt(16))
        mask = valid[:, None, None, :]
        weights = logits.float().masked_fill(~mask, -1e9).softmax(dim=-1) * mask.float()
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        out = torch.matmul(weights, v).transpose(2, 3).contiguous().view(b, 64, h, w)
        out = self.proj(out) * torch.sigmoid(self.gate)
        return self.norm(pixels + out.to(pixels.dtype))


class GlobalAdaptation(nn.Module):
    """Modulate each pixel channel using the global graph descriptor."""

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(256, 2 * 128)

    def forward(self, pixels, descriptor):
        gamma, beta = self.fc(descriptor).chunk(2, dim=1)
        return pixels * (1 + gamma[:, :, None, None]) + beta[:, :, None, None]


class DDFNet(nn.Module):
    """U+B inference network for grayscale or RGB images padded to multiples of 16."""

    def __init__(self, in_channels=3):
        super().__init__()
        self.gnn = GraphEncoder()
        self.inc = DoubleConv(in_channels, 32)
        self.down1, self.conv1 = Downsample(32, 64), DoubleConv(64, 64)
        self.down2, self.conv2 = Downsample(64, 128), DoubleConv(128, 128)
        self.down3, self.conv3 = Downsample(128, 128), DoubleConv(128, 128)
        self.down4, self.conv4 = Downsample(128, 128), DoubleConv(128, 128)
        self.pixel_logits4 = nn.Conv2d(128, 2, 1)
        self.pixel_logits5 = nn.Conv2d(128, 2, 1)
        self.reducer4, self.reducer5 = NodeSelector(92), NodeSelector(196)
        self.ca4, self.ca5 = LocalFusion(), LocalFusion()
        self.film4, self.film5 = GlobalAdaptation(), GlobalAdaptation()
        self.bottleneck = DoubleConv(128, 256)
        self.up1 = Upsample(256, 128, 128)
        self.up2 = Upsample(128, 128, 64)
        self.up3 = Upsample(64, 64, 32)
        self.up4 = Upsample(32, 32, 32)
        self.outc = nn.Conv2d(32, 2, 1)

    def forward(self, graph, image):
        """Take a batched DGL graph and BCHW image tensor. Return [B, 2, H, W]."""
        counts = graph.batch_num_nodes()
        sizes = counts.tolist()
        with torch.autocast(device_type=image.device.type, enabled=False):
            hidden, descriptor = self.gnn(graph)
            nodes = pad_sequence(hidden.split(sizes), batch_first=True)
        valid = torch.arange(nodes.size(1), device=image.device)[None, :] < counts[:, None]
        # SGC stores (row, column). grid_sample expects (x, y) in [-1, 1].
        positions = graph.ndata["pos"].float()
        coords = pad_sequence(positions.split(sizes), batch_first=True)
        grid = (coords.flip(-1).clamp(0, 1) * 2 - 1).unsqueeze(2)

        x1 = self.inc(image)
        x2 = self.conv1(self.down1(x1))
        x3 = self.conv2(self.down2(x2))
        x4 = self.conv3(self.down3(x3))
        prior4 = pixel_priors(self.pixel_logits4(x4), grid)
        n4, m4 = self.reducer4(nodes, valid, x4, prior4)
        x4 = self.film4(self.ca4(x4, n4, m4), descriptor)

        x5 = self.conv4(self.down4(x4))
        prior5 = pixel_priors(self.pixel_logits5(x5), grid)
        n5, m5 = self.reducer5(nodes, valid, x5, prior5)
        x5 = self.film5(self.ca5(x5, n5, m5), descriptor)

        x = self.up1(self.bottleneck(x5), x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        return self.outc(self.up4(x, x1))
