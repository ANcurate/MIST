"""MIST and component/design ablations."""
from __future__ import annotations
import math
import torch
from torch import nn, Tensor
from torch.nn import functional as torch_f
from einops.layers.torch import Rearrange
from dpeeg.models.MSVTNet import PositionalEncoding, Transformer, ClsHead


class NestedTemporalDecomposition(nn.Module):
    """One master filter cropped into aligned cumulative or incremental scales."""

    def __init__(self, filters: int = 9, crop_sizes: tuple[int, ...] = (15, 31, 63, 125)) -> None:
        super().__init__()
        if tuple(sorted(crop_sizes)) != crop_sizes or any(size % 2 == 0 for size in crop_sizes):
            raise ValueError("crop_sizes must be increasing odd integers")
        self.filters = filters
        self.crop_sizes = crop_sizes
        self.master_weight = nn.Parameter(torch.empty(filters, 1, 1, crop_sizes[-1]))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.master_weight, a=math.sqrt(5))

    def cropped_weight(self, size: int) -> Tensor:
        if size not in self.crop_sizes:
            raise ValueError(f"Unsupported crop size: {size}")
        start = (self.crop_sizes[-1] - size) // 2
        return self.master_weight[..., start : start + size]

    def cumulative(self, x: Tensor) -> list[Tensor]:
        return [
            torch_f.conv2d(x, self.cropped_weight(size), padding=(0, size // 2))
            for size in self.crop_sizes
        ]

    def forward(self, x: Tensor, telescoping: bool = True) -> list[Tensor]:
        cumulative = self.cumulative(x)
        if not telescoping:
            return cumulative
        return [cumulative[0]] + [
            cumulative[index] - cumulative[index - 1]
            for index in range(1, len(cumulative))
        ]

    @property
    def temporal_parameter_count(self) -> int:
        return self.master_weight.numel()


class IndependentTemporalDecomposition(nn.Module):
    """Four independent MSVTNet-style temporal convolutions for the w/o SMDC configuration."""

    def __init__(self, filters: int = 9, kernel_sizes: tuple[int, ...] = (15, 31, 63, 125)) -> None:
        super().__init__()
        if any(size % 2 == 0 for size in kernel_sizes):
            raise ValueError("kernel_sizes must be odd")
        self.kernel_sizes = kernel_sizes
        self.convolutions = nn.ModuleList(
            nn.Conv2d(
                1,
                filters,
                (1, size),
                padding=(0, size // 2),
                bias=False,
            )
            for size in kernel_sizes
        )

    def forward(self, x: Tensor, telescoping: bool = False) -> list[Tensor]:
        # ``telescoping`` is accepted only to share the front-end interface;
        # independent responses are never differenced.
        return [convolution(x) for convolution in self.convolutions]

    @property
    def temporal_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


class TSConvTail(nn.Sequential):
    """Everything after the first temporal convolution in an MSVTNet branch."""

    def __init__(self, n_ch: int, filters: int, c2: int, depth: int, p1: int, p2: int, dropout: float):
        super().__init__(
            nn.BatchNorm2d(filters),
            nn.Conv2d(filters, filters * depth, (n_ch, 1), groups=filters, bias=False),
            nn.BatchNorm2d(filters * depth),
            nn.ELU(),
            nn.AvgPool2d((1, p1)),
            nn.Dropout(dropout),
            nn.Conv2d(
                filters * depth,
                filters * depth,
                (1, c2),
                padding=(0, c2 // 2),
                groups=filters * depth,
                bias=False,
            ),
            nn.BatchNorm2d(filters * depth),
            nn.ELU(),
            nn.AvgPool2d((1, p2)),
            nn.Dropout(dropout),
            Rearrange("b d 1 t -> b t d"),
        )


class SpectralPriorModulation(nn.Module):
    """Route four temporal scales through MI-relevant frequency bands.

    The short-to-long temporal increments are paired with high-to-low motor
    bands.  A small broadband floor preserves transient/boundary information
    and prevents the fixed prior from becoming an irreversible hard filter.
    """

    bands_hz = ((20.0, 30.0), (13.0, 20.0), (8.0, 13.0), (4.0, 8.0))

    def __init__(
        self,
        n_time: int,
        sampling_rate: float = 250.0,
        transition_hz: float = 1.0,
        broadband_floor: float = 0.15,
        bands_hz: tuple[tuple[float, float], ...] | None = None,
    ) -> None:
        super().__init__()
        if bands_hz is not None:
            if len(bands_hz) != 4 or any(not 0 <= low < high <= sampling_rate / 2 for low, high in bands_hz):
                raise ValueError("Expected four valid frequency bands below Nyquist")
            self.bands_hz = tuple(tuple(pair) for pair in bands_hz)
        self.sampling_rate = float(sampling_rate)
        self.transition_hz = float(transition_hz)
        self.broadband_floor = float(broadband_floor)
        frequencies = torch.fft.rfftfreq(n_time, d=1.0 / sampling_rate)
        masks = []
        for low, high in self.bands_hz:
            lower = torch.sigmoid((frequencies - low) / transition_hz)
            upper = torch.sigmoid((high - frequencies) / transition_hz)
            masks.append(broadband_floor + lower * upper)
        self.register_buffer("masks", torch.stack(masks), persistent=True)

    def routing_metadata(self) -> dict[str, object]:
        return {
            "bands_hz": [list(pair) for pair in self.bands_hz],
            "sampling_rate": self.sampling_rate,
            "transition_hz": self.transition_hz,
            "broadband_floor": self.broadband_floor,
        }

    def forward(self, responses: list[Tensor]) -> list[Tensor]:
        if len(responses) != len(self.bands_hz):
            raise ValueError("Expected four telescoping temporal responses")
        filtered = []
        for index, response in enumerate(responses):
            spectrum = torch.fft.rfft(response, dim=-1)
            mask = self.masks[index].to(dtype=spectrum.real.dtype)
            filtered.append(
                torch.fft.irfft(spectrum * mask, n=response.shape[-1], dim=-1)
            )
        return filtered

DESIGNS = {
    2: ((31,63), ((13.,30.),(4.,13.))),
    3: ((31,63,125), ((13.,30.),(8.,13.),(4.,8.))),
    4: ((15,31,63,125), ((20.,30.),(13.,20.),(8.,13.),(4.,8.))),
    5: ((7,15,31,63,125), ((25.,30.),(20.,25.),(13.,20.),(8.,13.),(4.,8.))),
}
VARIANTS = ('MIST','wo_smdc','wo_spm','noaug','cumulative','independent_diff','reverse_spm','K2','K3','K5')

class BranchSpectralPriorModulation(SpectralPriorModulation):
    def __init__(self,n_time,bands):
        self.bands_hz=tuple(bands)
        super().__init__(n_time)

class IndependentDifferencedTemporal(IndependentTemporalDecomposition):
    def __init__(self,filters=9,crop_sizes=(15,31,63,125)):
        super().__init__(filters,crop_sizes)
        self.crop_sizes=crop_sizes
    def forward(self,x,telescoping=True):
        values=[conv(x) for conv in self.convolutions]
        return [values[0]]+[values[i]-values[i-1] for i in range(1,len(values))] if telescoping else values

class MIST(nn.Module):
    """Input (batch,1,channels,1000); return global and branch log-probabilities."""
    def __init__(self,n_ch=22,n_time=1000,classes=4,variant='MIST',
                 filters=9,c2=15,depth=2,p1=8,p2=7,conv_dropout=.3,
                 ff_ratio=1,transformer_dropout=.5,layers=2):
        super().__init__()
        if variant not in VARIANTS: raise ValueError(variant)
        self.variant=variant;self.n_ch=n_ch;self.n_time=n_time
        count=int(variant[1:]) if variant in ('K2','K3','K5') else 4
        self.crop_sizes=DESIGNS[count][0]
        self.temporal=(IndependentTemporalDecomposition(filters,self.crop_sizes) if variant=='wo_smdc'
                       else NestedTemporalDecomposition(filters,self.crop_sizes))
        self.frequency_split=None if variant=='wo_spm' else SpectralPriorModulation(n_time)
        self.tails=nn.ModuleList(TSConvTail(n_ch,filters,c2,depth,p1,p2,conv_dropout) for _ in self.crop_sizes)
        seq_len=(n_time//p1)//p2;dim=filters*depth
        self.branch_heads=nn.ModuleList(ClsHead(seq_len*dim,classes) for _ in self.crop_sizes)
        self.transformer=Transformer(seq_len,dim*count,2*count,ff_ratio,transformer_dropout,layers)
        self.last_head=ClsHead(dim*count,classes)
        # Projection heads preserve checkpoint parameter names.
        self.contrastive_heads=nn.ModuleList(nn.Sequential(nn.Flatten(),nn.Linear(seq_len*dim,256)) for _ in self.crop_sizes)
        # Replace variant modules after common layers to preserve initialization order.
        if count!=4: self.frequency_split=BranchSpectralPriorModulation(n_time,DESIGNS[count][1])
        if variant=='reverse_spm': self.frequency_split=SpectralPriorModulation(n_time,bands_hz=tuple(reversed(SpectralPriorModulation.bands_hz)))
        if variant=='independent_diff': self.temporal=IndependentDifferencedTemporal(filters,self.crop_sizes)
    def branch_features(self,x):
        responses=self.temporal(x,telescoping=self.variant not in ('wo_smdc','cumulative'))
        if self.frequency_split is not None: responses=self.frequency_split(responses)
        return [tail(response) for tail,response in zip(self.tails,responses)]
    def forward(self,x):
        features=self.branch_features(x)
        return self.last_head(self.transformer(torch.cat(features,dim=2))),[head(v) for head,v in zip(self.branch_heads,features)]

class MISTLoss(nn.Module):
    """0.6 global NLL + 0.4 sum of branch NLLs (not their mean)."""
    def __init__(self, lamd=.6):
        super().__init__()
        self.lamd = lamd

    def forward(self, output, target):
        final, branches = output[:2]
        return self.lamd * torch_f.nll_loss(final, target) + (1. - self.lamd) * sum(
            torch_f.nll_loss(branch, target) for branch in branches)
