"""Tab-1 sequence-model building blocks: exact dilated convolution by space-to-batch folding, spectral channels,
noise-robust / rare-class losses, DANN gradient reversal. CPU-only, small tensors."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.models import r2_seqnet2 as s2  # noqa: E402


def _dconv(net, d):
    return [b for b in net.blocks if b.c1.d == d][0].c1


@pytest.mark.parametrize("d", [1, 2, 4, 32])
def test_folded_conv_equals_dilated_conv_definition(d):
    # reference = the definition (explicit sum), not F.conv1d(dilation=d): torch 2.5.1's CPU float64 dilated conv is
    # wrong for batch > 1 with several channels, the folded form is exact.
    torch.manual_seed(0)
    net = s2.dtcn(4, 3, 5, spec_idx=[0, 1, 2], width=16).double()
    dc = _dconv(net, d)
    B, C, L = 3, 16, 64
    x = torch.randn(B, C, L, dtype=torch.float64)
    W, b = dc.conv.weight.data, dc.conv.bias.data
    xp = torch.nn.functional.pad(x, (d, d))
    ref = b[None, :, None] + sum(torch.einsum("oc,bct->bot", W[:, :, j], xp[:, :, j * d:j * d + L]) for j in range(3))
    assert (dc(x) - ref).abs().max().item() < 1e-12


def test_spectral_channels_shape_finite_and_masked():
    torch.manual_seed(0)
    net = s2.dtcn(6, 3, 5, spec_idx=[0, 1, 2], width=16)
    x = torch.randn(2, 512, 6)
    mask = torch.ones(2, 512)
    mask[1, 200:] = 0
    sp = net.spectral(x, mask)
    assert tuple(sp.shape) == (2, 12, 512)
    assert torch.isfinite(sp).all() and (sp[1, :, 200:] == 0).all()
    out = net(x, mask, torch.randn(2, 3))
    assert tuple(out.shape) == (2, 5) and torch.isfinite(out).all()


@pytest.mark.parametrize("kind", ["focal", "gce", "focal_ls", "cb"])
def test_losses_finite_with_gradients(kind):
    torch.manual_seed(0)
    y_tr = np.random.default_rng(0).integers(0, 18, 500)
    loss = s2.make_loss(kind, 18)(y_tr)
    logits = torch.randn(32, 18, requires_grad=True)
    val = loss(logits, torch.from_numpy(y_tr[:32]))
    val.backward()
    assert torch.isfinite(val) and torch.isfinite(logits.grad).all()


def test_gce_per_sample_loss_is_bounded():
    y_tr = np.random.default_rng(1).integers(0, 18, 500)
    loss = s2.make_loss("gce", 18)(y_tr)
    logits = torch.full((1, 18), -20.0)
    logits[0, 0] = 20.0                      # confidently wrong for target 5
    assert float(loss(logits, torch.tensor([5]))) <= float(loss.alpha[5] / loss.q) + 1e-6


def test_model_factory_maps_spectral_channels_by_name():
    kept = ["sog"] + [f"c{i}" for i in range(10)] + ["k_acc", "k_turn"]
    net = s2.model_factory("dtcn", kept)(len(kept), 4, 18)
    assert net.spec_idx == [0, 12, 11]
    assert s2.model_factory("strided", kept) is None


def test_dft_basis_spectral_matches_fft():
    # dtcn2 computes |rfft| with a fixed Hann-weighted DFT basis (cuBLAS) instead of cuFFT plans: same channels
    torch.manual_seed(0)
    a = s2.dtcn(6, 3, 5, spec_idx=[0, 1, 2], width=16, spec_impl="fft")
    b = s2.dtcn(6, 3, 5, spec_idx=[0, 1, 2], width=16, spec_impl="dft")
    x = torch.randn(3, 512, 6)
    mask = torch.ones(3, 512)
    mask[2, 100:] = 0
    assert (a.spectral(x, mask) - b.spectral(x, mask)).abs().max().item() < 1e-4
    assert s2.model_factory("dtcn2", ["sog", "k_turn", "k_acc"])(3, 3, 5).spec_idx == [0, 1, 2]


def test_trimmed_ce_drops_highest_losses_after_warmup():
    y_tr = np.random.default_rng(2).integers(0, 18, 128 * 4)          # 4 steps per epoch
    loss = s2.make_loss("trim", 18)(y_tr)
    assert loss.spe == 4 and loss.warm == 3
    torch.manual_seed(0)
    logits, t = torch.randn(100, 18), torch.from_numpy(y_tr[:100])
    per = torch.nn.functional.cross_entropy(logits, t, label_smoothing=0.1, reduction="none")
    for _ in range(12):                                               # warm-up: plain mean
        assert torch.isclose(loss(logits, t), per.mean())
    trimmed = loss(logits, t)                                         # step 13: drop the top 10%
    assert torch.isclose(trimmed, per.sort().values[:90].mean())
    logits.requires_grad_(True)
    loss(logits, t).backward()
    assert torch.isfinite(logits.grad).all() and (logits.grad.abs().sum(1) == 0).sum() == 10
