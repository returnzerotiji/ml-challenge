"""S1 (pretrained e012 backbone) and S2 (class-balanced pseudo-labels) pieces on synthetic data."""
import numpy as np
import torch

from research.modelling.r2_s2_pseudo import class_balanced
from src.models.r2_seqnet import make_model
from src.models.r2_shift import _backbone, pretrained_model_fn


def test_class_balanced_threshold_cap_and_order():
    Q = np.array([[.9, .1, 0], [.7, .3, 0], [.8, .2, 0], [.5, .5, 0], [.2, .7, .1], [.1, .2, .7], [.3, .3, .4]])
    idx, lab = class_balanced(Q, tau=0.6, cap=2)
    assert idx.tolist() == [0, 2, 4, 5]           # class 0: 0.9, 0.8 (0.7 dropped by the cap); class 1: row 4; class 2: row 5
    assert lab.tolist() == [0, 0, 1, 2]
    idx, _ = class_balanced(Q, tau=0.95, cap=10)
    assert len(idx) == 0


def test_backbone_is_the_e012_forward_before_pooling():
    torch.manual_seed(0)
    net = make_model(6, 4, 3, width=16).eval()
    x, s = torch.randn(3, 64, 6), torch.randn(3, 4)
    m = (torch.arange(64)[None, :] < torch.tensor([[64], [40], [17]])).float()
    with torch.no_grad():
        h, mm = _backbone(net, x, m)
        mean = h.sum(2) / mm.sum(2).clamp(min=1)
        mx = h.masked_fill(mm == 0, -1e4).max(2).values
        out = net.head(torch.cat([mean, mx, net.stat(s)], 1))
        assert torch.equal(out, net(x, m, s))


def test_pretrained_init_loads_backbone_and_keeps_e012_head_init(tmp_path):
    torch.manual_seed(1)
    donor = make_model(6, 4, 3)
    state = {k: v.clone() for k, v in donor.state_dict().items() if k.startswith(("inp.", "blocks."))}
    ckpt = tmp_path / "b.pt"
    torch.save({"backbone": state}, ckpt)
    torch.manual_seed(5)
    net = pretrained_model_fn(ckpt)(6, 4, 3)
    torch.manual_seed(5)
    ref = make_model(6, 4, 3)
    for k, v in net.state_dict().items():
        if k.startswith(("inp.", "blocks.")):
            assert torch.equal(v, state[k]), k
        else:                                        # head / static MLP: same random init as plain e012
            assert torch.equal(v, ref.state_dict()[k]), k


def test_seqnet2_backbones_match_the_forward_pass():
    """r2_shift2.backbone reproduces msres / tcnattn up to pooling (so pretrained weights are the ones the head uses)."""
    from src.models.r2_seqnet2 import msres, tcnattn
    from src.models.r2_shift2 import backbone
    for name, make in (("msres", msres), ("tcnattn", tcnattn)):
        torch.manual_seed(0)
        net = make(6, 4, 3).eval()
        x, s = torch.randn(2, 64, 6), torch.randn(2, 4)
        m = (torch.arange(64)[None, :] < torch.tensor([[64], [23]])).float()
        with torch.no_grad():
            h, mm = backbone(net, x, m, name)
            mean = h.sum(2) / mm.sum(2).clamp(min=1)
            mx = h.masked_fill(mm == 0, -1e4).max(2).values
            assert torch.allclose(net.head(torch.cat([mean, mx, net.stat(s)], 1)), net(x, m, s), atol=1e-6), name
