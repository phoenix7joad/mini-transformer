import math

import pytest
import torch
import torch.nn.functional as F

from minitransformer.data import CharData, batch, windows
from minitransformer.model import (
    Config, MultiHeadAttention, TinyDecoder, attention, causal_mask, positional_encoding,
)
from minitransformer.train import learning_rate


def small(**kw):
    torch.manual_seed(0)
    return TinyDecoder(Config(vocab_size=11, context=16, d_model=32, heads=4, layers=2, d_ff=64, dropout=0.0, **kw))


def test_attention_matches_hand_calculation():
    q = torch.tensor([[1.0, 0, 1]])
    k = torch.tensor([[1.0, 0, 0], [0, 1, 0], [1, 0, 1]])
    v = torch.tensor([[10.0, 0], [0, 10], [10, 10]])
    out, w = attention(q, k, v)
    e = [math.exp(s / math.sqrt(3)) for s in (1, 0, 2)]  # dot products 1, 0 and 2
    expected = [x / sum(e) for x in e]
    assert w[0].tolist() == pytest.approx(expected, abs=1e-5)
    assert out[0].tolist() == pytest.approx(
        [10 * (expected[0] + expected[2]), 10 * (expected[1] + expected[2])], abs=1e-4)


def test_attention_matches_pytorch():
    torch.manual_seed(1)
    q, k, v = torch.randn(3, 2, 4, 7, 8).unbind(0)
    ours, _ = attention(q, k, v, causal_mask(7))
    assert torch.allclose(ours, F.scaled_dot_product_attention(q, k, v, is_causal=True), atol=1e-5)


def test_multi_head_matches_pytorch():
    torch.manual_seed(2)
    ours = MultiHeadAttention(32, 4)
    ref = torch.nn.MultiheadAttention(32, 4, bias=False, batch_first=True)
    with torch.no_grad():
        ref.in_proj_weight.copy_(torch.cat([ours.w_q.weight, ours.w_k.weight, ours.w_v.weight]))
        ref.out_proj.weight.copy_(ours.w_o.weight)
    x = torch.randn(2, 9, 32)
    a, wa = ours(x, causal_mask(9))
    # PyTorch's mask uses True for positions that are blocked, the opposite of ours.
    b, wb = ref(x, x, x, attn_mask=~causal_mask(9), average_attn_weights=False)
    assert torch.allclose(a, b, atol=1e-5)
    assert torch.allclose(wa, wb, atol=1e-5)


def test_heads_must_divide_d_model():
    with pytest.raises(ValueError):
        MultiHeadAttention(30, 4)


def test_positional_encoding_values():
    pe = positional_encoding(50, 16)
    for pos, i in [(0, 0), (3, 0), (7, 2), (49, 7)]:
        angle = pos / 10000 ** (2 * i / 16)
        assert pe[pos, 2 * i].item() == pytest.approx(math.sin(angle), abs=1e-5)
        assert pe[pos, 2 * i + 1].item() == pytest.approx(math.cos(angle), abs=1e-5)


def test_weights_are_causal_and_sum_to_one():
    _, weights = small()(torch.randint(11, (2, 10)), return_weights=True)
    for w in weights:
        assert w.shape == (2, 4, 10, 10)
        assert torch.allclose(w.sum(-1), torch.ones(2, 4, 10), atol=1e-5)
        assert (w.triu(1) == 0).all()


def test_later_tokens_do_not_change_earlier_predictions():
    model = small().eval()
    a = torch.randint(11, (1, 12))
    b = a.clone()
    b[0, 8:] = (b[0, 8:] + 1) % 11
    la, lb = model(a), model(b)
    assert torch.allclose(la[0, :8], lb[0, :8], atol=1e-5)
    assert not torch.allclose(la[0, 8:], lb[0, 8:], atol=1e-3)


@pytest.mark.parametrize("positions", [True, False])
def test_order_of_earlier_tokens_in_one_layer(positions):
    """In a single layer without positions, swapping two earlier tokens cannot
    change the last prediction. With positions it does."""
    torch.manual_seed(0)
    model = TinyDecoder(Config(vocab_size=11, context=16, d_model=32, heads=4, layers=1,
                               d_ff=64, dropout=0.0, positions=positions)).eval()
    a, b = model(torch.tensor([[1, 2, 3]]))[0, -1], model(torch.tensor([[2, 1, 3]]))[0, -1]
    assert torch.allclose(a, b, atol=1e-5) == (not positions)


def test_context_limit():
    with pytest.raises(ValueError):
        small()(torch.zeros(1, 17, dtype=torch.long))


def test_model_can_memorise_one_batch():
    model = small()
    x = torch.randint(11, (4, 17))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(300):
        loss = F.cross_entropy(model(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    # The first token of each row predicts the second with nothing else to go on,
    # so the loss does not have to reach zero, but it falls far below log(11) = 2.40.
    assert loss.item() < 0.3


def test_generate_length_and_prompt():
    prompt = torch.tensor([[1, 2, 3]])
    out = small().generate(prompt, 20)  # goes past the context of 16
    assert out.shape == (1, 23)
    assert (out[:, :3] == prompt).all()


def test_data():
    d = CharData()
    s = "First Citizen:\n"
    assert d.decode(d.encode(s)) == s
    x, y = batch(d.train, 4, 32, torch.Generator().manual_seed(0))
    assert (x[:, 1:] == y[:, :-1]).all()
    x, y = windows(d.val, 32)
    assert (x[:, 1:] == y[:, :-1]).all() and (x[1:, 0] == y[:-1, -1]).all()


def test_learning_rate_peaks_at_warmup():
    lr = [learning_rate(s, 128, 400) for s in range(1, 1001)]
    assert lr.index(max(lr)) == 399
