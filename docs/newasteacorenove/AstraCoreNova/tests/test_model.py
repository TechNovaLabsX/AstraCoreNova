import torch

from astracorenova.model import AstraCoreNovaMini


def test_exact_parameter_count_exceeds_million():
    model = AstraCoreNovaMini()
    assert model.parameter_count() > 1_000_000
    assert model.config == {
        "vocab_size": 4096,
        "dim": 128,
        "heads": 4,
        "ff_dim": 512,
        "blocks": 4,
        "max_positions": 512,
    }


def test_forward_loss_and_gradient():
    torch.manual_seed(2027)
    model = AstraCoreNovaMini()
    ids = torch.randint(4, 4096, (2, 16))
    logits, loss = model(ids[:, :-1], ids[:, 1:])
    assert logits.shape == (2, 15, 4096)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.token_embedding.weight.grad is not None


def test_causal_attention_masks_future_positions():
    torch.manual_seed(2027)
    model = AstraCoreNovaMini()
    ids = torch.randint(4, 4096, (1, 8))
    logits_first, _ = model(ids[:, :1])
    logits_full, _ = model(ids)
    torch.testing.assert_close(logits_full[:, :1, :], logits_first[:, :1, :], rtol=1e-4, atol=1e-4)
