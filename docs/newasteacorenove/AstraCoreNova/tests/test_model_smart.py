import torch

from astracorenova.model_smart import SMART_MINI_CONFIG, AstraCoreNovaSmartMini


def test_smart_mini_exact_parameter_count():
    model = AstraCoreNovaSmartMini(device=torch.device("meta"))
    assert model.parameter_count() == 13_767_552
    assert 10_000_000 <= model.parameter_count() < 15_000_000


def test_smart_mini_forward_and_gradient():
    torch.manual_seed(2027)
    model = AstraCoreNovaSmartMini()
    ids = torch.randint(4, 8192, (2, 16))
    logits, loss = model(ids[:, :-1], ids[:, 1:])
    assert logits.shape == (2, 15, 8192)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.token_embedding.weight.grad is not None


def test_smart_mini_config():
    assert SMART_MINI_CONFIG["vocab_size"] == 8192
    assert SMART_MINI_CONFIG["blocks"] == 6
    assert SMART_MINI_CONFIG["dim"] == 384
    assert SMART_MINI_CONFIG["heads"] == 6
    assert SMART_MINI_CONFIG["ff_dim"] == 1024
    assert SMART_MINI_CONFIG["max_positions"] == 512
