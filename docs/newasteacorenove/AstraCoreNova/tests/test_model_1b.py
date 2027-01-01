import torch

from astracorenova.model_1b import ASTRA1B_CONFIG, AstraCoreNova1B


def test_exact_1b_parameter_count():
    model = AstraCoreNova1B(device=torch.device("meta"))
    assert model.parameter_count() == 1_041_852_416
    assert model.parameter_count() >= 1_000_000_000


def test_1b_configuration():
    assert ASTRA1B_CONFIG["vocab_size"] == 32768
    assert ASTRA1B_CONFIG["blocks"] == 22
    assert ASTRA1B_CONFIG["dim"] == 2048
    assert ASTRA1B_CONFIG["query_heads"] == 16
    assert ASTRA1B_CONFIG["kv_heads"] == 4
    assert ASTRA1B_CONFIG["head_dim"] == 128
    assert ASTRA1B_CONFIG["ff_dim"] == 5504
    assert ASTRA1B_CONFIG["max_positions"] == 2048
