import torch

from drift_eval.models.transformer import EnergyTransformer


def test_transformer_output_shape():
    model = EnergyTransformer(n_features=35, d_model=64, nhead=4, num_encoder_layers=2, output_horizon=24)
    x = torch.randn(2, 168, 35)
    out = model(x)
    assert out.shape == (2, 24)


def test_transformer_no_nan_in_output():
    model = EnergyTransformer(n_features=35)
    x = torch.randn(4, 168, 35)
    out = model(x)
    assert not torch.isnan(out).any()


def test_transformer_parameter_count():
    model = EnergyTransformer(n_features=35)
    params = model.count_parameters()
    assert params > 0
    assert params < 1_000_000  # well under 1M for d_model=64


def test_transformer_model_name():
    model = EnergyTransformer(n_features=10)
    assert model.model_name == "EnergyTransformer"


def test_transformer_single_batch():
    model = EnergyTransformer(n_features=10, d_model=32, nhead=4, output_horizon=24)
    x = torch.randn(1, 168, 10)
    out = model(x)
    assert out.shape == (1, 24)
