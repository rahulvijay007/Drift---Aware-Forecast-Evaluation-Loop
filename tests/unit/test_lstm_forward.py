import torch

from drift_eval.models.lstm import EnergyLSTM


def test_lstm_output_shape():
    model = EnergyLSTM(n_features=35, hidden_size=128, num_layers=2, output_horizon=24)
    x = torch.randn(2, 168, 35)
    out = model(x)
    assert out.shape == (2, 24)


def test_lstm_no_nan_in_output():
    model = EnergyLSTM(n_features=35)
    x = torch.randn(4, 168, 35)
    out = model(x)
    assert not torch.isnan(out).any()


def test_lstm_parameter_count():
    model = EnergyLSTM(n_features=35)
    params = model.count_parameters()
    assert params > 0
    assert params < 5_000_000  # well under 5M for hidden=128


def test_lstm_model_name():
    model = EnergyLSTM(n_features=10)
    assert model.model_name == "EnergyLSTM"


def test_lstm_single_batch():
    model = EnergyLSTM(n_features=10, hidden_size=64, output_horizon=24)
    x = torch.randn(1, 168, 10)
    out = model(x)
    assert out.shape == (1, 24)
