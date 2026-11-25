import torch
from recmodels.sequential.gru4rec.gru4rec import Gru4rec

DEFAULT_PARAMS = {
    "loss": "bpr-max",
    "constrained_embedding": True,
    "embedding": 0,          
    "elu_param": 1,
    "logq": 0.0,
    "n_sample": 2048,
    "momentum": 0.3,
    "sample_alpha": 0.3,
    "bpreg": 1.0,
}


def build_gru(config, hyperparameter_tuning_df=None):
    """Construct an unfitted BPR model.

    Param precedence (later wins): DEFAULT_PARAMS < config["model_params"] < params
    (the tuner passes candidate hyperparameters through **params).
    """
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if "session_size" not in config:
        raise ValueError("config must include 'session_size'")

    model_params = {
        **DEFAULT_PARAMS,
        **config,
    }
    return Gru4rec(params_dict=model_params, dev=dev, **model_params)
