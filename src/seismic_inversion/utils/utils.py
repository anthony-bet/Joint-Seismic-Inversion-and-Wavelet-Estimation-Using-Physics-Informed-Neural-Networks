from seismic_inversion.models.inversion_model import InverseModel
from dataclasses import dataclass, field
import torch
from torch import fft
import os
import csv
import yaml
import csv
import shutil
import numpy as np
from typing import Union, Tuple



def save_checkpoint(
    epoch,
    model,
    config,        
    loss=None,
    prop_loss=None,
    seis_loss=None,
    w_loss=None,
    r2=None,
    corr=None,
    is_best=False
):

    ckpt_dir = os.path.join(config.exp, "checkpoints")

    os.makedirs(ckpt_dir, exist_ok=True)

    config_path = os.path.join(config.exp, "config.yaml")
    if not os.path.exists(config_path):
        with open(config_path, "w") as f:
            yaml.dump(config.config, f, sort_keys=False)

    loss_str = f"{loss:.4f}" if loss is not None else "NA"
    r2_str   = f"{r2:.4f}"   if r2   is not None else "NA"
    corr_str = f"{corr:.4f}" if corr is not None else "NA"

    filename = (
        f"epoch={epoch:04d}_loss={loss_str}_"
        f"r2={r2_str}_corr={corr_str}.ckpt"
    )
    ckpt_path = os.path.join(ckpt_dir, filename)

    state = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "val_loss": loss,
        "r2": r2,
        "corr": corr
    }

    # Save checkpoint
    torch.save(state, ckpt_path)

    if is_best:
        best_path = os.path.join(ckpt_dir, "best.ckpt")
        torch.save(state, best_path)


    csv_path = os.path.join(config.exp, "metrics.csv")
    write_header = not os.path.exists(csv_path)

    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)

        if write_header:
            writer.writerow(["epoch", "loss", "property_loss", "seismic_loss", "wavelet_loss", "r2", "corr"])

        writer.writerow([epoch, loss, prop_loss, seis_loss, w_loss,  r2, corr])

    print(
        f"[save_checkpoint] Epoch {epoch} saved | "
        f"loss={loss_str}, r2={r2_str}, corr={corr_str}, best={is_best}"
    )


def load_checkpoint(
    exp_path,
    ckpt="best",   # "best", int epoch, or filename
    device="cuda"
):
    """
    Load a checkpoint for inference / visualization / testing.

    Parameters
    ----------
    exp_name : str
        Name of the experiment (same as used in save_checkpoint).
        Checkpoints are expected in runs/{exp_name}/checkpoints.
    ckpt : str or int, default "best"
        - "best"  -> loads runs/{exp_name}/checkpoints/best.ckpt
        - int     -> loads checkpoint from that epoch
                     (searches by "epoch={epoch:03d}_" prefix)
        - str     -> treated as a filename relative to the
                     checkpoints directory, or an absolute path.
    device : str, default "cuda"
        Device to map the checkpoint to.

    Returns
    -------
    model : torch.nn.Module
        The model with loaded weights, moved to `device` and in eval() mode.
    info : dict
        Dictionary with:
            - "epoch"
            - "val_loss"
            - "r2"
            - "corr"
            - "config"
            - "ckpt_path"
    """
    ckpt_dir = os.path.join(exp_path, "checkpoints")
    print(ckpt_dir)

    # If ckpt is a numeric string (e.g. "50"), convert to int
    if isinstance(ckpt, str) and ckpt.isdigit():
        ckpt = int(ckpt)

    if isinstance(ckpt, str) and ckpt == "best":
        ckpt_path = os.path.join(ckpt_dir, "best.ckpt")
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"No best.ckpt found in {ckpt_dir}")
    elif isinstance(ckpt, int):
        prefixes = [
            f"epoch={ckpt:04d}_",
            f"epoch={ckpt:03d}_",
            f"epoch={ckpt}_",
            f"epoch={ckpt:04d}.",
            f"epoch={ckpt:03d}.",
            f"epoch={ckpt}."
        ]
        candidates = [
            f for f in os.listdir(ckpt_dir)
            if any(f.startswith(p) for p in prefixes) and f.endswith(".ckpt")
        ]
        if not candidates:
            candidates = [
                f for f in os.listdir(ckpt_dir)
                if f.endswith(".ckpt") and f"epoch={ckpt}" in f
            ]
        if not candidates:
            raise FileNotFoundError(
                f"No checkpoint for epoch {ckpt} found in {ckpt_dir}"
            )
        # if multiple, just pick the first sorted match
        ckpt_path = os.path.join(ckpt_dir, sorted(candidates)[0])
    else:
        # treat as filename or full path
        if os.path.isabs(ckpt):
            ckpt_path = ckpt
        else:
            ckpt_path = os.path.join(ckpt_dir, ckpt)

        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}")

    config_path = os.path.join(exp_path, "config.yaml")
    if os.path.exists(config_path):
        config = load_config(config_path)
    else:
        config = None

    
    checkpoint = torch.load(ckpt_path, map_location=device)

    model = InverseModel(config.model_in_channels,
                         config.model_type,
                         config.wavelet_spectrum_length)

    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    info = {
        "epoch": checkpoint.get("epoch", None),
        "val_loss": checkpoint.get("val_loss", None),
        "r2": checkpoint.get("r2", None),
        "corr": checkpoint.get("corr", None),
        "config": config,
        "ckpt_path": ckpt_path,
    }

    print(
        f"[load_checkpoint] Loaded {ckpt_path} | "
        f"epoch={info['epoch']} | val_loss={info['val_loss']} | val_corr={info['corr']} | val_r2={info['r2']}"
    )

    return model, info


def load_experiment_metrics(exp_name, device="cpu"):
    """
    Reads runs/{exp_name}/metrics.csv and returns:
    - data_tensor: torch.Tensor of shape (N, M) with numeric values
    - headers: list of column names
    """
    csv_path = os.path.join(exp_name, "metrics.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"metrics.csv not found for experiment: {exp_name}")

    rows = []
    with open(csv_path, "r") as f:
        reader = csv.reader(f)
        headers = next(reader)
        for row in reader:
            rows.append([float(x) if x != "NA" else float("nan") for x in row])

    data_tensor = torch.tensor(rows, dtype=torch.float32, device=device)
    return data_tensor, headers


def get_power_spectra(
    signal: Union[torch.Tensor, np.ndarray, list],
    dt: float,
    nfft: int = None
) -> Tuple[torch.Tensor, torch.Tensor]:

    """
    Calculates the power spectrum of a signal.
    Args:
        signal (Union[torch.Tensor, np.ndarray, list]): The input signal.
            If not a torch.Tensor, it will be converted.
        dt (float): The sampling interval in seconds.
        nfft (int) optional: signal size 


    Returns:
        Tuple[torch.Tensor, torch.Tensor]: A tuple containing:
            - freqs (torch.Tensor): The frequency bins.
            - power_spectrum (torch.Tensor): The power for each frequency bin.
    """

    if not isinstance(signal, torch.Tensor):
        signal = torch.tensor(signal, dtype=torch.float32)

    if nfft is not None:
        N = nfft
    else:
        N = len(signal)

    if N % 2 == 0:
        N += 1  # Make even
    freqs = fft.rfftfreq(N, d=float(dt))
    spectrum = torch.abs(fft.rfft(signal, n=N, norm=None))
    power_spectrum = (spectrum / N) ** 2
    power_spectrum[..., 1:-1] *= 2

    return freqs, power_spectrum


def get_amplitude_spectra(
    signal: Union[torch.Tensor, np.ndarray, list],
    dt: float,
    nfft: int = None
) -> Tuple[torch.Tensor, torch.Tensor]:

    """
    Calculates the amplitude spectrum of a signal.
    Args:
        signal (Union[torch.Tensor, np.ndarray, list]): The input signal.
            If not a torch.Tensor, it will be converted.
        dt (float): The sampling interval in seconds.
        nfft (int) optional: signal size 


    Returns:
        Tuple[torch.Tensor, torch.Tensor]: A tuple containing:
            - freqs (torch.Tensor): The frequency bins.
            - power_spectrum (torch.Tensor): The power for each frequency bin.
    """

    if not isinstance(signal, torch.Tensor):
        signal = torch.tensor(signal, dtype=torch.float32)

    if nfft is not None:
        N = nfft
    else:
        N = len(signal)

    if N % 2 == 0:
        N += 1  # Make even
    freqs = fft.rfftfreq(N, d=float(dt))

    X = fft.rfft(signal, n=N, norm=None)

    spectrum = torch.abs(X)
    amplitudes = (spectrum / N)
    amplitudes[..., 1:-1] *= 2

    phase = torch.angle(X) + torch.pi

    return freqs, amplitudes,phase



@dataclass
class ExperimentConfig:
    # --- model ---
    model_type: str
    model_alpha: float
    model_beta: float
    model_gamma: float
    model_unlabeled_batch: int
    model_labeled_batch: int
    model_n_epochs: int
    model_in_channels: int
    model_unlabeled_limit: int 
    model_dataset: str

    # --- wavelet ---
    wavelet_dt_s: float
    wavelet_duration_s: float

    # computed field (filled in __post_init__)
    wavelet_spectrum_length: int = field(init=False)
    wavelet_length: int = field(init=False)

    # --- data paths ---
    data_labeled_seismic_path: str
    data_unlabeled_seismic_path: str
    data_labeled_impedance_path: str
    data_labeled_mask_path: str
    data_unlabeled_mask_path: str
    data_seismic_time_path: str
    data_wells_indexes_path: str
    data_real_wavelet_path: str

    # --- splits ---
    splits_test: str
    splits_train: str

    # ---- config dict
    config: dict

    exp: str = field(init=False)

    def __post_init__(self):
        N = int(self.wavelet_duration_s / self.wavelet_dt_s)
        if N % 2 == 0:
            N += 1
        self.wavelet_spectrum_length = N // 2 + 1
        self.wavelet_length = N



def update_config_dict(cfg):
    """
    Update the nested cfg.config dictionary using the current values stored
    in the ExperimentConfig dataclass.

    This preserves the original YAML structure while synchronizing updated
    hyperparameters from the dataclass.
    """
    raw = cfg.config

    # MODEL
    raw["model"]["type"] = cfg.model_type
    raw["model"]["alpha"] = cfg.model_alpha
    raw["model"]["beta"] = cfg.model_beta
    raw["model"]["gamma"] = cfg.model_gamma
    raw["model"]["unlabeled_batch"] = cfg.model_unlabeled_batch
    raw["model"]["labeled_batch"] = cfg.model_labeled_batch
    raw["model"]["n_epochs"] = cfg.model_n_epochs
    raw["model"]["in_channels"] = cfg.model_in_channels
    raw["model"]["unlabeled_limit"] = cfg.model_unlabeled_limit
    raw["model"]["dataset"] = cfg.model_dataset

    # WAVELET
    raw["wavelet"]["dt_s"] = cfg.wavelet_dt_s
    raw["wavelet"]["duration_s"] = cfg.wavelet_duration_s

    # DATA
    raw["data"]["labeled_seismic_path"] = (
        cfg.data_labeled_seismic_path
    )
    raw["data"]["unlabeled_seismic_path"] = (
        cfg.data_unlabeled_seismic_path
    )
    raw["data"]["labeled_impedance_path"] = (
        cfg.data_labeled_impedance_path
    )
    raw["data"]["labeled_mask_path"] = cfg.data_labeled_mask_path
    raw["data"]["unlabeled_mask_path"] = cfg.data_unlabeled_mask_path
    raw["data"]["seismic_time_path"] =  cfg.data_seismic_time_path
    raw["data"]["wells_indexes_path"] = cfg.data_wells_indexes_path
    raw["data"]["real_wavelet_path"] = cfg.data_real_wavelet_path

    # SPLITS
    raw["splits"]["test"] = cfg.splits_test
    raw["splits"]["train"] = cfg.splits_train

    return raw



def load_config(path: str) -> ExperimentConfig:

    """
    Loads a YAML experiment config file and returns a single flattened dataclass.
    """
    with open(path, "r") as f:
        raw = yaml.safe_load(f)

    return ExperimentConfig(
        model_type=raw["model"]["type"],
        model_alpha=raw["model"]["alpha"],
        model_beta=raw["model"]["beta"],
        model_gamma=raw["model"]["gamma"],
        model_unlabeled_batch=raw["model"]["unlabeled_batch"],
        model_labeled_batch=raw["model"]["labeled_batch"],
        model_n_epochs=raw["model"]["n_epochs"],
        model_in_channels=raw["model"]["in_channels"],
        model_unlabeled_limit=raw["model"]["unlabeled_limit"],
        model_dataset=raw["model"].get("dataset", "marmousi"),

        wavelet_dt_s=raw["wavelet"]["dt_s"],
        wavelet_duration_s=raw["wavelet"]["duration_s"],

        data_labeled_seismic_path=raw["data"]["labeled_seismic_path"],
        data_unlabeled_seismic_path=raw["data"]["unlabeled_seismic_path"],
        data_labeled_impedance_path=raw["data"]["labeled_impedance_path"],
        data_labeled_mask_path=raw["data"]["labeled_mask_path"],
        data_unlabeled_mask_path=raw["data"]["unlabeled_mask_path"],
        data_seismic_time_path=raw["data"]["seismic_time_path"],
        data_wells_indexes_path=raw["data"]["wells_indexes_path"],
        data_real_wavelet_path=raw["data"]["real_wavelet_path"],

        splits_test=raw["splits"]["test"],
        splits_train=raw["splits"]["train"],

        config=raw,
    )



def inspect_loss_gradients(loss_dict, shared_params):
    """
    Mede a norma dos gradientes de cada loss não escalada
    em relação aos parâmetros compartilhados.

    loss_dict:
        {
            "seismic": L_seismic,
            "physics": L_physics,
            "well": L_well
        }

    shared_params:
        lista de parâmetros em relação aos quais os gradientes serão medidos
    """

    grad_norms = {}

    for name, loss_i in loss_dict.items():

        grads = torch.autograd.grad(
            outputs=loss_i,
            inputs=shared_params,
            retain_graph=True,
            create_graph=False,
            allow_unused=True
        )

        grads = [g.detach() for g in grads if g is not None]

        if len(grads) == 0:
            grad_norm = torch.tensor(0.0, device=loss_i.device)
        else:
            grad_norm = torch.norm(
                torch.cat([g.reshape(-1) for g in grads]),
                p=2
            )

        grad_norms[name] = grad_norm.item()

    return grad_norms

def save_gradients(exp_path, epoch, gradients):
    """
    Saves the measured gradients to a CSV file in the root 
    of the experiment.
    """
    os.makedirs(exp_path, exist_ok=True)
    file_path = os.path.join(exp_path, "gradients.csv")
    write_header = not os.path.exists(file_path)
    
    with open(file_path, "a", newline="") as f:
        writer = csv.writer(f)
        keys = list(gradients.keys())
        if write_header:
            headers = ["epoch"] + keys
            writer.writerow(headers)
        
        row = [epoch] + [gradients[k] for k in keys]
        writer.writerow(row)
