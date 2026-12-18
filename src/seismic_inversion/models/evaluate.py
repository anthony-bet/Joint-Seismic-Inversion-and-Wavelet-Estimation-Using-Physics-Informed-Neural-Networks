import torch
from seismic_inversion.models.inversion_model import InverseModel
from seismic_inversion.models.convolutional_forward_model import ConvolutionalForwardModel
from seismic_inversion.models.grad_norm import GradNormBalancer
from seismic_inversion.utils.utils import ExperimentConfig
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import torch.nn.functional as F
from torch import Tensor, nn


@torch.no_grad()
def model_eval(inverse_net: InverseModel, forward_model: ConvolutionalForwardModel, gradnorm: GradNormBalancer,
                data: DataLoader, impedance_normalization, seismic_normalization,
                seismic_criterion, property_criterion, use_grad_norm, exp: ExperimentConfig, device='cuda'):

    inverse_net.eval()
    corr_hist = []
    r2_hist = []
    loss_hist = []
    real_lp_hist = []
    real_ls_hist = []
    
    if use_grad_norm:
        w = gradnorm.weights.detach()
    
    for labeled_seismic, labeled_impedance, labeled_mask in data:


        idxs = torch.where(labeled_mask==1)

        # unsupervised training
        predicted_impedance, wavelet_paramns = inverse_net(labeled_seismic)
        # property_loss = criterion(predicted_impedance[idxs],labeled_impedance[idxs])
        property_loss = property_criterion(predicted_impedance, labeled_impedance, labeled_mask)

        # unormalize the impedance to get a wavelet with real amplitude
        predicted_impedance_un = impedance_normalization.unnormalize(predicted_impedance)
        # real_property_loss = criterion( predicted_impedance_un[idxs],  impedance_normalization.unnormalize(labeled_impedance[idxs]) )
        real_property_loss = property_criterion( predicted_impedance_un,  impedance_normalization.unnormalize(labeled_impedance), labeled_mask )

        if exp.model_type == 'pinn':
            envelope = wavelet_paramns[0]
            phase = wavelet_paramns[1]
            wavelet_time, wavelet, freqs = forward_model.generate_wavelet(envelope, phase)

            predicted_rc, predicted_seismic_un = forward_model.forward(predicted_impedance_un, wavelet)

            
            # fix data sizes to match the synthetic seismic tht has length-1 becouse of the RC calculation
            labeled_seismic = labeled_seismic[:,:,:-1]
            labeled_mask =  labeled_mask[:,:,:-1]
            idxs = torch.where(labeled_mask==1)

            # normalize data again to match the normalized seismic
            predicted_seismic = seismic_normalization.normalize(predicted_seismic_un)
            
            # seismic_loss = criterion(predicted_seismic[idxs], labeled_seismic[idxs])
            seismic_loss = seismic_criterion(predicted_seismic, labeled_seismic, labeled_mask)

            # unnormalized losses
            # real_seismic_loss = criterion( predicted_seismic_un[idxs], seismic_normalization.unnormalize(labeled_seismic[idxs]))
            # real_seismic_loss = compute_seismic_loss( predicted_seismic_un[idxs], seismic_normalization.unnormalize(labeled_seismic[idxs]))
            real_seismic_loss = seismic_criterion( predicted_seismic_un, seismic_normalization.unnormalize(labeled_seismic), labeled_mask)

            # wavelet loss
            normalized_frequencies = torch.linspace(0,1,envelope.shape[-1], device='cuda').expand(envelope.shape)
            normalized_envelope = envelope/(envelope.sum(dim=2, keepdim=True))
            wavelet_loss = torch.sum(normalized_frequencies*normalized_envelope, dim=2).mean()

        elif exp.model_type=='nn':
            seismic_loss = wavelet_loss = real_seismic_loss = torch.tensor(0.0)
            
        # Keep unscaled losses for GradNorm
        if use_grad_norm:
            loss = w[0] * property_loss + w[1] * seismic_loss + w[2] * wavelet_loss
        else:
            loss = exp.model_alpha * property_loss + exp.model_beta * seismic_loss + exp.model_gamma * wavelet_loss

        corr, r2 = metrics(labeled_impedance[idxs], predicted_impedance[idxs])
        corr_hist.append(corr)
        r2_hist.append(r2)
        loss_hist.append(loss.item())
        real_lp_hist.append(real_property_loss.item())
        real_ls_hist.append(real_seismic_loss.item())

    corr_hist = np.array(corr_hist)
    r2_hist = np.array(r2_hist)
    loss_hist = np.array(loss_hist)
    real_ls_hist = np.array(real_ls_hist)
    real_lp_hist = np.array(real_lp_hist)

    return corr_hist.mean(), r2_hist.mean(), loss_hist.mean(), real_lp_hist.mean(), real_ls_hist.mean()


def compute_seismic_loss(
    synth: torch.Tensor,
    real_seismic: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Calculate Geophysical Consistency Loss (Seismic Loss).

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        (Loss scalar, spatial residual map (B, 1, H, W))
    """


    # 1. Zero-mean the signals to remove DC bias
    # synth_zero = synth - synth.mean()
    # real_zero = real_seismic - real_seismic.mean()

    # 2. Soft-RMS Normalization
    # eps_safe = 1e-4
    # synth_rms = torch.sqrt(
    #     torch.mean(synth**2) + eps_safe
    # )
    # real_rms = torch.sqrt(torch.mean(real_seismic**2) + eps_safe)

    # synth_norm = synth_zero / synth_rms
    # real_norm = real_zero / real_rms

    # 3. Spatial Point-wise Loss and Residual Map
    # Residual map is the absolute difference in normalized space (B, 1, H, W)
    residual_map = torch.abs(synth - real_seismic)


    spatial_loss = F.mse_loss(synth_norm, real_norm)

    # 4. Phase-sensitive Correlation Loss (1 - Cosine Similarity)
    cos_sim = F.cosine_similarity(
        synth_zero.reshape(-1,1), real_zero.reshape(-1,1)
    ).mean()
    corr_loss = 1.0 - cos_sim

    total_loss = spatial_loss + 0.1 * corr_loss
    return total_loss

class PinnLoss(torch.nn.Module):

    def __init__(self, metric: str = 'mse', cos_sim: bool = False):
        super().__init__()
        
        self.metric = metric
        self.cos_sim = cos_sim

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        
        
    ) -> torch.Tensor:
        """
        Compute the trace-wise MAE only over positions selected by the mask.

        Expected shape:
            prediction: [batch, samples, channels, sample_size]
            target:     [batch, samples, channels, sample_size]
            mask:       [batch, samples, channels, sample_size]

        metric: ['mse','mae']
            
        The loss is first averaged along the sample_size dimension.
        Then, the losses of all valid traces are averaged.
        """


        if prediction.shape != target.shape or prediction.shape != mask.shape:
            raise ValueError(
                "prediction, target, and mask must have the same shape."
            )

        # Convert the mask to the same device and dtype as the prediction
        mask = mask.to(
            device=prediction.device,
            dtype=prediction.dtype,
        )

        prediction_masked = prediction*mask
        target_masked = target*mask

        if self.metric == 'mse':
        # Compute the element-wise absolute error
            elementwise_loss = torch.sqrt(prediction_masked - target_masked)
        elif self.metric == 'mae':
            elementwise_loss = torch.abs(prediction_masked - target_masked)

        

        # Count the number of valid points in each trace
        # Shape: [batch, samples, channels]
        valid_points_per_trace = mask.sum(dim=-1)

        # Sum the error along the sample_size dimension
        # Shape: [batch, samples, channels]
        loss_sum_per_trace = elementwise_loss.sum(dim=-1)

        # Compute the mean error for each trace
        loss_per_trace = (
            loss_sum_per_trace
            / valid_points_per_trace.clamp_min(1.0)
        )

        # Identify traces containing at least one valid point
        valid_traces = valid_points_per_trace > 0

        # Return a differentiable zero if the mask contains no valid points
        if not valid_traces.any():
            return prediction.sum() * 0.0

        if self.cos_sim:
            spatial_loss = 1 - F.cosine_similarity(prediction_masked, target_masked, dim=-1)
            return loss_per_trace[valid_traces].mean() + 0.1*spatial_loss.mean()
        
        # Give the same weight to every valid trace
        return loss_per_trace[valid_traces].mean() 

class MaskedTraceMSELoss(nn.Module):
    """
    Trace-wise masked MSE with an optional cosine-distance term.

    Expected shapes:
        prediction: [batch, traces, channels, sample_size]
        target:     [batch, traces, channels, sample_size]
        mask:       [batch, traces, channels, sample_size]

    For maximum performance:
        - Keep mask on the same device as prediction.
        - Prefer a boolean mask.
        - Do not convert mask dtype/device inside this loss.
        - Keep tensor shapes constant when using torch.compile.
    """

    def __init__(
        self,
        cos_sim: bool = False,
        cosine_weight: float = 0.1,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()

        self.cos_sim = cos_sim
        self.cosine_weight = cosine_weight
        self.eps = eps

    def forward(
        self,
        prediction: Tensor,
        target: Tensor,
        mask: Tensor,
    ) -> Tensor:
        # Number of selected samples in each trace.
        # Shape: [batch, traces, channels]
        valid_points = mask.sum(dim=-1)

        # Identify traces containing at least one selected sample.
        valid_traces = valid_points > 0

        # Number of valid traces. Clamping also handles an entirely empty mask
        # without requiring a Python conditional or GPU synchronization.
        number_of_valid_traces = valid_traces.sum().clamp_min(1)

        # Compute residual only once.
        residual = prediction - target

        # Sum squared errors directly, without creating masked prediction
        # and target tensors.
        squared_error_sum = (
            residual.square() * mask
        ).sum(dim=-1)

        # Compute the mean error independently for each trace.
        trace_loss = (
            squared_error_sum
            / valid_points.clamp_min(1)
        )

        # Give the same weight to every valid trace.
        mse_loss = (
            trace_loss * valid_traces
        ).sum() / number_of_valid_traces

        if self.cos_sim:
            # These full-sized temporary tensors are created only when the
            # cosine term is enabled.
            masked_prediction = prediction * mask
            masked_target = target * mask

            cosine_distance = 1.0 - F.cosine_similarity(
                masked_prediction,
                masked_target,
                dim=-1,
                eps=self.eps,
            )

            # Exclude completely masked traces from the cosine average.
            cosine_loss = (
                cosine_distance * valid_traces
            ).sum() / number_of_valid_traces

            mse_loss = mse_loss + self.cosine_weight * cosine_loss

        return mse_loss


class MaskedTraceMAELoss(nn.Module):
    """
    Trace-wise masked MAE with an optional cosine-distance term.

    Expected shapes:
        prediction: [batch, traces, channels, sample_size]
        target:     [batch, traces, channels, sample_size]
        mask:       [batch, traces, channels, sample_size]
    """

    def __init__(
        self,
        cos_sim: bool = False,
        cosine_weight: float = 0.1,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()

        self.cos_sim = cos_sim
        self.cosine_weight = cosine_weight
        self.eps = eps

    def forward(
        self,
        prediction: Tensor,
        target: Tensor,
        mask: Tensor,
    ) -> Tensor:
        # Number of selected samples in each trace.
        valid_points = mask.sum(dim=-1)

        # Identify traces containing at least one selected sample.
        valid_traces = valid_points > 0

        # Avoid a Python conditional when the entire mask is empty.
        number_of_valid_traces = valid_traces.sum().clamp_min(1)

        # Compute the residual only once.
        residual = prediction - target

        # Sum absolute errors directly.
        absolute_error_sum = (
            residual.abs() * mask
        ).sum(dim=-1)

        # Compute the mean error independently for each trace.
        trace_loss = (
            absolute_error_sum
            / valid_points.clamp_min(1)
        )

        # Give the same weight to every valid trace.
        mae_loss = (
            trace_loss * valid_traces
        ).sum() / number_of_valid_traces

        if self.cos_sim:
            masked_prediction = prediction * mask
            masked_target = target * mask

            cosine_distance = 1.0 - F.cosine_similarity(
                masked_prediction,
                masked_target,
                dim=-1,
                eps=self.eps,
            )

            # Exclude completely masked traces from the cosine average.
            cosine_loss = (
                cosine_distance * valid_traces
            ).sum() / number_of_valid_traces

            mae_loss = mae_loss + self.cosine_weight * cosine_loss

        return mae_loss


def metrics(y,x):
    """
    y: estimated signal
    x: reference signal
    """

    if torch.is_tensor(x):
        if x.is_cuda:
            x = x.cpu()
        x = x.numpy()
    if torch.is_tensor(y):
        if y.is_cuda:
            y = y.cpu()
        y = y.numpy()

    #corrlation
    x_mean = np.mean(x, axis=-1, keepdims=True)
    y_mean = np.mean(y, axis=-1, keepdims=True)
    x_std = np.std(x, axis=-1, keepdims=True)
    y_std = np.std(y, axis=-1, keepdims=True)
    corr = np.mean((x-x_mean)*(y-y_mean), axis=-1,keepdims=True)/(x_std*y_std)

    #coefficeint of determination (r2)
    S_tot = np.sum((x-x_mean)**2, axis=-1, keepdims=True)
    S_res = np.sum((x - y)**2, axis=-1, keepdims=True)

    r2 = (1-S_res/S_tot)

    return corr, r2