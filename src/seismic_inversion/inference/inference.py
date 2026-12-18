from seismic_inversion.utils.utils import *
from seismic_inversion.models.inversion_model import *
from seismic_inversion.models.convolutional_forward_model import *
from seismic_inversion.data.dataloaders import create_unlabeled_inference_loader, create_labeled_inference_loader
import torch
import argparse
import segyio
import numpy as np

@torch.no_grad()
def run_inferences_pinn(exp: str, mode: str, ckpt='best'):
    """
    Parameters
    ----------
    exp : str
        Name of the experiment (same as used in save_checkpoint).
        Checkpoints are expected in runs/{exp_name}/checkpoints.
    mode : str
        - "unlabeled"
        - "labeled"
    ckpt : str or int, default "best"
        - "best"  -> loads runs/{exp_name}/checkpoints/best.ckpt
        - int     -> loads checkpoint from that epoch
                     (searches by "epoch={epoch:03d}_" prefix)
        - str     -> treated as a filename relative to the
                     checkpoints directory, or an absolute path.

    """

    inverse_net, experiment = load_checkpoint(exp,ckpt)
    inverse_net.eval()

    config: ExperimentConfig = experiment["config"]

    forward_model = ConvolutionalForwardModel(config.wavelet_dt_s, 
                                              config.wavelet_duration_s,
                                              config.model_in_channels,
                                              config.wavelet_length)

    unlabeled_loader, seismic_normalizarion =  create_unlabeled_inference_loader(
                                                config.data_unlabeled_seismic_path,
                                                config.data_unlabeled_mask_path,
                                                config.model_unlabeled_batch)
    
    labeled_loader, impedance_normalization = create_labeled_inference_loader(
                                                config.data_labeled_seismic_path,
                                                config.data_labeled_impedance_path,
                                                config.data_unlabeled_seismic_path,
                                                config.data_labeled_mask_path,
                                                config.data_unlabeled_mask_path,
                                                config.model_labeled_batch)

    if mode=='unlabeled':
        loader = unlabeled_loader
    elif mode=='labeled':
        loader = labeled_loader

    all_predicted_impedance = []
    all_real_impedance = []
    all_envelopes = []
    all_wavelets = []
    all_predicted_seismic = []
    all_mask = []
    all_real_seismic = []
    all_predicted_seismic_well_data = []

    for seismic, impedance, mask in loader:
        predicted_impedance, wavelet_params = inverse_net(seismic)

        envelope = wavelet_params[0]
        phase = wavelet_params[1]
        sigma = wavelet_params[2]

        wavelet_time, wavelet, freqs = forward_model.generate_wavelet(
            envelope,
            phase
        )

        predicted_impedance = impedance_normalization.unnormalize(
            predicted_impedance
        )
        predicted_rc, predicted_seismic = forward_model.forward(
            predicted_impedance,
            wavelet
        )

        # fix size
        seismic = seismic[:,:,:-1]

        if mode=='labeled':
            impedance = impedance_normalization.unnormalize(
                impedance
            )

            _, predicted_seismic_well_data = forward_model.forward(
            impedance,
            wavelet
        )
        else:
            predicted_seismic_well_data = torch.zeros_like(predicted_seismic)


        seismic =  seismic_normalizarion.unnormalize(seismic)

        all_real_impedance.append(impedance)
        all_predicted_impedance.append(predicted_impedance)
        all_envelopes.append(envelope)
        all_wavelets.append(wavelet)
        all_predicted_seismic.append(predicted_seismic)
        all_real_seismic.append(seismic)
        all_mask.append(mask)
        all_predicted_seismic_well_data.append(predicted_seismic_well_data)


    all_predicted_impedance = torch.cat(all_predicted_impedance, dim=0)
    all_real_impedance = torch.cat(all_real_impedance, dim=0)
    all_envelopes = torch.cat(all_envelopes, dim=0)
    all_wavelets = torch.cat(all_wavelets, dim=0)
    all_predicted_seismic = torch.cat(all_predicted_seismic, dim=0)
    all_real_seismic = torch.cat(all_real_seismic, dim=0)
    all_mask = torch.cat(all_mask, dim=0)
    all_predicted_seismic_well_data = torch.cat(all_predicted_seismic_well_data, dim=0)

    return (all_predicted_impedance.cpu(), all_envelopes.cpu(), all_wavelets.cpu(), 
            wavelet_time.cpu(), all_predicted_seismic.cpu(), all_real_impedance.cpu(), 
            all_real_seismic.cpu(), all_mask.cpu(), all_predicted_seismic_well_data.cpu(),
            freqs.cpu(), phase.cpu())

@torch.no_grad()
def run_inferences_nn(exp: str, mode='unlabeled', ckpt='best'):

    inverse_net, experiment = load_checkpoint(exp, ckpt=ckpt)
    inverse_net.eval()

    config: ExperimentConfig = experiment["config"]


    unlabeled_loader, seismic_normalization =  create_unlabeled_inference_loader(
                                                config.data_unlabeled_seismic_path,
                                                config.data_unlabeled_mask_path,
                                                config.model_unlabeled_batch)
    
    labeled_loader, impedance_normalization = create_labeled_inference_loader(
                                                config.data_labeled_seismic_path,
                                                config.data_labeled_impedance_path,
                                                config.data_unlabeled_seismic_path,
                                                config.data_labeled_mask_path,
                                                config.data_unlabeled_mask_path,
                                                config.model_labeled_batch)

    if mode=='unlabeled':
        loader = unlabeled_loader
    elif mode=='labeled':
        loader = labeled_loader


    all_predicted_impedance = []
    all_impedace = []
    masks = []

    for seismic, impedance, mask in loader:
        predicted_impedance, _ = inverse_net(seismic)

      
        predicted_impedance = impedance_normalization.unnormalize(
            predicted_impedance
        )

        if mode=='labeled':
            impedance = impedance_normalization.unnormalize(
                impedance
            )


        all_predicted_impedance.append(predicted_impedance)
        all_impedace.append(impedance)
        masks.append(mask)

    all_predicted_impedance = torch.cat(all_predicted_impedance, dim=0)
    all_impedace = torch.cat(all_impedace, dim=0)
    masks = torch.cat(masks, dim=0)


    return all_predicted_impedance.cpu(), all_impedace.cpu(), masks.cpu()


@torch.no_grad()
def run_inference_on_segy(exp: str, segy_input_path: str, ckpt='best', output_filename=None):
    """
    Runs inference on a SEGY seismic cube and saves the result (predicted impedance) 
    as a new SEGY cube in the 'cubes' folder within the experiment directory.
    """
    # 1. Load model and config
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inverse_net, experiment = load_checkpoint(exp, ckpt, device=device)
    inverse_net.eval()
    
    config: ExperimentConfig = experiment["config"]
    
    # 2. Setup output directory
    cubes_dir = os.path.join(exp, "cubes")
    os.makedirs(cubes_dir, exist_ok=True)
    
    if output_filename is None:
        input_base = os.path.basename(segy_input_path)
        output_filename = f"impedance_{input_base}"
    
    output_path = os.path.join(cubes_dir, output_filename)
    
    # We need normalization stats from the training data
    # (assuming they are stored or can be recomputed from the same paths)
    _, seismic_normalization = create_unlabeled_inference_loader(
        config.data_unlabeled_seismic_path,
        config.data_unlabeled_mask_path,
        batch_size=1
    )
    
    _, impedance_normalization = create_labeled_inference_loader(
        config.data_labeled_seismic_path,
        config.data_labeled_impedance_path,
        config.data_unlabeled_seismic_path,
        config.data_labeled_mask_path,
        config.data_unlabeled_mask_path,
        batch_size=1
    )

    print(f"Opening SEGY: {segy_input_path}")
    with segyio.open(segy_input_path, "r", strict=False) as src:
        # 3. Create output SEGY based on input
        spec = segyio.tools.metadata(src)
        
        # Prepare to write the output
        with segyio.create(output_path, spec) as dst:
            dst.text[0] = src.text[0]
            dst.bin = src.bin
            dst.header = src.header
            
            # 4. Process traces
            # For 3D cubes, we can iterate over inlines or traces.
            # Traces are more general for large files to avoid memory issues.
            n_traces = src.tracecount
            batch_size = config.model_unlabeled_batch
            
            print(f"Processing {n_traces} traces...")
            for i in range(0, n_traces, batch_size):
                end_idx = min(i + batch_size, n_traces)
                
                # Load batch of traces (convert generator/slice to numpy array)
                traces_batch = [src.trace[j] for j in range(i, end_idx)]
                traces = np.stack(traces_batch)
                traces = torch.from_numpy(traces).float().to(device)
                
                # Shape: (batch, samples) -> (batch, 1, samples)
                if traces.dim() == 1:
                    traces = traces.unsqueeze(0)
                traces = traces.unsqueeze(1)
                
                # Normalize
                traces = seismic_normalization.normalize(traces)
                
                # Inference
                pred_imp, _ = inverse_net(traces)
                
                # Unnormalize
                pred_imp = impedance_normalization.unnormalize(pred_imp)
                
                # Shape: (batch, 1, samples) -> (batch, samples)
                pred_imp = pred_imp.squeeze(1).cpu().numpy()
                
                # Write to output
                dst.trace[i:end_idx] = pred_imp
                
                if (i // batch_size) % 100 == 0:
                    print(f"Progress: {end_idx}/{n_traces}")

    print(f"Inference complete. Saved to: {output_path}")
    return output_path





if __name__=='__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", type=str, required=True)
    args = parser.parse_args()

    # predicted_impedance, envelope, wavelet, predicted_seismic = run_inferences_pinn(args.exp)




    