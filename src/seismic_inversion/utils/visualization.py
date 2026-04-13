import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpec
from seismic_inversion.utils.utils import *
import numpy as np
from seismic_inversion.inference.inference import *
from seismic_inversion.utils.utils import *
from seismic_inversion.utils.utils import *


def plot_losses(epochs: list, metrics: list[dict]):

    # Create figure
    fig = plt.figure(figsize=(6, 5))

    # GridSpec --- start simple (1 row, 1 column)
    # Increase rows/cols here when expanding the layout
    gs = GridSpec(1, 1,
                left=0.1, right=0.95,
                bottom=0.1, top=0.95,
                wspace=0.2, hspace=0.2)

    # Main axis (easy to expand: just add more subplots from gs)
    ax = fig.add_subplot(gs[0, 0])

    # Example plot
    for metric in metrics:

        ax.plot(epochs, metric['values'], label=metric['metric'])

    plt.legend()
    ax.set_title('Metrics')
    ax.set_xlabel('epoch')
    ax.set_ylabel('loss')

    plt.show()
    plt.close()

def plot_exp_metrics(exp_path: str, metrics_list: list, name:str):

    plots_path = os.path.join(exp_path, "plots")
    os.makedirs(plots_path, exist_ok=True)

    metrics, headers = load_experiment_metrics(exp_path)

    epochs = metrics[:, headers.index("epoch")]

    # Create figure
    fig = plt.figure(figsize=(6, 5))

    # GridSpec --- start simple (1 row, 1 column)
    # Increase rows/cols here when expanding the layout
    gs = GridSpec(1, 1,
                left=0.1, right=0.95,
                bottom=0.15, top=0.95,
                wspace=0.2, hspace=0.2)

    # Main axis (easy to expand: just add more subplots from gs)
    ax = fig.add_subplot(gs[0, 0])

    # Example plot
    for metric in metrics_list:

        ax.plot(epochs, metrics[:, headers.index(metric)], label=metric)

    plt.legend()
    ax.set_title('Metrics')
    ax.set_xlabel('Epoch')

    print(plots_path, name)
    # plt.show()
    plt.savefig(os.path.join(plots_path,f"{name}.png"))
    plt.savefig(os.path.join(plots_path,f"{name}.pdf"))
    plt.close()

def plot_impedance_inference(config: ExperimentConfig, predicted_impedance, real_impedance=None):

    
    t_seismic =  np.load(config.data_seismic_time_path)
    impedance_mask = np.load(config.data_unlabeled_mask_path)
    wells_mask = np.load(config.data_labeled_mask_path)

    train_idxs = np.load(config.splits_train)
    test_idxs = np.load(config.splits_test)
    wells_idxs = np.load(config.data_wells_indexes_path)

    rows = ['Predicted AI', 'Reference AI', 'Absolute difference']
    if real_impedance is not None:
        N = 4
    else:
        N = 2


    plots_path = os.path.join(config.exp, "plots")
    os.makedirs(plots_path, exist_ok=True)


    # Create a figure with custom grid layout
    fig = plt.figure(figsize=(10,6))
    gs = GridSpec(N, 1, height_ratios=[0.1, 1, 1, 1][:N], hspace=0.7, left=0.08, right=0.99, top=0.99, bottom=0.13)  # extra row for horizontal colorbar

    # Subplots
    ax_cbar = fig.add_subplot(gs[0])
    ax_cbar.tick_params(axis='x', labelsize=14)

    ax0 = fig.add_subplot(gs[1])

    predicted_impedance_masked = np.ma.masked_where(impedance_mask[:,0,:]==0, predicted_impedance[:,0,:])

    # Predicted IP
    im_pred = ax0.imshow(predicted_impedance_masked.T, cmap='rainbow', aspect='auto', 
                         extent=[0,predicted_impedance_masked.shape[0], t_seismic[-1]/1000, t_seismic[0]/1000])
    # ax0.plot(top/1000, lw=2, c='black')
    # ax0.plot(base/1000, lw=2, c='black')

    ax0.set_ylabel("Time (s)", fontsize=15)
    ax0.set_xlabel("Index", fontsize=15)
    ax0.set_title(rows[0], fontsize=20)
    ax0.tick_params(axis='both', labelsize=14)

    for idx in train_idxs:

        ymin = t_seismic[np.where(wells_mask[idx,0,:]==1)[0][0]]/1000
        ymax = t_seismic[np.where(wells_mask[idx,0,:]==1)[0][-1]]/1000

        ax0.vlines(wells_idxs[idx], ymin=ymin, ymax=ymax, colors='black', ls='--', lw=4, label='well logs (train)')
        
        
    for idx in test_idxs:

        ymin = t_seismic[np.where(wells_mask[idx,0,:]==1)[0][0]]/1000
        ymax = t_seismic[np.where(wells_mask[idx,0,:]==1)[0][-1]]/1000

        ax0.vlines(wells_idxs[idx], ymin=ymin, ymax=ymax, colors='red', ls='--', lw=4, label='well log (test)')


    ax0.set_ylim((3.78, 3.40))


    # ax0.legend()

    # Shared horizontal colorbar
    cbar = fig.colorbar(im_pred, cax=ax_cbar, orientation='horizontal')
    cbar.set_label('AI (kPa.s/m)', fontsize=15)
    # cbar.set_label('Impedance scale')

    # Absolute difference
    # diff = abs(true_impedance[:, 0, :].T - predicted_impedance[:, 0, :].T)
    # ax2.imshow(diff, cmap='gray', aspect='auto',
    #            extent=args.data_extent)
    # ax2.set_ylabel("Time (s)")
    # if args.dataset=='marmousi': ax2.set_xlabel("Distance (m)") 
    # else: ax2.set_xlabel("Trace")
    # ax2.set_title(rows[2])

    plt.savefig(os.path.join(plots_path,"impedance.png"))
    plt.savefig(os.path.join(plots_path,f"impedance.pdf"))
    plt.close()

def plot_seismic_inference(exp_path, seismic):

    
    plots_path = os.path.join(exp_path, "plots")
    os.makedirs(plots_path, exist_ok=True)

    # Create figure
    fig = plt.figure(figsize=(10, 6))
    
    # GridSpec --- start simple (1 row, 1 column)
    # Increase rows/cols here when expanding the layout
    gs = GridSpec(1, 1,
                  left=0.07, right=0.95,
                  bottom=0.07, top=0.95,
                  wspace=0.2, hspace=0.2)
    
    # Main axis (easy to expand: just add more subplots from gs)
    ax = fig.add_subplot(gs[0, 0])
    
    # Example plot
    ax.imshow(seismic[:,0,:].T, cmap='gray')
    # ax.set_title('Main Plot')
    # ax.set_xlabel('X Label')
    # ax.set_ylabel('Y Label')
    plt.savefig(os.path.join(plots_path,"seismic.png"))
    plt.savefig(os.path.join(plots_path,f"seismic.pdf"))
    plt.close()

def plot_wavelets_inference(exp: ExperimentConfig, wavelets: torch.Tensor, wavelet_time: torch.Tensor, phase):

    plots_path = os.path.join(exp.exp, "plots")
    os.makedirs(plots_path, exist_ok=True)


    # Create figure
    fig = plt.figure(figsize=(7, 6))
    
    # GridSpec --- start simple (1 row, 1 column)
    # Increase rows/cols here when expanding the layout
    gs = GridSpec(1, 1,
                  left=0.07, right=0.95,
                  bottom=0.07, top=0.95,
                  wspace=0.2, hspace=0.2)
    
    # Main axis (easy to expand: just add more subplots from gs)
    ax = fig.add_subplot(gs[0, 0])
    
    wavelets = torch.mean(wavelets, dim=0, keepdim=True)

    # Example plot
    for i in range(wavelets.shape[0]):
        ax.plot(wavelet_time, wavelets[i,0,:], c='red', alpha=1, label='predicted')

    # plot real wavelet if it exists
    if exp.data_real_wavelet_path is not None:
        real_wavelet_time = np.load(exp.data_real_wavelet_path)[0]
        real_wavelet = np.load(exp.data_real_wavelet_path)[1]
        ax.plot(real_wavelet_time, real_wavelet, c='black', ls='--', alpha=1, label='reference')
    
    handles, labels = ax.get_legend_handles_labels()
    labels.append(f'\nPhase={round(float(phase),3)}°')
    handles.append(Line2D([], [], linestyle='none'))
    ax.legend(handles, labels)

    mean_wavelet = wavelets.mean(dim=0)
    mean_wavelet = mean_wavelet.reshape(-1).numpy()
    np.save(os.path.join(plots_path,"wavelet.npy"), mean_wavelet)

    
    ax.set_title('Wavelet')
    ax.set_xlabel('Times (s)')
    ax.set_ylabel('Amplitude')
    
    plt.savefig(os.path.join(plots_path,"wavelet.png"))
    plt.savefig(os.path.join(plots_path,"wavelet.pdf"))
    plt.close()

def plot_envelope_inference(exp: ExperimentConfig, wavelets):
    
    plots_path = os.path.join(exp.exp, "plots")
    os.makedirs(plots_path, exist_ok=True)

    # Create figure
    fig = plt.figure(figsize=(7, 6))
    
    # GridSpec --- start simple (1 row, 1 column)
    # Increase rows/cols here when expanding the layout
    gs = GridSpec(1, 1,
                  left=0.13, right=0.95,
                  bottom=0.1, top=0.95,
                  wspace=0.2, hspace=0.2)
    
    # Main axis (easy to expand: just add more subplots from gs)
    ax = fig.add_subplot(gs[0, 0])
    
    wavelets = torch.mean(wavelets, dim=0, keepdim=True)

    # plot real wavelet if it exists
    # if exp.data_real_wavelet_path is not None:
    #     real_wavelet_time = np.load(exp.data_real_wavelet_path)[0]
    #     real_wavelet = np.load(exp.data_real_wavelet_path)[1]
    #     ax.magnitude_spectrum(real_wavelet, Fs=1/exp.wavelet_dt_s, c='black', ls='--', alpha=1, label='reference')
    
    if exp.data_real_wavelet_path is not None:
        real_wavelet_time = np.load(exp.data_real_wavelet_path)[0]
        real_wavelet = np.load(exp.data_real_wavelet_path)[1]
        freqs, real_power = get_power_spectra(real_wavelet, exp.wavelet_dt_s)
        ax.plot(freqs, real_power, c='black', ls='--', alpha=1, label='reference')


    # Example plot
    for i in range(wavelets.shape[0]):
        freqs, pred_power = get_power_spectra(wavelets[i,0,:], exp.wavelet_dt_s)
        ax.plot(freqs, pred_power, c='red', alpha=1)

    ax.set_title('Spectrum')
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Power')
    plt.legend()
    
    plt.savefig(os.path.join(plots_path,"envelope.png"))
    plt.savefig(os.path.join(plots_path,"envelope.pdf"))
    plt.close()

def plot_well_logs_inference(exp: ExperimentConfig, impedace, predicted_impedance, labeled_mask):

    exp_path = exp.exp
    plots_path = os.path.join(exp_path, "plots")
    os.makedirs(plots_path, exist_ok=True)

    t_seis = torch.tensor(np.load(exp.data_seismic_time_path), device='cpu')
    train_idxs = np.load(exp.splits_train)
    test_idxs = np.load(exp.splits_test)
    all_idxs = np.sort(np.append(train_idxs, test_idxs))

    fig = plt.figure(figsize=(7, 7))
    gs = GridSpec(1, len(test_idxs), wspace=0.4, left=0.12, right=0.99, top=0.99, bottom=0.1) 

    for i, log_idx in enumerate(test_idxs):

        ax = fig.add_subplot(gs[i])
        
        idxs = torch.where(labeled_mask[log_idx,0,:]==1)[0]

        pred = predicted_impedance[log_idx,0,idxs]
        label = impedace[log_idx,0,idxs]

        ax.plot(pred, t_seis[idxs]/1000, alpha=1, label="Predicted", c='red')
        ax.plot(label, t_seis[idxs]/1000, alpha=1, label="True", c='black', ls='--')
        ax.tick_params(axis='both', labelsize=14)

        if log_idx in train_idxs:
            ax.set_title("train")
        else:
            ax.set_title("test")

        ax.set_xlabel("AI (kPa.s/m)", fontsize=15)
        ax.set_ylabel("Time (s)", fontsize=15)
        ax.legend()
        ax.grid()
        ax.invert_yaxis()

    plt.savefig(os.path.join(plots_path,"wells.png"))
    plt.savefig(os.path.join(plots_path,"wells.pdf"))
    plt.close()

def plot_traces_seismic_inferece(config: ExperimentConfig, real_seismic: torch.Tensor, predicted_seismic: torch.Tensor, syntheic_seismic_well_data: torch.Tensor, seismic_mask: torch.Tensor):

    # seismic_mask = torch.tensor(np.load(config.data_labeled_mask_path), device='cpu')
    t_seismic = torch.tensor(np.load(config.data_seismic_time_path), device='cpu')
    
    # Create figure
    fig = plt.figure(figsize=(10, 6))
    
    # GridSpec --- start simple (1 row, 1 column)
    # Increase rows/cols here when expanding the layout
    gs = GridSpec(1, 4,
                  left=0.07, right=0.95,
                  bottom=0.07, top=0.95,
                  wspace=0.2, hspace=0.2)
    
    for i in range(real_seismic.shape[0]):

        ax = fig.add_subplot(gs[i])
        
        idxs = torch.where(seismic_mask[i,0,:]==1)[0]
        pred = predicted_seismic[i, 0, idxs]
        real = real_seismic[i, 0, idxs]
        synthetic = syntheic_seismic_well_data[i,0,idxs]
        
        ax.plot(pred, t_seismic[idxs]/1000, alpha=1, label="Predicted", c='red')
        ax.plot(synthetic, t_seismic[idxs]/1000, alpha=1, label="Synthetic", c='blue')
        ax.plot(real, t_seismic[idxs]/1000, alpha=1, label="True", c='black', ls='--')


        ax.invert_yaxis()
    # Example plot
    ax.set_title('Main Plot')
    ax.set_xlabel('X Label')
    ax.set_ylabel('Y Label')
    
    plt.show()

def plot_impedance_comparison(config: ExperimentConfig, real_impedance: torch.Tensor, predicted_impedance: torch.Tensor):

    plots_path = os.path.join(config.exp, "plots")
    os.makedirs(plots_path, exist_ok=True)

    t_seismic =  np.load(config.data_seismic_time_path)
    wells_mask = np.load(config.data_labeled_mask_path)

    data_extent = [0, 17e3, t_seismic[-1]/1000, t_seismic[0]/1000]

    train_idxs = np.load(config.splits_train)
    test_idxs = np.load(config.splits_test)

    rows = ['Predicted AI', 'Reference AI', 'Absolute difference']

    # Create a figure with custom grid layout
    fig = plt.figure(figsize=(10, 10))
    gs = GridSpec(4, 1, height_ratios=[0.1, 1, 1, 1], hspace=0.75, left=0.08, right=0.99, top=0.99, bottom=0.1)  # extra row for horizontal colorbar

    # Subplots
    ax_cbar = fig.add_subplot(gs[0])
    ax_cbar.tick_params(axis='x', labelsize=14)

    ax0 = fig.add_subplot(gs[1])
    ax1 = fig.add_subplot(gs[2])
    ax2 = fig.add_subplot(gs[3])

    
    # Predicted IP
    im_pred = ax0.imshow(predicted_impedance[:, 0, :].T, cmap='rainbow', aspect='auto', vmin=real_impedance.min(), vmax=real_impedance.max(),
                            extent=data_extent
                            )
    # ax0.axis('off')


    ax0.set_ylabel("Time (s)", fontsize=15)
    ax0.set_xlabel("Distance (m)", fontsize=15)
    ax0.tick_params(axis='both', labelsize=14) 
    ax0.set_title(rows[0], fontsize=20)


    # True IP
    im_true = ax1.imshow(real_impedance[:, 0, :].T, cmap='rainbow', aspect='auto', vmin=real_impedance.min(), vmax=real_impedance.max(),
                            extent=data_extent
                            )


    train_wells =  np.array(train_idxs)*(data_extent[1]/real_impedance.shape[0])
    test_wells =  np.array(test_idxs)*(data_extent[1]/real_impedance.shape[0])

    for i, idx in enumerate(train_wells):

        ymin = t_seismic[np.where(wells_mask[train_idxs[i],0,:]==1)[0][0]]/1000
        ymax = t_seismic[np.where(wells_mask[train_idxs[i],0,:]==1)[0][-1]]/1000

        if i==0:
            ax1.vlines(idx, ymin=ymin, ymax=ymax, colors='black', ls='--', lw=2, label='well logs (train)')
        else:
            ax1.vlines(idx, ymin=ymin, ymax=ymax, colors='black', ls='--', lw=2)
        
        
    for i, idx in enumerate(test_wells):

        ymin = t_seismic[np.where(wells_mask[test_idxs[i],0,:]==1)[0][0]]/1000
        ymax = t_seismic[np.where(wells_mask[test_idxs[i],0,:]==1)[0][-1]]/1000
        
        if i==0:
            ax1.vlines(idx, ymin=ymin, ymax=ymax, colors='red', ls='--', lw=2, label='well log (test)')
        else:
            ax1.vlines(idx, ymin=ymin, ymax=ymax, colors='red', ls='--', lw=2)

    ax1.set_ylabel("Time (s)", fontsize=15)
    ax1.set_xlabel("Distance ", fontsize=15) 
    ax1.set_title(rows[1], fontsize=20)
    ax1.tick_params(axis='both', labelsize=14)
    ax1.legend()

    # Shared horizontal colorbar
    cbar = fig.colorbar(im_true, cax=ax_cbar, orientation='horizontal')
    cbar.set_label('AI (km/s x g/cm³)', fontsize=15)

    # Absolute difference
    diff = abs(real_impedance[:, 0, :].T - predicted_impedance[:, 0, :].T)
    ax2.imshow(diff, cmap='gray', aspect='auto',
                extent=data_extent
                )
    ax2.set_ylabel("Time (s)", fontsize=15)
    ax2.set_xlabel("Distance (m)", fontsize=15) 
    ax2.set_title(rows[2], fontsize=20)
    ax2.tick_params(axis='both', labelsize=14)


    # fig.tight_layout()
    plt.savefig(os.path.join(plots_path,"impedance_comparison.png"))
    plt.savefig(os.path.join(plots_path,"impedance_comparison.png"))

def plot_seismic_comparison(config: ExperimentConfig, real_seismic: torch.Tensor, predicted_seismic: torch.Tensor):

    plots_path = os.path.join(config.exp, "plots")
    os.makedirs(plots_path, exist_ok=True)

    t_seismic =  np.load(config.data_seismic_time_path)
  
    data_extent = [0, 17e3, t_seismic[-1]/1000, t_seismic[0]/1000]

    rows = ['Predicted Seismic', 'Reference Seismic', 'Absolute difference']

    # Create a figure with custom grid layout
    fig = plt.figure(figsize=(10, 10))
    gs = GridSpec(3, 1, height_ratios=[1, 1, 1], hspace=0.70, left=0.08, right=0.99, top=0.95, bottom=0.1)  # extra row for horizontal colorbar

    # Subplots
    ax0 = fig.add_subplot(gs[0])
    ax1 = fig.add_subplot(gs[1])
    ax2 = fig.add_subplot(gs[2])

    
    im_pred = ax0.imshow(predicted_seismic[:, 0, :].T, cmap='gray', aspect='auto', vmin=real_seismic.min(), vmax=real_seismic.max(),
                            extent=data_extent
                            )
    # ax0.axis('off')


    ax0.set_ylabel("Time (s)", fontsize=15)
    ax0.set_xlabel("Distance (m)", fontsize=15)
    ax0.tick_params(axis='both', labelsize=14) 
    ax0.set_title(rows[0], fontsize=20)


    # True IP
    im_true = ax1.imshow(real_seismic[:, 0, :].T, cmap='gray', aspect='auto', vmin=real_seismic.min(), vmax=real_seismic.max(),
                            extent=data_extent
                            )


    ax1.set_ylabel("Time (s)", fontsize=15)
    ax1.set_xlabel("Distance ", fontsize=15) 
    ax1.set_title(rows[1], fontsize=20)
    ax1.tick_params(axis='both', labelsize=14)


    # Absolute difference
    diff = abs(real_seismic[:, 0, :].T - predicted_seismic[:, 0, :].T)
    ax2.imshow(diff, cmap='gray', aspect='auto',
                extent=data_extent
                )
    ax2.set_ylabel("Time (s)", fontsize=15)
    ax2.set_xlabel("Distance (m)", fontsize=15) 
    ax2.set_title(rows[2], fontsize=20)
    ax2.tick_params(axis='both', labelsize=14)


    # fig.tight_layout()
    plt.savefig(os.path.join(plots_path,"seismic_comparison.png"))
    plt.savefig(os.path.join(plots_path,"seismic_comparison.png"))



def make_inference_plots(config: ExperimentConfig, ckpt='best'):

    if config.model_type=='pinn':
        _, envelope_inference, wavelet_inferece, wavelet_time, seismic_inference, real_impedances, real_seismic, unlabeled_masks, seismic_inference_well_data, freqs, phase = run_inferences_pinn(config.exp, mode='unlabeled', ckpt=ckpt)
        # plot_impedance_inference(config, impedance_inference)
        # plot_seismic_inference(config.exp, seismic_inference)
        plot_seismic_comparison(config, real_seismic, seismic_inference)
        plot_wavelets_inference(config, wavelet_inferece, wavelet_time, phase)
        plot_envelope_inference(config, wavelet_inferece)

        impedance_inference, envelope_inference, wavelet_inferece, wavelet_time, seismic_inference, real_impedances, real_seismic, labeled_masks, seismic_inference_well_data, freqs, phase = run_inferences_pinn(config.exp, mode='labeled', ckpt=ckpt)
        plot_well_logs_inference(config, real_impedances, impedance_inference, labeled_masks)
        plot_impedance_comparison(config, real_impedances, impedance_inference)
        # plot_traces_seismic_inferece(config, real_seismic, seismic_inference, seismic_inference_well_data, labeled_masks)

    elif config.model_type=='nn':
        impedance_inference, real_impedances, labeled_masks = run_inferences_nn(config.exp)
        plot_impedance_comparison(config, real_impedances, impedance_inference)
        plot_well_logs_inference(config, real_impedances, impedance_inference, labeled_masks)



if __name__=='__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=False, default='best')

    args = parser.parse_args()

    config_path = os.path.join("runs", args.exp, "config.yaml")
    config = load_config(config_path)
    config.exp =  os.path.join("runs", args.exp)

    make_inference_plots(config, args.ckpt)
