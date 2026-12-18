from seismic_inversion.models.inversion_model import InverseModel
from seismic_inversion.data.dataloaders import *
from seismic_inversion.models.convolutional_forward_model import ConvolutionalForwardModel
from seismic_inversion.models.evaluate import *
from seismic_inversion.utils.utils import * 
from seismic_inversion.utils.visualization import *
from seismic_inversion.inference.inference import *
from torch.utils import data
from seismic_inversion.models.grad_norm import *
from torch import nn
from itertools import cycle
import torch
import yaml
import argparse
from pathlib import Path
import os
from datetime import datetime
import numpy as np
from copy import deepcopy
import wandb


random_seed=31
torch.manual_seed(random_seed)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(random_seed)
np.random.seed(random_seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def train_epoc_pinn(
        epoch,
        labeled_loader: data.DataLoader, 
        unlabeled_loader: data.DataLoader,
        seismic_normalization,
        impedance_normalization, 
        inverse_net: InverseModel, 
        forward_model: ConvolutionalForwardModel,
        seismic_criterion: PinnLoss, 
        property_criterion: PinnLoss, 
        optimizer, 
        alpha,
        beta,
        gamma,
        use_grad_norm: bool = False,
        gradnorm=None,
        optimizer_weights=None,
        should_update_gradnorm = False
    ):
    
    labeled_iter = cycle(labeled_loader)
    
    epoch_loss_hist = []
    property_loss_hist = []
    seismic_loss_hist = []
    wavelet_loss_hist = []
    
    # Initialize gradient accumulations for plotting/logging
    epoch_gradients = {"Gp": 0, "Gs": 0, "Gw": 0}
    num_grad_batches = 0

    # an epoch is defined by looping the unlabeled data
    for unlabeled_seismic, _, unlabeled_seismic_mask in unlabeled_loader:
            
        labeled_seismic, labeled_impedance, labeled_mask = next(labeled_iter)


        # supervised training
        predicted_labeled_impedance, _ = inverse_net(labeled_seismic)
        x_labeled = inverse_net.last_shared_representation

        # labeled_mask_idxs = torch.where(labeled_mask==1)
        # property_loss = criterion(predicted_labeled_impedance[labeled_mask_idxs],labeled_impedance[labeled_mask_idxs])
        property_loss = property_criterion(predicted_labeled_impedance, labeled_impedance, labeled_mask)


        # unsupervised training
        predicted_unlabeled_impedance, wavelet_paramns = inverse_net(unlabeled_seismic)
        x_unlabeled = inverse_net.last_shared_representation

        envelope = wavelet_paramns[0]
        phase = wavelet_paramns[1]
        sigma = wavelet_paramns[2]

        wavelet_time, wavelet, freqs = forward_model.generate_wavelet(envelope, phase)

        # unormalize the impedance to get a wavelet with real amplitude
        predicted_unlabeled_impedance = impedance_normalization.unnormalize(predicted_unlabeled_impedance)
        predicted_rc, predicted_seismic = forward_model.forward(predicted_unlabeled_impedance, wavelet)
        
        # fix data sizes to match the synthetic seismic tht has length-1 becouse of the RC calculation
        unlabeled_seismic = unlabeled_seismic[:,:,:-1]
        unlabeled_seismic_mask =  unlabeled_seismic_mask[:,:,:-1]

        # normalize data again to match the normalized seismic
        predicted_seismic = seismic_normalization.normalize(predicted_seismic)

        # unlabeled_mask_idxs = torch.where(unlabeled_seismic_mask==1)    
        # seismic_loss = criterion(predicted_seismic[unlabeled_mask_idxs], unlabeled_seismic[unlabeled_mask_idxs])
        # seismic_loss = compute_seismic_loss(predicted_seismic[unlabeled_mask_idxs], unlabeled_seismic[unlabeled_mask_idxs])
        seismic_loss = seismic_criterion(predicted_seismic, unlabeled_seismic, unlabeled_seismic_mask)

        # wavelet loss
        normalized_frequencies = torch.linspace(0,1,envelope.shape[-1], device='cuda').expand(envelope.shape)
        normalized_envelope = envelope/(envelope.sum(dim=2, keepdim=True))
        wavelet_loss = torch.sum(normalized_frequencies*normalized_envelope, dim=2).mean()
        
        # Keep unscaled losses for GradNorm
        unscaled_property_loss = property_loss
        unscaled_seismic_loss = seismic_loss
        unscaled_wavelet_loss = wavelet_loss

        if use_grad_norm:
            if should_update_gradnorm:
                losses_tensor = torch.stack([unscaled_property_loss, unscaled_seismic_loss, unscaled_wavelet_loss])
                
                # Capture initial losses weights on the absolute first batch of training,
                # ensuring they are recorded with weight = 1 (unscaled)
                if gradnorm.initial_losses is None:
                    gradnorm.initial_losses = losses_tensor.detach()

                loss = torch.sum(gradnorm.weights.detach() * losses_tensor)
                
                w = gradnorm.weights.detach()

                property_loss_val = (w[0] * unscaled_property_loss)
                seismic_loss_val = (w[1] * unscaled_seismic_loss)
                wavelet_loss_val = (w[2] * unscaled_wavelet_loss)
            
                # Clear weight gradients
                optimizer_weights.zero_grad()
                
                # Compute the gradnorm loss using the activation tensors of shared representations
                shared_params = [x_labeled]
                gradnorm_loss, grad_norms, target_grad_norms = gradnorm.compute_gradnorm_loss(losses_tensor, shared_params)
                

                # Backward pass for the gradnorm weights
                gradnorm_loss.backward()
                
                # Update the gradnorm weights
                optimizer_weights.step()
                gradnorm.renormalize_weights()

                for i, k in enumerate(epoch_gradients.keys()):
                    epoch_gradients[k] += grad_norms[i].item()
                num_grad_batches += 1
                

            else:
                w = gradnorm.weights.detach()
                property_loss = w[0] * unscaled_property_loss
                seismic_loss = w[1] * unscaled_seismic_loss
                wavelet_loss = w[2] * unscaled_wavelet_loss
                loss = property_loss + seismic_loss + wavelet_loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        
        else:
            property_loss = alpha * unscaled_property_loss
            seismic_loss = beta * unscaled_seismic_loss
            wavelet_loss = gamma * unscaled_wavelet_loss
            loss = property_loss + seismic_loss + wavelet_loss
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        property_loss_val = property_loss.item()
        seismic_loss_val = seismic_loss.item()
        wavelet_loss_val = wavelet_loss.item()


        epoch_loss_hist.append(loss.item())
        seismic_loss_hist.append(seismic_loss_val)
        property_loss_hist.append(property_loss_val)
        wavelet_loss_hist.append(wavelet_loss_val)
    
    
    if (should_update_gradnorm) and num_grad_batches > 0 and use_grad_norm:
        w = [a.item() for a in gradnorm.weights.detach()]
        gradients = {k: v / num_grad_batches for k, v in epoch_gradients.items()}
        # gradients["epoch"] =  epoch
        epoch_grad_weights = {"Wp": w[0], "Ws": w[1], "Ww": w[2]}
    else:
        gradients = None
        epoch_grad_weights = None
    
    return np.mean(epoch_loss_hist), np.mean(property_loss_hist), np.mean(seismic_loss_hist), np.mean(wavelet_loss_hist), gradients, epoch_grad_weights

def train_epoc_nn(
        labeled_loader: data.DataLoader, 
        inverse_net: InverseModel, 
        property_criterion: PinnLoss, 
        optimizer, 
        alpha,
    ):
    
    
    epoch_loss_hist = []
            
    for labeled_seismic, labeled_impedance, labeled_mask in labeled_loader:
    
        # supervised training
        predicted_labeled_impedance, _ = inverse_net(labeled_seismic)

        predicted_labeled_impedance *= labeled_mask
        labeled_impedance *= labeled_mask

        property_loss = property_criterion(predicted_labeled_impedance,labeled_impedance, labeled_mask)

        loss = alpha*property_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss_hist.append(loss.item())
    
    return np.mean(epoch_loss_hist)

def train(wandb_run, config: ExperimentConfig, use_grad_norm: bool = False):

    # --- data ---
    labeled_seismic_path = config.data_labeled_seismic_path
    labeled_impedance_path = config.data_labeled_impedance_path
    unlabeled_seismic_path = config.data_unlabeled_seismic_path
    labeled_mask_path = config.data_labeled_mask_path
    unlabeled_mask_path = config.data_unlabeled_mask_path

    # --- splits ---
    train_idx_path = config.splits_train
    test_idx_path = config.splits_test

    # --- model ---
    unlabeled_batch = config.model_unlabeled_batch
    labeled_batch = config.model_labeled_batch
    n_epochs = config.model_n_epochs
    alpha = config.model_alpha
    beta = config.model_beta
    gamma = config.model_gamma
    model_type = config.model_type
    in_channels = config.model_in_channels

    # --- wavelet ---
    dt_s = config.wavelet_dt_s
    duration_s = config.wavelet_duration_s
    wavelet_spectrum_length = config.wavelet_spectrum_length
    wavelet_length = config.wavelet_length


    # create loaders
    labeled_loader, seismic_normalization, impedance_normalization = create_labeled_train_loader(
        labeled_seismic_path,
        labeled_impedance_path,
        unlabeled_seismic_path,
        labeled_mask_path, 
        unlabeled_mask_path,
        train_idx_path,
        labeled_batch
    )

    unlabeled_loader, _ = create_unlabeled_train_loader(
        unlabeled_seismic_path,
        unlabeled_mask_path,
        unlabeled_batch
        )

    labeled_test_loader = create_labeled_test_loader(
        labeled_seismic_path,
        labeled_impedance_path,
        unlabeled_seismic_path,
        labeled_mask_path, 
        unlabeled_mask_path,
        test_idx_path,
        labeled_batch
    )

    # prepare network
    seismic_criterion = MaskedTraceMAELoss(True)
    property_criterion = MaskedTraceMAELoss()
    net = InverseModel(
        in_channels,
        model=model_type,
        wavelet_output=wavelet_spectrum_length,
    )
    if torch.cuda.is_available():
        net.cuda()

    optimizer = net.optimizer
    forwad_model = ConvolutionalForwardModel(dt_s, duration_s, in_channels, wavelet_length)


    #gradNorm
    gradnorm = None
    optimizer_weights = None
    if use_grad_norm:
        gradnorm = GradNormBalancer(
            num_losses=3,
            alpha=0.1,
            weights=torch.tensor([alpha,beta,gamma]),
            loger=wandb_run
        ).to(device)
        optimizer_weights = torch.optim.Adam(gradnorm.parameters(), lr=3e-4)


    # w = len(labeled_loader)*4/(len(unlabeled_loader)*unlabeled_batch)
    # config.model_beta = w
    # config.model_gamma = w
    # config.config = update_config_dict(config)

    best_corr = -9999
    best_r2 = -99999
    best_eval = 9999

    gradnorm_epoch = 1



    for epoch in range(n_epochs):

        net.train()
        if model_type == 'pinn':

            gradients, grad_weights = gradnorm.gadnorm_forward(net,forwad_model,
                                                               labeled_loader, unlabeled_loader,
                                                               property_criterion,seismic_criterion,
                                                                impedance_normalization,seismic_normalization, 
                                                                optimizer_weights)
        
            epoch_loss, property_loss, seismic_loss, wavelet_loss, _, __ = train_epoc_pinn(
                epoch, labeled_loader, unlabeled_loader,
                seismic_normalization, impedance_normalization,
                net, forwad_model, seismic_criterion, property_criterion,
                optimizer, alpha, beta, gamma,
                use_grad_norm=use_grad_norm,
                gradnorm=gradnorm,
                optimizer_weights=optimizer_weights,
            )

            if gradients is not None:
                # save_gradients(config.exp, epoch, gradients)

                log = {**{"epoch": epoch,
                        "Loss": epoch_loss,
                        "Lp": property_loss,
                        "Ls": seismic_loss,
                        "Lw": wavelet_loss},
                        **gradients,
                        **grad_weights}
            else:

                log = {"epoch": epoch,
                        "Loss": epoch_loss,
                        "Lp": property_loss,
                        "Ls": seismic_loss,
                        "Lw": wavelet_loss}

            wandb_run.log(log)

        elif model_type == 'nn':
            epoch_loss = train_epoc_nn(labeled_loader, net, property_criterion, optimizer, alpha)
            property_loss = seismic_loss = wavelet_loss = 0

            log = {"epoch": epoch,
                    "Loss": epoch_loss}
            wandb_run.log(log)


        if epoch%5==0 or epoch==n_epochs-1:
            eval_corr, eval_r2, eval_loss, real_lp, real_ls = model_eval(net, forwad_model, gradnorm, labeled_test_loader, impedance_normalization,
                                                                         seismic_normalization, seismic_criterion, property_criterion, use_grad_norm, config)

            wandb_run.log({"epoch": epoch, "eval_corr": eval_corr, "eval_r2": eval_r2, "eval_loss": eval_loss,
                           "real_lp": real_lp, "real_ls": real_ls})
            
            if (real_lp) < best_eval:
                is_best=True 
                best_eval = real_lp
            else:
                is_best=False
            save_checkpoint(epoch, net, config, 
                            epoch_loss, property_loss, seismic_loss, wavelet_loss, 
                            eval_r2, eval_corr, is_best)
            


    # plot metrics
    # if model_type=='pinn':
    #     plot_exp_metrics(config.exp, ["loss", "property_loss", "seismic_loss", "wavelet_loss"], "loss")
    #     plot_exp_metrics(config.exp, ["r2","corr"], "metrics")
    # elif model_type == 'nn':
    #     plot_exp_metrics(config.exp, ["loss"], "loss")
    #     plot_exp_metrics(config.exp, ["r2","corr"], "metrics")

    # plot inferences
    make_inference_plots(config)

def kfold_cross_val(config: ExperimentConfig, use_grad_norm: bool = False):

    # --- data ---
    labeled_seismic_path = config.data_labeled_seismic_path
    labeled_impedance_path = config.data_labeled_impedance_path
    unlabeled_seismic_path = config.data_unlabeled_seismic_path
    labeled_mask_path = config.data_labeled_mask_path
    unlabeled_mask_path = config.data_unlabeled_mask_path

    # --- splits ---
    train_idx_path = config.splits_train
    test_idx_path = config.splits_test

    # --- model ---
    unlabeled_batch = config.model_unlabeled_batch
    labeled_batch = config.model_labeled_batch
    n_epochs = config.model_n_epochs
    alpha = config.model_alpha
    beta = config.model_beta
    gamma = config.model_gamma
    model_type = config.model_type
    in_channels = config.model_in_channels

    # --- wavelet ---
    dt_s = config.wavelet_dt_s
    duration_s = config.wavelet_duration_s
    wavelet_spectrum_length = config.wavelet_spectrum_length
    wavelet_length = config.wavelet_length

    unlabeled_loader, _ = create_unlabeled_train_loader(
        unlabeled_seismic_path,
        unlabeled_mask_path,
        unlabeled_batch
        )

    exp = config.exp

    corr_hist = []
    r2_hist = []

    k = 1
    for labeled_train, labeled_val, seismic_normalization, impedance_normalization in create_labeled_kfold_loaders(
            labeled_seismic_path,
            labeled_impedance_path,
            unlabeled_seismic_path,
            labeled_mask_path, 
            unlabeled_mask_path,
            train_idx_path,
            labeled_batch
        ):



        config.exp = os.path.join(exp, f"fold_{k}")
    
        # prepare network
        criterion = nn.MSELoss()
        net = InverseModel(
            in_channels,
            model=model_type,
            wavelet_output=wavelet_spectrum_length,
        )
        if torch.cuda.is_available():
            net.cuda()

        optimizer = net.optimizer
        forward_model = ConvolutionalForwardModel(dt_s, duration_s, in_channels, wavelet_length)

        #gradNorm
        gradnorm = None
        optimizer_weights = None
        if use_grad_norm:
            gradnorm = GradNormBalancer(
                num_losses=3,
                alpha=1.5
            ).to(device)
            optimizer_weights = torch.optim.Adam(gradnorm.parameters(), lr=1e-3)

        net.train()

        best_corr = -9999999
        best_r2 = -9999
        best_metric = -99999
        for epoch in range(n_epochs):
            if model_type=='pinn':
                epoch_loss, property_loss, seismic_loss, wavelet_loss, gradients = train_epoc_pinn(
                    epoch, labeled_train, unlabeled_loader, seismic_normalization,
                    impedance_normalization, net, forward_model, criterion,
                    optimizer, alpha, beta, gamma,
                    use_grad_norm=use_grad_norm,
                    gradnorm=gradnorm,
                    optimizer_weights=optimizer_weights
                )
            elif model_type=='nn':
                epoch_loss = train_epoc_nn(labeled_train, net, criterion, optimizer, alpha)
            
            eval_corr, eval_r2 = model_eval(net, labeled_val, 'cpu')
            net.train()

            if epoch%20==0 or epoch==n_epochs-1:
                if (eval_corr+eval_r2) > best_metric:
                    is_best=True 
                    best_corr = eval_corr
                    best_r2 = eval_r2
                    best_metric = eval_r2+eval_corr
                else:
                    is_best=False
                save_checkpoint(epoch, net, config, 
                                epoch_loss, property_loss, seismic_loss, wavelet_loss, 
                                eval_r2, eval_corr, is_best)
                if gradients is not None:
                    save_gradients(config.exp, epoch, gradients)
        
        # plot_exp_metrics(exp_path, ['loss', 'property_loss'])
        # plot_exp_metrics(exp_path, ['loss', 'property_loss','seismic_loss', 'wavelet_loss'])
        k+=1
        corr_hist.append(best_corr)
        r2_hist.append(best_r2)
        
        # plot metrics
        plot_exp_metrics(config.exp, ["loss", "property_loss", "seismic_loss", "wavelet_loss"], "loss")
        plot_exp_metrics(config.exp, ["r2","corr"], "metrics")
        
        # plot inferences
        make_inference_plots(config)
        
    avg_corr = np.mean(corr_hist)
    avg_r2 = np.mean(r2_hist)
    print(f"[cross-val resuts] avg_corr={avg_corr:.4f} | avg_r2={avg_r2:.4f}")
    
    return avg_corr, avg_r2

def get_random_config(config: ExperimentConfig):
    c = deepcopy(config)
    
    c.model_alpha = np.random.uniform(0.055, 0.095)
    c.model_beta = np.random.uniform(0.3, 0.95)
    c.model_gamma = np.random.uniform(0.001, 0.003)
    # c.model_unlabeled_batch = int(np.random.choice([50,100,200,300]))
    c.config = update_config_dict(c)
    return c


def search_paramns(config: ExperimentConfig, use_grad_norm: bool = False):

    csv_path = os.path.join(config.exp, "search_results.csv")
    write_header = not os.path.exists(csv_path)
    exp = config.exp

    for i in range(200):

        config.exp = os.path.join(exp, f"search_{i}")
        config: ExperimentConfig = get_random_config(config)
        print(f"[param seach {i}] alpha={config.model_alpha} | beta={config.model_beta} | gamma={config.model_gamma} | batch={config.model_unlabeled_batch}")
        corr, r2 = kfold_cross_val(config, use_grad_norm=use_grad_norm)
        print(f"[seach {i} result] avg_corr={corr:.4f} | avg_r2={r2:.4f}")

        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)

            if write_header:
                writer.writerow(["run", "alpha", "beta", "gamma", "batch", "corr", "r2"])
                write_header=False

            writer.writerow([i, config.model_alpha,config.model_beta,config.model_gamma, config.model_unlabeled_batch, corr, r2])

def load_yaml(file):
    path = Path(f"configs/{file}")
    with open(path, "r") as f:
        return yaml.safe_load(f)


if __name__=='__main__':

    os.makedirs("runs", exist_ok=True)

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--exp", type=str, required=False, default=datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    parser.add_argument("--mode", type=str, required=True, help="'tune' or 'train'")
    parser.add_argument("--use_grad_norm", action="store_true", help="Use GradNorm to balance losses")
    args = parser.parse_args()
    
    config = load_config(f"configs/{args.config}")
    config.exp = os.path.join("runs", args.exp)

    if os.path.exists(config.exp):
        shutil.rmtree(config.exp)

    run = wandb.init(
        # Set the wandb entity where your project will be logged (generally your team name).
        entity="anthony-bet-universidade-federal-de-santa-catarina",
        # Set the wandb project where this run will be logged.
        project="pinns-seismic-inversion2",
        # Track hyperparameters and run metadata.
        name = args.exp,
        config={
            "name": args.exp,
            "exp": args.exp,
            "config": args.config,
            "use_gradnorm": args.use_grad_norm,
        },
    )



    if args.mode=='train':
        train(run, config, use_grad_norm=args.use_grad_norm)
    elif args.mode=='tune':
        search_paramns(config, use_grad_norm=args.use_grad_norm)
    # kfold_cross_val(config)
