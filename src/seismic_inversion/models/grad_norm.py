import torch
import torch.nn as nn
import torch.nn.functional as F
from itertools import cycle




class GradNormBalancer(nn.Module):
    def __init__(self, num_losses, alpha=1.5, weights=None, loger=None):
        super().__init__()

        self.num_losses = num_losses
        self.alpha = alpha
        self.loger=loger
        
        if weights is not None:
            self.weights = nn.Parameter(weights)
        else:
            # Pesos treináveis. Inicialmente todos iguais.
            self.weights = nn.Parameter(torch.ones(num_losses))

        # Loss inicial L_i(0), usada para medir a taxa relativa de treinamento.
        self.initial_losses = None

    def weighted_loss(self, losses):
        """
        losses: tensor com shape [num_losses]
        """
        return torch.sum(self.weights * losses)

    def compute_gradnorm_loss(self, losses, shared_params):
        """
        losses: tensor [num_losses]
        shared_params: parâmetros compartilhados usados para medir os gradientes.
                       Exemplo: última camada compartilhada da rede.
        """

        eps = 1e-8
        shared_params = tuple(shared_params)

        if len(shared_params) == 0:
            raise ValueError("shared_params cannot be empty.")

        if self.initial_losses is None:
            self.initial_losses = (
                losses.detach()
                .clone()
                .clamp_min(eps)
            )

        base_grad_norms = []

        for i, loss_i in enumerate(losses.unbind()):

            grads = torch.autograd.grad(
                outputs=loss_i,
                inputs=shared_params,
                retain_graph=True,
                create_graph=False,
                allow_unused=True
            )

            valid_grads = [
                grad.detach()
                for grad in grads
                if grad is not None
            ]

            if not valid_grads:
                raise RuntimeError(
                    f"Loss {i} is not connected to the selected "
                    "shared parameters."
                )

            squared_norm = sum(
                grad.pow(2).sum()
                for grad in valid_grads
            )

            base_grad_norms.append(
                squared_norm.clamp_min(eps).sqrt()
            )

        base_grad_norms = torch.stack(base_grad_norms)

        # Equivalent to ||∇_W (w_i L_i)|| when w_i >= 0.
        grad_norms = self.weights * base_grad_norms

        # The target must be treated as a constant when updating weights.
        mean_grad_norm = grad_norms.detach().mean()

        loss_ratios = (
            losses.detach().clamp_min(eps)
            / self.initial_losses
        )

        inverse_train_rates = (
            loss_ratios
            / loss_ratios.mean().clamp_min(eps)
        )

        target_grad_norms = (
            mean_grad_norm
            * inverse_train_rates.pow(self.alpha)
        )

        gradnorm_loss = (
            grad_norms - target_grad_norms
        ).abs().sum()

        if self.loger is not None:
            rates = inverse_train_rates.detach()

            self.loger.log({
                "r_p": rates[0].item(),
                "r_s": rates[1].item(),
                "r_w": rates[2].item()
            })

        return (
            gradnorm_loss,
            grad_norms.detach(),
            target_grad_norms.detach()
        )

    def renormalize_weights(self):
        """
        Mantém soma dos pesos igual ao número de losses.
        Isso evita crescimento ou colapso global dos pesos.
        """
        with torch.no_grad():
            self.weights.data.clamp_(min=1e-6)
            self.weights.data = (
                self.num_losses * self.weights.data / self.weights.data.sum()
            )


    def gadnorm_forward(self, inverse_net, forward_model, 
                        labeled_loader, unlabeled_loader,
                        property_criterion,seismic_criterion, 
                        impedance_normalization, seismic_normalization,
                        optimizer_weights):

        labeled_iter = cycle(labeled_loader)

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
            
            losses_tensor = torch.stack([property_loss, seismic_loss, wavelet_loss])

            shared_params = (
                list(inverse_net.cnn.parameters())
                + list(inverse_net.gru.parameters())
            )


            optimizer_weights.zero_grad()
            gradnorm_loss, grad_norms, target_grad_norms = self.compute_gradnorm_loss(losses_tensor,shared_params)

            # Backward pass for the gradnorm weights
            gradnorm_loss.backward()
            
            # Update the gradnorm weights
            optimizer_weights.step()
            self.renormalize_weights()

            for i, k in enumerate(epoch_gradients.keys()):
                epoch_gradients[k] += grad_norms[i].item()
            num_grad_batches += 1

        w = [a.item() for a in self.weights.detach()]
        gradients = {k: v / num_grad_batches for k, v in epoch_gradients.items()}
        epoch_grad_weights = {"Wp": w[0], "Ws": w[1], "Ww": w[2]}

        return gradients, epoch_grad_weights
