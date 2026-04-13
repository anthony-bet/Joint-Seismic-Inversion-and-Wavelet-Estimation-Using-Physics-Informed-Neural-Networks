import torch
from seismic_inversion.models.inversion_model import InverseModel
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt

@torch.no_grad()
def model_eval(inverse_net: InverseModel, data: DataLoader, device='cuda'):

    inverse_net.eval()
    corr_hist = []
    r2_hist = []
    
    
    for labeled_seismic, labeled_impedance, labeled_mask in data:

        # supervised training
        predicted_labeled_impedance, _ = inverse_net(labeled_seismic)

        # get non zero values from mask
        idxs = torch.where(labeled_mask==1)

        corr, r2 = metrics(labeled_impedance[idxs], predicted_labeled_impedance[idxs])
        corr_hist.append(corr)
        r2_hist.append(r2)

    corr_hist = np.array(corr_hist)
    r2_hist = np.array(r2_hist)

    return corr_hist.mean(), r2_hist.mean()


    
def metrics(y,x):
    #x: reference signal
    #y: estimated signal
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