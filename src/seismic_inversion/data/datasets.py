import numpy as np
import torch
from torch.utils.data import Dataset

class Normalization:
    def __init__(self, mean_val=None,std_val=None):
        self.mean_val = mean_val
        self.std_val = std_val

    def normalize(self, x):
        return (x-self.mean_val)/self.std_val

    def unnormalize(self, x):
        return x*self.std_val + self.mean_val

class LabeledDataset(Dataset):
    def __init__(
        self,
        labeled_seismic_path,
        labeled_impedance_path,
        unlabeled_seismic_path,
        labeled_mask_path,
    ):
        # -------------------------------------------------
        # 1. Load all arrays into RAM
        # -------------------------------------------------
        self.labeled_seis = np.load(labeled_seismic_path)      # labeled seismic data
        self.labeled_ip = np.load(labeled_impedance_path)      # labeled impedance data
        self.unlabeled_seis = np.load(unlabeled_seismic_path)    # unlabeled seismic/impedance data
        self.labeled_mask = np.load(labeled_mask_path)         # mask for labeled samples
        
        # -------------------------------------------------
        # 2. Convert numpy arrays into PyTorch tensors
        # -------------------------------------------------
        self.labeled_seis = torch.from_numpy(self.labeled_seis).float()
        self.labeled_ip = torch.from_numpy(self.labeled_ip).float()
        self.unlabeled_seis = torch.from_numpy(self.unlabeled_seis).float()

        # Masks remain float/bool (0/1)
        self.labeled_mask = torch.from_numpy(self.labeled_mask).float()

        # 3. Detect device (CUDA if available)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 4. Move everything to the device (CPU or GPU)
        self.labeled_seis = self.labeled_seis.to(self.device)
        self.labeled_ip = self.labeled_ip.to(self.device)
        self.unlabeled_seis = self.unlabeled_seis.to(self.device)
        self.labeled_mask = self.labeled_mask.to(self.device)

        # 5. Compute mean/std for:
        #    - Unlabeled seismic data (unlabeled_seis)
        #    - Labeled impedance data (labeled_ip)
        self.unlabeled_seis_mean = self.unlabeled_seis.mean()
        self.unlabeled_seis_std = self.unlabeled_seis.std().clamp_min(1e-8)

        self.impedance_mean = self.labeled_ip.mean()
        self.impedance_std = self.labeled_ip.std().clamp_min(1e-8)

        self.seismic_normalization = Normalization(self.unlabeled_seis_mean, 
                                                   self.unlabeled_seis_std)
        
        self.impedance_normalization = Normalization(self.impedance_mean,
                                                     self.impedance_std)

        # 6. Normalize all continuous data
        self.labeled_seis = self.seismic_normalization.normalize(self.labeled_seis)
        self.labeled_ip = self.impedance_normalization.normalize(self.labeled_ip)


    def __len__(self):
        # The dataset length is defined by the labeled samples
        return self.labeled_seis.shape[0]

    def __getitem__(self, idx):
        # Return a structured dictionary for clarity
        return (
            self.labeled_seis[idx],
            self.labeled_ip[idx],
            self.labeled_mask[idx],
        )
    
class UnlabeledDataset(Dataset):
    def __init__(
        self,
        unlabeled_seismic_path,
        unlabeled_mask_path,
    ):
        # 1. Load all arrays into RAM
        self.unlabeled_seis = np.load(unlabeled_seismic_path)    # unlabeled seismic/impedance data
        self.unlabeled_mask = np.load(unlabeled_mask_path)     # mask for unlabeled samples
        
        # 2. Convert numpy arrays into PyTorch tensors
        self.unlabeled_seis = torch.from_numpy(self.unlabeled_seis).float()

        # Masks remain float/bool (0/1)
        self.unlabeled_mask = torch.from_numpy(self.unlabeled_mask).float()

        # 3. Detect device (CUDA if available)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 4. Move everything to the device (CPU or GPU)
        self.unlabeled_seis = self.unlabeled_seis.to(self.device)
        self.unlabeled_mask = self.unlabeled_mask.to(self.device)

        # 5. Compute mean/std for:
        #    - Unlabeled seismic data (unlabeled_seis)
        #    - Labeled impedance data (labeled_ip)
        self.unlabeled_seis_mean = self.unlabeled_seis.mean()
        self.unlabeled_seis_std = self.unlabeled_seis.std().clamp_min(1e-8)

        self.seismic_normalization = Normalization(self.unlabeled_seis_mean, 
                                                   self.unlabeled_seis_std)
        
        # 6. Normalize all continuous data
        #    - Seismic (labeled + unlabeled) use seismic stats
        #    - Impedance uses impedance stats
        self.unlabeled_seis = self.seismic_normalization.normalize(self.unlabeled_seis)


    def __len__(self):
        # The dataset length is defined by the labeled samples
        return self.unlabeled_seis.shape[0]

    def __getitem__(self, idx):
        # Return a structured dictionary for clarity
        return ( 
            self.unlabeled_seis[idx],
            torch.nan,
            self.unlabeled_mask[idx],
        )