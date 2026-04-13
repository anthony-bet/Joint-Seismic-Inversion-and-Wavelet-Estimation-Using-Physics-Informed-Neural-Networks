from seismic_inversion.data.datasets import LabeledDataset, UnlabeledDataset
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import KFold
import numpy as np

def create_unlabeled_train_loader(
        unlabeled_seismic_path,
        unlabeled_mask_path,
        batch_size,
        N = None
        ):
        
    dataset = UnlabeledDataset(
        unlabeled_seismic_path,
        unlabeled_mask_path,
    )

    dataset_size = len(dataset)

    if N is not None:
        assert N<=dataset_size
    else:
        N = dataset_size
    
    subset_idxs = np.arange(0, dataset_size, dataset_size//N)

    
    unlabeled_subset = Subset(dataset, subset_idxs)

    loader = DataLoader(
        unlabeled_subset,
        batch_size,
        shuffle = True
    )

    return loader, dataset.seismic_normalization

def create_unlabeled_inference_loader(
        unlabeled_seismic_path,
        unlabeled_mask_path,
        batch_size,
        ):
    
    dataset = UnlabeledDataset(
        unlabeled_seismic_path,
        unlabeled_mask_path,
    )

    loader = DataLoader(
        dataset,
        batch_size,
        shuffle = False
    )

    return loader, dataset.seismic_normalization


def create_labeled_train_loader(
        labeled_seismic_path,
        labeled_impedance_path,
        unlabeled_seimisc_path,
        labeled_mask_path,
        unlabeled_mask_path,
        train_idxs_path,
        batch_size
    ):

    train_idxs = np.load(train_idxs_path)

    dataset = LabeledDataset(
        labeled_seismic_path,
        labeled_impedance_path,
        unlabeled_seimisc_path,
        labeled_mask_path,
    )

    train_subset = Subset(dataset, train_idxs)

    print("unlabeled dataset size: ", len(train_subset))

    loader = DataLoader(
        train_subset,
        batch_size,
        shuffle = True
    )

    
    
    return loader, dataset.seismic_normalization, dataset.impedance_normalization


def create_labeled_inference_loader(
        labeled_seismic_path,
        labeled_impedance_path,
        unlabeled_seimisc_path,
        labeled_mask_path,
        unlabeled_mask_path,
        batch_size
    ):

    dataset = LabeledDataset(
        labeled_seismic_path,
        labeled_impedance_path,
        unlabeled_seimisc_path,
        labeled_mask_path,
    )

    loader = DataLoader(
        dataset,
        batch_size,
        shuffle = False
    )
    
    return loader, dataset.impedance_normalization


def create_labeled_test_loader(
        labeled_seismic_path,
        labeled_impedance_path,
        unlabeled_seimisc_path,
        labeled_mask_path,
        unlabeled_mask_path,
        test_idxs_path,
        batch_size
    ):

    test_idxs = np.load(test_idxs_path)
    dataset = LabeledDataset(
        labeled_seismic_path,
        labeled_impedance_path,
        unlabeled_seimisc_path,
        labeled_mask_path,
    )

    test_subset = Subset(dataset, test_idxs)

    loader = DataLoader(
        test_subset,
        batch_size,
        shuffle = False
    )
    
    return loader


def create_labeled_kfold_loaders(
    labeled_seismic_path,
    labeled_impedance_path,
    unlabeled_seismic_path,
    labeled_mask_path,
    unlabeled_mask_path,
    cv_idxs_path,
    batch_size,
    k=3,
):
    """Create k-fold dataloaders for cross validation."""

    cv_idxs = np.load(cv_idxs_path)

    # Load full dataset once
    dataset = LabeledDataset(
        labeled_seismic_path,
        labeled_impedance_path,
        unlabeled_seismic_path,
        labeled_mask_path,
    )

    kf = KFold(n_splits=k, shuffle=True, random_state=42)

    for train_idx, val_idx in kf.split(cv_idxs):
        train_subset = Subset(dataset, train_idx)
        val_subset = Subset(dataset, val_idx)

        train_loader = DataLoader(
            train_subset,
            batch_size=batch_size,
            shuffle=False,
        )

        val_loader = DataLoader(
            val_subset,
            batch_size=batch_size,
            shuffle=False,
        )

        yield train_loader, val_loader, dataset.seismic_normalization, dataset.impedance_normalization




