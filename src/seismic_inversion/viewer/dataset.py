"""CPU, memory-mapped bundle loader with statistics fitted on training only.

This loader is separate from the dissertation's historical training protocol.
Use with torch.utils.data.DataLoader; transfer returned batches to device.
"""
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


def _stats(array, masks, indices):
    total = square = count = 0
    for index in indices:
        values = np.asarray(array[index], dtype=np.float64)[masks[index].astype(bool)]
        total += values.sum(); square += (values * values).sum(); count += values.size
    if not count:
        raise ValueError('Nenhuma amostra válida para normalização de treino.')
    mean = total / count
    std = max(float(np.sqrt(max(0, square / count - mean * mean))), 1e-8)
    return float(mean), std


class PreparedBundle:
    def __init__(self, path):
        self.path = Path(path)
        self.metadata = json.loads((self.path / 'metadata.json').read_text(encoding='utf-8'))
        if not self.metadata.get('complete'):
            raise ValueError('Exportação incompleta.')
        if self.metadata.get('well_sampling') == 'native':
            raise ValueError('Perfis na amostragem original em native_wells/. Ative a reamostragem para gerar arrays alinhados ao treino.')
        def load(name):
            return np.load(self.path / f'{name}.npy', mmap_mode='r')
        self.seismic, self.mask = load('seismic'), load('seismic_mask')
        self.labeled_seismic, self.ip, self.labeled_mask = map(load, ('labeled_seismic', 'labeled_impedance', 'labeled_mask'))
        self.indices = {split: load(split + '_idxs') for split in ('train', 'val', 'test')}
        self.unlabeled_indices = load('unlabeled_train_idxs')
        self.seismic_stats = _stats(self.seismic, self.mask, self.unlabeled_indices)
        self.impedance_stats = _stats(self.ip, self.labeled_mask, self.indices['train'])

    def dataset(self, split):
        if split not in ('train', 'val', 'test', 'unlabeled_train'):
            raise ValueError('Split desconhecido.')
        return BundleDataset(self, split)

    def close(self):
        """Release file mappings after all DataLoaders have finished."""
        arrays = [self.seismic, self.mask, self.labeled_seismic, self.ip,
                  self.labeled_mask, self.unlabeled_indices, *self.indices.values()]
        for array in arrays:
            array._mmap.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class BundleDataset(Dataset):
    def __init__(self, bundle, split):
        self.bundle, self.split = bundle, split
        self.indices = bundle.unlabeled_indices if split == 'unlabeled_train' else bundle.indices[split]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        b, i = self.bundle, int(self.indices[item])
        unlabeled = self.split == 'unlabeled_train'
        seismic = np.array((b.seismic if unlabeled else b.labeled_seismic)[i], dtype=np.float32)
        mask = np.array((b.mask if unlabeled else b.labeled_mask)[i], dtype=bool)
        mean, std = b.seismic_stats
        seismic = (seismic - mean) / std
        # Seismic outside the zone is kept when the export retained full traces.
        ip = np.zeros_like(seismic) if unlabeled else np.array(b.ip[i], dtype=np.float32)
        if not unlabeled:
            mean, std = b.impedance_stats
            ip = np.where(mask, (ip - mean) / std, 0).astype(np.float32)
        return torch.from_numpy(seismic), torch.from_numpy(ip), torch.from_numpy(mask)
