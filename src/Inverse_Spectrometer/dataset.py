from torch.utils.data import Dataset
import h5py
import torch
import numpy as np

class SpectrometerDataSet(Dataset):
    def __init__(self, h5_path, indices):
        self.path = h5_path
        self.indices = np.sort(np.asarray(indices))
        self.file = None

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        if self.file is None:
            self.file = h5py.File(self.path, "r")
        real_idx = self.indices[index]
        image = torch.tensor(self.file["X"][real_idx], dtype=torch.float32)
        target = torch.tensor(self.file["Y"][real_idx], dtype=torch.float32)
        return image.unsqueeze(0), target

class InMemoryDataset(Dataset):
    def __init__(self, h5_path, indices):
            self.path = h5_path
            self.indices = np.asarray(indices)
            with h5py.File(h5_path, "r") as f:
                X = f["X"][:]
                Y = f["Y"][:]
            self.X = torch.from_numpy(X[self.indices]).float().unsqueeze(1)
            self.Y = torch.from_numpy(Y[self.indices]).float()
            del X, Y
    
    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.X[index], self.Y[index]