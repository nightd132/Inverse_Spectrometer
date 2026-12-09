import h5py
from data_preprocessing import train_val_test_indices_split
from configs.config import Paths
import numpy as np

def main():
    with h5py.File(Paths.SIMULATION_DATA_DIR) as f:
        num_datapoint = len(f["X"])
    train, val, test = train_val_test_indices_split(num_datapoint)
    np.savez(Paths.SIMULATION_SPLIT_INDICES_DIR, train=train, val=val, test=test)
    with h5py.File(Paths.EXPERIMENT_DATA_DIR) as f:
        num_datapoint = len(f["X"])
    train, val, test = train_val_test_indices_split(num_datapoint)
    np.savez(Paths.EXPERIMENT_SPLIT_INDICES_DIR, train=train, val=val, test=test)

if __name__ == "__main__":
    main()