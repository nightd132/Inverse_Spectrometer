from sklearn.model_selection import train_test_split
import numpy as np
import h5py

def train_val_test_indices_split(n_datapoints):
    indices_set = [i for i in range(n_datapoints)]

    split_indices = {}
    train_val, test = train_test_split(indices_set, test_size=0.15,random_state=42, shuffle=True)
    train, val = train_test_split(train_val, test_size=0.15/0.85 ,random_state=42, shuffle=True)
    # print(train, val, test)
    split_indices["train"] = train
    split_indices["val"] = val
    split_indices["test"] = test
    
    return split_indices

def flip_vertical(image):
    return np.flip(image, axis=0)

def flip_horrizontal(image):
    return np.flip(image, axis=1)

def rot90_augumentation(image, axis):
    return np.rot90(image, axis)

def cutout_augmentation(image):
    pass

def brighness_augementation(image):
    pass

def contrast_jitter(image):
    pass

def gaussian_blur(image):
    pass

def gaussian_noise(image):
    pass