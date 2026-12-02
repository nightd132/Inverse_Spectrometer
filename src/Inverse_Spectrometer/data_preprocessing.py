from sklearn.model_selection import train_test_split
import numpy as np
import h5py
from scipy.ndimage import gaussian_filter, rotate

def train_val_test_indices_split(n_datapoints):
    indices_set = [i for i in range(n_datapoints)]

    train_val, test = train_test_split(indices_set, test_size=0.15,random_state=42, shuffle=True)
    train, val = train_test_split(train_val, test_size=0.15/0.85 ,random_state=42, shuffle=True)
    # print(train, val, test)

    return train, val, test

def cutout_augmentation(image, max_frac=0.2):
    h, w = image.shape
    ch = np.random.randint(1, max(2, int(h * max_frac)))
    cw = np.random.randint(1, max(2, int(w * max_frac)))
    y = np.random.randint(0, h - ch + 1)
    x = np.random.randint(0, w - cw + 1)
    out = image.copy()
    out[y:y + ch, x:x + cw] = 0
    return out

def brightness_augmentation(image, max_delta=0.1):
    return np.clip(image + np.random.uniform(-max_delta, max_delta), 0, None)

def contrast_jitter(image, low=0.8, high=1.2):
    factor = np.random.uniform(low, high)
    mean = image.mean()
    return np.clip((image - mean) * factor + mean, 0, None)

def gaussian_blur(image, sigma_range=(0.5, 1.5)):
    return gaussian_filter(image, sigma=np.random.uniform(*sigma_range))

def gaussian_noise(image, max_std=0.02):
    std = np.random.uniform(0, max_std)
    return np.clip(image + np.random.normal(0, std, image.shape), 0, None)

def hot_pixels(image, max_pixels=10, value=1.0):
    out = image.copy()
    n = np.random.randint(1, max_pixels + 1)
    ys = np.random.randint(0, image.shape[0], n)
    xs = np.random.randint(0, image.shape[1], n)
    out[ys, xs] = value
    return out

AUGMENTATIONS = [
    (gaussian_noise, 0.5),
    (hot_pixels, 0.3),
    (brightness_augmentation, 0.5),
    (contrast_jitter, 0.5),
    (gaussian_blur, 0.3),
    (cutout_augmentation, 0.3),
]

def augment(image):
    """image: 2D numpy array (H, W)."""
    for fn, p in AUGMENTATIONS:
        if np.random.rand() < p:
            image = fn(image)
    return image.astype(np.float32)