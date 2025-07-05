'''
Plots adversarial samples against original samples
'''
import numpy as np
import pandas as pd
import torch
import sys
import time
import matplotlib.pyplot as plt
import seaborn as sns
import pywt

def bayes_thresh(coeffs, eps=1e-8):
    # Bayesian thresholding

    thresholded_coeffs = []
    for _ , detail in enumerate(coeffs[1:]):
        sigma = np.median(np.abs(detail)) / 0.6745
        std_detail = np.std(detail)

        if sigma < eps or std_detail < eps:
            threshold = 0.0
        else:
            threshold = sigma**2 / std_detail

        
        thresholded_detail = pywt.threshold(detail, threshold, mode='hard')
        thresholded_coeffs.append(thresholded_detail)
    return [coeffs[0]] + thresholded_coeffs

def wavelet_filter(x, wavelet='haar'):
    T = len(x)
    level = int(np.floor(0.5 * np.log2(T)))
    coeffs = pywt.wavedec(x, wavelet=wavelet, level=level)
    coeffs_thresh = bayes_thresh(coeffs)
    x_filtered = pywt.waverec(coeffs_thresh, wavelet=wavelet)
    return x_filtered[:T]

def apply_wavelet_filtering(tensor, wavelet):
    #Applies wavelet filtering to each sample in a 3D PyTorch tensor [N, T, 1]
    
    N, T, C = tensor.shape
    assert C == 1, "Expected univariate time series (last dim = 1)"
    
    tensor_np = tensor.squeeze(-1).cpu().numpy()  # shape: [N, T]
    
    # Apply filtering to each sample
    filtered_np = np.array([wavelet_filter(sample, wavelet) for sample in tensor_np])
    
    # Convert back to torch and reshape to [N, T, 1]
    filtered_tensor = torch.from_numpy(filtered_np).float().unsqueeze(-1)
    
    return filtered_tensor

def plot_og_vs_filtered(raw_data, filtered_data,  i, save_location):
    # Flatten the tensors to 1D arrays
    y1 = raw_data.squeeze().numpy()
    y2 = filtered_data.squeeze().numpy()

    # Time axis
    t = np.arange(0, 1200) * 0.1  # seconds

    # Plot
    plt.figure(figsize=(7, 5))
    plt.plot(t[150:200], y1[150:200], color='green', label='Raw Light Curve')
    plt.plot(t[150:200], y2[150:200], color='orange', label='Filtered Light Curve')
    plt.xlabel('Time (s)')
    plt.ylabel('Apparent Magnitude (Normalized)')
    plt.title('Raw vs. Wavelet Filtered Sample (Haar)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()  
    plt.savefig(save_location + f"sample_{i}_{wavelet}.png", dpi=400)


X_test_path = '/home/anne/scripts/fgsm/data/X_test.pt'
y_test_path = '/home/anne/scripts/fgsm/data/y_test_og.pt'
X_train_path = '/home/anne/scripts/fgsm/data/X_train.pt'
y_train_path = '/home/anne/scripts/fgsm/data/y_train.pt'

wavelet = 'haar' #db2 or haar
window_size = 'haar'
model = 'lstm'
idx = 12


plot_location = f'/home/anne/scripts/fgsm/adv_sample_gen/plots/defended_{window_size}/'
sample_loc = f'/home/anne/scripts/fgsm/adv_sample_gen/defended_{window_size}/results_{model}/'


plot_location= f'/home/anne/scripts/fgsm/defense_methods/results_{wavelet}/'

raw = torch.load(sample_loc + f'adv_samples0_{model}.pt').detach().numpy()[idx]
raw = torch.from_numpy(raw).unsqueeze(0)  # Add batch dimension
print('Raw sample shape: ', raw.shape)

# Apply wavelet filtering (e.g., with Daubechies-2 or Haar)
print(f'Applying wavelet filtering with {wavelet} wavelet')
filtered = apply_wavelet_filtering(raw, wavelet=wavelet) 

print(f'Wavelet data shape: {filtered.shape}')


plot_og_vs_filtered(raw, filtered, idx, plot_location) #plot original vs filtered data

