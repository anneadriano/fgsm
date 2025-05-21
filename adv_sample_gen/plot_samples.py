'''
Plots adversarial samples against original samples
'''

import torch
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

def plot_samples(samples, save_loc, idx, labels, model):

    if model == 'fcn':
        mod = 'FCN'
    elif model == 'lstm':
        mod = 'LSTM'

    sns.set_palette("tab20c")
    t = np.arange(0, 1200) * 0.1
    for i in range(samples.shape[0]):
        plt.plot(t[:25], samples[i, :25], label=f"\u03B5 = {labels[i]}")
    
    plt.legend(fontsize='small')
    plt.title(f"Light curve with varying FGSM perturbation strength (\u03B5) - {mod}")
    plt.xlabel("Time [s]")
    plt.ylabel('Apparent Magnitude (Normalized)')
    plt.show()

    plt.savefig(save_loc + f'LC_idx{idx}_varying_eps_{model}.png', dpi=400)

    return

model = 'lstm'
model_type = 'undefended'
window_size = 30

if model_type == 'defended':
    plot_location = f'/home/anne/scripts/depAI_proj/adv_sample_gen/plots/{model_type}_{window_size}/'
    sample_loc = f'/home/anne/scripts/depAI_proj/adv_sample_gen/{model_type}_{window_size}/results_{model}/'
else: 
    plot_location = f'/home/anne/scripts/depAI_proj/adv_sample_gen/plots/{model_type}/'
    sample_loc = f'/home/anne/scripts/depAI_proj/adv_sample_gen/{model_type}/results_{model}/'

idx = 0
samples_to_plot = []
labels = [0.0, 0.001, 0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
labels = [0.0, 0.01, 0.1, 0.25, 0.5]
labels_idx = [0, 2, 4, 7, 12]

# Goes through all epsilon values to collect the samples at index idx
for i, eps in enumerate(labels):
    samples = torch.load(sample_loc + f'adv_samples{i}_{model}.pt')
    np_samples = samples.detach().numpy()

    # print(samples.shape)
    # print(samples[idx].shape)
    # print(type(samples[idx]))

    samples_to_plot.append(np_samples[idx])


samples_to_plot = np.squeeze(np.array(samples_to_plot))
print(samples_to_plot.shape)
print(samples_to_plot[0].shape)

plot_samples(samples_to_plot, plot_location, idx, labels, model)

