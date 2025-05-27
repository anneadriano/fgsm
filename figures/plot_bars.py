'''
Plot bar graphs of the adversarial testing results
takes the accuracy from the most effective epsilon value when testing on surogate models
'''

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

save_loc = '/home/anne/scripts/depAI_proj/figures/'

# Data
types = ['perturbed & undefended', 'wf-db2', 'wf-haar', 'maf-30', 'maf-60']
fcn_accuracies = []
lstm_accuracies = [62.79, 62.70, 58.89, 48.30, 68.62]

# Define fixed colors for each adversarial type
colors = {
    'perturbed & undefended': '#FFB347',     # orange
    'wf-db2': '#E57373',    # red
    'wf-haar': '#64B5F6',   # blue
    'maf-30': '#81C784',     # green
    'maf-60': '#FFD54F'      # yellow
}

x = np.arange(2)  # Two groups: FCN and LSTM
width = 0.10
offsets = np.linspace(-width*2, width*2, len(types))

# Plot
plt.figure(figsize=(8, 4))
for i, label in enumerate(types):
    plt.bar(x[0] + offsets[i], fcn_accuracies[i], width=width, color=colors[label], label=label if x[0] == 0 else "", alpha=0.9)
    plt.bar(x[1] + offsets[i], lstm_accuracies[i], width=width, color=colors[label], alpha=0.9)

# 50% horizontal line
plt.axhline(73, color='green', linestyle='--', linewidth=1, label='unperturbed & undefended')

# Axis and legend
plt.xticks(ticks=x, labels=['FCN-FGSM Samples', 'LSTM-FGSM Samples'])
plt.ylabel('Model Accuracy [%]')
plt.xlabel('Surrogate Model')
plt.title('LSTM-FCN Performances by Defense Type')
plt.legend(title='Defense Type', fontsize='small')
plt.grid(axis='y', linestyle=':', alpha=0.5)
plt.tight_layout()
plt.savefig(save_loc + 'performance_bars.png', dpi=400)