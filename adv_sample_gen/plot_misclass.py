'''
pots misclassification rate (right to wrong over total) for each class
alsoplots wrong to right rate
info from attack log files
'''

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def plot_misclass(right_to_wrong, wrong_to_right, accuracies, baseline_accuracy, epsilons, save_loc, surrogate):
    sns.set_palette("tab20c")
    
    fig, ax1 = plt.subplots()

    # Left Y-axis: Misclassifications
    ax1.plot(epsilons, right_to_wrong, label='Correct to Incorrect', color='tab:green')
    ax1.plot(epsilons, wrong_to_right, label='Incorrect to Correct', color='tab:red')
    ax1.set_xlabel("Epsilon")
    ax1.set_ylabel("# of Samples", color='black')
    ax1.tick_params(axis='y', labelcolor='black')

    # Combine legend for both lines on left axis
    lines_1, labels_1 = ax1.get_legend_handles_labels()

    # Right Y-axis: Accuracy
    ax2 = ax1.twinx()
    ax2.axhline(y=baseline_accuracy, color='gray', linestyle=':', linewidth=1, label='Original Accuracy')
    ax2.plot(epsilons, accuracies, label='Perturbed Accuracy', color='tab:blue', linestyle='dotted', linewidth=2)
    ax2.set_ylabel("Accuracy", color='tab:blue')
    ax2.tick_params(axis='y', labelcolor='tab:blue')
    ax2.set_ylim(0.0, 1.0)


    # Combine legends from both axes
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='best', fontsize='small')

    plt.title(f"{surrogate} Classification Analysis vs Epsilon")
    plt.tight_layout()
    plt.savefig(save_loc + f'misclass_plots_{surrogate}.png', dpi=400)

model_type = 'defended'
window_size = 60
surrogate = 'FCN'

if model_type == 'undefended':
    save_loc = f'/home/anne/scripts/depAI_proj/adv_sample_gen/plots/{model_type}/'
else:
    save_loc = f'/home/anne/scripts/depAI_proj/adv_sample_gen/plots/{model_type}_{window_size}/'

total_preds = 3381
# epsilons = [0.0, 0.001, 0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9]

'''
LSTM win=30
adv_accuracies =  [0.72, 0.72, 0.72, 0.72, 0.72, 0.72, 0.73, 0.74, 0.75, 0.76, 0.77, 0.78, 0.79, 0.79, 0.76, 0.71, 0.67]
right_to_wrong =  [0, 1, 13, 26, 39, 62, 72, 75, 71, 65, 64, 63, 63, 76, 177, 339, 481]
wrong_to_right = [0, 0, 11, 19, 36, 69, 105, 144, 169, 203, 232, 256, 292, 318, 322, 316, 314]
'''

'''
#LSTM win=60

adv_accuracies =  [0.67, 0.67, 0.66, 0.65, 0.62, 0.6, 0.58, 0.56, 0.54, 0.52, 0.5, 0.48, 0.47, 0.46, 0.45, 0.43, 0.42]
right_to_wrong =  [0, 0, 8, 71, 146, 216, 280, 359, 422, 492, 558, 617, 668, 697, 742, 788, 835]
wrong_to_right = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
'''


#FCN defended win=60

adv_accuracies =   [0.84, 0.83, 0.69, 0.23, 0.2, 0.33, 0.37, 0.39, 0.4, 0.4, 0.41, 0.41, 0.41, 0.42, 0.42, 0.42, 0.42]
right_to_wrong =  [0, 41, 493, 2052, 2172, 1793, 1653, 1613, 1592, 1587, 1571, 1563, 1558, 1548, 1551, 1551, 1556]
wrong_to_right =  [0, 0, 0, 1, 19, 58, 73, 85, 97, 103, 108, 113, 117, 123, 130, 133, 138]

'''
#FCN defended win=30
right_to_wrong = [0, 66, 797, 2137, 2286, 2303, 2213, 2100, 1997, 1945, 1900, 1868, 1855, 1815, 1796, 1783, 1787]
wrong_to_right = [0, 0, 1, 1, 7, 20, 57, 87, 108, 130, 141, 149, 160, 170, 171, 177, 179]
adv_accuracies = [0.87, 0.85, 0.63, 0.23, 0.19, 0.19, 0.23, 0.27, 0.31, 0.33, 0.34, 0.36, 0.36, 0.38, 0.38, 0.39, 0.39]
'''
'''
#FCN defended wf-db2
adv_accuracies = [0.88, 0.85, 0.64, 0.34, 0.26, 0.23, 0.25, 0.28, 0.29, 0.31, 0.33, 0.34, 0.34, 0.35, 0.37, 0.38, 0.39]
right_to_wrong = [0, 78, 788, 1797, 2083, 2178, 2140, 2081, 2057, 2000, 1967, 1933, 1919, 1900, 1865, 1843, 1812]
wrong_to_right = [0, 0, 0, 0, 1, 11, 42, 64, 76, 91, 108, 115, 126, 140, 158, 165, 173]
'''
'''
#FCN defended wf-haar
adv_accuracies =  [0.89, 0.87, 0.63, 0.28, 0.22, 0.23, 0.27, 0.29, 0.31, 0.32, 0.33, 0.34, 0.34, 0.35, 0.35, 0.35, 0.36]
right_to_wrong = [0, 67, 863, 2064, 2274, 2241, 2143, 2074, 2030, 2002, 1976, 1957, 1946, 1928, 1934, 1928, 1915]
wrong_to_right = [0, 0, 0, 0, 2, 15, 36, 53, 67, 80, 86, 91, 100, 112, 113, 115, 121]
'''
'''
# LSTM defended wf-db2
adv_accuracies =  [0.65, 0.65, 0.65, 0.64, 0.62, 0.6, 0.58, 0.56, 0.54, 0.52, 0.5, 0.48, 0.46, 0.41, 0.36, 0.32, 0.28]
right_to_wrong = [0, 2, 11, 51, 117, 178, 236, 309, 386, 453, 519, 588, 658, 817, 973, 1127, 1266]
wrong_to_right =  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
'''
'''
#LSTM defended wf-haar
adv_accuracies =  [0.86, 0.85, 0.78, 0.55, 0.5, 0.47, 0.43, 0.4, 0.37, 0.36, 0.35, 0.35, 0.35, 0.4, 0.44, 0.49, 0.51]
right_to_wrong = [0, 25, 245, 1033, 1199, 1314, 1470, 1569, 1662, 1715, 1739, 1746, 1755, 1612, 1475, 1344, 1294]
wrong_to_right = [0, 0, 0, 0, 5, 23, 37, 39, 34, 29, 29, 36, 37, 61, 81, 109, 127]
'''
'''
#FCN
right_to_wrong = [0, 92, 1136, 2003, 2142, 2212, 2191, 2176, 2142, 2096, 2073, 2055, 2022, 1960, 1944, 1924, 1886]
wrong_to_right = [0, 0, 0, 0, 2, 4, 14, 21, 29, 43, 53, 61, 70, 81, 89, 97, 99]
adv_accuracies = [0.92, 0.9, 0.59, 0.33, 0.29, 0.27, 0.28, 0.29, 0.3, 0.32, 0.33, 0.33, 0.35, 0.37, 0.38, 0.38, 0.4]
'''

'''
#LSTM
right_to_wrong = [0, 6, 51, 274, 516, 692, 798, 857, 876, 867, 857, 834, 817, 760, 717, 692, 689]
wrong_to_right = [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 2, 3, 7, 13, 36, 74]
adv_accuracies = [0.74, 0.74, 0.73, 0.66, 0.59, 0.54, 0.51, 0.49, 0.49, 0.49, 0.49, 0.5, 0.5, 0.52, 0.54, 0.55, 0.56]
'''

epsilons = [0.0, 0.001, 0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9]
baseline = adv_accuracies[0]

plot_misclass(right_to_wrong, wrong_to_right, adv_accuracies, baseline, epsilons, save_loc, surrogate)