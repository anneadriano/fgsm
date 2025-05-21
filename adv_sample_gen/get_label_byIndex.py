'''
Input index (idx) and outputs whether the sample is a debris or satellite
'''

import torch
import numpy as np


model = 'lstm'

idx = 1
true_labels = '/home/anne/scripts/depAI_proj/surrogate_models/y_test_true.pt'
lstmfcn_labels = f'/home/anne/scripts/depAI_proj/surrogate_models/results_{model}/y_test_{model}.pt' 
epsilons = [0.0, 0.001, 0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9]
# labels_idx = range(0, len(epsilons))

ground_truth = torch.load(true_labels)
black_box_label = torch.load(lstmfcn_labels)

if ground_truth[idx] == 0:
    print("Ground Truth: Debris")
else:
    print("Ground Truth: Satellite")

if black_box_label[idx] == 0:
    print("Black Box: Debris")
else:
    print("Black Box: Satellite")


# Get information on which epsilons misclassify the FGSM sample at this index

# for i, eps in enumerate(epsilons):
