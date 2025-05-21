'''
Creates light curve pt files
Length of samples are dependent on specified shape
Splits into training and testing
saves .pt file of train and test sets
Test set is 50% of total so more data can be used for surrogate models
labels:
    0: DEB or RB
    1: ACT
For recording dataset info
python data_eng/collect_lcs.py 2>&1 | tee collect_lcs.log
Saves log to refer back in information on dataset mean, std, and dataset partitioning

'''

import numpy as np
import pandas as pd
import os
import torch
import sys
from sklearn.preprocessing import MinMaxScaler  #For  scaling wst coefficients
from sklearn.model_selection import train_test_split

def get_unavailable_list(error_path, not_counted_path):
    '''
    goes through the error and not_counted files and returns a list of all the light curves that are not available
    '''
    with open(error_path, 'r') as f:
        error = f.readlines()
    with open(not_counted_path, 'r') as f:
        not_counted = f.readlines()
    unavailable = error + not_counted
    unavailable = [x.strip() for x in unavailable]

    print('Unavailable light curves:', len(unavailable))

    return unavailable

def read_filled_track(path):
    df = pd.read_csv(path, sep=' ', skiprows=7, names=['Date', 'Time_shifted', 'Mag', 'Distance', 'Phase'], encoding='latin1')
    # return df['Date'], df['Time_shifted'], df['Mag'], df['Distance'], df['Phase']
    return df

def z_normalize_array(arr):
    """
    Parameters:
        arr (np.ndarray): Input array.
    
    Returns:
        np.ndarray: Z-normalized array.
    """
    mean = np.mean(arr)
    std = np.std(arr)
    max_val = np.max(arr)
    min_val = np.min(arr)

    print('Dataset Mean:', mean)
    print('Dataset Std:', std)
    print('Dataset Max:', max_val)
    print('Dataset Min:', min_val)
    
    if std == 0:
        print('All values are identical; returning zeros')
        return np.zeros_like(arr)  # Avoid division by zero; return zeros if all values are identical
    else:
        print('Normalizing to mean of 0 and std of 1')

        new_arr = (arr - mean) / std

        print('Normalized Max:', np.max(new_arr))
        print('Normalized Min:', np.min(new_arr))
        return new_arr


lc_length = 1200

filled_loc = '/home/anne/scripts/'

X_all_unorm = '/home/anne/scripts/depAI_proj/data/X_all_unorm.pt'
X_all = '/home/anne/scripts/depAI_proj/data/X_all.pt'
y_all = '/home/anne/scripts/depAI_proj/data/y_all.pt'

X_test_path = '/home/anne/scripts/depAI_proj/data/X_test.pt'
y_test_path = '/home/anne/scripts/depAI_proj/data/y_test_og.pt' #og for original ground truth test labels
X_train_path = '/home/anne/scripts/depAI_proj/data/X_train.pt'
y_train_path = '/home/anne/scripts/depAI_proj/data/y_train.pt'

error_path = '/home/anne/scripts/depAI_proj/data_eng/error_tracks.txt'
not_counted_path = '/home/anne/scripts/depAI_proj/data_eng/too_many_gaps.txt'
gapRecord_path = '/home/anne/scripts/depAI_proj/data_eng/gapRecord_ALL.txt'

# Get list of unavailable light curves

unavailable = get_unavailable_list(error_path, not_counted_path)
gapRecord_df = pd.read_csv(gapRecord_path, skiprows=1, sep=' ', names=['Track', 'Gaps'])
locs = ['/home/anne/scripts/filled_lcs_DEB/', '/home/anne/scripts/filled_lcs_ACT/', '/home/anne/scripts/filled_lcs_RB/']

X = []
y = []

count_errors = 0
total_deb = 0
total_act = 0
total_rb = 0

for loc in locs:
    if loc == locs[0]:
        obj_type = 'DEB'
    elif loc == locs[1]:
        obj_type = 'ACT'
    else:
        obj_type = 'RB'
    
    count_obj = 0

    # Get list of all light curves in file_loc
    track_list = [f for f in os.listdir(loc) if os.path.isfile(os.path.join(loc, f))]
    
    # Remove unavailable light curves
    track_list = [x for x in track_list if x not in unavailable]

    # Get the light curve data
    for track in track_list:
        # print('Track:', track)
        track_path = loc + track
        
        # read the light curve
        contents_df = read_filled_track(track_path)
        lc = contents_df['Mag']
        lc_length = len(lc)
        lc_mean = lc.mean()

        # Get gap percentage
        try:
            gap_value = gapRecord_df.loc[gapRecord_df['Track'] == track, 'Gaps'].values[0]
        except:
            print(f'Gap value not found for track {track}')
            count_errors += 1
            gap_value = 0.9 ###<-------------

        if 1100 <= lc_length < 1200 and float(gap_value) <= 0.2: #makes sure max pad is 100 and max gaps is 0.2
            # pad the light curve with mean
            lc = np.pad(lc.values, (0, 1200 - lc_length), mode='constant', constant_values=lc_mean)  # Pad at the end
            lc = pd.Series(lc)
            X.append(lc)
            y.append(0 if (loc == locs[0] or loc == locs[2]) else 1)
            count_obj += 1

            if obj_type == 'RB' and (total_deb + count_obj) == total_act:
                break
            
        elif float(gap_value) <= 0.4:
            # split the lc into 1200 length segments
            for i in range(0, lc_length - lc_length%1200, 1200):
                segment = lc[i:i+1200]
                X.append(segment)
                y.append(0 if (loc == locs[0] or loc == locs[2]) else 1)
                count_obj += 1

                if obj_type == 'RB' and (total_deb + count_obj) == total_act:
                    break

            if obj_type == 'RB' and (total_deb + count_obj) == total_act:
                break
            
            # Handle the last segment if it is longer than 1100 meansurements and there are less than 20% filled gaps
            remaining = lc_length % 1200  # Length of the last segment

            if 1100 <= remaining < 1200:  # Check if it's between 1100 and 1200
                
                last_segment = lc[-remaining:]  # Get the last segment
                
                # Check the percentage of repeated values
                unique_values, counts = np.unique(last_segment, return_counts=True)
                max_repeat_ratio = max(counts) / remaining  # Max count ratio

                if max_repeat_ratio <= 0.2:  # Less than 20% repeated
                    padded_seg = np.pad(last_segment, (0, 1200 - remaining), mode='constant', constant_values=last_segment.mean())  # Pad at the end
                    padded_seg = pd.Series(padded_seg)
                    X.append(padded_seg)  # Add to X
                    y.append(0 if (loc == locs[0] or loc == locs[1]) else 1)
                    count_obj += 1

                    if obj_type == 'RB' and (total_deb + count_obj) == total_act:
                        break

                    
    

    print(f'{obj_type}: {count_obj}')

    if obj_type == 'DEB':
        total_deb = count_obj
    elif obj_type == 'ACT':
        total_act = count_obj
    else:
        total_rb = count_obj


# convert list of series into 2D array
X_np = np.array([s.values for s in X]) 
# print([type(x) for x in X[:10]])  # Check the types inside X
# print([x.shape if isinstance(x, np.ndarray) else len(x) for x in X[:10]])  # Check shapes

print('Count Errors - no gap value found:', count_errors)
print(f'Total INACT: {total_deb + total_rb}; Total DEB: {total_deb}; Total RB: {total_rb}')
print(f'Total ACT: {total_act}')

sys.exit()

print('Type')
print(type(X), type(y))
print('Length')
print(len(X), len(y))
print('X[0]')
print(type(X[0]))
print(X[0].shape)
print('X_np')
print(type(X_np))
print(X_np.shape)



#Save X and y as .pt files unnormalized (unshuffled)
X_tensor = torch.tensor(X_np).float()
y_tensor = torch.tensor(y).int()
print('Tensor Shape')
print(X_tensor.shape)
print(y_tensor.shape)

torch.save(X_tensor, X_all_unorm)
torch.save(y_tensor, y_all)
print('Saved unnormalized tensors')

# Normalize X
X_norm = z_normalize_array(X_tensor.numpy())
X_norm = torch.tensor(X_norm)
print('Normalized tensors')

#Save X and y as .pt files normalized (unshuffled)
torch.save(X_norm, X_all)
print('Saved normalized tensor')

# train test split (shuffles the data automatically)
# Splits into 50% train and 50% test so that surrogates can train on more data 
X_train, X_test, y_train, y_test = train_test_split(X_norm, y_tensor, test_size=0.5, random_state=42, stratify=y_tensor)
print('Train test split')
print('X_train:', X_train.shape)
print('y_train:', y_train.shape)
print('X_test:', X_test.shape)
print('y_test:', y_test.shape)

#Save test and train sets as .pt files
torch.save(X_train, X_train_path)
torch.save(y_train, y_train_path)
torch.save(X_test, X_test_path)
torch.save(y_test, y_test_path)
print('Train and test sets saved')



