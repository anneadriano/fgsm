'''
Determining lengths of tracks and associated number of tracks with those lengths
More measurements = better
considers files with gaps <= 0.4
'''

import numpy as np
import os
import pandas as pd
import sys

#Returns time, mag, dist, and phase as series
def read_filled_track(path):
    df = pd.read_csv(path, sep=' ', skiprows=7, names=['Date', 'Time_shifted', 'Mag', 'Distance', 'Phase'], encoding='latin1')
    return df['Date'], df['Time_shifted'], df['Mag'], df['Distance'], df['Phase']

def disp_percent_filled(ser):
    full_len = len(ser)
    og_len = len(ser[ser != '---------- --:--:--.------'])
    # print('Full length: ', full_len)
    # print('Original length: ', og_len)
    # print('Percent gaps: ', (full_len - og_len)*100/full_len)
 
    return (full_len - og_len)/full_len
    
class_name = 'RB'  # ACT, DEB, RB
external_path = f'/home/anne/scripts/filled_lcs_{class_name}/'



count_1200 = 0 # 2 min
count_2400 = 0 # 4 min
count_3600 = 0 # 6 min
count_4800 = 0 # 8 min
count_less = 0
not_counted = 0
error_tracks = 0
not_counted_list = []
error_list = []
gap_list = []

#looks only at files in the directory, not folders
tracks =[f for f in os.listdir(external_path) if os.path.isfile(os.path.join(external_path, f))]
df_gaps = pd.DataFrame(columns=['Track', 'Gaps'])

for track in tracks:
    track_path = external_path + track
    try:
        date, time, mag, dist, phase = read_filled_track(track_path)
        gaps = disp_percent_filled(date)

        if gaps <= 0.4:
            # record gaps
            new_row = pd.DataFrame([{'Track': track, 'Gaps': gaps}])
            df_gaps = pd.concat([df_gaps, new_row], ignore_index=True)

            length = len(time)
            if length >= 4800:
                count_4800 += 1
            elif length >= 3600:
                count_3600 += 1
            elif length >= 2400:
                count_2400 += 1
            elif length >= 1200:
                count_1200 += 1
            else:
                count_less += 1
        else:
            not_counted += 1
            # print('Gap Percent: ' + str(gaps))
            not_counted_list.append(track)
            

    except:
        # print('Error with file: %s'%(track))
        error_tracks += 1
        error_list.append(track)


print('Tracks with length >= 1200: %d'%(count_1200))
print('Tracks with length >= 2400: %d'%(count_2400))
print('Tracks with length >= 3600: %d'%(count_3600))
print('Tracks with length >= 4800: %d'%(count_4800))
print('Tracks with length <= 1200: %d'%(count_less))
print('Tracks not counted (too many gaps): %d'%(not_counted))
print('Tracks not counted (error in file): %d'%(error_tracks))

with open(f"/home/anne/scripts/depAI_proj/data_eng/too_many_gaps_{class_name}.txt", "w") as f:
        f.writelines("\n".join(not_counted_list))

with open(f"/home/anne/scripts/depAI_proj/data_eng/error_tracks_{class_name}.txt", "w") as f:
        f.writelines("\n".join(error_list))

df_gaps.to_csv(f'/home/anne/scripts/depAI_proj/data_eng/gapRecord_{class_name}.txt', sep=" ", index=False)