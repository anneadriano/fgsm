'''
functions required for gap filling Rocket Bodies
Gap filling with MEAN VALUE of the two surrounding points (mag, distance, phase)
includes distance and phase in final filled light curve - fills these with mean as well
'''

import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
import os
import warnings
import sys
# Ignore all future warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.simplefilter(action='ignore', category=UserWarning)

#Function returns the header info and the data as a dataframe
#Works only on original track file with all headers
def track_to_lc(path_to_file):
    #Get header
    with open(path_to_file) as input_file:
        head = [next(input_file) for _ in range(6)]

    id = str(head[0].strip('# satellite: ')).split(' ')[0]
    name = str(head[0].strip('# satellite: ')).strip(' ' + id)
    track = str(head[2].strip('# track: '))
    period = float(head[4].strip('# variability_period: '))
    points = int(head[5].strip('# npoints: '))

    #Get rest as dataframe
    df = pd.read_csv(path_to_file, sep=' ', skiprows=8, names=['Date', 'Time', 'StdMag', 'Mag', 'Filter', 'Penumbra', 'Distance', 'Phase', 'Channel'])
    
    return id, name, track, period, points, df

#function returns intermediate light curve time info needed for gap filling
def get_features(df):
  #---
  #merge date and time and build lc dataframe
  #---
  #Split miliseconds from time stamp
    def split_ms(t):
        #print(t)
        if len(t)>8:
            microseconds = t.rsplit('.', 1)[-1]
            time = t.rsplit('.', 1)[0]
            return time, microseconds
        else:
            return t, 0

    columns_to_print = ['Date','Time', 'Mag', 'Distance', 'Phase']
    date_format = "%Y-%m-%d %H:%M:%S.%f"
    lc = pd.DataFrame(columns=['Datetime','Time_sec', 'Mag'])

    for index, row in df.iterrows():
        for value in columns_to_print:
            if value=='Time':
                t_raw = row[value].rstrip('0')
                t, ms = split_ms(t_raw)
            elif value=='Date':
                d = row[value]
            elif value=='Mag':
                mag = row[value]
            elif value=='Distance':
                dist = row[value]
            else:
                phase = row[value]

        date_string = d + ' ' + t + '.' + str(ms)

        try:
            new_date = datetime.strptime(date_string, date_format)
            new_row={
                'Datetime': new_date,
                'Time_sec': ms,
                'Mag': mag,
                'Distance': dist,
                'Phase': phase
            }
            new_row = pd.DataFrame(new_row, index=[0])
            lc = pd.concat([lc, new_row], axis=0, ignore_index=True)
            lc.reset_index(drop=True, inplace=True)

        except ValueError:
            pass
    
    lc = lc.set_index('Datetime')
    lc.insert(0,'Time_min',lc.index.minute)
    lc.insert(2,'Time_shifted','')
    lc.reset_index(inplace=True)

    return lc

def fill_gaps(lc):

    i = 0
    count_zeros = 0    #Counter to keep track of how many rows are filled
    while i < len(lc):
    #print('Line %s'%(i))
        if i == 0:
            #setting first value in time_shifted column
            lc.iloc[[i],[3]] = 0.0
            i = i + 1
        else:
            time_diff = lc.at[i,'Datetime'] - lc.at[i-1,'Datetime']
            delta = time_diff.seconds + time_diff.microseconds/1000000

            #check unreasonably large delta (ie. 5 min), remove line if true
            if delta > 300: 
                # print('Time difference: %s'%(delta))
                # print('Removing line %s'%(i))
                lc.drop(lc.index[i], inplace=True)
                lc.reset_index(drop=True, inplace=True)

            #If diff between seconds > 0.15, then there is a gap in the data
            elif delta > 0.15:

                #Calculate the means
                mean_mag = (lc.at[i-1,'Mag'] + lc.at[i,'Mag'])/2
                mean_dist = (lc.at[i-1,'Distance'] + lc.at[i,'Distance'])/2
                mean_phase = (lc.at[i-1,'Phase'] + lc.at[i,'Phase'])/2
                empty_rows = int(delta/0.1)
            #--------------------------------------------------------------------------------------------
                #print('empty rows: %s'%(empty_rows))
                count_zeros = count_zeros + empty_rows

                #Open empty dataframe and fill the dataframe with mean
                rows = pd.DataFrame(columns=['Datetime', 'Time_min', 'Time_sec', 'Time_shifted', 'Mag', 'Distance', 'Phase'])
                for j in range(empty_rows):
                    if j == 0:
                        #print(lc['Time_shifted'].values[i-1])
                        new_time = lc['Time_shifted'].values[i-1] + 0.1
                    else:
                        new_time = new_time + 0.1
                
                    # Use the loc method to add the new row to the DataFrame
                    new_row = {'Datetime': '---------- --:--:--.------', 'Time_min': '-', 'Time_sec': '-', 'Time_shifted': round(new_time,3), 'Mag': mean_mag, 'Distance': mean_dist, 'Phase': mean_phase}
                    new_row = pd.DataFrame(new_row, index=[0])
                    rows = pd.concat([rows, new_row], axis=0, ignore_index=True)


                df_part1 = lc.iloc[:i]
                df_part2 = lc.iloc[i:]  
                lc = pd.concat([df_part1, rows, df_part2], ignore_index=True)
                lc.at[i+empty_rows,'Time_shifted'] = float(lc.at[i+empty_rows-1,'Time_shifted']) + 0.1
                #print(lc[i-2:i+empty_rows+2])  
                i = i + empty_rows + 1

            #No gap in data    
            else:  
                #add delta to previous value in time_shifted column
                lc.at[i,'Time_shifted'] = float(lc.at[i-1,'Time_shifted']) + delta
                i = i + 1
    return lc

def plot_filled_LC(lc, time, track):
    plt.plot(lc[time], lc['Mag'], '.', markersize=1, color='blue')
    plt.xlabel('Time since track start [s]')
    plt.ylabel('Magnitude')
    plt.title('Light Curve of track %s'%(track))
    plt.grid(True)
    plt.show()

def plot_before_and_after(lc0, time_label_0, lc1, time_label_1, track, save_loc):
    # Create subplots
    plt.figure(figsize=(11, 5))

    # Subplot 1
    plt.subplot(1, 2, 1)  # 1 row, 2 columns, subplot 1
    plt.plot(lc0[time_label_0], lc0['Mag'], '.', markersize=1, color='blue')#, label='Before')
    plt.xlabel('Measurement Time [UTC]')
    plt.ylabel('Apparent Magnitude')
    plt.title('Original Light Curve of track %s'%(track))
    plt.xticks(rotation=45)
    plt.locator_params(axis='x', nbins=10) 
    plt.grid(True)

    # Subplot 2
    plt.subplot(1, 2, 2)  # 1 row, 2 columns, subplot 2
    plt.plot(lc1[time_label_1], lc1['Mag'], '.', markersize=1, color='blue')#, label='After')
    plt.xlabel('Time since track start [s]')
    plt.ylabel('Apparent Magnitude')
    plt.title('Gap-filled Light Curve of track %s'%(track))
    plt.xticks(rotation=45)
    plt.locator_params(axis='x', nbins=10) 
    plt.grid(True) 
    plt.subplots_adjust(hspace=0.5, top=0.9, bottom=0.2, left=0.1, right=0.9)

    # plt.show()
    plt.savefig(save_loc + f'beforeAfter_{track}.png')


def write_head_info(path_new_file, path_old_file):
    #writes old header to new filled file with exception of number of points
    #original number of points no longer applies
    with open(path_old_file) as old:
        head = [next(old) for _ in range(5)]

    # Open the CSV file in write mode with newline='' to prevent extra blank lines in Windows
    with open(path_new_file, 'w') as csvfile:
        for item in head:
            item.strip('\n')
            csvfile.write(item)
        csvfile.write('#\n')

'''
MAIN CODE BELOW
'''
if __name__ == "__main__":

    # Get list of track files in 

    save_loc = '/home/anne/scripts/filled_lcs_RB/'
    path = '/home/anne/Desktop/MMT/RB/'
    txt_files = [f for f in os.listdir(path) if f.startswith("track")]

    # print(txt_files[1])

    count = 0
    errors = []
    columns = ['Datetime', 'Time_shifted', 'Mag', 'Distance', 'Phase']

    for trackid in txt_files:

        if trackid not in [f for f in os.listdir(save_loc) if f.startswith("track")]:
            print(trackid)

            og_path = os.path.join(path, trackid)
            new_path = os.path.join(save_loc, trackid)
            id, name, track, period, points, df = track_to_lc(og_path)
            
            try:
                write_head_info(new_path, og_path)
                lc_empty = get_features(df)
                # print(lc_empty.head())
                lc_filled = fill_gaps(lc_empty)
                # print(lc_filled.head())

                # Save filled light curve to existing file with head information
                lc_filled[columns].to_csv(new_path, mode='a', header=True, index=False, sep=' ')
                         

            except:
                errors.append(trackid)
                continue

    # # plot_filled_LC(lc, 'Time_shifted', track)
    # plot_before_and_after(lc_empty, 'Datetime', lc_filled, 'Time_shifted', track, save_loc+'plots/')

    with open("/home/anne/scripts/depAI_proj/data_eng/problem_tracks_RB.txt", "w") as f:
        f.writelines("\n".join(errors))