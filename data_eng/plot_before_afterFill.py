'''
Plots lcs before and after filling gaps
'''

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import MaxNLocator  # Correct import


import pandas as pd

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
    plt.grid(True) 
    # Get current axis and apply formatting
    ax = plt.gca()
    ax.xaxis.set_major_locator(MaxNLocator(nbins=10))  # Use MaxNLocator from ticker
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d %H:%M"))  # Format datetime labels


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

    return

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

def track_to_lc(path_to_file):
    #Get header
    with open(path_to_file) as input_file:
        head = [next(input_file) for _ in range(6)]

    id = str(head[0].strip('# satellite: ')).split(' ')[0]
    name = str(head[0].strip('# satellite: ')).strip(' ' + id)
    track = str(head[2].strip('# track: '))
    period = float(head[4].strip('# variability_period: '))
    # points = int(head[5].strip('# npoints: '))

    #Get rest as dataframe
    df = pd.read_csv(path_to_file, sep=' ', skiprows=8, names=['Date', 'Time', 'StdMag', 'Mag', 'Filter', 'Penumbra', 'Distance', 'Phase', 'Channel'])
    
    # return id, name, track, period, points, df
    return df

def read_filled_track(path):
    df = pd.read_csv(path, sep=' ', skiprows=7, names=['Date', 'Time_shifted', 'Mag', 'Distance', 'Phase'], encoding='latin1')
    return df


track = 'track_19264405.txt'

save_loc = '/home/anne/scripts/depAI_proj/data_eng/'
path_raw = '/home/anne/Desktop/MMT/DEB/'
path_filled = '/home/anne/scripts/filled_lcs_DEB/'


# df = track_to_lc(path + track) 
lc_empty = track_to_lc(path_raw + track)
print(lc_empty.head())
lc_filled = read_filled_track(path_filled + track)


plot_before_and_after(lc_empty, 'Time', lc_filled, 'Time_shifted', track, save_loc)
