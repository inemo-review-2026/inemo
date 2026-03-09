import numpy as np
import scipy.io
import matplotlib.pyplot as plt
import pandas as pd
import os
from pathlib import Path
import scipy.stats as stats
import neurokit2 as nk


import warnings
warnings.filterwarnings('ignore')


############################ STAT FEATURES ##############################

def eda_stat(array, sampling_freq=1000):
    # Input: Arrays (numpy, dataframe, list) 
    # -> Output : A pd.DataFrame
    
    x = np.array(array)
    if np.any(np.isnan(x)) or np.std(x) == 0 or np.min(np.abs(x)) < 1e-6:
        return pd.DataFrame(np.full((1, 17), np.nan), columns=[
            'max_eda', 'min_eda', 'mean_eda', 'sd_eda', 'ku_eda', 'sk_eda', 'median_eda',
            'scr_scl_ratio', 'scl_slope', 'scr_max', 'scr_min', 'scr_mean', 'scr_sd',
            'scl_max', 'scl_min', 'scl_mean', 'scl_sd'])
    
    try:
        eda = nk.eda_phasic(x, sampling_freq)
        scr = np.array(eda['EDA_Phasic'])
        scl = np.array(eda['EDA_Tonic'])
        x_axis = np.linspace(0, scl.shape[0]/sampling_freq, scl.shape[0])
        slope = np.polyfit(x_axis, scl, 1)[0]
        ratio = x.max() / x.min() if x.min() != 0 else np.nan
        
        df = pd.DataFrame(data = [x.max(), x.min(), x.mean(), x.std(),
                                  stats.kurtosis(x), stats.skew(x), np.quantile(x,0.5),
                                  ratio, slope, scr.max(), scr.min(), scr.mean(), scr.std(),
                                  scl.max(), scl.min(), scl.mean(), scl.std()]).T
        df.columns = ['max_eda', 'min_eda', 'mean_eda', 'sd_eda', 'ku_eda', 'sk_eda', 'median_eda',
                      'scr_scl_ratio', 'scl_slope', 'scr_max', 'scr_min', 'scr_mean', 'scr_sd',
                      'scl_max', 'scl_min', 'scl_mean', 'scl_sd']
        return df

    except Exception as e:
        print("Warning:", e)
        return pd.DataFrame(np.full((1, 17), np.nan), columns=[
            'max_eda', 'min_eda', 'mean_eda', 'sd_eda', 'ku_eda', 'sk_eda', 'median_eda',
            'scr_scl_ratio', 'scl_slope', 'scr_max', 'scr_min', 'scr_mean', 'scr_sd',
            'scl_max', 'scl_min', 'scl_mean', 'scl_sd'])

############################ TIME FEATURES ##############################    
    
def eda_time(array, sampling_freq=1000):
    # Input: An array (numpy, dataframe, list) 
    # -> Output : A pd.DataFrame
    x = np.array(array)
    if np.all(np.isnan(x)):
        return pd.DataFrame(np.full((1, 7), np.nan), columns=[
            'nSCR', 'aucSCR', 'meanAmpSCR', 'maxAmpSCR', 'meanRespSCR',
            'sumAmpSCR', 'sumRespSCR'])
    eda = nk.eda_phasic(x, sampling_freq)
    scr = np.array(eda['EDA_Phasic'])
    
    _, info = nk.eda_peaks(scr, sampling_freq)
    peaks = info['SCR_Peaks']
    amplitude = info['SCR_Amplitude']
    recovery = info['SCR_RecoveryTime']
    
    nSCR = len(info['SCR_Peaks']) / (x.shape[0]/sampling_freq/60) #to get the number of peaks per minute
    aucSCR = np.trapz(scr)
    meanAmpSCR = np.nanmean(amplitude)
    maxAmpSCR = np.nanmax(amplitude)
    meanRespSCR = np.nanmean(recovery)
    sumAmpSCR = np.nansum(amplitude) / (x.shape[0]/sampling_freq/60) # per minute
    sumRespSCR = np.nansum(recovery) / (x.shape[0]/sampling_freq/60) # per minute

        
    df = pd.DataFrame(data = [nSCR, aucSCR, meanAmpSCR, maxAmpSCR, meanRespSCR,
                             sumAmpSCR, sumRespSCR]).T
    
    df.columns = ['nSCR', 'aucSCR', 'meanAmpSCR', 'maxAmpSCR', 'meanRespSCR',
                  'sumAmpSCR', 'sumRespSCR']
    return df
    


############################ DATABASE ##############################    
    

def eda_stat_features(dictionnary, sampling_freq =1000):
    data = dictionnary.copy()
    df_stat = eda_stat(list(data.values())[0], sampling_freq)
    names = [list(data.keys())[0]]
    
    items = iter(data.items())
    first_item = next(items)
    
    for k,v in items:
        df_stat = pd.concat([df_stat, eda_stat(v, sampling_freq)], axis=0)
        names.append(k)
        
    df_stat.index = names
    return df_stat


def eda_time_features(dictionnary, sampling_freq =1000):
    data = dictionnary.copy()
    df_time = eda_time(list(data.values())[0], sampling_freq)
    names = [list(data.keys())[0]]
    
    items = iter(data.items())
    first_item = next(items)
    
    for k,v in items:
        df_time = pd.concat([df_time, eda_time(v, sampling_freq)], axis=0)
        names.append(k)
        
    df_time.index = names
    return df_time

def get_eda_features(dictionnary, sampling_freq =500):    
    df_stat = eda_stat_features(dictionnary, sampling_freq)
    df_time = eda_time_features(dictionnary, sampling_freq)
    
    df = pd.concat([df_stat,df_time], axis=1)
    return df