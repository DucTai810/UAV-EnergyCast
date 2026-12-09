"""Strict documented ArduPilot conversion for a prospectively reserved subset."""
import numpy as np
import pandas as pd


def canonical_ardu(record,max_age=.6):
    for key in ['CURR','GPS','IMU']:
        if key not in record or not isinstance(record[key],pd.DataFrame):raise ValueError('Missing required subsystem '+key)
        if 'TimeUS' not in record[key]:raise ValueError('Unsupported/ambiguous legacy timestamp in '+key)
    curr,gps,imu=[record[k].copy() for k in ['CURR','GPS','IMU']]
    for f in [curr,gps,imu]:
        t=pd.to_numeric(f.TimeUS,errors='coerce').to_numpy(float)
        if not np.isfinite(t).all() or (np.diff(t)<0).any():raise ValueError('Invalid/reversing boot clock')
    if not len(curr) or not len(gps) or not len(imu):raise ValueError('Empty sensor')
    origin=float(curr.TimeUS.iloc[0])/1e6
    end=max(float(f.TimeUS.iloc[-1])/1e6 for f in [curr,gps,imu])-origin
    if end<0:raise ValueError('No aligned time support')
    grid=np.arange(int(np.floor(end))+1,dtype=float);output=pd.DataFrame(dict(time_s=grid))
    source_times=[]
    def align(f,values,name):
        t=f.TimeUS.to_numpy(float)/1e6-origin;keep=~pd.Series(t).duplicated().to_numpy();t=t[keep];values=values[keep]
        ix=np.searchsorted(t,grid,side='right')-1;clipped=np.maximum(0,ix);source=t[clipped]
        invalid=(ix<0)|(grid-source>max_age+1e-9)|(source>grid+1e-9)
        values=values[clipped].astype(float,copy=True);values[invalid]=np.nan
        output[name+'_source_time_s']=source;source_times.append(source)
        return values
    voltage=pd.to_numeric(curr.Volt,errors='coerce').to_numpy(float)/100
    current=pd.to_numeric(curr.Curr,errors='coerce').to_numpy(float)/100
    output['power_w']=align(curr,voltage*current,'power')
    gs=pd.to_numeric(gps.Spd,errors='coerce').to_numpy(float);vz=pd.to_numeric(gps.VZ,errors='coerce').to_numpy(float)
    gps_good=(pd.to_numeric(gps.Status,errors='coerce').to_numpy(float)>=3)&(gs>=0)
    gs[~gps_good]=np.nan;vz[~gps_good]=np.nan
    output['horizontal_speed_mps']=align(gps,gs,'horizontal_speed')
    output['speed_mps']=align(gps,np.hypot(gs,vz),'speed')
    accel=gps_good  # No GPS labels enter acceleration; retain its own clock.
    del accel
    acc=np.linalg.norm(imu[['AccX','AccY','AccZ']].apply(pd.to_numeric,errors='coerce').to_numpy(float),axis=1)
    output['acceleration_mps2']=align(imu,acc,'acceleration')
    bad_power=~np.isfinite(output.power_w)|(output.power_w<0)
    output.loc[bad_power,['power_w','speed_mps','acceleration_mps2']]=np.nan
    output['source_time_s']=np.min(np.stack(source_times),axis=0)
    return output
