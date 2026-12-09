"""Small source-trained missingness feature control, not a new neural model."""
import numpy as np
from sklearn.linear_model import Ridge


def corrupt(raw,condition,seed):
    x=np.array(raw,dtype=float,copy=True)
    if condition=='mcar10':x[np.random.default_rng(seed).random(x.shape)<.1]=np.nan
    elif condition=='last5_missing':x[:,-5:,:]=np.nan
    elif condition!='clean':raise ValueError('Unknown missingness condition')
    return x


class MaskedRidge:
    def __init__(self,mean,floor,alpha=1.,mask_age=False):
        self.mean=np.asarray(mean);self.floor=np.asarray(floor);self.mask_age=mask_age
        self.regressor=Ridge(alpha=alpha)

    def features(self,raw):
        x=np.array(raw,dtype=float,copy=True);mask=np.isfinite(x)
        age=np.zeros(x.shape);last=np.broadcast_to(self.mean,(len(x),3)).copy();ages=np.full((len(x),3),30.)
        for t in range(x.shape[1]):
            ages=np.where(mask[:,t],0,np.minimum(30,ages+1));last=np.where(mask[:,t],x[:,t],last)
            x[:,t]=last;age[:,t]=ages/30
        anchor=x.mean(axis=1);scale=np.maximum(x.std(axis=1),self.floor)
        features=[((x-anchor[:,None])/scale[:,None]).reshape(len(x),-1)]
        features+=[(anchor-self.mean)/np.maximum(self.mean,self.floor),scale/np.maximum(self.mean,self.floor)]
        if self.mask_age:features.extend([mask.reshape(len(x),-1).astype(float),age.reshape(len(x),-1)])
        return np.concatenate(features,axis=1),anchor[:,0],scale[:,0]

    def fit(self,raw,truth):
        x,a,s=self.features(raw);self.regressor.fit(x,(truth-a[:,None])/s[:,None]);return self

    def predict(self,raw):
        x,a,s=self.features(raw);return np.maximum(0,self.regressor.predict(x)*s[:,None]+a[:,None])
