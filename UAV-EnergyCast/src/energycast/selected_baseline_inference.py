"""Frozen source-selected EXP24 ensemble; no training or target-based choice."""
from pathlib import Path
import json
import joblib
import numpy as np
import torch
import xgboost
from .benchmark_models import make_benchmark,tabular_prediction
from .data import cumulative_energy,sha256


class SourceSelectedPredictor:
    def __init__(self,project,direction):
        project=Path(project);root=project/'results/EXP24_strong_baselines_v1'
        selector=project/'results/analyses/EXP24_post_loso_v1/source_selected_baseline_lock.json'
        self.family=json.loads(selector.read_text())['directions'][direction]['selected_family']
        self.selector_sha256=sha256(selector)
        lock=json.loads((root/'selection_lock.json').read_text())
        self.records=lock['directions'][direction][self.family]['members']
        self.floor=np.asarray(json.loads((root/direction/'source_training_statistics.json').read_text())['floor'])
        self.members=[]
        for record in self.records:
            path=project/record['checkpoint']
            if sha256(path)!=record['checkpoint_sha256']:raise ValueError('Source-selected checkpoint changed')
            if path.suffix=='.pt':
                a=torch.load(path,weights_only=True,map_location='cpu')
                m=make_benchmark(a['family'],a['config'],a['floor']);m.load_state_dict(a['state_dict']);m.eval()
            elif self.family=='XGBoost':m=xgboost.XGBRegressor(n_jobs=2);m.load_model(path)
            else:m=joblib.load(path)
            self.members.append(m)

    def predict_windows(self,raw):
        values=[]
        for model in self.members:
            if isinstance(model,torch.nn.Module):
                with torch.inference_mode():p=model(torch.as_tensor(np.array(raw,dtype=np.float32,copy=True)))[0].numpy()
            else:p=tabular_prediction(model,raw,self.floor)
            values.append(p)
        p=np.mean(values,axis=0)
        return p,cumulative_energy(p)
