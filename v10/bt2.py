"""Chạy 7 mạng rouaanaim ở một mốc cắt lịch sử; lưu dự báo log1p, xác suất mở cửa và nhãn thật."""
import sys,gc,time,numpy as np,pandas as pd,torch
from dataclasses import replace
from pathlib import Path
torch.set_num_threads(2)
work=Path("/home/claude/work/rn"); sys.path.insert(0,str(work))
data_dir=Path("/home/claude/work/store-sales-forecasting/data")
from forecast import load_panel
from deep_schedule import neural_schedule
from deep_panel_open import predict_open_probability
from deep_direct import predict_direct
from deep_store import predict_store
from deep_panel_hurdle import predict_hurdle
from deep_panel import predict_panel
from deep_calendar_adaptive import predict_adaptive
from deep_retrieval_family import predict_family_graph
W={"A1":"2017-04-25","A2":"2017-05-23","A3":"2017-06-13","A4":"2017-07-04","H":"2017-07-25","V1":"2017-06-28","V2":"2017-07-14","T":"2017-07-30"}
name=sys.argv[1]; out=work/"bt_s2"; out.mkdir(exist_ok=True)
full=load_panel(data_dir)
H=16
if name=="K":
    c=full.test_start; panel=full; truth=np.full((H,len(full.stores)*len(full.families)),np.nan,dtype=np.float32)
else:
    c=int(np.where(full.dates==np.datetime64(W[name],"D"))[0][0])+1   # cutoff = ngày đầu của khoảng dự báo
    sales=full.sales[:c+H].copy(); truth=sales[c:].copy(); sales[c:]=np.nan
    panel=replace(full,dates=full.dates[:c+H],sales=sales,promos=full.promos[:c+H],test_start=c)
dims=(H,len(panel.stores),len(panel.families)); cutoff=c
t0=time.time()
p_open=predict_open_probability(panel,cutoff,run_lengths=True)
adjusted,rep=neural_schedule(panel,data_dir,cutoff); print(name,"repaired",[(r['date'],len(r['stores'])) for r in rep],flush=True)
f={}
def put(k,raw): f[k]=np.log1p(raw.astype(np.float64)).reshape(dims); gc.collect(); print(name,k,round(time.time()-t0),flush=True)
put('hurdle',predict_hurdle(adjusted,data_dir,cutoff,seed=411+1000,adjust_schedule=False))
put('hurdle_matched',predict_hurdle(adjusted,data_dir,cutoff,steps=3900,seed=892+1000,matched=True,adjust_schedule=False))
put('direct',predict_direct(adjusted,data_dir,cutoff,device='cpu',seed=271+1000))
put('store',predict_store(adjusted,data_dir,cutoff,seed=715+1000))
put('factor',predict_panel(adjusted,data_dir,cutoff,seed=161+1000,adjust_schedule=False)[0])
put('adaptive_calendar',predict_adaptive(adjusted,data_dir,cutoff,seed=919+1000))
put('graph',predict_family_graph(adjusted,data_dir,cutoff,steps=4000,samples=52000,adaptive=True,seed=721+1000))
np.savez(out/f"{name}.npz",F=np.stack(list(f.values())),models=np.array(list(f)),p_open=p_open,truth=np.log1p(truth.reshape(dims)),families=panel.families)
print(name,"done",round(time.time()-t0),flush=True)
