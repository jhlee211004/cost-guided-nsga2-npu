"""Recompute paper metrics and plot fronts and search progress from archived or new runs."""
import argparse,json,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,default=ROOT/'results/search_runs.json');p.add_argument('--baselines',type=Path,default=ROOT/'results/baseline_fronts.json');p.add_argument('--output',type=Path,default=ROOT/'reproduced/report');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
r=json.loads(a.runs.read_text());b=json.loads(a.baselines.read_text());assert r['ref']==b['ref'];ref=r['ref'];groups={n:sorted([x for x in r['runs'] if x['mode']==mode],key=lambda x:x['seed']) for n,mode in [('A3','random_original'),('FULL','random_guided')]};assert all(groups.values())
def front(points):
 out=[];best=float('inf')
 for t,e in sorted(set(map(tuple,points))):
  if e<best-1e-12:out.append((t,e));best=e
 return out
def hv(pts):
 y=ref[1];v=0.
 for t,e in sorted(pts):
  if t<ref[0] and e<y:v+=(ref[0]-t)*(y-e);y=e
 return v
def save(name,header,rows):
 with (a.output/name).open('w',newline='') as f:w=csv.writer(f);w.writerow(header);w.writerows(rows)
def stats(vals):return (float(np.mean(vals)),float(np.std(vals,ddof=1)) if len(vals)>1 else None,len(vals)) if len(vals) else (None,None,0)
for n,g in groups.items():
 for x in g:assert np.isclose(hv(x['front']),x['hv'],atol=1e-7,rtol=0)
 print(n,len(g),'runs',[(k,stats([x[k] for x in g])[:2]) for k in ['hv','generations','cpu_s','wall_s']])
print('Baseline HV',[(n,hv(b[n])) for n in ['A1','A2']])
rows=[]
for k in ['hv','points','generations','cpu_s','wall_s','min_t','min_e','feasible_count']:
 rows.append([k,*stats([x[k] for x in groups['A3']])[:2],*stats([x[k] for x in groups['FULL']])[:2]])
rows.append(['stagnation_count',sum(x['reason']=='hv_stagnation' for x in groups['A3']),None,sum(x['reason']=='hv_stagnation' for x in groups['FULL']),None]);save('search_summary.csv',['metric','A3_mean','A3_sd','FULL_mean','FULL_sd'],rows)
for name,budgets,con,obj in [('energy_budget',[3.05,3.10,3.15,3.20,3.40,3.60,4.,4.60,5.20,5.80],1,0),('latency_limit',[3040,3060,3080,3100,3150,3200,3300],0,1)]:
 def best(pts,lim):return min((p[obj] for p in pts if p[con]<=lim),default=None)
 rows=[]
 for lim in budgets:
  ss=[stats([v for x in g if (v:=best(x['front'],lim)) is not None]) for g in groups.values()];m1,_,n1=ss[0];m2,_,n2=ss[1];reduction=100*(m1-m2)/m1 if n1==len(groups['A3']) and n2==len(groups['FULL']) else None
  rows.append([lim,best(b['A1'],lim),best(b['A2'],lim),*ss[0],*ss[1],reduction])
 save(name+'.csv',['limit','A1','A2','A3_mean','A3_sd','A3_n','FULL_mean','FULL_sd','FULL_n','reduction_pct'],rows)
fig,axs=plt.subplots(1,2,figsize=(10,4))
for ax in axs:
 for n,pts in [('A1',b['A1']),('A2',b['A2'])]+[(n,front([v for x in g for v in x['front']])) for n,g in groups.items()]:
  t,e=np.array(pts).T;ax.step(t,e,where='post',label=n);ax.scatter(t,e,s=3)
 ax.set(xlabel='Execution time (µs)',ylabel='Estimated energy (mJ)');ax.grid(alpha=.2)
axs[0].legend();axs[1].set_xlim(3040,3350);axs[1].set_ylim(2.95,5.6);fig.tight_layout();fig.savefig(a.output/'pareto_fronts.pdf');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(10,4));mx=max(x['generations'] for g in groups.values() for x in g);grid=np.arange(1000,mx+1,50)
if len(grid)==0:grid=np.array([0,mx])
for ax,key,label in zip(axs,['hv','min_t'],['Hypervolume (µs·mJ)','Minimum execution time (µs)']):
 for n,g in groups.items():
  Y=np.array([[x['curve'][max(0,np.searchsorted([c['gen'] for c in x['curve']],j,side='right')-1)][key] for j in grid] for x in g]);mu=Y.mean(axis=0);sd=Y.std(axis=0,ddof=1) if len(Y)>1 else np.zeros_like(mu);ax.plot(grid,mu,label=n);ax.fill_between(grid,mu-sd,mu+sd,alpha=.2)
 ax.set(xlabel='Generation',ylabel=label);ax.legend();ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(a.output/'search_progress.pdf');plt.close(fig)
