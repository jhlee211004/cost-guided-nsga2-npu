import os,sys,time,json,random,multiprocessing as mp,importlib.util
from pathlib import Path
import numpy as np
from numba import njit
import argparse
import optimizer as m
BASE=Path(__file__).resolve().parent.parent
parser=argparse.ArgumentParser(description="Reproduce A3 and FULL (random initialization only). Linux/fork.")
parser.add_argument('--seeds',type=int,default=10)
parser.add_argument('--max-gen',type=int,default=20000)
parser.add_argument('--output',type=Path,default=BASE/'reproduced'/'search_runs.json')
parser.add_argument('--cache',type=Path,default=BASE/'reproduced'/'cached_costs.npz')
parser.add_argument('--smoke',action='store_true',help='One seed per method, 2 generations; not paper results.')
args=parser.parse_args();NS=1 if args.smoke else args.seeds;MAXGEN=2 if args.smoke else args.max_gen;DEST=args.output.resolve();DEST.parent.mkdir(parents=True,exist_ok=True)
recorded=json.load(open(BASE/'results'/'search_runs.json'));ref=np.array(recorded['ref']);TOL=recorded['settings']['hv_gain_threshold']
if not args.cache.exists():
 args.cache.parent.mkdir(parents=True,exist_ok=True)
 with mp.get_context('fork').Pool(4) as pool:
  tab={d:(a,t) for d,a,t in pool.imap_unordered(m.table,m.DIMS)}
 np.savez_compressed(args.cache,C=np.stack([tab[d][0] for d in m.DIMS]),tiles=np.stack([tab[d][1] for d in m.DIMS]))
Z=np.load(args.cache);C=Z['C'];tiles=Z['tiles'];w0=m.reference_weight(C);short,weights=m.shortlist(C,w0)
@njit
def hv(F,ref):
 ids=np.argsort(F[:,0]); y=ref[1]; v=0.
 for i in ids:
  x,e=F[i]
  if x<ref[0] and e<y:v+=(ref[0]-x)*(y-e);y=e
 return v
STEP=50; PATIENCE=500; MINGEN=1000; CPUCAP=120.
MODES=['random_original','random_guided']
def run(task):
 seed,mode=task;start=time.perf_counter();cpu=time.process_time();rng=random.Random(seed);pop=np.array([[rng.randrange(m.NC) for _ in m.ROW] for _ in range(200)],np.int32)
 F=m.ep(pop,C,m.ROW);m.reseed(seed)
 if mode: sh,w=m.shortlist(C,w0)
 else:sh=np.zeros((len(C),1),np.int32);w=np.ones(1)
 curve=[];best=-1.;reason='generation_cap';g=0
 def record():
  nonlocal best
  h=float(hv(F,ref));best=max(best,h);curve.append(dict(gen=g,hv=h,best_hv=best,wall_s=time.perf_counter()-start,cpu_s=time.process_time()-cpu,min_t=float(F[:,0].min()),min_e=float(F[:,1].min())))
 record()
 while g<MAXGEN:
  pop,F=m.gen(pop,F,C,tiles,m.ROW,sh,w,int(mode!=0));g+=1
  if g%STEP==0:
   record()
   if g>=MINGEN and best-curve[-1-PATIENCE//STEP]['best_hv']<=TOL:reason='hv_stagnation';break
   if time.process_time()-cpu>=CPUCAP:reason='cpu_cap';break
 if curve[-1]['gen']!=g:record()
 f=m.pf(F); assert np.all((pop>=0)&(pop<m.NC)); assert np.allclose(m.ep(pop,C,m.ROW),F,rtol=0,atol=1e-9); return dict(seed=seed,mode=MODES[mode],reason=reason,generations=g,hv=float(hv(F,ref)),best_hv=best,min_t=min(x[0] for x in f),min_e=min(x[1] for x in f),points=len(f),feasible_count=int(len(pop)),chromosomes=pop.tolist(),wall_s=time.perf_counter()-start,cpu_s=time.process_time()-cpu,front=f,curve=curve)
if __name__=='__main__':
 from fast_sort import sort_impl as fast_sort
 old_sort=m.sort_impl
 rng=np.random.default_rng(42)
 for trial in range(1000):
  F=rng.integers(0,100 if trial%2 else 10,size=(400,2)).astype(float)
  o,z=old_sort(F); a,b=fast_sort(F); assert np.array_equal(o,a) and np.array_equal(z,b), trial
 print('Exact sorter matches reference on 1000 tied-objective cases',flush=True)
 # Compile reference generation then recompile an otherwise identical generation with the faster sorter.
 p0=np.array([[random.Random(int(i*1000+j)).randrange(m.NC) for j in m.ROW] for i in range(200)],np.int32);f0=m.ep(p0,C,m.ROW)
 reference_gen=m.gen
 tests=[]
 for mode in (0,1):
  m.reseed(123);p,F=p0.copy(),f0.copy()
  for _ in range(100):p,F=reference_gen(p,F,C,tiles,m.ROW,short,weights,mode)
  tests.append((p,F))
 m.sort_impl=fast_sort;m.gen=njit(reference_gen.py_func)
 for mode in (0,1):
  m.reseed(123);p,F=p0.copy(),f0.copy()
  for _ in range(100):p,F=m.gen(p,F,C,tiles,m.ROW,short,weights,mode)
  assert np.array_equal(p,tests[mode][0]) and np.array_equal(F,tests[mode][1]),mode
 print('Both algorithms: identical chromosomes and costs after 100 generations',flush=True)
 p=p0.copy();F=m.ep(p,C,m.ROW);m.reseed(999);hv(F,ref)
 for mode in [0,1]:m.gen(p,F,C,tiles,m.ROW,short,weights,mode)
 for seed in range(3):
  rng=random.Random(seed);ch=np.array([rng.randrange(m.NC) for _ in m.ROW]);genes=[]
  for i,g in enumerate(ch):
   f=g%5;a=(g//5)%21;d=(g//105)%3;sh=g//315;genes.append(tuple(m.SHAPES[sh])+(m.CY.DATAFLOWS[d],)+tuple(map(int,tiles[m.ROW[i],d,a]))+('k',m.CY.ALLOCS[a],f))
  assert np.allclose(m.evaluate(ch,C,m.ROW),np.array(m.P.evaluate(genes))*[1e6,1e3],atol=1e-8,rtol=0)
 out={'settings':{'seeds':NS,'pop':200,'patience_gen':PATIENCE,'min_gen':MINGEN,'check_every_gen':STEP,'hv_gain_threshold':TOL,'max_gen':MAXGEN,'max_cpu_s':CPUCAP,'workers':4,'sorter':'Exact two-objective sorter validated against reference traversal and 100-generation trajectories','notes':'Common cost precompute and JIT excluded; per-run shortlist included.'},'ref':ref.tolist(),'runs':[]}
 print('JIT and cost check complete; HV tolerance',TOL,flush=True)
 tasks=[(s,mode) for s in range(NS) for mode in range(2)]
 dest=str(DEST)
 with mp.get_context('fork').Pool(4) as pool:
  for r in pool.imap_unordered(run,tasks):
   out['runs'].append(r);print({k:r[k] for k in ('seed','mode','reason','generations','hv','min_t','min_e','cpu_s','wall_s')},flush=True)
   with open(dest+'.tmp','w') as f:json.dump(out,f)
   os.replace(dest+'.tmp',dest)
 print('DONE',flush=True)