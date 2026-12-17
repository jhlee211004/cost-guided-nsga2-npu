import os,sys,time,json,math,random,multiprocessing as mp
import numpy as np
from numba import njit
from _setup import *
P=FixedProblem(LAYERS,**KW); NC=len(SHAPES)*315; SWT=P.t_f*1e6; SWE=np.array([P.leak_nom*EN.volt(f)*P.t_f*1e3 for f in P.flev]); DIMS=list(dict.fromkeys(tuple(l[1:]) for l in LAYERS)); ROW=np.array([DIMS.index(tuple(l[1:])) for l in LAYERS],np.int32)
def eff(df,M,N,K,rl,cl):
 dr,dc,_=CY.layout(df,M,N,K);return dr*dc/(math.ceil(dr/rl)*math.ceil(dc/cl)*rl*cl)
CY.mapping_efficiency=eff
def table(dim):
 M,N,K=dim;i=next(i for i,l in enumerate(LAYERS) if tuple(l[1:])==dim);p=FixedProblem(LAYERS,**KW);tiles=np.array([[tile_for(p,df,M,N,K,a) for a in CY.ALLOCS] for df in CY.DATAFLOWS],np.int32);c=np.empty((NC,2));k=0
 for rl,cl in SHAPES:
  for d,df in enumerate(CY.DATAFLOWS):
   for a,al in enumerate(CY.ALLOCS):
    tile=tuple(map(int,tiles[d,a]));assert SP.buffer_ok(df,*tile,al)
    for f in range(5):
     t,e=p.cell(i,(rl,cl,df)+tile+('k',al,f));c[k]=[t*1e6,e*1e3];k+=1
 return dim,c,tiles
@njit
def sort_impl(F):
 n=len(F);adj=np.zeros((n,n),np.uint8);nd=np.zeros(n,np.int64)
 for p in range(n):
  for q in range(p+1,n):
   a,b=F[p],F[q]
   if a[0]<=b[0] and a[1]<=b[1] and (a[0]<b[0] or a[1]<b[1]):adj[p,q]=1;nd[q]+=1
   elif b[0]<=a[0] and b[1]<=a[1] and (b[0]<a[0] or b[1]<a[1]):adj[q,p]=1;nd[p]+=1
 order=np.empty(n,np.int64);ends=np.empty(n+1,np.int64);tail=0;ends[0]=0
 for i in range(n):
  if nd[i]==0:order[tail]=i;tail+=1
 r=0;start=0;end=tail
 while end>start:
  for j in range(start,end):
   p=order[j]
   for q in range(n):
    if adj[p,q]:
     nd[q]-=1
     if nd[q]==0:order[tail]=q;tail+=1
  r+=1;ends[r]=end;start=end;end=tail
 return order,ends[:r+1]
@njit
def crowd(F,o,z):
 rank=np.empty(len(F),np.int32);dist=np.zeros(len(F))
 for r in range(len(z)-1):
  ids=o[z[r]:z[r+1]];rank[ids]=r
  if len(ids)<=2:dist[ids]=np.inf;continue
  for obj in range(2):
   s=ids[np.argsort(F[ids,obj],kind='mergesort')];dist[s[0]]=np.inf;dist[s[-1]]=np.inf;span=F[s[-1],obj]-F[s[0],obj]
   if span>0:
    for j in range(1,len(s)-1):dist[s[j]]+=(F[s[j+1],obj]-F[s[j-1],obj])/span
 return rank,dist
@njit
def better(rank,d,n):
 a=np.random.randint(n);b=np.random.randint(n)
 if rank[a]!=rank[b]:return a if rank[a]<rank[b] else b
 return a if d[a]>d[b] else b
@njit
def evaluate(ch,C,row):
 t=e=0.
 for i in range(len(ch)):
  g=ch[i];f=g%5;t+=C[row[i],g,0];e+=C[row[i],g,1]
  if i and f!=ch[i-1]%5:t+=SWT;e+=SWE[f]
 return t,e
@njit
def ep(pop,C,row):
 F=np.empty((len(pop),2))
 for i in range(len(pop)):F[i,0],F[i,1]=evaluate(pop[i],C,row)
 return F
@njit
def mutation(ch,tiles,row):
 n=len(ch)
 for i in range(n):
  if np.random.random()>=.06:continue
  if n>1 and np.random.random()<.20:
   j=i-1 if (i>0 and np.random.random()<.5) else min(n-1,i+1)
   if j!=i:
    g=ch[j];a=(g//5)%21;d=(g//105)%3
    if np.all(tiles[row[i],d,a]==tiles[row[j],d,a]):ch[i]=g
    else:ch[i]=g-a*5+np.random.randint(21)*5
    continue
  if np.random.random()<.25:ch[i]=np.random.randint(NC)
  else:
   step=(1,2,5,25,125)[np.random.randint(5)];ch[i]=(ch[i]+step*(-1 if np.random.randint(2)==0 else 1))%NC
@njit
def local(ch,C,row,i):
 t=e=0.
 for j in range(max(0,i-1),min(len(ch),i+2)):
  g=ch[j];f=g%5;t+=C[row[j],g,0];e+=C[row[j],g,1]
  if j and f!=ch[j-1]%5:t+=SWT;e+=SWE[f]
 return t,e
@njit
def guided(ch,C,row,short,weights):
 for i in range(len(ch)):
  if np.random.random()>=.06:continue
  if np.random.random()<.15:ch[i]=np.random.randint(NC);continue
  old=ch[i];t0,e0=local(ch,C,row,i);w=weights[np.random.randint(len(weights))];mode=np.random.randint(3);dt=t0*(.005+.15*np.random.random());de=e0*(.005+.15*np.random.random());best=old;val=e0+w*t0 if mode==0 else e0 if mode==1 else t0
  for g in short[row[i]]:
   if g<0:break
   ch[i]=g;t,e=local(ch,C,row,i)
   if mode==1 and t>t0+dt:continue
   if mode==2 and e>e0+de:continue
   v=e+w*t if mode==0 else e if mode==1 else t
   if v<val-1e-12:best=g;val=v
  ch[i]=best
@njit
def gen(pop,F,C,tiles,row,short,weights,mode):
 n,L=pop.shape;o,z=sort_impl(F);rank,d=crowd(F,o,z);kids=np.empty_like(pop)
 for k in range(0,n,2):
  p=better(rank,d,n);q=better(rank,d,n);i=np.random.randint(L);j=np.random.randint(L-1);j+=j>=i
  if i>j:i,j=j,i
  kids[k]=pop[p];kids[k,i:j]=pop[q,i:j];kids[k+1]=pop[q];kids[k+1,i:j]=pop[p,i:j]
  if mode==0:mutation(kids[k],tiles,row);mutation(kids[k+1],tiles,row)
  else:guided(kids[k],C,row,short,weights);guided(kids[k+1],C,row,short,weights)
 allp=np.concatenate((pop,kids));allF=np.concatenate((F,ep(kids,C,row)));o,z=sort_impl(allF);rank,d=crowd(allF,o,z);ix=np.empty(n,np.int64);k=0
 for r in range(len(z)-1):
  ids=o[z[r]:z[r+1]]
  if k+len(ids)<=n:ix[k:k+len(ids)]=ids;k+=len(ids)
  else:s=ids[np.argsort(-d[ids],kind='mergesort')];ix[k:]=s[:n-k];k=n
  if k==n:break
 return allp[ix],allF[ix]
@njit
def reseed(s):np.random.seed(s)
def reference_weight(C):
 return sum(C[r,:,1].min() for r in ROW)/sum(C[r,:,0].min() for r in ROW)
def shortlist(C,w0):
 weights=w0*np.logspace(-2,2,17);out=[]
 for c in C:
  inds=set()
  for f in range(5):
   a=np.arange(f,len(c),5)
   for w in weights:inds.add(int(a[np.argmin(c[a,1]+w*c[a,0])]))
   inds.add(int(a[np.argmin(c[a,0])]));inds.add(int(a[np.argmin(c[a,1])]))
  out.append(sorted(inds))
 short=np.full((len(C),max(map(len,out))),-1,np.int32)
 for i,a in enumerate(out):short[i,:len(a)]=a
 return short,weights
def pf(F):
 out, best = [], float("inf")
 for x,y in sorted(set(tuple(p) for p in F)):
  if y < best - 1e-12:
   out.append((x,y));best=y
 return out
