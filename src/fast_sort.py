"""Exact two-objective nondominated sorting; preserves reference traversal order."""
import numpy as np
from numba import njit
@njit
def sort_impl(F):
 n=len(F)
 by_y=np.argsort(F[:,1],kind='mergesort'); ys=F[by_y,1]
 order_xy=by_y[np.argsort(F[by_y,0],kind='mergesort')]
 tree=np.zeros(n+1,np.int64); rank=np.empty(n,np.int64); counts=np.zeros(n,np.int64)
 i=0; nr=0
 while i<n:
  a=order_xy[i]; j=i+1
  while j<n and F[order_xy[j],0]==F[a,0] and F[order_xy[j],1]==F[a,1]:j+=1
  k=np.searchsorted(ys,F[a,1])+1; v=0; q=k
  while q>0:
   v=max(v,tree[q]);q-=q&(-q)
  for p in range(i,j):rank[order_xy[p]]=v
  counts[v]+=j-i; nr=max(nr,v+1)
  while k<=n:
   tree[k]=max(tree[k],v+1);k+=k&(-k)
  i=j
 ends=np.empty(nr+1,np.int64); ends[0]=0
 for r in range(nr):ends[r+1]=ends[r]+counts[r]
 fill=ends[:-1].copy(); order=np.empty(n,np.int64)
 for i in range(n):
  r=rank[i];order[fill[r]]=i;fill[r]+=1
 # Original algorithm emits a dominated point when its last dominator has been processed.
 # The last dominator lies in the immediately preceding front.
 for r in range(1,nr):
  lo=ends[r];hi=ends[r+1];keys=np.empty(hi-lo,np.int64)
  for j in range(lo,hi):
   q=order[j];last=-1
   for k in range(ends[r]-1,ends[r-1]-1,-1):
    p=order[k]
    if F[p,0]<=F[q,0] and F[p,1]<=F[q,1] and (F[p,0]<F[q,0] or F[p,1]<F[q,1]):last=k;break
   keys[j-lo]=last*n+q
  order[lo:hi]=order[lo:hi][np.argsort(keys)]
 return order,ends