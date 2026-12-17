import argparse,json,random
from pathlib import Path
from _setup import FixedProblem,LAYERS,KW,NF,PR
from dp_bound import build_front

def pareto(pts):
 out=[]; best=float('inf')
 for x,y in sorted(set(pts)):
  if y<best-1e-12:out.append((x,y));best=y
 return out

def main():
 root=Path(__file__).resolve().parent.parent
 parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=root/'reproduced'/'baseline_fronts.json');args=parser.parse_args()
 prob=FixedProblem(LAYERS,**KW);ival=PR.interval_candidates(LAYERS);base=PR.redas_mapper(prob,ival,freq_idx=0)
 a1=[]
 for fi in range(NF):
  ch=[prob.repair(i,g[:8]+(fi,),random.Random(i)) for i,g in enumerate(base)]
  t,e=prob.evaluate(ch);a1.append((t*1e6,e*1e3))
 a2=build_front(prob,[[base[i][:8]+(fi,) for fi in range(NF)] for i in range(len(LAYERS))],bin_us=0.5)
 ref=json.loads((root/'results'/'baseline_fronts.json').read_text())['ref']
 args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(dict(A1=pareto(a1),A2=a2,ref=ref),indent=2))
 print('A1 and A2 saved:',args.output)
if __name__=='__main__':main()
