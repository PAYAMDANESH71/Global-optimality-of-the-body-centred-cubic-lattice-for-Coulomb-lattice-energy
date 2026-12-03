"""Independently replay a closed rational box tree using monomial derivatives.
"""
from fractions import Fraction as F
from pathlib import Path
from collections import Counter
import argparse,itertools,json,time,hashlib
from flint import arb,ctx
ROOT=[(F(51,100),F(4,3)),(F(3221199,16000000),F(4,3)),(F(0),F(1,2)),(F(0),F(1)),(F(0),F(1,2))]
FCC=[F(4,3),F(9,8),F(1,2),F(1,2),F(1,3)]
BETA=F(1962205990339,2**44)
PAIRS=[(i,j) for i in range(3) for j in range(i,3)]
VECTORS=[n for n in itertools.product(range(-2,3),repeat=3) if next((x for x in n if x),0)>0]
if not __debug__:raise RuntimeError('Assertions must be enabled')
def ball(q):
 q=F(q);return arb(q.numerator)/q.denominator
def interval(l,h):return ball(l).union(ball(h))
def contract(X):
 X=list(X)
 for repeat in range(2):
  ymax=min(X[0][1],1/(1-X[2][1]**2))
  vmax=min(X[1][1],1/(1-X[4][1]**2))
  vmin=max(X[1][0],F(71,100)**3/ymax**2)
  if X[0][0]>ymax or vmin>vmax:return None
  X[0]=(X[0][0],ymax);X[1]=(vmin,vmax)
 return X

def constraints(z):
 u,v,a,b,c=z
 sq=lambda t:t*t
 return [1-u+u*a*a,1-v+v*c*c,u*u*v-ball(F(71,100)**3),
  1-v*u+v*u*sq(1+a-b)+v*sq(1-c),
  1-v*u+v*u*sq(a-b)+v*sq(1-c),
  1-v*u+v*u*b*b+v*c*c,1-v*u+v*u*sq(b-1)+v*c*c,
  1-u*(1-a*a),1-v*(1-c*c),
  1-v*(u*(1-sq(1+a-b))-sq(1-c)),
  1-v*(u*(1-sq(a-b))-sq(1-c)),
  1-v*(u*(1-b*b)-c*c),1-v*(u*(1-sq(b-1))-c*c)]
# Monomial tuples: coefficient and exponents. First two exponents are in thirds.
def term(c,u,v,a=0,b=0,z=0):return (c,(u,v,a,b,z))
POLYS=[
 [term(1,2,1)],
 [term(1,2,1,1)],
 [term(1,2,1,0,1)],
 [term(1,2,1,2),term(1,-1,1)],
 [term(1,2,1,1,1),term(1,-1,1,0,0,1)],
 [term(1,2,1,0,2),term(1,-1,1,0,0,2),term(1,-1,-2)],
 [term(1,-2,-1),term(1,1,-1,2),term(1,1,2,2,0,2),term(-2,1,2,1,1,1),term(1,1,2,0,2)],
 [term(-1,1,-1,1),term(-1,1,2,1,0,2),term(1,1,2,0,1,1)],
 [term(1,1,2,1,0,1),term(-1,1,2,0,1)],
 [term(1,1,-1),term(1,1,2,0,0,2)],
 [term(-1,1,2,0,0,1)],
 [term(1,1,2)]]

def diff(poly,i):
 result=[]
 for coef,p in poly:
  if not p[i]:continue
  pp=list(p);pp[i]-=3 if i<2 else 1
  result.append((F(coef)*F(p[i],3 if i<2 else 1),tuple(pp)))
 return result
GRADS=[[diff(p,i) for i in range(5)] for p in POLYS]
HESS=[[[diff(g,j) for j in range(5)] for g in gs] for gs in GRADS]
class Eval:
 def __init__(self,z):self.z=[z[0].root(3),z[1].root(3),*z[2:]];self.cache={};self.pc={}
 @staticmethod
 def integer_power(x,e):
  assert e>=0
  r=arb(1)
  for _ in range(e):r*=x
  return r
 def monomial(self,p):
  if p not in self.cache:
   t=arb(1)
   for i,e in enumerate(p):
    if e:
     if (i,e) not in self.pc:self.pc[i,e]=self.z[i]**e if i<2 else self.integer_power(self.z[i],e)
     t*=self.pc[i,e]
   self.cache[p]=t
  return self.cache[p]
 def poly(self,p):return sum((ball(c)*self.monomial(e) for c,e in p),arb(0))
def G(a,x):
 assert x>0, repr(x)
 denominator=x if a==1 else x*x if a==2 else x.sqrt() if a==F(1,2) else x*x.sqrt()
 return x.gamma_upper(ball(a))/denominator

def tangent(X):
 center=[(l+h)/2 for l,h in X];r=[ball((h-l)/2) for l,h in X]
 ec=Eval([ball(x) for x in center]);ex=Eval([interval(l,h) for l,h in X])
 values=[ec.poly(p) for p in POLYS];coef=[arb(0) for _ in POLYS];f=arb(0);pi=arb.pi()
 for n in VECTORS:
  w=[(1 if i==j else 2)*n[i]*n[j] for i,j in PAIRS]
  for k,a in [(0,1),(6,F(1,2))]:
   x=pi*sum((w[l]*values[k+l] for l in range(6)),arb(0))
   f+=2*G(a,x);s=-2*pi*G(a+1,x)
   for l in range(6):coef[k+l]+=s*w[l]
 grad=[sum((coef[k]*ec.poly(GRADS[k][i]) for k in range(12)),arb(0)) for i in range(5)]
 hess=[[sum((coef[k]*ex.poly(HESS[k][i][j]) for k in range(12)),arb(0)) for j in range(5)] for i in range(5)]
 loss=sum((r[i]*grad[i].abs_upper() for i in range(5)),arb(0))
 loss+=sum((r[i]*r[j]*hess[i][j].abs_upper()/2 for i in range(5) for j in range(5)),arb(0))
 return (f-loss).lower()

def monotone(X):
 u,v,a,b,c=[interval(l,h) for l,h in X]
 ul,uh=[ball(x).root(3) for x in X[0]];vl,vh=[ball(x).root(3) for x in X[1]]
 d=[uh**2*vh,vh/ul,1/(ul*vl**2)];inv=[1/(ul**2*vl),uh/vl,uh*vh**2];s=arb(0);pi=arb.pi()
 for n1,n2,n3 in VECTORS:
  q=d[0]*(n1+a*n2+b*n3).abs_upper()**2+d[1]*(n2+c*n3).abs_upper()**2+d[2]*n3*n3
  vq=inv[0]*n1*n1+inv[1]*(n2-a*n1).abs_upper()**2+inv[2]*(n3-c*n2+(a*c-b)*n1).abs_upper()**2
  
  s+=2*(G(1,(pi*q).upper())+G(F(1,2),(pi*vq).upper()))
 return s.lower()

def crosscheck():
 # Optional development check, not needed to run this independent verifier.
 from certify_local import matrices,rat
 worst=arb(0)
 for point in [FCC,[F(1),F(1),F(0),F(0),F(0)], [F(7,10),F(11,10),F(1,4),F(2,3),F(1,5)]]:
  e=Eval([ball(x) for x in point]);M=matrices([rat(x) for x in point])
  for k,(i,j) in enumerate(PAIRS*2):
   jet=M[k//6][i][j]
   residuals=[e.poly(POLYS[k])-jet.v]
   residuals += [e.poly(GRADS[k][d])-jet.g[d] for d in range(5)]
   residuals += [e.poly(HESS[k][d][f])-jet.h[d][f] for d in range(5) for f in range(5)]
   assert all(x.contains(0) and x.abs_upper()<ball(F(1,10**45)) for x in residuals)
 return {'pass':True,'points':3,'matrix_entries':12,'coefficients_per_entry':31}

def refine(X,budget=10000):
 """Recheck or subdivide a leaf; both closed children must terminate."""
 stack=[('',X)];leaves=[];visited=0;minimum=arb(1)
 while stack:
  path,box=stack.pop();visited+=1
  if visited>budget:raise RuntimeError('Refinement budget exhausted')
  box=contract(box)
  if box is None:leaves.append([path,'contract_empty']);continue
  if any(t<0 for t in constraints([interval(l,h) for l,h in box])):
   leaves.append([path,'constraint']);continue
  if all(FCC[i]-F(1,1000)<=l<=h<=FCC[i]+F(1,1000) for i,(l,h) in enumerate(box)):
   leaves.append([path,'local']);continue
  low=tangent(box)
  if low>ball(BETA):
   leaves.append([path,'tangent',str(low)])
   if low-ball(BETA)<minimum:minimum=(low-ball(BETA)).lower()
   continue
  w=[(h-l)/(ROOT[i][1]-ROOT[i][0]) for i,(l,h) in enumerate(box)]
  dim=max(range(5),key=lambda i:w[i]);l,h=box[dim];mid=(l+h)/2
  left=box.copy();right=box.copy();left[dim]=(l,mid);right[dim]=(mid,h)
  stack.append((path+'1',right));stack.append((path+'0',left))
 assert visited==2*len(leaves)-1
 return {'nodes':visited,'leaves':leaves},minimum

def main():
 ap=argparse.ArgumentParser();ap.add_argument('certificate',type=Path);ap.add_argument('--bits',type=int,default=192)
 ap.add_argument('--output',type=Path,default=Path('replay.json'));ap.add_argument('--crosscheck',action='store_true')
 args=ap.parse_args();ctx.prec=args.bits;t0=time.time()
 if args.crosscheck:print(crosscheck(),flush=True)
 original=args.certificate.read_bytes();data=json.loads(original)
 assert data['status']=='COMPLETE' and not data['frontier'] and data['unresolved_boxes']==0
 assert data['root']==[[str(l),str(h)] for l,h in ROOT]
 leaf={r[0]:r for r in data['resolved_leaves']};assert len(leaf)==len(data['resolved_leaves'])
 nodes=set(leaf)
 for p in leaf:
  assert set(p)<=set('01')
  for k in range(len(p)):nodes.add(p[:k])
 for p in nodes:
  if p in leaf:assert p+'0' not in nodes and p+'1' not in nodes
  else:assert p+'0' in nodes and p+'1' in nodes
 stack=[('',ROOT)];checked=Counter();failures=[];refinements=[];minimum=arb(1);visited=0;last=t0
 while stack:
  path,X=stack.pop();visited+=1;box=contract(X)
  if path not in leaf:
   assert box is not None
   w=[(h-l)/(ROOT[i][1]-ROOT[i][0]) for i,(l,h) in enumerate(box)]
   dim=max(range(5),key=lambda i:w[i]);l,h=box[dim];mid=(l+h)/2
   left=box.copy();right=box.copy();left[dim]=(l,mid);right[dim]=(mid,h)
   stack.append((path+'1',right));stack.append((path+'0',left));continue
  record=leaf[path];kind=record[1];okay=False
  if kind=='contract_empty':okay=box is None
  else:
   assert box is not None
   if kind=='constraint':okay=any(x<0 for x in constraints([interval(l,h) for l,h in box]))
   elif kind=='local':okay=all(FCC[i]-F(1,1000)<=l<=h<=FCC[i]+F(1,1000) for i,(l,h) in enumerate(box))
   elif kind in ('energy','tangent'):
    low=monotone(box) if kind=='energy' else tangent(box)
    okay=low>ball(BETA)
    if okay and low-ball(BETA)<minimum:minimum=(low-ball(BETA)).lower()
   else:raise RuntimeError('Unrecognised leaf disposition: '+kind)
  checked[kind]+=1
  if not okay:
   assert box is not None
   sub,margin=refine(box);sub['original_path']=path;refinements.append(sub)
   if margin<minimum:minimum=margin
  if time.time()-last>30:
   print('REPLAY',sum(checked.values()),'of',len(leaf),'REFINED',len(refinements),flush=True);last=time.time()
 assert visited==len(nodes)==data['processed']
 out={'status':'PASS' if not failures else 'FAIL','precision_bits':args.bits,'input_sha256':hashlib.sha256(original).hexdigest(),
  'nodes':visited,'leaves':len(leaf),'max_depth':max(map(len,leaf)),'counts':dict(checked),'failures':failures,
  'refinements':refinements,'refined_original_leaves':len(refinements),
  'additional_splits':sum((r['nodes']-1)//2 for r in refinements),
  'minimum_energy_margin_lower':str(minimum),'elapsed_seconds':time.time()-t0,
  'derivatives':'expanded monomials, independent of generator Jet class','kernels':'upper incomplete gamma function'}
 args.output.write_text(json.dumps(out,indent=2)+'\n');print({k:v for k,v in out.items() if k not in ('refinements','failures')},flush=True)
 if failures:raise SystemExit(1)
if __name__=='__main__':main()
