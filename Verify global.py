"""Complete rational branch-and-bound certificate using positive kernel tangents.
"""
from pathlib import Path
from fractions import Fraction as Q
import argparse,json,time,itertools,heapq
from flint import arb,ctx
BASE=Path(__file__).resolve().parent
from certify_local import rat,ZF,matrices,kernel,vectors
ROOT=[(Q(51,100),Q(4,3)),(Q(3221199,16000000),Q(4,3)),
      (Q(0),Q(1,2)),(Q(0),Q(1)),(Q(0),Q(1,2))]

def balls(box):
    return [arb(rat((l+r)/2).mid(),rat((l+r)/2).rad()+rat((r-l)/2)) for l,r in box]

def constraints(z):
    u,v,a,b,c=z
    return [1-u*(1-a*a),1-v*(1-c*c),u*u*v-rat(Q(71,100)**3),
        1-v*(u*(1-(1+a-b)**2)-(1-c)**2),
        1-v*(u*(1-(a-b)**2)-(1-c)**2),
        1-v*(u*(1-b*b)-c*c),1-v*(u*(1-(b-1)**2)-c*c)]

def objective_lower(z,N):
    u,v,a,b,c=z
    ul,uh=u.lower().root(3),u.upper().root(3)
    vl,vh=v.lower().root(3),v.upper().root(3)
    d1=uh*uh*vh;d2=vh/ul;d3=1/(ul*vl*vl)
    A=1/(ul*ul*vl);B=uh/vl;C=uh*vh*vh;p=arb.pi();total=arb(0)
    for n1,n2,n3 in vectors(N):
        q=d1*(n1+a*n2+b*n3).abs_upper()**2+d2*(n2+c*n3).abs_upper()**2+d3*n3*n3
        qv=A*n1*n1+B*(n2-a*n1).abs_upper()**2+C*(n3-c*n2+(a*c-b)*n1).abs_upper()**2
        x=(p*q).upper();y=(p*qv).upper()
        assert x>0 and y>0
        total+=2*((-x).exp()/x+(p/y).sqrt()*y.sqrt().erfc())
    return total.lower()

if not __debug__:raise RuntimeError('Verification requires Python assertions enabled')
IND=[(i,j) for i in range(3) for j in range(i,3)]
VECS={}
for N in (1,2,3,4,5,6):
 VECS[N]=[(n,[(1 if i==j else 2)*n[i]*n[j] for i,j in IND])
   for n in itertools.product(range(-N,N+1),repeat=3)
   if next((x for x in n if x),0)>0]

def upper(x):return x.upper()
def lower(x):return x.lower()
def record(x):return [str(t) for t in x.mid_rad_10exp(25)]
def sqsum(x):return sum((a.abs_upper()**2 for a in x),arb(0))
def contraction(box):
 """Keep a smaller rational box containing all feasible points of the input."""
 box=list(box)
 for _ in range(2):
  u,v,a,b,c=box
  uh=min(u[1],1/(1-a[1]**2))
  vh=min(v[1],1/(1-c[1]**2))
  vl=max(v[0],Q(71,100)**3/uh**2)
  if u[0]>uh or vl>vh:return None
  box[0]=(u[0],uh);box[1]=(vl,vh)
 return box

def tangent_lower(z,centre,radii,N=2):
 """Kernel tangents, followed by Taylor expansion of the Gram entries."""
 MPs=matrices([rat(x) for x in centre]);MX=matrices(z);p=arb.pi();v=arb(0)
 coefs=[[arb(0) for _ in IND] for _ in range(2)]
 for n,cs in VECS[N]:
  for k,(M,a) in enumerate(zip(MPs,(1,Q(1,2)))):
   q=sum((cs[l]*M[i][j].v for l,(i,j) in enumerate(IND) if cs[l]),arb(0))
   g,g1,_=kernel(a,p*q);v+=2*g
   for l,c in enumerate(cs):
    if c:coefs[k][l]+=-2*p*g1*c
 grad=[arb(0) for _ in range(5)];H=[[arb(0) for _ in range(5)] for _ in range(5)]
 for k in range(2):
  for l,(i,j) in enumerate(IND):
   c=coefs[k][l]
   for a in range(5):
    grad[a]+=c*MPs[k][i][j].g[a]
    for b in range(5):H[a][b]+=c*MX[k][i][j].h[a][b]
 loss=sum((rat(radii[i])*grad[i].abs_upper() for i in range(5)),arb(0))
 loss+=sum((rat(radii[i]*radii[j])*H[i][j].abs_upper()/2 for i in range(5) for j in range(5)),arb(0))
 return (v-loss).lower()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--budget',type=int,default=100000)
 ap.add_argument('--bits',type=int,default=192);ap.add_argument('--output',type=Path,default=BASE/'results/global_certificate_192.json')
 ap.add_argument('--depth-first',action='store_true');ap.add_argument('--resume',type=Path)
 ap.add_argument('--checkpoint-seconds',type=int,default=60)
 args=ap.parse_args();ctx.prec=args.bits;t0=time.time();last=t0
 threshold=rat(Q(1962205990339,2**44))
 heap=[(0,'',ROOT)];leaves=[];counts={'excluded':0,'energy':0,'local':0,'split':0};processed=0
 if args.resume:
  old=json.loads(args.resume.read_text());leaves=old['resolved_leaves'];counts=old['counts'];processed=old['processed']
  heap=[(a,b,[(Q(l),Q(r)) for l,r in box]) for a,b,box in old['frontier']];heapq.heapify(heap)
 goal=processed+args.budget
 def save():
  result={'status':'COMPLETE' if not heap else 'INCOMPLETE','root':[[str(l),str(r)] for l,r in ROOT],
    'split_rule':'longest root-normalized side, midpoint; lowest coordinate breaks ties; rational contraction',
    'processed':processed,'counts':counts,'unresolved_boxes':len(heap),'precision_bits':args.bits,
    'elapsed_seconds_this_run':time.time()-t0,'resolved_leaves':leaves,
    'frontier':[[d,path,[[str(l),str(r)] for l,r in box]] for d,path,box in heap]}
  assert len(leaves)+len(heap)==counts['split']+1
  tmp=args.output.with_suffix('.tmp');tmp.write_text(json.dumps(result,separators=(',',':'))+'\n');tmp.replace(args.output)
  print({k:v for k,v in result.items() if k not in ('root','split_rule','resolved_leaves','frontier')},flush=True)
 while heap and processed<goal:
  depth,path,original=heapq.heappop(heap);processed+=1
  box=contraction(original)
  if box is None:counts['excluded']+=1;leaves.append([path,'contract_empty']);continue
  z=balls(box);bad=[i for i,x in enumerate(constraints(z)) if x<0]
  if bad:counts['excluded']+=1;leaves.append([path,'constraint',bad[0]]);continue
  if all(ZF[i]-Q(1,1000)<=box[i][0] and box[i][1]<=ZF[i]+Q(1,1000) for i in range(5)):
   counts['local']+=1;leaves.append([path,'local']);continue
  low=objective_lower(z,2)
  if low>threshold:counts['energy']+=1;leaves.append([path,'energy',record(low)]);continue
  widths=[(r-l)/(ROOT[i][1]-ROOT[i][0]) for i,(l,r) in enumerate(box)]
  if max(widths)<Q(1,4):
   centre=[(l+r)/2 for l,r in box];radii=[(r-l)/2 for l,r in box]
   low=tangent_lower(z,centre,radii)
   if low>threshold:counts['energy']+=1;leaves.append([path,'tangent',record(low)]);continue
  dim=max(range(5),key=lambda i:widths[i]);l,r=box[dim];mid=(l+r)/2
  a=box.copy();b=box.copy();a[dim]=(l,mid);b[dim]=(mid,r)
  nd=depth-1 if args.depth_first else depth+1
  heapq.heappush(heap,(nd,path+'0',a));heapq.heappush(heap,(nd,path+'1',b));counts['split']+=1
  if time.time()-last>args.checkpoint_seconds:save();last=time.time()
 save()
 if heap:raise SystemExit(2)
if __name__=='__main__':main()
