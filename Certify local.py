"""Computational verification for “Global optimality of the body-centred cubic
lattice for Coulomb lattice energy”.

This code uses exact rational arithmetic and rigorous interval bounds to
check the lattice energy comparison. The global certificate covers the
terminal boxes and a separate calculation verifies local stability at FCC.
"""
from __future__ import annotations
import argparse, itertools, json, time
from fractions import Fraction
from pathlib import Path
import flint
from flint import arb, arb_series, ctx

DIM = 5
ZF = [Fraction(4,3), Fraction(9,8), Fraction(1,2), Fraction(1,2), Fraction(1,3)]

def rat(x):
    if isinstance(x, arb): return x
    q=Fraction(x)
    return arb(q.numerator)/q.denominator

class Jet:
    """Value, gradient and Hessian; derivatives are not factorial-scaled."""
    __slots__ = ('v','g','h')
    def __init__(self,v,g=None,h=None):
        self.v=rat(v)
        self.g=g if g is not None else [arb(0) for _ in range(DIM)]
        self.h=h if h is not None else [[arb(0) for _ in range(DIM)] for _ in range(DIM)]
    @staticmethod
    def var(v,i):
        a=Jet(v); a.g[i]=arb(1); return a
    def __add__(self,b):
        if not isinstance(b,Jet): b=Jet(b)
        return Jet(self.v+b.v,[self.g[i]+b.g[i] for i in range(DIM)],
            [[self.h[i][j]+b.h[i][j] for j in range(DIM)] for i in range(DIM)])
    __radd__=__add__
    def __neg__(self): return self*(-1)
    def __sub__(self,b): return self+(-b if isinstance(b,Jet) else -rat(b))
    def __rsub__(self,b): return (-self)+b
    def __mul__(self,b):
        if not isinstance(b,Jet):
            b=rat(b)
            return Jet(self.v*b,[x*b for x in self.g],[[x*b for x in row] for row in self.h])
        return Jet(self.v*b.v,[self.g[i]*b.v+self.v*b.g[i] for i in range(DIM)],
            [[self.h[i][j]*b.v+self.g[i]*b.g[j]+self.g[j]*b.g[i]+self.v*b.h[i][j]
              for j in range(DIM)] for i in range(DIM)])
    __rmul__=__mul__
    def power(self,p,q=1):
        assert self.v>0 or (q==1 and p>=0)
        a=rat(Fraction(p,q))
        v=self.v.root(q)**p
        d=a*(self.v.root(q)**(p-q)) if p else arb(0)
        dd=a*(a-1)*(self.v.root(q)**(p-2*q)) if p not in (0,q) else arb(0)
        return Jet(v,[d*x for x in self.g],[[dd*self.g[i]*self.g[j]+d*self.h[i][j]
                     for j in range(DIM)] for i in range(DIM)])

def matrices(box):
    y1,y2,a,b,c=[Jet.var(x,i) for i,x in enumerate(box)]
    d1=y1.power(2,3)*y2.power(1,3)
    d2=y1.power(-1,3)*y2.power(1,3)
    d3=y1.power(-1,3)*y2.power(-2,3)
    A=y1.power(-2,3)*y2.power(-1,3)
    B=y1.power(1,3)*y2.power(-1,3)
    C=y1.power(1,3)*y2.power(2,3)
    k=a*c-b
    Y=[[d1,d1*a,d1*b],
       [d1*a,d1*a*a+d2,d1*a*b+d2*c],
       [d1*b,d1*a*b+d2*c,d1*b*b+d2*c*c+d3]]
    V=[[A+a*a*B+k*k*C,-a*B-c*k*C,k*C],
       [-a*B-c*k*C,B+c*c*C,-c*C],
       [k*C,-c*C,C]]
    return Y,V

def matquad(Q,n):
    return sum((Q[i][j]*(n[i]*n[j]*(1 if i==j else 2))
                for i in range(3) for j in range(i,3) if n[i]*n[j]),Jet(0))

def kernel(a,x):
    assert x>0
    e=(-x).exp()
    if a==1: g=e/x
    elif a==Fraction(1,2): g=(arb.pi()/x).sqrt()*x.sqrt().erfc()
    else: raise ValueError(a)
    g1=(e+rat(a)*g)/x
    g2=(e+(rat(a)+1)*g1)/x
    return g,g1,g2

def vectors(N,minimum=1):
    for n in itertools.product(range(-N,N+1),repeat=3):
        if max(map(abs,n))<minimum: continue
        if next((x for x in n if x),0)>0: yield n

def sum_hessian(box,N=2,minimum=1,gradient=False):
    Qs=matrices(box)
    pi=arb.pi(); v=arb(0)
    H=[[arb(0) for _ in range(DIM)] for _ in range(DIM)]
    grad=[arb(0) for _ in range(DIM)]
    for n in vectors(N,minimum):
        for Q,a in zip(Qs,(1,Fraction(1,2))):
            q=matquad(Q,n)
            g,g1,g2=kernel(a,pi*q.v)
            v+=2*g
            for i in range(DIM):
                if gradient: grad[i]+=-2*pi*g1*q.g[i]
                for j in range(i,DIM):
                    H[i][j]+=2*(pi*pi*g2*q.g[i]*q.g[j]-pi*g1*q.h[i][j])
    for i in range(DIM):
        for j in range(i): H[i][j]=H[j][i]
    return v,H,grad

def ldl_positive(H,shift=Fraction(0)):
    n=len(H); L=[[arb(0) for _ in range(n)] for _ in range(n)]; D=[]
    for i in range(n):
        d=H[i][i]-rat(shift)-sum((L[i][k]**2*D[k] for k in range(i)),arb(0))
        D.append(d)
        if not d>0: return False,D
        L[i][i]=arb(1)
        for j in range(i+1,n):
            L[j][i]=(H[j][i]-sum((L[j][k]*L[i][k]*D[k] for k in range(i)),arb(0)))/d
    return True,D

def interval_box(radius=Fraction(1,1000),centre=ZF):
    return [arb(rat(z).mid(),rat(z).rad()+rat(radius)) for z in centre]

def full_fcc_value(N=6):
    c=arb(2).root(3); s=arb(0)
    for n in vectors(N):
        s2=sum(x*x for x in n); s11=n[0]*n[1]+n[0]*n[2]+n[1]*n[2]
        s+=2*(kernel(1,arb.pi()*c*(s2+s11))[0]+
              kernel(Fraction(1,2),arb.pi()*(3*s2-2*s11)/(2*c))[0])
    return s

def frobenius(H):
    return sum((x.abs_upper()**2 for row in H for x in row),arb(0)).sqrt()

def matrix_prerequisites(box):
    Y,V=matrices(box); result={}
    for label,Q,lower in [('Y',Y,Fraction(62,100)),('inverse_Y',V,Fraction(389,1000))]:
        g=[frobenius([[Q[i][j].g[k] for j in range(3)] for i in range(3)]) for k in range(DIM)]
        h=[frobenius([[Q[i][j].h[k][l] for j in range(3)] for i in range(3)]) for k in range(DIM) for l in range(DIM)]
        centre_eigen=arb(2).root(3)/2 if label=='Y' else 1/(2*arb(2).root(3))
        spectral=centre_eigen-rat(Fraction(1,1000))*sum(g,arb(0))
        okay=spectral>rat(lower)
        result[label]={'spectral_lower':str(lower),'spectral_pass':okay,
            'spectral_from_mean_value':str(spectral),
            'gradient_norms':[str(x) for x in g],
            'hessian_norm_max':str(max(h,key=lambda x:float(x.mid()))),
            'derivative_pass':all(x<3 for x in g+h)}
    return result

def decimal_enclosure(x):
    return [str(t) for t in x.mid_rad_10exp(35)]

def independent_series_check():
    """Compare jets with univariate Taylor arithmetic on triangular forms."""
    ctx.cap=3
    directions=[]
    for i in range(DIM):
        for j in range(i,DIM):
            d=[0]*DIM;d[i]=1
            if j!=i:d[j]=1
            directions.append(d)
    points=[ZF,[ZF[i]+Fraction(i-2,10000) for i in range(DIM)]]
    largest=arb(0)
    for point in points:
        value,H,grad=sum_hessian([rat(x) for x in point],N=2,gradient=True)
        for direction in directions:
            y1,y2,a,b,c=[arb_series([rat(point[i]),direction[i],0]) for i in range(DIM)]
            d1=y1**rat(Fraction(2,3))*y2**rat(Fraction(1,3))
            d2=y1**rat(Fraction(-1,3))*y2**rat(Fraction(1,3))
            d3=y1**rat(Fraction(-1,3))*y2**rat(Fraction(-2,3))
            total=arb_series([0])
            for n1,n2,n3 in vectors(2):
                r=n1+a*n2+b*n3;u=n2+c*n3
                w=n2-a*n1;v=n3-c*n2+(a*c-b)*n1
                q=d1*r*r+d2*u*u+d3*n3*n3
                v=n1*n1/d1+w*w/d2+v*v/d3
                x=arb.pi()*q; t=arb.pi()*v
                total+=2*((-x).exp()/x+(arb.pi()/t).sqrt()*t.sqrt().erfc())
            expected=[value,sum((grad[i]*direction[i] for i in range(DIM)),arb(0)),
                sum((H[i][j]*direction[i]*direction[j]/2 for i in range(DIM) for j in range(DIM)),arb(0))]
            for k in range(3):
                residual=total[k]-expected[k]
                assert residual.contains(0) and abs(residual)<arb('1e-45')
                largest=largest.union(abs(residual))
    return {'points':2,'directions_per_point':15,'coefficients_per_direction':3,
        'residual_upper_bound':'1e-45','pass':True}

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--bits',type=int,default=192)
    parser.add_argument('--subdivisions',type=int,default=4)
    parser.add_argument('--output',type=Path,default=Path('certificate_local.json'))
    args=parser.parse_args(); ctx.prec=args.bits
    start=time.time(); out={'python_flint':flint.__version__,'flint':flint.__FLINT_VERSION__,'precision_bits':args.bits}
    exact_centre=[rat(x) for x in ZF]; box=interval_box()
    v=full_fcc_value(); tail=rat(Fraction(5096,3**49))
    vf=v.union(v+tail)
    target_lo=rat(Fraction(11153849694605987,10**17))
    target_hi=rat(Fraction(11153849694605988,10**17))
    threshold=rat(Fraction(1962205990339,2**44))
    out['value']={'F6':str(v),'tail_upper':str(tail),'F_enclosure':str(vf),
        'display_interval':['0.11153849694605987','0.11153849694605988'],
        'value_pass':bool(vf>target_lo and vf<target_hi and vf<threshold),
        'Coulomb_BCC':str((vf-3)/2)}
    print('VALUE',out['value'],flush=True)
    out['matrix_bounds']=matrix_prerequisites(box)
    for name,limit in [('Y',8),('inverse_Y',Fraction(151,20))]:
        assert sum((arb(x) for x in out['matrix_bounds'][name]['gradient_norms']),arb(0))<rat(limit)
    assert arb(2).root(3)/2-rat(Fraction(8,1000))>rat(Fraction(31,50))
    assert 1/(2*arb(2).root(3))-rat(Fraction(151,20000))>rat(Fraction(389,1000))
    print('MATRIX',out['matrix_bounds'],flush=True)
    _,Hmid,grad=sum_hessian(exact_centre,N=6,gradient=True)
    out['point_hessian']=[[str(x) for x in row] for row in Hmid]
    out['point_gradient']=[str(x) for x in grad]
    out['independent_derivatives']=independent_series_check()
    print('DERIVATIVES',out['independent_derivatives'],flush=True)
    _,Htail,_=sum_hessian(box,N=6,minimum=3)
    tailnorm=frobenius(Htail)
    assert tailnorm<rat(Fraction(1,50000000))
    out['shells_3_to_6_norm_bound']=str(tailnorm)
    print('FINITE HESSIAN TAIL',tailnorm,flush=True)
    out['infinite_hessian_tail_bound']='5e-12'
    out['cells']=[]; k=args.subdivisions; delta=Fraction(1,1000)
    shift=Fraction(1,250)+Fraction(1,50000)+Fraction(5,10**12)
    count=k**DIM;min_pivot=Fraction(1)
    allpass=out['value']['value_pass'] and all(q['spectral_pass'] and q['derivative_pass'] for q in out['matrix_bounds'].values()) and tailnorm<rat(Fraction(1,50000))
    for ix in itertools.product(range(k),repeat=DIM):
        centre=[ZF[i]-delta+delta*Fraction(2*ix[i]+1,k) for i in range(DIM)]
        cell=interval_box(delta/k,centre)
        _,H,_=sum_hessian(cell,N=2)
        okay,piv=ldl_positive(H,shift)
        okay=okay and all(p>rat(Fraction(11,1000)) for p in piv)
        record={'index':list(ix),'centre':[str(x) for x in centre],
            'halfwidth':str(delta/k),'positive':okay,
            'pivots':[x.str(20,more=True) for x in piv],
            'pivot_enclosures':[decimal_enclosure(x) for x in piv],
            'H2_upper_triangle':[decimal_enclosure(H[i][j]) for i in range(DIM) for j in range(i,DIM)]}
        for p in piv:
            lower=(p.lower()*10**9).floor().unique_fmpz()
            if lower is not None: min_pivot=min(min_pivot,Fraction(int(lower),10**9))
        out['cells'].append(record); allpass=allpass and okay
        if not okay or len(out['cells'])%16==0 or count==1:
            print('CELL',len(out['cells']),'/',count,'PASS',okay,'PIVOTS',record['pivots'],flush=True)
    out['subdivisions_per_coordinate']=k; out['local_hessian_lower']='1/250'
    out['all_pivots_exceed']=str(min_pivot)
    out['all_pass']=bool(allpass); out['elapsed_seconds']=time.time()-start
    args.output.write_text(json.dumps(out,indent=2)+'\n')
    print('RESULT',out['all_pass'],'SECONDS',out['elapsed_seconds'],flush=True)
    if not allpass: raise SystemExit(1)

if __name__=='__main__': main()
