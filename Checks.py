"""Exact rational arithmetic for the cusp and tail estimates."""
from fractions import Fraction as Q
from math import factorial
from pathlib import Path
import json

def exp_upper(r):
    assert 0<r<22
    return sum((r**k/factorial(k) for k in range(21)),Q(0))+r**21/factorial(21)/(1-r/22)

def atan_bounds(x):
    assert 0<x<1
    lo=sum(((-1)**k*x**(2*k+1)/Q(2*k+1) for k in range(20)),Q(0))
    return lo,lo+x**41/41

def run():
    table=[(Q(781,350),Q(10737,100000)),(Q(55451,17850),Q(4475,100000)),
           (Q(7733,3500),Q(1097,10000)),(Q(10659,3500),Q(475,10000))]
    checks=[]
    for x,l in table:
        upper=exp_upper(x);assert upper<1/l
        checks.append({'argument':str(x),'exp_negative_lower':str(l),'rational_margin':str(1/l-upper)})
    lo5,hi5=atan_bounds(Q(1,5));lo239,hi239=atan_bounds(Q(1,239))
    pi_lo=4*(4*lo5-hi239);pi_hi=4*(4*hi5-lo239)
    assert Q(157,50)<pi_lo<pi_hi<Q(22,7)
    assert Q(703,1000)**3>Q(867,2500)
    assert Q(969,1000)**3>Q(68,75)
    beta=Q(1962205990339,2**44)
    L1=2*table[0][1]/table[0][0]+2*table[1][1]/(table[1][0]+Q(1,2))
    L2=2*table[2][1]/table[2][0]+2*table[3][1]/(table[3][0]+Q(1,2))
    assert L1==Q(6086141859,50277656000)>beta
    assert L2==Q(60500468,479793985)>beta
    for x in [Q(9,8),Q(61,50)]:assert sum((x**k/factorial(k) for k in range(5)),Q(0))>3
    assert Q(157,50)*Q(389,1000)>Q(61,50)
    assert (Q(8,7)**6)<3
    assert (Q(8,7)**2)*Q(1,3**15)<Q(1,2)
    assert Q(5096,3**49)<Q(1,10**19)
    assert Q(2*69264*7**6,3**49)<Q(1,10**12)
    assert Q(71,100)**3/Q(4,3)**2==Q(3221199,16000000)
    assert beta-Q(11153849694605988,10**17)>Q(539,10**13)
    result={'status':'PASS','exponential_checks':checks,'pi_bounds':[str(pi_lo),str(pi_hi)],
            'cusp_lower_bounds':[str(L1),str(L2)],'value_tail':str(Q(5096,3**49)),
            'hessian_entry_tail':str(Q(2*69264*7**6,3**49))}
    out=Path(__file__).parent/'results'/'exact_checks.json';out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':run()
