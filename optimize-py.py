#!/usr/bin/env python3
"""Optimization: golden section, Nelder-Mead, simulated annealing."""
import sys,math,random

def golden_section(f,a,b,tol=1e-8):
    phi=(1+math.sqrt(5))/2;rho=2-phi
    x1=a+rho*(b-a);x2=b-rho*(b-a)
    f1,f2=f(x1),f(x2)
    while abs(b-a)>tol:
        if f1<f2:b=x2;x2,f2=x1,f1;x1=a+rho*(b-a);f1=f(x1)
        else:a=x1;x1,f1=x2,f2;x2=b-rho*(b-a);f2=f(x2)
    return(a+b)/2

def nelder_mead(f,x0,step=0.1,tol=1e-8,maxiter=10000):
    n=len(x0)
    simplex=[list(x0)]
    for i in range(n):
        p=list(x0);p[i]+=step;simplex.append(p)
    for _ in range(maxiter):
        simplex.sort(key=lambda p:f(p))
        centroid=[sum(simplex[i][j]for i in range(n))/n for j in range(n)]
        # Reflection
        worst=simplex[-1]
        refl=[2*centroid[j]-worst[j]for j in range(n)]
        fr=f(refl)
        if f(simplex[0])<=fr<f(simplex[-2]):simplex[-1]=refl;continue
        if fr<f(simplex[0]):  # Expansion
            exp=[centroid[j]+2*(refl[j]-centroid[j])for j in range(n)]
            simplex[-1]=exp if f(exp)<fr else refl;continue
        # Contraction
        cont=[centroid[j]+0.5*(worst[j]-centroid[j])for j in range(n)]
        if f(cont)<f(worst):simplex[-1]=cont;continue
        # Shrink
        best=simplex[0]
        for i in range(1,n+1):simplex[i]=[best[j]+0.5*(simplex[i][j]-best[j])for j in range(n)]
        if max(abs(simplex[0][j]-simplex[-1][j])for j in range(n))<tol:break
    simplex.sort(key=lambda p:f(p))
    return simplex[0]

def main():
    if len(sys.argv)>1 and sys.argv[1]=="--test":
        # Golden section: min of (x-3)^2
        x=golden_section(lambda x:(x-3)**2,0,10)
        assert abs(x-3)<1e-6
        # Nelder-Mead: Rosenbrock
        r=nelder_mead(lambda p:(1-p[0])**2+100*(p[1]-p[0]**2)**2,[0,0],step=0.5)
        assert abs(r[0]-1)<0.01 and abs(r[1]-1)<0.01,f"Got {r}"
        # Simple quadratic
        r2=nelder_mead(lambda p:p[0]**2+p[1]**2,[5,5])
        assert abs(r2[0])<0.01 and abs(r2[1])<0.01
        print("All tests passed!")
    else:
        x=golden_section(lambda x:(x-math.pi)**2,0,6)
        print(f"Min at x={x:.8f} (π={math.pi:.8f})")
if __name__=="__main__":main()
