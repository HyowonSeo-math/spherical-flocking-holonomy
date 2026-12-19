
"""Publication-oriented numerical figures for
'Spherical Flocking: Holonomy, Polarization, and the Cost of Rotation'


Implements the second-order spherical equations (2.1), energy (2.8),
polynomial weighted transport (6.11), and Riemannian Hessian.

Examples:
    python figure_generation.py --mode quick
    python figure_generation.py --mode full
    python figure_generation.py --mode full --only holonomy threshold

Outputs manuscript figures, CSV diagnostics, and summary.json.

"""
from __future__ import annotations
import argparse
import csv
import itertools
import json
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.linalg import norm, eigvalsh
from scipy.integrate import solve_ivp
from scipy.linalg import null_space
from scipy.optimize import minimize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator

np.set_printoptions(precision=8, suppress=True)
E3 = np.array([0., 0., 1.])
EPS = 1e-15
DEFAULT_RTOL = 2e-12
DEFAULT_ATOL = 2e-14
ACCURACY_STEPS = (0.24, 0.12, 0.06)
RANDOM_CONFIGURATION_SEED = 2026  
REGIME_SEEDS = {"Rendezvous": 1701, "Formation": 1702, "Zero centroid": 1703}


def nrm(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def proj(x: np.ndarray, v: np.ndarray) -> np.ndarray:
    return v - np.sum(x * v, axis=-1, keepdims=True) * x


def normalize_state(y: np.ndarray, N: int) -> tuple[np.ndarray, np.ndarray]:
    x = nrm(y[:3*N].reshape(N, 3))
    v = proj(x, y[3*N:].reshape(N, 3))
    return x, v


def state(x: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.r_[x.ravel(), v.ravel()]


@dataclass(frozen=True)
class Params:
    sa: float = 1.0
    sr: float = 0.4
    kappa: float = 1.0


def pair_data(x: np.ndarray):
    c = np.clip(x @ x.T, -1.0, 1.0)
    s = np.maximum(2*(1-c), 0.0)
    np.fill_diagonal(s, 0.)
    return c, s


def force(x: np.ndarray, p: Params) -> np.ndarray:
    """F_i=(1/N)sum_j [sa-sr/|xi-xj|^2] P_xi xj."""
    N = len(x)
    c, s = pair_data(x)
    f = np.full_like(s, p.sa)
    if p.sr:
        mask = ~np.eye(N, dtype=bool)
        if np.min(s[mask]) <= 1e-13:
            raise FloatingPointError('Particle collision/near-collision under positive repulsion.')
        f[mask] -= p.sr/s[mask]
    np.fill_diagonal(f, 0.)
    return (f @ x - np.sum(f*c, axis=1)[:, None] * x)/N


def alignment(x: np.ndarray, v: np.ndarray, kappa: float) -> np.ndarray:
    """Polynomial weighted transport, including antipodes (manuscript 6.11)."""
    N = len(x)
    c = np.clip(x @ x.T, -1, 1)
    ps = 2 * kappa * (1+c)
    xv = x @ v.T     
    return (ps @ v - 2*kappa*(xv.sum(axis=1)[:, None]*x + xv @ x)
            - ps.sum(axis=1)[:, None]*v)/N


def rhs(t: float, y: np.ndarray, N: int, p: Params,
        omega: float = 0.0, steer: bool = False, propulsion: str = 'none') -> np.ndarray:
    x, v = normalize_state(y, N)
    f = force(x, p)
    a = -np.sum(v*v, axis=1)[:, None]*x + alignment(x, v, p.kappa) + f
    if propulsion == 'speed-feedback':
        a += (0.55 - norm(v, axis=1))[:, None]*v
    elif propulsion == 'exact':
        z2 = 0.75
        a += 4*p.kappa*z2*v
    elif propulsion != 'none':
        raise ValueError(propulsion)
    if steer:
        
        
        xref = latitude_triangle(sr=0.75, sa=1., angle=omega*t)
        z = np.sqrt(3.)/2
        uref = omega**2*z*(E3[None, :] - z*xref)
        a += proj(x, uref)
    return state(v, a)


def integrate(x0, v0, p, T, dt_sample=0.1, rtol=DEFAULT_RTOL,
              atol=DEFAULT_ATOL, max_step=0.13, omega=0., steer=False,
              propulsion='none'):
    N = len(x0)
    ts = np.linspace(0., T, round(T/dt_sample)+1)
    sol = solve_ivp(lambda t, y: rhs(t, y, N, p, omega, steer, propulsion),
                    (0, T), state(x0, v0), method='DOP853', t_eval=ts,
                    rtol=rtol, atol=atol, max_step=max_step)
    if not sol.success:
        raise RuntimeError(sol.message)
    xs, vs = [], []
    for k in range(len(ts)):
        x, v = normalize_state(sol.y[:, k], N)
        xs.append(x)
        vs.append(v)
    return ts, np.array(xs), np.array(vs)


def energy(x: np.ndarray, v: np.ndarray, p: Params) -> float:
    N = len(x)
    _, s = pair_data(x)
    ids = np.triu_indices(N, 1)
    ss = s[ids]
    val = p.sa/(2*N*N)*ss.sum()
    if p.sr:
        val -= p.sr/(2*N*N)*np.log(ss).sum()
    return val + np.sum(v*v)/(2*N)


def ambient_grad(x: np.ndarray, p: Params) -> np.ndarray:
    N = len(x)
    c, s = pair_data(x)
    f = np.full_like(s, p.sa)
    if p.sr:
        mask = ~np.eye(N, dtype=bool)
        f[mask] -= p.sr/s[mask]
    np.fill_diagonal(f, 0)
    return (f.sum(axis=1)[:, None]*x - f @ x)/(N*N)


def tangent_grad(x: np.ndarray, p: Params) -> np.ndarray:
    return proj(x, ambient_grad(x, p))


def tangent_frame(x: np.ndarray) -> np.ndarray:
    """3N by 2N orthonormal product tangent basis."""
    N = len(x)
    B = np.zeros((3*N, 2*N))
    for i, xi in enumerate(x):
        a = np.eye(3)[np.argmin(np.abs(xi))]
        a = nrm(a-np.dot(a, xi)*xi)
        b = np.cross(xi, a)
        B[3*i:3*i+3, 2*i:2*i+2] = np.column_stack((a, b))
    return B


def rotation_frame(x, B):
    rot = np.column_stack([np.cross(np.eye(3)[j], x).ravel() for j in range(3)])
    return B.T @ rot


def tangent_hessian(x: np.ndarray, p: Params, B: np.ndarray | None = None):
    """Exact Riemannian Hessian, no finite differences.

    dG_i[W]=N^-2 sum_j{(sa-sr/s_ij)(w_i-w_j)
     +2*sr/s_ij^2*((xi-xj) dot (wi-wj))*(xi-xj)}.
    Hess_i[W]=P_i dG_i[W]-(xi dot G_i)*w_i.
    """
    N = len(x)
    if B is None:
        B = tangent_frame(x)
    _, s = pair_data(x)
    G = ambient_grad(x, p)
    h = np.zeros((2*N, 2*N))
    for k in range(2*N):
        w = B[:, k].reshape(N, 3)
        dw = w[:, None, :] - w[None, :, :]
        dx = x[:, None, :] - x[None, :, :]
        mask = ~np.eye(N, dtype=bool)
        f = np.zeros((N, N))
        f[mask] = p.sa
        if p.sr:
            f[mask] -= p.sr/s[mask]
        dg = np.sum(f[:, :, None]*dw, axis=1)
        if p.sr:
            dots = np.sum(dx*dw, axis=2)
            extra = np.zeros_like(s)
            extra[mask] = 2*p.sr * dots[mask]/s[mask]**2
            dg += np.sum(extra[:, :, None]*dx, axis=1)
        dg /= N*N
        covH = proj(x, dg) - np.sum(x*G, axis=1)[:, None]*w
        h[:, k] = B.T @ covH.ravel()
    return 0.5*(h+h.T)


def normal_spectrum(x, p, return_details=False):
    B = tangent_frame(x)
    H = tangent_hessian(x, p, B)
    R = rotation_frame(x, B)
    U = null_space(R.T)
    Hn = 0.5*(U.T@H@U + (U.T@H@U).T)
    ev = eigvalsh(Hn)
    if return_details:
        return ev, Hn, B, U, H
    return ev


def damping_matrix(x: np.ndarray, kappa: float = 1.0):
    B = tangent_frame(x)
    N = len(x)
    H = np.column_stack([-alignment(x, B[:, j].reshape(N, 3), kappa).ravel()
                         for j in range(2*N)])
    D = B.T@H
    return 0.5*(D+D.T)


def triangle_gamma(x, kappa=1.):
    """Lemma 4.2 for N=3; all three edges directly communicate."""
    assert len(x) == 3
    c, _ = pair_data(x)
    det = np.linalg.det(x)
    denom = 1 + c[0,1]+c[1,2]+c[2,0]
    A = 2*np.arctan2(abs(det), denom)
    delta = 2*abs(np.sin(A/2))
    psistar = min(2*kappa*(1+c[0,1]), 2*kappa*(1+c[1,2]),
                  2*kappa*(1+c[2,0]))
    return psistar*delta**2/(len(x)**2*(np.sqrt(3)+np.sqrt(2)*delta)**2)


def gamma_general(x, kappa=1.):
    """Largest Lemma 4.2 bound among triangle/root/path choices.
    For chosen root and other nodes select direct edge, or a two-edge
    root->hub->node path if antipodal. Selected-edge minimum is psi_*.
    """
    N = len(x)
    c, _ = pair_data(x)
    ps = 2*kappa*(1+c)
    np.fill_diagonal(ps, 0)
    best, best_tuple = 0., None
    for tri in itertools.combinations(range(N), 3):
        sub = x[np.array(tri)]
        denom = 1+np.dot(sub[0],sub[1])+np.dot(sub[1],sub[2])+np.dot(sub[2],sub[0])
        A = 2*np.arctan2(abs(np.linalg.det(sub)), denom)
        delta = 2*abs(np.sin(A/2))
        if delta < 1e-13:
            continue
        for root in tri:
            edges = [tuple(sorted(v)) for v in itertools.combinations(tri, 2)]
            valid = all(ps[i,j] > 1e-12 for i,j in edges)
            if not valid: continue
            for i in range(N):
                if i == root: continue
                if ps[root,i] > 1e-12:
                    edges.append(tuple(sorted((root,i))))
                else:
                    hubs = [j for j in range(N) if ps[root,j]>1e-12 and ps[j,i]>1e-12]
                    if not hubs:
                        valid=False; break
                    j=max(hubs, key=lambda j:min(ps[root,j],ps[j,i]))
                    edges += [tuple(sorted((root,j))),tuple(sorted((j,i)))]
            if not valid: continue
            psi_star = min(ps[i,j] for i,j in edges)
            bound = psi_star*delta**2/(N*N*(np.sqrt(3)+np.sqrt(2)*delta)**2)
            if bound > best:
                best, best_tuple = bound, (tri, root, psi_star, A)
    return best, best_tuple


def latitude_triangle(sr=0.75, sa=1., angle=0.):
    r = np.sqrt(sr/(3*sa))
    z = np.sqrt(1-r*r)
    th = np.arange(3)*2*np.pi/3 + angle
    return np.column_stack((r*np.cos(th), r*np.sin(th), np.full(3,z)))


def regular_shape(shape):
    if shape == 'Tetrahedron':
        x = np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]], float)
    elif shape == 'Octahedron':
        x = np.vstack((np.eye(3),-np.eye(3)))
    elif shape == 'Icosahedron':
        phi=(1+np.sqrt(5))/2
        x=[]
        for a in [-1,1]:
            for b in [-1,1]:
                x.extend([[0,a,b*phi],[a,b*phi,0],[b*phi,0,a]])
        x=np.asarray(x, float)
    else: raise ValueError(shape)
    return nrm(x)


def procrustes(xref, x):
    U, _, VT = np.linalg.svd(xref.T@x)
    flip = np.diag([1,1, np.linalg.det(U@VT)])
    R=U@flip@VT    
    return R, np.sqrt(np.mean(np.sum((xref@R-x)**2, axis=1)))


def orbit_dist(xref, x):
    return procrustes(xref, x)[1]


def savefig(fig, output: Path, stem: str):
    for fmt in ['png', 'pdf', 'eps']:
        fig.savefig(output/f'{stem}.{fmt}', dpi=220, bbox_inches='tight',
                    facecolor='white')
    plt.close(fig)


def save_csv(output, name, header, rows):
    with (output/name).open('w', newline='', encoding='utf-8') as f:
        w=csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def style():
    plt.rcParams.update({'font.size':10, 'axes.labelsize':11,
        'axes.titlesize':11, 'figure.dpi':110, 'savefig.dpi':220,
        'axes.spines.top':False, 'axes.spines.right':False,
        'lines.linewidth':1.8, 'pdf.fonttype':42, 'ps.fonttype':42,
        'legend.frameon':False})


def fig1_regimes(out, quick=False):
    """Proposition 2.1: three asymptotic regimes (no rotating-pentagon test here)."""
    N=6
    specs=[('Rendezvous', 0., 100., REGIME_SEEDS['Rendezvous'], .25),
           ('Formation', .4, 180., REGIME_SEEDS['Formation'], .45),
           ('Zero centroid', 3., 180., REGIME_SEEDS['Zero centroid'], None)]
    fig, ax = plt.subplots(figsize=(7.4,4.35))
    summary={}; rows=[]
    for name,sr,T,seed,a in specs:
        rng=np.random.default_rng(seed)
        if a is None:
            x0=nrm(rng.normal(size=(N,3)))
        else:
            x0=nrm(np.column_stack((a*rng.normal(size=(N,2)), np.ones(N))))
        v0=proj(x0,.05*rng.normal(size=(N,3)))
        p=Params(sr=sr)
        E0=energy(x0,v0,p)
        if name=='Rendezvous':
            barrier=2*(N-1)/(N*N)
            if not E0<barrier:
                raise AssertionError('Rendezvous initial energy condition fails')
        elif name=='Formation':
            barrier=.5 - sr*(N-1)/(4*N)*np.log(2*N/(N-1))
            if not E0<barrier:
                raise AssertionError('Formation initial energy condition fails')
        else:
            barrier=2*N/(N-1)
            assert sr >= barrier
        t, X, V=integrate(x0,v0,p,T,dt_sample=0.2 if quick else 0.1,
                          max_step=.25 if quick else .15)
        diagnostics=[]
        signed_formation_errors=[]
        for x in X:
            if name=='Rendezvous':
                dd=norm(x[:,None,:]-x[None,:,:],axis=-1).max()
            elif name=='Formation':
                m=x.mean(axis=0); u=m/norm(m)
                rhoN=np.mean(1-(x@u)**2)
                signed_error=rhoN-(N-1)*sr/(2*N)
                dd=abs(signed_error)
                signed_formation_errors.append(float(signed_error))
            else:
                dd=norm(x.mean(axis=0))
            diagnostics.append(dd)
        dd=np.array(diagnostics)
        ax.semilogy(t, np.maximum(dd/max(dd[0],1e-16),1e-15),label=name)
        summary[name]={'E0':E0,'T':T,'last_absolute_diagnostic':float(dd[-1]),
                       'condition_value':float(barrier)}
        normalized=np.maximum(dd/max(dd[0],1e-16),1e-15)
        if name=='Formation':
            signed=np.asarray(signed_formation_errors)
            cross=np.where(signed[:-1]*signed[1:]<0)[0]
            summary[name]['signed_error_sign_change_intervals']=[(float(t[k]),float(t[k+1])) for k in cross]
            select=(t>=120.)&(t<=180.)&(dd>1e-14)
            if np.count_nonzero(select)>=2:
                rate=-float(np.polyfit(t[select],np.log(dd[select]),1)[0])
                summary[name]['late_time_fit_rate_120_180']=rate
            rows += [(name,float(ti),float(di),float(ni),float(si))
                     for ti,di,ni,si in zip(t,dd,normalized,signed)]
        else:
            rows += [(name,float(ti),float(di),float(ni),'')
                     for ti,di,ni in zip(t,dd,normalized)]
        print(f'[Fig1] {name}: E0={E0:.8f}, condition={barrier:.8f}, final={dd[-1]:.5g}')
    ax.set(xlabel='Time', ylabel='Diagnostic / initial diagnostic',
           title='Conditional asymptotic regimes (Proposition 2.1)')
    ax.legend(); ax.grid(alpha=.2)
    savefig(fig,out,'Fig1_asymptotic_regimes')
    save_csv(out,'Fig1_regimes.csv',
             ['regime','t','absolute_diagnostic','normalized_for_plot','signed_formation_error'],rows)
    
    
    return summary


def fig2_holonomy(out, quick=False):
    """Theorem 1, Lemma 4.2: smallest actual eigenvalue >= gamma_X."""
    epss=np.geomspace(0.002, .55, 24 if quick else 55)
    eigs=[]; gammas=[]; rows=[]
    for eps in epss:
        th=np.deg2rad(42.); phi=np.deg2rad(98.)
        X=np.array([[1,0,0],[np.cos(th),np.sin(th),0],
                    [np.cos(phi)*np.cos(eps),np.sin(phi)*np.cos(eps),np.sin(eps)]])
        gap=eigvalsh(damping_matrix(X))[0]
        g=triangle_gamma(X)
        if gap+1e-13 < g or g<=0:
            raise AssertionError(f'Lemma 4.2 bound invalid at eps={eps}: {gap}, {g}')
        eigs.append(gap);gammas.append(g)
        rows.append((eps,gap,g,gap/g))
    
    X0=np.array([[1,0,0],[np.cos(th),np.sin(th),0],
                 [np.cos(phi),np.sin(phi),0]])
    eg0=eigvalsh(damping_matrix(X0))[0]
    assert abs(eg0)<1e-10
    s1=np.polyfit(np.log(epss[:8]),np.log(eigs[:8]),1)[0]
    s2=np.polyfit(np.log(epss[:8]),np.log(gammas[:8]),1)[0]
    fig,ax=plt.subplots(figsize=(7.4,4.45))
    ax.loglog(epss,eigs,'o-',ms=4,label=r'Computed $\lambda_{\min}(D_X)$')
    ax.loglog(epss,gammas,'--',label=r'Lemma 4.2 lower bound $\gamma_X$')
    ax.set(xlabel=r'Great-circle departure $\varepsilon$ (radians)',
           ylabel='Damping spectral gap',
           title='Holonomy-induced coercivity (Theorem 1)')
    ax.grid(alpha=.2,which='both');ax.legend(loc='upper left')
    savefig(fig,out,'Fig2_holonomy_spectral_gap')
    save_csv(out,'Fig2_holonomy.csv',
             ['epsilon_rad','eig_min_D','lemma4_2_gamma','eig_min_over_gamma'],rows)
    print(f'[Fig2] planar eig={eg0:.3e}; near-planar log slopes actual={s1:.4f}, bound={s2:.4f}')
    return {'planar_eig':float(eg0),'near_planar_slopes':[float(s1),float(s2)],
            'last_lambda_min':float(eigs[-1]),'last_gamma':float(gammas[-1])}


def polish_newton(x, p, maxiter=15):
    """Refine a stationary candidate normal to its rotation orbit."""
    x=x.copy()
    N=len(x)
    for iteration in range(maxiter):
        grad=tangent_grad(x,p)
        residual=N*norm(grad)
        if residual < 3e-10:
            break
        ev,Hn,B,U,H=normal_spectrum(x,p,True)
        if ev[0] <= 1e-8:
            break
        coord=B.T@grad.ravel()
        delta=-B@U@np.linalg.solve(Hn,U.T@coord)
        W=delta.reshape(N,3)
        maxdelta=np.max(norm(W,axis=1))
        if maxdelta > .30:
            W *= .30/maxdelta
        descent=float(np.sum(grad*W))
        if descent >= 0:
            break
        old=energy(x,np.zeros_like(x),p)
        accepted=False
        for j in range(30):
            step=2.**(-j)
            candidate=nrm(x+step*W)
            new=energy(candidate,np.zeros_like(candidate),p)
            if new <= old+1e-4*step*descent+1e-14:
                x=candidate; accepted=True; break
        if not accepted:
            break
    return x


def minimized_configuration(N, beta, seed, maxiter=1300):
    """Optimize spherical potential energy from a seeded initial state."""
    sr=2*N*beta/(N-1)
    p=Params(sr=sr)
    rng=np.random.default_rng(seed)
    
    if beta<.4:
        base=np.column_stack((rng.normal(size=(N,2))*np.sqrt(beta),
                              np.ones(N)))
    else:
        base=rng.normal(size=(N,3))
    y0=nrm(base).ravel()
    def ef(y):
        z=y.reshape(N,3)
        norms=norm(z,axis=1)
        if np.min(norms)<1e-9:
            return 1e10, np.zeros_like(y)
        x=z/norms[:,None]
        try:
            val=energy(x,np.zeros_like(x),p)
            g=proj(x,ambient_grad(x,p))/norms[:,None]
            return val,g.ravel()
        except (FloatingPointError,FloatingPointError):
            return 1e10,np.zeros_like(y)
    res=minimize(ef,y0,method='L-BFGS-B',jac=True,
                 options={'maxiter':maxiter,'ftol':3e-14,'gtol':3e-10,
                          'maxls':35, 'maxcor':18})
    x=nrm(res.x.reshape(N,3))
    x=polish_newton(x,p)
    ev=normal_spectrum(x,p)
    gres=norm(tangent_grad(x,p))
    stable=(N*gres<1e-8 and ev[0]>1e-7)
    return x,p, {'N':N,'beta':beta,'seed':seed,
                 'success':int(stable),'optimizer_success':int(res.success),
                 'potential':energy(x,np.zeros_like(x),p),
                 'force_residual':N*gres,'least_normal_H':ev[0],
                 'centroid_sq':norm(x.mean(axis=0))**2,
                 'iterations':int(res.nit)}


def find_stable_minimum(N,beta, seeds):
    best=None
    for seed in seeds:
        x,p,info=minimized_configuration(N,beta,seed)
        if best is None or info['force_residual'] < best[2]['force_residual']:
            best=(x,p,info)
        if info['success']:
            return x,p,info
    raise RuntimeError(f'No screened stable minimum for N={N}, beta={beta}; best={best[2]}')


def fig3_polarization(out, quick=False):
    """Theorem 2(i). 80 starts in full mode; numerical Hessian screening."""
    Ns=[4,6] if quick else [4,6,8,10]
    betas=[.15,.30,.60] if quick else [.05,.15,.30,.45,.60]
    repeats=1 if quick else 4
    fig,ax=plt.subplots(figsize=(7.4,4.4))
    rows=[]; valid=[]
    for N in Ns:
        for j,beta in enumerate(betas):
            for rr in range(repeats):
                seed=170000+1000*N+10*j+rr
                x,p,info=minimized_configuration(N,beta,seed)
                lower=1-2*beta+3*beta**2/4
                upper=1-beta
                if info['success']:
                    if not(lower-1e-7<=info['centroid_sq']<=upper+1e-7):
                        raise AssertionError('Polarization bound violated for screened minimum')
                    valid.append(info)
                else:
                    warnings.warn(f'Not a screened minimum N={N}, beta={beta}, seed={seed}; excluded')
                rows.append([info[k] for k in info])
                if info['success']:
                    ax.scatter(beta,info['centroid_sq'],s=30,alpha=.7,
                               marker={4:'o',6:'s',8:'^',10:'D'}[N],
                               label=f'N={N}' if j==0 and rr==0 else None)
    b=np.linspace(0,2/3,160)
    ax.plot(b,1-2*b+3*b*b/4,'k--',lw=1.8,label='Analytic lower bound')
    ax.plot(b,1-b,'k-',lw=1.8,label='Analytic upper bound')
    ax.axvline(2/3,color='gray',ls=':',lw=1,label=r'$\beta_c=2/3$')
    ax.set(xlabel=r'Normalized repulsion $\beta_N$',
           ylabel=r'Squared centroid norm $\|m_X\|^2$',
           title='Polarization of screened local minima (Theorem 2)')
    ax.legend(ncol=2,fontsize=9,loc='upper right');ax.grid(alpha=.2)
    ax.set_xlim(-.01,.72);ax.set_ylim(0,1.02)
    savefig(fig,out,'Fig3_polarization_bounds')
    if rows:
        save_csv(out,'Fig3_optimization.csv',list(info.keys()),rows)
    print(f'[Fig3] {len(valid)}/{len(rows)} screened local minima; excluded {len(rows)-len(valid)}')
    return {'screened':len(valid),'attempted':len(rows),
            'min_normal_eigenvalue':float(min(v['least_normal_H'] for v in valid)) if valid else None}


def fig4_threshold(out, quick=False):
    """Compute symmetry spectra and tetrahedral threshold trajectories."""
    betas=np.linspace(.48,.83,15 if quick else 55)
    rows=[]
    for name,N in [('Tetrahedron',4),('Octahedron',6),('Icosahedron',12)]:
        x=regular_shape(name)
        assert norm(x.mean(axis=0))<1e-13
        for beta in betas:
            lam=2*N*beta/(N-1)
            p=Params(sr=lam)
            ev, Hn, B, U, H = normal_spectrum(x,p,True)
            
            theoretical=(beta-2/3)/N
            if abs(ev[0]-theoretical)>1e-7 and beta < 2/3:
                raise AssertionError(f'{name} Hessian spectral mismatch')
            
            
            w=proj(x,np.tile(np.array([1.,0,0]),(N,1))).ravel()
            z=B.T@w
            eigconf=(z@H@z)/(z@z)
            if abs(eigconf-theoretical)>2e-8:
                raise AssertionError(f'{name} conformal eigenvalue mismatch {eigconf} vs {theoretical}')
            rows.append((name,N,beta,lam,ev[0],eigconf,N*eigconf))
    save_csv(out,'Fig4a_spectra.csv',
             ['shape','N','beta','lambda','least_normal_H','conformal_H','rescaled_conformal_H'],rows)

    
    
    tetra=regular_shape('Tetrahedron')
    fig,ax=plt.subplots(figsize=(7.4,4.45))
    trials=[]
    for beta in [.58,.76]:
        p=Params(sr=2*4*beta/3)
        delta=.018
        perturb=proj(tetra,np.tile(np.array([1.,0,0]),(4,1)))
        x0=nrm(tetra+delta*perturb);v0=np.zeros((4,3))
        t,X,V=integrate(x0,v0,p,95 if quick else 200,
                         dt_sample=.3 if quick else .2,
                         max_step=.2 if quick else .15)
        d=np.array([orbit_dist(tetra,x) for x in X])
        mode='below (unstable)' if beta<2/3 else 'above (stable)'
        ax.semilogy(t,np.maximum(d,1e-13),label=rf'$\beta_N={beta:.2f}$ {mode}')
        trials += [(beta,ti,di) for ti,di in zip(t,d)]
        print(f'[Fig4b] beta={beta:.2f}, orbit error initial={d[0]:.5f}, terminal={d[-1]:.5f}')
    ax.set(xlabel='Time',ylabel='Distance to tetrahedral rotation orbit',
           title='Tetrahedral threshold: nonlinear perturbation response')
    ax.legend();ax.grid(alpha=.2)
    savefig(fig,out,'Fig4b_threshold_dynamics')
    save_csv(out,'Fig4b_dynamics.csv',['beta','t','orbit_error'],trials)
    return {'critical_beta':2/3,'thresholds':{'tetra':16/9,'octa':8/5,'icosa':16/11}}


def fig5_settling(out, quick=False):
    """Estimate exponential settling near a screened six-agent minimum."""
    N=6; beta=.30
    xref,p,info=find_stable_minimum(N,beta,range(173100,173125))
    ev, Hn, B,U,H=normal_spectrum(xref,p,True)
    D=damping_matrix(xref,p.kappa)
    gamma,_=gamma_general(xref,p.kappa)
    mu=N*ev[0]
    M=N*np.max(np.abs(eigvalsh(H)))
    cth=gamma*mu/(48*(M+(4*p.kappa)**2))
    assert gamma>0 and mu>0 and cth>0
    fig,ax=plt.subplots(figsize=(7.4,4.45))
    summaries=[]; rows=[]
    for trial,seed in enumerate([1711,1712,1713]):
        rng=np.random.default_rng(seed)
        x0=nrm(xref+.04*proj(xref,rng.normal(size=(N,3))))
        v0=.02*proj(x0,rng.normal(size=(N,3)))
        t,X,V=integrate(x0,v0,p,105 if quick else 240,
                         dt_sample=.2 if quick else .1,max_step=.22 if quick else .12)
        od=np.array([orbit_dist(xref,x) for x in X])
        vm=np.max(norm(V,axis=2),axis=1)
        fixed_rot,_=procrustes(xref,X[-1])
        fixed=np.sqrt(np.mean(np.sum((X-xref[None,:,:]@fixed_rot)**2,axis=2),axis=1))
        
        signal=np.maximum(od+vm,1e-14)
        window=12
        chunks=[]
        for i in range(0,len(t)-window,window):
            chunks.append((float(np.mean(t[i:i+window])),float(np.max(signal[i:i+window]))))
        ct=np.array([z[0] for z in chunks]);ce=np.array([z[1] for z in chunks])
        select=(ct > (.13*t[-1])) & (ct < (.7*t[-1])) & (ce>2e-9)
        rate=float(-np.polyfit(ct[select],np.log(ce[select]),1)[0]) if np.sum(select)>=6 else None
        ax.semilogy(t,np.maximum(od,1e-12),label=f'Orbit distance, trial {trial+1}',alpha=.9)
        if trial==0:
            ax.semilogy(t,np.maximum(vm,1e-12),'--',lw=1.4,label='Max speed, trial 1')
            ax.semilogy(t,np.maximum(fixed,1e-12),':',lw=1.6,label='Terminal-aligned error, trial 1')
        summaries.append({'seed':seed,'observed_rate_envelope':rate,
                          'terminal_orbit_dist':float(od[-1]),
                          'terminal_max_speed':float(vm[-1]),
                          'terminal_fixed_error':float(fixed[-1])})
        rows += [(trial+1,ti,di,vi,fi) for ti,di,vi,fi in zip(t,od,vm,fixed)]
    ax.set(xlabel='Time',ylabel='Error or maximum speed',
           title='Exponential settling near a Morse--Bott minimum')
    ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=2)
    ax.text(.02,.035,rf'Rate-formula estimate $c_\mathrm{{th}}={cth:.2e}$',
            transform=ax.transAxes,fontsize=9,
            bbox=dict(facecolor='white',edgecolor='0.85',alpha=.85))
    savefig(fig,out,'Fig5_exponential_settling')
    save_csv(out,'Fig5_relaxation.csv',
             ['trial','t','orbit_error','max_speed','fixed_orientation_error'],rows)
    print(f'[Fig5] min normal H={ev[0]:.6g}; mu={mu:.5g}; gamma={gamma:.5g}; '
          f'M={M:.5g}; c_th={cth:.6e}; observed {[k["observed_rate_envelope"] for k in summaries]}')
    return {'N':N,'beta':beta,'candidate':info,
            'least_D':float(eigvalsh(D)[0]),
            'mu':float(mu),'gamma':float(gamma),'M':float(M),
            'c_theory':float(cth),'trials':summaries}


def fig6_steering(out, quick=False):
    """Compare propulsion and steering; measure rotation-speed cost."""
    x0=latitude_triangle();omega=.5
    v0=omega*np.cross(E3,x0)
    p=Params(sa=1.,sr=.75,kappa=.1)
    fig,ax=plt.subplots(figsize=(7.4,4.35))
    rows=[];stats={}
    for st in [False,True]:
        t,X,V=integrate(x0,v0,p,25 if quick else 40,
                         dt_sample=.1 if quick else .05,
                         max_step=.055 if quick else .06,
                         omega=omega,steer=st,propulsion='speed-feedback')
        d=np.sum((X[:,0,:]-X[:,1,:])**2,axis=1)
        err=np.array([np.max(norm(x-latitude_triangle(angle=omega*ti),axis=1))
                      for ti,x in zip(t,X)])
        label='Scalar propulsion + transverse steering' if st else 'Scalar propulsion only'
        ax.plot(t,d,label=label)
        stats[label]={'terminal_d2':float(d[-1]),'max_target_error':float(max(err)),
                      'max_pair_distance_deviation':float(max(abs(d-.75)))}
        rows += [(int(st),ti,di,ei) for ti,di,ei in zip(t,d,err)]
    ax.axhline(.75,c='k',ls=':',lw=1,label='Rigid reference')
    ax.set(xlabel='Time',ylabel=r'Squared pair distance $\|x_1-x_2\|^2$',
           title='Scalar propulsion cannot replace transverse steering')
    ax.legend(fontsize=9);ax.grid(alpha=.2)
    savefig(fig,out,'Fig6a_propulsion_vs_steering')
    save_csv(out,'Fig6a_steering_dynamics.csv',
             ['steer_0_or_1','t','squared_pair_distance','reference_pos_error'],rows)

    
    omegas=np.array([.15,.25,.35,.5,.65,.8,1.,1.2])
    numer=[];analytic=[];errors=[];rows=[]
    z=np.sqrt(3.)/2;r=.5
    for om in omegas:
        vstart=om*np.cross(E3,x0)
        t,X,V=integrate(x0,vstart,p,6 if quick else 14,
                         dt_sample=.1,max_step=.1,
                         omega=float(om),steer=True,propulsion='exact')
        rms=[]
        target_err=[]
        for ti,x,v in zip(t,X,V):
            xref=latitude_triangle(angle=om*ti)
            uref=om*om*z*(E3[None,:]-z*xref)
            u=proj(x,uref)
            v2=np.sum(v*v,axis=1,keepdims=True)
            uperp=u-np.divide(np.sum(u*v,axis=1,keepdims=True)*v,v2,
                               out=np.zeros_like(u),where=v2>1e-24)
            rms.append(np.sqrt(np.mean(np.sum(uperp*uperp,axis=1))))
            target_err.append(max(norm(x-xref,axis=1)))
        val=float(np.mean(rms));pred=float(om*om*z*r)
        numer.append(val);analytic.append(pred);errors.append(max(target_err))
        rows.append((om,val,pred,max(target_err)))
        if abs(val-pred)>1e-7 or max(target_err)>1e-6:
            raise AssertionError(f'Steering not realized at Omega={om}: {val} vs {pred}, err={max(target_err)}')
    fig,ax=plt.subplots(figsize=(7.4,4.35))
    curve=np.linspace(0,omegas.max()*1.05,200)
    ax.plot(curve,z*r*curve**2,'-',label=r'Exact bound and attainable cost $zr\Omega^2$')
    ax.scatter(omegas,numer,s=43,marker='o',zorder=5,label='Full ODE: measured RMS steering')
    ax.set(xlabel=r'Rotation speed $\Omega$',
           ylabel=r'RMS transverse acceleration $U_{\mathrm{rms}}$',
           title='Quadratic cost of rigid rotation (Proposition 6.1)')
    ax.legend();ax.grid(alpha=.2)
    savefig(fig,out,'Fig6b_steering_cost')
    save_csv(out,'Fig6b_steering_cost.csv',
             ['omega','measured_RMS_steering','theoretical_Omega_sq_zr','max_target_error'],rows)
    print(f'[Fig6] no steering terminal={stats["Scalar propulsion only"]["terminal_d2"]:.6g}; '
          f'with steering max reference error={stats["Scalar propulsion + transverse steering"]["max_target_error"]:.3e}')
    return {'compare':stats,'steering_speed_sweep_max_trajectory_error':float(max(errors))}


def dissipation(x, v, p):
    """Nonnegative mechanical dissipation in the normalization of Eq. (3.1)."""
    return -float(np.sum(v*alignment(x,v,p.kappa)))/len(x)


def run_accuracy_case(x0,v0,p,T,max_step,dt_sample=0.2):
    """Integrate raw extended state and accumulated pair dissipation.
    RHS evaluates the normalized/tangent-projected state, as in all figure runs.
    Values recorded for energies and diagnostics use the same correction.
    """
    N=len(x0)
    tt=np.linspace(0,T,round(T/dt_sample)+1)
    def extended_rhs(t,y):
        yn=y[:-1]; x,v=normalize_state(yn,N)
        return np.r_[rhs(t,yn,N,p),dissipation(x,v,p)]
    init=np.r_[state(x0,v0),0.]
    sol=solve_ivp(extended_rhs,(0.,T),init,method='DOP853',t_eval=tt,
                  rtol=DEFAULT_RTOL,atol=DEFAULT_ATOL,max_step=max_step)
    if not sol.success: raise RuntimeError(sol.message)
    XS=[]; VS=[]; en=[]; nd=0.;tg=0.
    for j in range(len(tt)):
        rawx=sol.y[:3*N,j].reshape(N,3)
        rawv=sol.y[3*N:6*N,j].reshape(N,3)
        nd=max(nd,float(np.max(np.abs(np.sum(rawx*rawx,axis=1)-1))))
        tg=max(tg,float(np.max(np.abs(np.sum(rawx*rawv,axis=1)))))
        x,v=normalize_state(sol.y[:6*N,j],N)
        XS.append(x);VS.append(v)
        en.append(energy(x,v,p))
    en=np.asarray(en)
    defect=float(np.max(np.abs(en-en[0]+sol.y[-1])))
    return tt,np.asarray(XS),np.asarray(VS),{'energy_defect':defect,
        'raw_sphere_defect':nd,'raw_tangency_defect':tg,
        'nfev':int(sol.nfev), 'last_E':float(en[-1])}


def accuracy_cases():
    N=6
    cases=[]
    for name,sr,T,seed,a in [('Rendezvous',0.,100.,REGIME_SEEDS['Rendezvous'],.25),
                              ('Formation',.4,180.,REGIME_SEEDS['Formation'],.45),
                              ('Zero centroid',3.,180.,REGIME_SEEDS['Zero centroid'],None)]:
        rng=np.random.default_rng(seed)
        x=nrm(rng.normal(size=(N,3))) if a is None else nrm(np.column_stack((a*rng.normal(size=(N,2)),np.ones(N))))
        v=proj(x,.05*rng.normal(size=(N,3)))
        cases.append((name,x,v,Params(sr=sr),T))
    th=2*np.pi*np.arange(5)/5
    x=np.column_stack((np.cos(th),np.sin(th),np.zeros(5)))
    v=.4*np.column_stack((-np.sin(th),np.cos(th),np.zeros(5)))
    cases.append(('Great circle',x,v,Params(sr=.5),20.))
    xref,p,info=find_stable_minimum(6,.3,range(173100,173125))
    rng=np.random.default_rng(1711)
    x=nrm(xref+.04*proj(xref,rng.normal(size=(6,3))))
    v=.02*proj(x,rng.normal(size=(6,3)))
    cases.append(('Local attraction',x,v,p,240.))
    return cases


def fig0_accuracy(out,quick=False):
    """Integrated energy-balance residual and DOP853 max-step refinement."""
    rows=[]; raw=[]
    for name,x0,v0,p,T in accuracy_cases():
        time_end=T if not quick else min(T,25.)
        runs=[run_accuracy_case(x0,v0,p,time_end,h) for h in ACCURACY_STEPS]
        errs=[r[3]['energy_defect'] for r in runs]
        difference=max(float(np.max(norm(runs[-2][1]-runs[-1][1],axis=2))),0.)
        max_raw=max(r[3]['raw_sphere_defect'] for r in runs)
        max_tan=max(r[3]['raw_tangency_defect'] for r in runs)
        row=(name,*errs,difference,max_raw,max_tan)
        rows.append(row)
        for h,r in zip(ACCURACY_STEPS,runs):
            raw.append((name,time_end,h,*[r[3][k] for k in ['energy_defect','raw_sphere_defect','raw_tangency_defect','nfev']]))
        print(f'[Accuracy] {name}: ' + ' '.join(f'{e:.3e}' for e in errs)
              +f'; diff={difference:.3e}; raw sphere={max_raw:.3e}; tangent={max_tan:.3e}',flush=True)
    save_csv(out,'Table1_accuracy.csv',
        ['run','energy_defect_h0.24','energy_defect_h0.12','energy_defect_h0.06',
         'maximum_position_difference_h0.12_h0.06','max_raw_sphere_defect','max_raw_tangency_defect'],rows)
    save_csv(out,'Table1_accuracy_details.csv',
        ['run','integrated_T','max_step','energy_defect','raw_sphere_defect','raw_tangency_defect','nfev'],raw)
    return {'max_energy_defect':float(max(max(r[1:4]) for r in rows)),
            'max_raw_sphere_defect':float(max(r[5] for r in rows)),
            'max_raw_tangency_defect':float(max(r[6] for r in rows)),
            'rows':[dict(zip(['run','defect_024','defect_012','defect_006','refinement','raw_norm','raw_tangent'],r)) for r in rows]}


def verification_spectra(out, quick=False):
    """Independent floating-point checks against exact spectra in Appendix A.
    Do not describe these comparisons as symbolic/exact arithmetic.
    """
    spec={'Tetrahedron':[(0,3),(3,3),(1.5,2)],
          'Octahedron':[(0,3),(5,3),(1,3),(4,3)],
          'Icosahedron':[(0,3),(11,3),(1,5),(2.5,4),(8.5,4),(10,5)]}
    rows=[];biggest=0.
    for name,expected in spec.items():
        x=regular_shape(name);N=len(x)
        
        ev=eigvalsh(tangent_hessian(x,Params(sa=0.,sr=2.*N*N)))
        expect=np.sort(np.concatenate([np.full(count,eigen) for eigen,count in expected]))
        diff=float(np.max(np.abs(ev-expect)))
        if diff>5e-10: raise AssertionError(f'Appendix A spectrum mismatch {name}: {diff}')
        rows.append((name,N,diff));biggest=max(biggest,diff)
    
    cube=nrm(np.asarray(list(itertools.product([-1.,1.],repeat=3))))
    rng=np.random.default_rng(RANDOM_CONFIGURATION_SEED)
    configs=[regular_shape('Tetrahedron'),regular_shape('Octahedron'),cube,regular_shape('Icosahedron')]
    target=16 if quick else 120
    for k in range(target): configs.append(nrm(rng.normal(size=( [3,4,6,10][k%4],3))))
    minmargin=float('inf')
    for k,x in enumerate(configs):
        
        lam=float(eigvalsh(damping_matrix(x))[0]); gamma,_=gamma_general(x)
        if gamma<=0 or lam < gamma-1e-10: raise AssertionError(f'Holonomy spectrum mismatch index={k}')
        minmargin=min(minmargin,lam-gamma)
    save_csv(out,'TableS1_appendix_spectra.csv',['shape','N','max_eigenvalue_error'],rows)
    print(f'[Verification] Appendix spectral error {biggest:.3e}; damping {len(configs)} pass, min margin {minmargin:.3e}',flush=True)
    return {'random_seed':RANDOM_CONFIGURATION_SEED,
            'max_appendix_spectral_error':biggest,'damping_checks':len(configs),
            'smallest_spectral_margin':minmargin}



def linearization_spectrum(x, p):
    """Full tangent-space Jacobian at a stationary, force-balanced formation.

    The normalized mechanical energy is E=|V|^2/(2N)+E_C(X), hence
    the position-velocity linearization is [[0,I],[-N*H,-D]].
    This does not apply directly to rotating relative equilibria.
    """
    N = len(x)
    residual = float(np.max(norm(force(x, p), axis=1)))
    if residual > 1e-8:
        raise AssertionError(f'Linearization requires a stationary equilibrium: {residual:.3e}')
    B = tangent_frame(x)
    H = tangent_hessian(x, p, B)
    D = damping_matrix(x, p.kappa)
    m = 2*N
    J = np.block([[np.zeros((m, m)), np.eye(m)], [-N*H, -D]])
    eig = np.linalg.eigvals(J)
    eig = eig[np.lexsort((eig.imag, eig.real))]

    # Check the position-force block independently by centered differences.
    h = 1e-5
    fd_error = 0.
    for k in range(m):
        w = B[:, k].reshape(N, 3)
        xp = nrm(x + h*w)
        xm = nrm(x - h*w)
        df = B.T @ ((force(xp, p) - force(xm, p))/(2*h)).ravel()
        fd_error = max(fd_error, float(norm(df + N*H[:, k])))
    if fd_error > 1e-6:
        raise AssertionError(f'Position Jacobian finite-difference mismatch: {fd_error:.3e}')

    # Rotation symmetry gives three stationary zero modes in the full Jacobian.
    R = rotation_frame(x, B)
    rotation_residual = float(norm(J @ np.vstack((R, np.zeros((m, 3))))))
    zero_tol = 1e-8
    n_zero = int(np.count_nonzero(abs(eig) < zero_tol))
    nullity = int(np.count_nonzero(np.linalg.svd(J, compute_uv=False) < zero_tol))
    if n_zero != 3 or nullity != 3 or rotation_residual > 1e-7:
        raise AssertionError(
            f'Unexpected rotation zero modes: eigenvalue count={n_zero}, '
            f'nullity={nullity}, residual={rotation_residual:.3e}'
        )
    nonzero = eig[abs(eig) >= zero_tol]
    dominant_real = float(np.max(nonzero.real))
    dominant = max(nonzero[np.abs(nonzero.real - dominant_real) < 1e-8],
                   key=lambda z: z.imag)
    if dominant_real >= 0:
        raise AssertionError(f'Non-decaying non-rotation mode: {dominant}')

    info = {'N': N, 'force_residual_max': residual,
            'matrix_dimension': 2*m, 'zero_eigenvalues': n_zero,
            'geometric_nullity': nullity,
            'rotation_mode_residual': rotation_residual,
            'force_jacobian_fd_max_error': fd_error,
            'dominant_real_part': dominant_real,
            'dominant_imag_part_positive': float(dominant.imag),
            'linearized_decay_rate': -dominant_real,
            'zero_tolerance': zero_tol}
    return eig, info


def verification_linearization(out, quick=False):
    """Reproduce the six-agent Fig. 5 candidate and its full Jacobian spectrum."""
    N, beta = 6, .30
    x, p, candidate = find_stable_minimum(N, beta, range(173100, 173125))
    eig, info = linearization_spectrum(x, p)
    # Independent consistency target: Section 7.4 of manuscript version 94.
    target = -0.04742 + 0.04257j
    if not np.isclose(info['dominant_real_part'], target.real, atol=1e-4) or not np.isclose(
            info['dominant_imag_part_positive'], target.imag, atol=1e-4):
        raise AssertionError('Fig. 5 dominant eigenvalue differs from the manuscript value')
    save_csv(out, 'TableS2_linearization_eigenvalues.csv',
             ['index', 'real_part', 'imag_part', 'absolute_value'],
             [(k+1, float(z.real), float(z.imag), float(abs(z)))
              for k, z in enumerate(eig)])
    print(f"[Linearization] Fig. 5 candidate seed={candidate['seed']}; "
          f"equilibrium residual={info['force_residual_max']:.3e}; "
          f"zero modes={info['zero_eigenvalues']}; "
          f"dominant eigenvalues={info['dominant_real_part']:.8f}"
          f" +/- {info['dominant_imag_part_positive']:.8f}i; "
          f"finite-difference error={info['force_jacobian_fd_max_error']:.3e}",
          flush=True)
    return {'beta': beta, 'candidate': candidate,
            'parameters': {'sa': p.sa, 'sr': p.sr, 'kappa': p.kappa},
            **info}

def selftest():
    """Finite-difference cross-check for analytic Riemannian Hessian and force."""
    rng=np.random.default_rng(1013)
    x=nrm(rng.normal(size=(5,3)))
    p=Params(sr=.55)
    assert norm(force(x,p)+5*tangent_grad(x,p))<1e-11
    B=tangent_frame(x)
    H=tangent_hessian(x,p,B)
    w=B[:,1].reshape(5,3)
    def expmap(step):
        speed=norm(w,axis=1)
        factor = np.full_like(speed, step)
        mask = speed > 1e-14
        factor[mask] = np.sin(step*speed[mask])/speed[mask]
        return nrm(np.cos(step*speed)[:,None]*x + factor[:,None]*w)
    h=1e-4
    second_fd=(energy(expmap(h),np.zeros_like(x),p)-2*energy(x,np.zeros_like(x),p)
              +energy(expmap(-h),np.zeros_like(x),p))/(h*h)
    expected=H[1,1]
    if abs(second_fd-expected)>2e-7:
        raise AssertionError(f'Hessian finite difference mismatch: {second_fd} vs {expected}')
    
    for name in ['Tetrahedron','Octahedron','Icosahedron']:
        X=regular_shape(name)
        assert norm(force(X,Params(sr=1.8)))<1e-11
        ev=normal_spectrum(X,Params(sr=2*len(X)*.77/(len(X)-1)))
        assert ev[0]>0
    print(f'[selftest] Force-gradient identity and Hessian FD check pass: {second_fd:.8f} vs {expected:.8f}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['quick','full'],default='full',
                        help='quick: smoke test; full: all manuscript-oriented figures')
    parser.add_argument('--out',default='figures_output',help='Output directory')
    parser.add_argument('--only',nargs='+',choices=['accuracy','verification','regimes','holonomy','polarization','threshold','settling','steering','linearization'],
                        help='Optional subset of figure groups')
    args=parser.parse_args()
    out=Path(args.out).expanduser().resolve()
    out.mkdir(parents=True,exist_ok=True)
    style();selftest()
    groups={'accuracy':fig0_accuracy,'verification':verification_spectra,
            'regimes':fig1_regimes,'holonomy':fig2_holonomy,
            'polarization':fig3_polarization,'threshold':fig4_threshold,
            'settling':fig5_settling,'steering':fig6_steering,
            'linearization':verification_linearization}
    todo=args.only or list(groups)
    results={'mode':args.mode,'note':'All numbers are freshly computed; no archive data were used.'}
    for i,name in enumerate(todo,1):
        print(f'\n========== [{i}/{len(todo)}] {name} ========== ',flush=True)
        results[name]=groups[name](out,quick=(args.mode=='quick'))
        (out/'summary.json').write_text(json.dumps(results,indent=2,ensure_ascii=False,allow_nan=False))
    print(f'\nAll requested figures written to: {out}',flush=True)


if __name__=='__main__':
    main()
