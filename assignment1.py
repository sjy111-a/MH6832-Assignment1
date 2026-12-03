"""MH6832 Assignment 1: reproducible experiments. Python 3.10+, NumPy, Matplotlib."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
SEED = 20261203
D = 10
L, X0, H = 40.0, 100.0, 160.0
GRID = np.arange(L, H, 5.0)
GAMMA, ALPHA = 0.95, 0.02
ETA = 1e-10
# Distinct probabilities and stock-specific binomial weekly returns.
P_UP = np.array([.42,.44,.46,.48,.50,.52,.54,.56,.58,.60])
R_UP = np.array([.15,.14,.13,.12,.11,.10,.09,.08,.07,.06])
R_DN = -np.array([.10,.095,.09,.085,.08,.075,.07,.065,.06,.055])
# Dollar allocations; each portfolio costs $40 and is feasible at every grid state.
ACTIONS = np.zeros((6,D))
ACTIONS[0,0]=40
ACTIONS[1,1]=40
ACTIONS[2,2]=40
ACTIONS[3,3]=40
ACTIONS[4,0:2]=20
ACTIONS[5,4:6]=20
ACTION_NAMES = ['P1: $40 S1','P2: $40 S2','P3: $40 S3','P4: $40 S4','P5: $20 S1+$20 S2','P6: $20 S5+$20 S6']
N_OUT = 1 << D
BITS = ((np.arange(N_OUT)[:,None] >> np.arange(D)) & 1).astype(bool)
Z = np.where(BITS, R_UP, R_DN)
PROB = np.prod(np.where(BITS, P_UP, 1-P_UP), axis=1)
assert np.isclose(PROB.sum(),1)

def project(y):
    if y < L: return -1
    if y >= H: return len(GRID)
    return int(np.floor((y-L)/5.0 + 1e-10))

def transition_arrays():
    # next-state index: -1=Low, len(GRID)=High; rewards use unprojected Y.
    ns=np.empty((len(GRID),len(ACTIONS),N_OUT),dtype=np.int16)
    rew=np.empty((len(GRID),len(ACTIONS),N_OUT),dtype=np.float64)
    for s,x in enumerate(GRID):
        for a,alloc in enumerate(ACTIONS):
            y=x+Z@alloc
            ns[s,a]=np.array([project(v) for v in y],dtype=np.int16)
            rew[s,a]=1-np.exp(-ALPHA*y)
    return ns,rew

NS, REW = transition_arrays()
PTRANS=np.zeros((len(GRID),len(ACTIONS),len(GRID)))
for s in range(len(GRID)):
    for a in range(len(ACTIONS)):
        for j in range(len(GRID)):
            PTRANS[s,a,j]=PROB[NS[s,a]==j].sum()
ER=np.einsum('o,sao->sa',PROB,REW)

# Exact Bellman action values and policy evaluation under the known law.
def q_from_v(v):
    cont=np.zeros_like(NS,dtype=float)
    valid=(NS>=0)&(NS<len(GRID))
    cont[valid]=v[NS[valid]]
    return np.einsum('o,sao->sa',PROB,REW+GAMMA*cont)

def value_iteration():
    v=np.zeros(len(GRID)); hist=[]
    while True:
        q=q_from_v(v); vn=q.max(axis=1); hist.append(vn[np.where(GRID==X0)[0][0]])
        delta=np.max(np.abs(vn-v)); v=vn
        if delta<=ETA: break
    q=q_from_v(v); pi=q.argmax(axis=1)
    return v,pi,np.array(hist)

def policy_eval(pi, stochastic=None, tol=1e-12):
    if stochastic is None:
        probs=np.eye(len(ACTIONS))[pi]
    else: probs=stochastic
    v=np.zeros(len(GRID))
    for _ in range(100000):
        q=q_from_v(v); vn=np.sum(probs*q,axis=1)
        if np.max(np.abs(vn-v))<tol: return vn
        v=vn
    raise RuntimeError('policy evaluation did not converge')

def policy_iteration():
    pi=np.zeros(len(GRID),dtype=int)
    hist=[]; policies=[pi.copy()]
    while True:
        v=policy_eval(pi); hist.append(v[np.where(GRID==X0)[0][0]])
        q=q_from_v(v); improved=q.argmax(axis=1)
        # Keep current action on numerical ties.
        for s in range(len(GRID)):
            best=q[s].max(); ties=np.flatnonzero(np.isclose(q[s],best,atol=1e-12,rtol=0))
            if pi[s] in ties: improved[s]=pi[s]
            else: improved[s]=ties[0]
        if np.array_equal(improved,pi): break
        pi=improved; policies.append(pi.copy())
    return v,pi,np.array(hist),policies

VSTAR, PISTAR, HIST_VI = value_iteration()
VPI, PIPI, HIST_PI, PI_POLICIES = policy_iteration()
assert np.max(np.abs(VSTAR-VPI))<1e-7
S0=int(np.where(GRID==X0)[0][0])

# Exact value of frozen stochastic/deterministic policies.
def eval_policy_value(pi, eps=0.0):
    probs=np.full((len(GRID),len(ACTIONS)),eps/len(ACTIONS))
    probs[np.arange(len(GRID)),pi]+=1-eps
    return policy_eval(pi,probs)[S0]

# First-visit MC control. Deterministic greedy tie rule: lowest action index.
def run_mc(mode, eps, seed, episodes=2000, checkpoints=(1,50,200,500,1000,2000)):
    rng=np.random.default_rng(seed)
    qsum=np.zeros((len(GRID),len(ACTIONS))); counts=np.zeros_like(qsum)
    pi=np.zeros(len(GRID),dtype=int)
    # Exploring starts: uniform over all feasible (wealth, action) pairs.
    pairs=[(s,a) for s in range(len(GRID)) for a in range(len(ACTIONS)) if ACTIONS[a].sum()<=GRID[s]]
    startvals=[]; gaps=[]; greedy_at=[]; final_pi=None
    checkpoints=set(checkpoints)
    for ep in range(1,episodes+1):
        if mode=='ES':
            s,a=pairs[rng.integers(len(pairs))]
        else:
            s=S0; a=None
        traj=[]; consecutive_down=0; steps=0
        while s>=0 and s<len(GRID):
            if a is None:
                if mode=='EG':
                    if rng.random()<eps: a=int(rng.integers(len(ACTIONS)))
                    else: a=int(pi[s])
                else: a=int(pi[s])
            # Sample a weekly 10-stock return vector using independent Bernoulli outcomes.
            up=rng.random(D)<P_UP
            z=np.where(up,R_UP,R_DN)
            y=GRID[s]+float(ACTIONS[a]@z)
            r=1-np.exp(-ALPHA*y)
            traj.append((s,a,r))
            consecutive_down = consecutive_down+1 if not np.any(up) else 0
            ns=project(y)
            steps+=1
            if ns<0 or ns>=len(GRID): break
            if consecutive_down>=24: break
            s=ns; a=None
        # Discounted returns and first occurrence of each (s,a) in this episode.
        G=0.0; returns=[0.0]*len(traj)
        for t in range(len(traj)-1,-1,-1):
            G=traj[t][2]+GAMMA*G; returns[t]=G
        seen=set(); visited=set()
        for t,(ss,aa,rr) in enumerate(traj):
            key=(ss,aa)
            if key not in seen:
                seen.add(key); qsum[ss,aa]+=returns[t]; counts[ss,aa]+=1
            visited.add(ss)
        # Improve only states visited in this episode; retain old policy elsewhere.
        qhat=np.divide(qsum,counts,out=np.zeros_like(qsum),where=counts>0)
        for ss in visited:
            best=np.max(qhat[ss]); ties=np.flatnonzero(np.isclose(qhat[ss],best,atol=1e-12,rtol=0))
            pi[ss]=int(ties[0])
        if ep in checkpoints:
            val=eval_policy_value(pi,eps=(0.0 if mode=='ES' else eps))
            gaps.append(max(0.0,VPI[S0]-val)); startvals.append(val); greedy_at.append(int(pi[S0]))
        final_pi=pi.copy()
    return final_pi,np.array(gaps),np.array(greedy_at),np.array(startvals)

# Figure 1
plt.figure(figsize=(6.3,2.6)); plt.plot(np.arange(1,len(HIST_VI)+1),HIST_VI,lw=1.8)
plt.xlabel('Value-iteration sweep k'); plt.ylabel(r'$v_k(x_0)$'); plt.grid(alpha=.25); plt.tight_layout(); plt.savefig(OUT/'value_iteration.pdf'); plt.close()
# Figure 2
plt.figure(figsize=(6.3,2.6)); plt.plot(np.arange(1,len(HIST_PI)+1),HIST_PI,marker='o',lw=1.8)
plt.xlabel('Policy-iteration round j'); plt.ylabel(r'$v_{\pi_j}(x_0)$'); plt.grid(alpha=.25); plt.tight_layout(); plt.savefig(OUT/'policy_iteration.pdf'); plt.close()

CHECKS=(1,50,200,500,1000,2000)
results={}
for name,mode,eps,seed in [('Exploring starts','ES',0.0,SEED+1),('epsilon=0.10','EG',0.10,SEED+2),('epsilon=0.30','EG',0.30,SEED+3)]:
    results[name]=run_mc(mode,eps,seed,2000,CHECKS)
plt.figure(figsize=(6.3,2.8))
for name,(pi,gaps,greedy,vals) in results.items(): plt.plot(CHECKS,gaps,marker='o',label=name,lw=1.5)
plt.xscale('log'); plt.xlabel('Training episodes n (log scale)'); plt.ylabel(r'$v^*(x_0)-v_{\pi_n}(x_0)$'); plt.legend(fontsize=7); plt.grid(alpha=.25); plt.tight_layout(); plt.savefig(OUT/'exploration_sensitivity.pdf'); plt.close()

# Fresh-episode exit tests for the final ES greedy policy and epsilon=.10 policy.
def test_exits(pi,eps,seed,N=1000):
    rng=np.random.default_rng(seed); lows=highs=weeks=0
    for _ in range(N):
        s=S0; t=0; consecutive_down=0
        while True:
            if eps and rng.random()<eps: a=int(rng.integers(len(ACTIONS)))
            else: a=int(pi[s])
            up=rng.random(D)<P_UP; z=np.where(up,R_UP,R_DN)
            y=GRID[s]+float(ACTIONS[a]@z); t+=1
            consecutive_down=consecutive_down+1 if not np.any(up) else 0
            ns=project(y)
            if ns<0: lows+=1; break
            if ns>=len(GRID): highs+=1; break
            if consecutive_down>=24: lows+=1; break
            s=ns
        weeks+=t
    return lows/N,highs/N,weeks/N

ESPI=results['Exploring starts'][0]; EPI=results['epsilon=0.10'][0]
EXIT_ES=test_exits(ESPI,0,SEED+101,N=1000); EXIT_EPS=test_exits(EPI,.10,SEED+102,N=1000)

# Write concise machine-readable experiment summary.
with open(OUT/'results.txt','w') as f:
    f.write(f'Seed={SEED}; d={D}; grid=[{L},{H}) step=5; x0={X0}; alpha={ALPHA}; gamma={GAMMA}; eta={ETA}\n')
    f.write('p_up='+np.array2string(P_UP,precision=2)+'\n')
    f.write('r_up='+np.array2string(R_UP,precision=2)+'\n')
    f.write('r_down='+np.array2string(R_DN,precision=3)+'\n')
    f.write(f'VI sweeps={len(HIST_VI)}; v*(x0)={VSTAR[S0]:.10f}; greedy={ACTION_NAMES[PISTAR[S0]]}\n')
    f.write(f'PI rounds={len(HIST_PI)}; v_PI(x0)={VPI[S0]:.10f}; greedy={ACTION_NAMES[PIPI[S0]]}; max value diff={np.max(np.abs(VSTAR-VPI)):.3g}\n')
    f.write('Policy table (wealth, initial, first improved, final):\n')
    init=PI_POLICIES[0]; first=PI_POLICIES[min(1,len(PI_POLICIES)-1)]
    for x in [40,60,100,140]:
        s=int(np.where(GRID==x)[0][0]); f.write(f'{x}: {ACTION_NAMES[init[s]]}; {ACTION_NAMES[first[s]]}; {ACTION_NAMES[PIPI[s]]}\n')
    f.write('MC checkpoints: '+str(CHECKS)+'\n')
    for name,(pi,gaps,greedy,vals) in results.items():
        f.write(f'{name}: gaps={np.round(gaps,6).tolist()}; greedy@x0 first/last={ACTION_NAMES[greedy[0]]}/{ACTION_NAMES[greedy[-1]]}\n')
    f.write(f'Exit test N=1000; ES (low,high,mean weeks)={EXIT_ES}; epsilon=.10={EXIT_EPS}\n')
print(open(OUT/'results.txt').read())
