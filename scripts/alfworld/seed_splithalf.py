#!/usr/bin/env python
"""Does the per-game channel preference repeat? Sampled-seed rollouts of the two hidden-goal ALFWorld 4B actors.

Reads the T 0.3 rollouts, seeds 1-4, of the latent and the text actor on the 134 unseen games
(interlat/logs/alfworld/rollout/seeds_t03_unseen.sh) and the greedy label table (oracle_gate.py). Prints
  - games won per arm, with a bootstrap interval over sender messages
  - the correlation of D = latent - text between seed halves, and the same for fake channels made of two
    draws of one arm (the noise floor)
  - routing: channel chosen per game on two seeds, scored on the other two, with a shuffled-choice null
  - win rates by task type and room, and leave-one-message-out gates on those
Run on the Spark host or in the container, no GPU:  python3 scripts/alfworld/seed_splithalf.py
"""
import json, glob, csv, random, collections, itertools
import numpy as np, os
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R=f'{ROOT}/interlat/results_alfworld'; seeds=[1,2,3,4]
def load(d):
    o={}
    for f in glob.glob(d+'/[0-9]*.json'):
        m=json.load(open(f))['meta']; o[m['error'].split('json_2.1.1/')[-1]]=int(bool(m['success']))
    return o
lab={r['game']:r for r in csv.DictReader(open(f'{ROOT}/results/alfworld-4b-gate/label_table.csv'))}
games=sorted(lab); n=len(games)
Lm=np.array([[load(f'{R}/alfworld-4b-nogoal-latent-s1-500/unseen/latent-hidden_t03-s{s}')[g] for g in games] for s in seeds]).T
Tm=np.array([[load(f'{R}/alfworld-4b-nogoal-text-s1-500/unseen/text-hidden_t03-s{s}')[g] for g in games] for s in seeds]).T
L0=np.array([int(lab[g]['latent']) for g in games]); T0=np.array([int(lab[g]['text']) for g in games])
msg=np.array([lab[g]['message'] for g in games]); typ=np.array([lab[g]['type'] for g in games]); room=np.array([lab[g]['room'] for g in games])
um=sorted(set(msg)); idx={m:np.where(msg==m)[0] for m in um}
rng=random.Random(0); nprng=np.random.default_rng(0)
def boot(f,B=4000):
    v=[]
    for _ in range(B):
        ii=np.concatenate([idx[m] for m in rng.choices(um,k=len(um))]); v.append(f(ii))
    return np.percentile(v,[2.5,97.5])
D=Lm-Tm
lo,hi=boot(lambda ii:100*(Lm[ii].mean()-Tm[ii].mean()))
print(f'latent {100*Lm.mean():.1f} text {100*Tm.mean():.1f} diff {100*(Lm.mean()-Tm.mean()):+.1f} [{lo:+.1f},{hi:+.1f}] (4 seeds, bootstrap over messages)')
print('per seed diff:', [round(100*D[:,k].mean(),1) for k in range(4)], 'greedy', round(100*(L0-T0).mean(),1))
cor=lambda a,b: float(np.corrcoef(a,b)[0,1])
splits=[((0,1),(2,3)),((0,2),(1,3)),((0,3),(1,2))]
print('\n== repeat of the per-game preference D = latent - text')
rs=[cor(D[:,a].mean(1),D[:,b].mean(1)) for a,b in splits]; print('corr between halves, 3 splits:',[round(r,2) for r in rs],'mean',round(np.mean(rs),2))
r1=[cor(D[:,i],D[:,j]) for i,j in itertools.combinations(range(4),2)]; print('corr single seed vs single seed, 6 pairs:',[round(r,2) for r in r1],'mean',round(np.mean(r1),2))
lo,hi=boot(lambda ii:np.mean([cor(D[ii][:,a].mean(1),D[ii][:,b].mean(1)) for a,b in splits])); print(f'  bootstrap CI of the mean half-vs-half corr: [{lo:+.2f},{hi:+.2f}]')
# crossed: latent seeds a with text seeds c  vs latent seeds b with text seeds d (all independent draws)
print('== null: fake channels made of two draws of ONE arm; D\' = X_a - X_b vs X_c - X_d, all pairings')
for name,M in(('latent',Lm),('text',Tm)):
    v=[]
    for a,b,c,d in itertools.permutations(range(4)):
        if a<c: v.append(cor(M[:,a]-M[:,b],M[:,c]-M[:,d]))
    print(f'  {name}: mean corr {np.mean(v):+.3f} (min {min(v):+.2f}, max {max(v):+.2f}, {len(v)} pairings)')
print('== how much is each arm\'s own outcome repeatable (game difficulty)')
for name,M in(('latent',Lm),('text',Tm)):
    print(f'  {name}: single-seed corr mean {np.mean([cor(M[:,i],M[:,j]) for i,j in itertools.combinations(range(4),2)]):+.2f}; half-vs-half {np.mean([cor(M[:,a].mean(1),M[:,b].mean(1)) for a,b in splits]):+.2f}')
print('  latent vs text, different seeds, single:', round(np.mean([cor(Lm[:,i],Tm[:,j]) for i in range(4) for j in range(4) if i!=j]),2), '; half vs other half:', round(np.mean([cor(Lm[:,a].mean(1),Tm[:,b].mean(1)) for a,b in splits]+[cor(Lm[:,b].mean(1),Tm[:,a].mean(1)) for a,b in splits]),2))
print('\n== routing: choose per game on 2 seeds, score on the other 2; gain over ALWAYS-LATENT and over the better arm')
def route(ch, Ls, Ts, default=1):
    pick=np.where(ch>0,1,np.where(ch<0,0,default)); return np.where(pick==1,Ls,Ts), pick
gl=[];gb=[];perm_p=[]
for a,b in splits:
    for x,y in((a,b),(b,a)):
        ch=D[:,x].sum(1); Ls=Lm[:,y].mean(1); Ts=Tm[:,y].mean(1); out,pick=route(ch,Ls,Ts)
        g=100*(out.mean()-Ls.mean()); gl.append(g); gb.append(100*(out.mean()-max(Ls.mean(),Ts.mean())))
        null=[]
        for _ in range(2000):
            p=nprng.permutation(n); o,_=route(ch[p],Ls,Ts); null.append(100*(o.mean()-Ls.mean()))
        perm_p.append(np.mean(np.array(null)>=g))
        print(f'  choose {[seeds[k] for k in x]} score {[seeds[k] for k in y]}: routed {100*out.mean():.1f} latent {100*Ls.mean():.1f} text {100*Ts.mean():.1f} | vs latent {g:+.1f} | to text {100*(1-pick.mean()):.0f}% | shuffled-choice null mean {np.mean(null):+.1f}, p {perm_p[-1]:.3f}')
print(f'  mean gain over always-latent {np.mean(gl):+.1f}, over the better arm {np.mean(gb):+.1f}')
def f(ii):
    v=[]
    for a,b in splits:
        for x,y in((a,b),(b,a)):
            ch=D[ii][:,x].sum(1); Ls=Lm[ii][:,y].mean(1); Ts=Tm[ii][:,y].mean(1); o,_=route(ch,Ls,Ts); v.append(100*(o.mean()-max(Ls.mean(),Ts.mean())))
    return np.mean(v)
lo,hi=boot(f,2000); print(f'  bootstrap CI (messages) of mean gain over the better arm: [{lo:+.1f},{hi:+.1f}]')
print('  oracle with all 4 seeds in-sample (pick higher 4-seed win rate):', round(100*np.maximum(Lm.mean(1),Tm.mean(1)).mean(),1), 'vs latent', round(100*Lm.mean(),1))
print('== same routing between two fake channels of one arm (choose 1 seed each, score 1 seed each), gain over the better fake arm')
for name,M in(('latent',Lm),('text',Tm)):
    v=[]
    for a,b,c,d in itertools.permutations(range(4)):
        ch=M[:,a]-M[:,b]; A=M[:,c]; B=M[:,d]; default=1 if A.mean()>=B.mean() else 0
        o,_=route(ch,A,B,default); v.append(100*(o.mean()-max(A.mean(),B.mean())))
    print(f'  {name}: mean {np.mean(v):+.2f} (min {min(v):+.1f}, max {max(v):+.1f}, 24 assignments)')
v=[]
for i,j in itertools.permutations(range(4),2):
    ch=D[:,i]; A=Lm[:,j]; B=Tm[:,j]; default=1 if A.mean()>=B.mean() else 0
    o,_=route(ch,A,B,default); v.append(100*(o.mean()-max(A.mean(),B.mean())))
print(f'  real latent vs text, choose 1 seed, score 1 seed: mean {np.mean(v):+.2f} (min {min(v):+.1f}, max {max(v):+.1f}, 12 pairs)')
print('\n== what the preference goes with (4-seed win rates)')
for key,arr in(('type',typ),('room',room)):
    for k in sorted(set(arr)):
        ii=arr==k; print(f'  {key} {k:28s} n={ii.sum():3d} latent {100*Lm[ii].mean():5.1f} text {100*Tm[ii].mean():5.1f} diff {100*(Lm[ii].mean()-Tm[ii].mean()):+6.1f}')
ds=D.sum(1); print('games with |sum D| >= 2:', int((ds>=2).sum()),'latent,',int((ds<=-2).sum()),'text; of',n)
# leave-one-message-out type gate and type x room gate on 4-seed means
for nm,keyarr in(('type',typ),('room',room),('type+room',np.array([a+'|'+b for a,b in zip(typ,room)]))):
    out=np.zeros(n)
    for m in um:
        te=idx[m]; tr=np.setdiff1d(np.arange(n),te)
        for i in te:
            s=tr[keyarr[tr]==keyarr[i]]
            pick = 1 if (len(s)==0 or Lm[s].mean()>=Tm[s].mean()) else 0
            out[i]=Lm[i].mean() if pick else Tm[i].mean()
    lo,hi=boot(lambda ii:100*(out[ii].mean()-Lm[ii].mean()),2000)
    print(f'  leave-one-message-out {nm} gate: {100*out.mean():.1f} vs latent {100*Lm.mean():.1f} = {100*(out.mean()-Lm.mean()):+.1f} [{lo:+.1f},{hi:+.1f}]')
