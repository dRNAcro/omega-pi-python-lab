import numpy as np, json, csv
from pathlib import Path
p=Path('/mnt/data')
rng=np.random.default_rng(27027)
labels=['Ω','Π','Πf','Ψ','Ω̂','Φ','Λ','RA','Δ','M','Ξ','Err','EC','ConΨ','RC','Υ','ℰ','Γf','Bridge','TAO','Eigen-Seed','τ','T_ref','Border Control','ARIADNA P.R.O.C.','CorrPen','Q-gate','Meta-GA']
classes=['F01','F02','F02','F03','F03','F04','F05','F05','F06','F07','F08','F09','F09','F10','F11','F12','F13','F14','F14','F15','F15','F16','F16','F17','F18','F05','F05','F05']
# Synthetic interface signatures: 6 dimensions, explicitly constructed, not observed.
base=rng.normal(size=(18,6)); base/=np.linalg.norm(base,axis=1,keepdims=True)
idx={f'F{i+1:02d}':i for i in range(18)}
sig=np.array([base[idx[c]] for c in classes]);
# targeted synthetic mechanisms, intentionally contrasting equivalent, partial and distinct behavior
n=3000
x=rng.normal(size=(n,4)); latent=x[:,0]+0.6*x[:,1]-0.3*x[:,2]
noise=rng.normal(size=n)
func={
'Λ':np.tanh(latent), 'RA':np.tanh(latent+0.22*x[:,3]),
'Γf':np.sin(latent), 'Bridge':np.sin(latent+0.55*x[:,2]),
'τ':np.cos(latent), 'T_ref':np.cos(latent+0.4*x[:,3]),
'CorrPen':latent-0.2*np.abs(x[:,2]), 'Q-gate':(latent>0).astype(float),
'Border Control':(x[:,0]>0).astype(float), 'ARIADNA P.R.O.C.':x[:,0].copy(),
'Ψ':np.tanh(x[:,0]), 'Ω̂':x[:,0], 'Err':np.abs(latent), 'EC':-0.4*latent,
'TAO':np.tanh(x[:,0]+x[:,3]), 'Eigen-Seed':x[:,0]+x[:,3],
'Ω':latent, 'Υ':0.8*latent, 'Meta-GA':np.tanh(x[:,1])}
# measure output overlap via absolute correlation; signed correlation retained for interpretation
pairs=[('Λ','RA'),('Γf','Bridge'),('τ','T_ref'),('CorrPen','Q-gate'),('Border Control','ARIADNA P.R.O.C.'),('Ψ','Ω̂'),('Err','EC'),('TAO','Eigen-Seed'),('Ω','Υ'),('Λ','Meta-GA')]
rows=[]
for a,b in pairs:
    y,z=func[a],func[b]
    corr=float(np.corrcoef(y,z)[0,1]); mse=float(np.mean((y-z)**2));
    # replacement test: predict original output from replacement using fixed 70/30 split, linear adapter trained only on train
    perm=rng.permutation(n); tr,te=perm[:2100],perm[2100:]
    mat=np.stack([np.ones(len(tr)),z[tr]],axis=1)
    coef=np.linalg.lstsq(mat,y[tr],rcond=None)[0]
    pred=coef[0]+coef[1]*z[te]
    baseline=np.mean((y[te]-np.mean(y[tr]))**2)
    replace_r2=1-np.mean((y[te]-pred)**2)/baseline
    # shuffle control: replace z with independently shuffled values in test
    shuffled=z[te][rng.permutation(len(te))]
    shuffle_pred=coef[0]+coef[1]*shuffled
    shuffle_r2=1-np.mean((y[te]-shuffle_pred)**2)/baseline
    rows.append(dict(pair=f'{a} / {b}',corr=round(corr,4),mse=round(mse,4),replace_R2=round(float(replace_r2),4),shuffle_R2=round(float(shuffle_r2),4)))
with open(p/'OVERLAP-SIM-01_Rev_A.csv','w',newline='',encoding='utf-8') as f:
 w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
with open(p/'OVERLAP-SIM-01_Rev_A.json','w',encoding='utf-8') as f:
 json.dump({'status':'SYNTHETIC_ONLY','seed':27027,'n':n,'labels':labels,'classes':classes,'assumptions':'Synthetic handcrafted functions; no REF source binding; replacement uses linear adapter trained on 70% of synthetic observations; 30% held out. No real CUT or architectural isolation performed.','results':rows},f,ensure_ascii=False,indent=2)
print(json.dumps(rows,ensure_ascii=False,indent=2))
