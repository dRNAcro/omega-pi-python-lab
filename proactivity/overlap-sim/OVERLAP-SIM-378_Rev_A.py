import numpy as np, itertools, csv
rng=np.random.default_rng(27027)
names=['Ω','Π','Πf','Ψ','Ω̂','Φ','Λ','RA','Δ','M','Ξ','Err','EC','ConΨ','RC','Υ','ℰ','Γf','Bridge','TAO','Eigen-Seed','τ','T_ref','Border Control','ARIADNA P.R.O.C.','CorrPen','Q-gate','Meta-GA']
cls=['F01','F02','F02','F03','F03','F04','F05','F05','F06','F07','F08','F09','F09','F10','F11','F12','F13','F14','F14','F15','F15','F16','F16','F17','F18','F05','F05','F05']
x=rng.normal(size=(3000,4)); z=x[:,0]+.6*x[:,1]-.3*x[:,2]
f={'Ω':z,'Υ':.8*z,'Λ':np.tanh(z),'RA':np.tanh(z+.22*x[:,3]),'Γf':np.sin(z),'Bridge':np.sin(z+.55*x[:,2]),'τ':np.cos(z),'T_ref':np.cos(z+.4*x[:,3]),'Ψ':np.tanh(x[:,0]),'Ω̂':x[:,0],'Err':abs(z),'EC':-.4*z,'TAO':np.tanh(x[:,0]+x[:,3]),'Eigen-Seed':x[:,0]+x[:,3],'CorrPen':z-.2*abs(x[:,2]),'Q-gate':(z>0).astype(float),'Border Control':(x[:,0]>0).astype(float),'ARIADNA P.R.O.C.':x[:,0],'Meta-GA':np.tanh(x[:,1])}
for j,name in enumerate(q for q in names if q not in f):
 w=rng.normal(size=4);w/=np.linalg.norm(w);f[name]=np.tanh(x@w+(.1+.07*j)*x[:,j%4]**2)
perm=rng.permutation(3000);train=perm[:2100];test=perm[2100:];rows=[]
for i,j in itertools.combinations(range(28),2):
 a,b=names[i],names[j];y,t=f[a],f[b]
 fit=np.linalg.lstsq(np.column_stack([np.ones(2100),t[train]]),y[train],rcond=None)[0]
 baseline=np.mean((y[test]-y[train].mean())**2)
 r2=1-np.mean((y[test]-fit[0]-fit[1]*t[test])**2)/baseline
 shuffled=t[test][rng.permutation(900)]
 sr2=1-np.mean((y[test]-fit[0]-fit[1]*shuffled)**2)/baseline
 same=cls[i]==cls[j]
 rows.append(dict(a=a,b=b,class_a=cls[i],class_b=cls[j],corr=round(float(np.corrcoef(y,t)[0,1]),5),replace_R2=round(float(r2),5),shuffle_R2=round(float(sr2),5),same_class=int(same),screen=int(same and r2>=.8 and sr2<.1)))
assert len(rows)==378 and len({(r['a'],r['b']) for r in rows})==378
path='/mnt/data/OVERLAP-SIM-378_Rev_A.csv'
with open(path,'w',encoding='utf-8',newline='') as out:
 w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
with open(path,encoding='utf-8',newline='') as inp: check=list(csv.DictReader(inp))
assert len(check)==378 and sum(int(r['screen']) for r in check)==sum(r['screen'] for r in rows)
print('PASS',len(rows),'same_class',sum(r['same_class'] for r in rows),'screen',sum(r['screen'] for r in rows),'high_R2',sum(r['replace_R2']>=.8 for r in rows))
print('SCREENED',[(r['a'],r['b'],r['replace_R2']) for r in rows if r['screen']])
print('TOP',[(r['a'],r['b'],r['replace_R2']) for r in sorted(rows,key=lambda r:r['replace_R2'],reverse=True)[:8]])
