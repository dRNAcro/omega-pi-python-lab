"""ST-1 novi CI i Cl — STVARNO iz LI-14 odluka, PRIJEDLOG, nije kanon.
Kriteriji zapisani PRIJE pokretanja (Copilot):
 CI=1-mean pairwise mean|X-Y| profila [0,1]; Lower95>0.8 organiziran,
 0.5-0.8 mjesovit, Upper95<0.5 dezorganiziran.
 Cl=(W50(AUC)-W50(X))/(W50(AUC)+W50(X)); >0.2 rana zrtva,
 +-0.2 sinkrono, <-0.2 kasni; jaka tvrdnja CI95 ne prelazi 0.
 DeltaCl=Cl(REL)-Cl(CON); Lower95>0 => REL odlazi prvi.
Operacionalizacija: LI-14 cache 200/k, W50-85 CORR4.
 R_REL=(F11-F01)/(F11-F01)@W50, R_CON=(F11-F10)/(F11-F10)@W50,
 AUCn=clip((AUC_REL-0.5)/0.5,0,1), R clip [0,1] primarno.
 W50 = linearna interpolacija prijelaza profila na 0.5.
Bootstrap 10000 uparenih ponavljanja, Holm primarna obitelj DeltaCl (2).
"""
import json, numpy as np, os
rng=np.random.default_rng(20261216)
WS=[50,60,65,67.5,70,72.5,75,77.5,80,82.5,85]
def load(k):
 d=json.load(open(os.path.expanduser(f'~/workspace/proactivity/a5-li14-drift/cache_li14_k{k}.json')))
 A={}
 for f in ['F11','F10','F01']:
  A[f]=np.array([[r[f'W{w:g}'][f]['cf'] for w in WS] for r in d])
 A['auc']=np.array([[r[f'W{w:g}']['auc_rel'] if r[f'W{w:g}']['auc_rel'] is not None else np.nan for w in WS] for r in d],dtype=float)
 A['eq']=np.array([[r[f'W{w:g}']['F11']['equiv'] for w in WS] for r in d])
 return A
def profiles(A,idx,clip=True):
 m={f:(np.nanmean(A[f][idx],0) if f=='auc' else A[f][idx].mean(0)) for f in A}
 rel=(m['F11']-m['F01'])/(m['F11'][0]-m['F01'][0])
 con=(m['F11']-m['F10'])/(m['F11'][0]-m['F10'][0])
 auc=np.clip((m['auc']-0.5)/0.5,0,1)
 if clip: rel,con=np.clip(rel,0,1),np.clip(con,0,1)
 return rel,con,auc,m
def cross(y):
 for i in range(len(WS)-1):
  if y[i]>=0.5>=y[i+1] and y[i]>y[i+1]:
   return WS[i]+(WS[i+1]-WS[i])*(y[i]-0.5)/(y[i]-y[i+1])
 return float('nan')
def stats(A,idx,clip=True):
 rel,con,auc,m=profiles(A,idx,clip)
 d=[np.mean(np.abs(rel-con)),np.mean(np.abs(rel-auc)),np.mean(np.abs(con-auc))]
 ci=1-np.mean(d); w=[cross(rel),cross(con),cross(auc)]
 cl=[(w[2]-w[0])/(w[2]+w[0]),(w[2]-w[1])/(w[2]+w[1])]
 return dict(rel=rel,con=con,auc=auc,d=d,ci=ci,w=w,cl=cl,dcl=cl[0]-cl[1],m=m)
out={}
for k in [8,16]:
 A=load(k); idx=np.arange(200); s=stats(A,idx)
 B=[]
 for _ in range(10000):
  j=rng.integers(0,200,200); t=stats(A,j); B.append([t['ci'],t['cl'][0],t['cl'][1],t['dcl'],t['w'][0],t['w'][1],t['w'][2]])
 B=np.array(B); ci95=np.percentile(B,[2.5,97.5],axis=0)
 p_dcl=2*min((B[:,3]<=0).mean(),(B[:,3]>=0).mean())
 sens=stats(A,idx,clip=False)
 # AUC raw sensitivity: profile=auc raw, W50 crossing 0.5
 aucraw=s['m']['auc']; wraw=cross(aucraw)
 print(f"\n=== k={k} generated eq W50 {int(A['eq'][:,0].sum())} F11 W67.5 {s['m']['F11'][3]:.3f} eq {int(A['eq'][:,3].sum())} W75 {s['m']['F11'][6]:.3f}/{int(A['eq'][:,6].sum())} W85 {s['m']['F11'][-1]:.3f}/{int(A['eq'][:,-1].sum())}")
 for i,w in enumerate(WS): print(f"W{w:g} R_REL {s['rel'][i]:.3f} R_CON {s['con'][i]:.3f} AUCn {s['auc'][i]:.3f} AUC {s['m']['auc'][i]:.3f}")
 print(f"d REL-CON {s['d'][0]:.3f} REL-AUC {s['d'][1]:.3f} CON-AUC {s['d'][2]:.3f}")
 print(f"CI {s['ci']:.3f} CI95 [{ci95[0,0]:.3f},{ci95[1,0]:.3f}]  neclip CI {sens['ci']:.3f}")
 print(f"W50 REL {s['w'][0]:.2f} [{ci95[0,4]:.2f},{ci95[1,4]:.2f}] CON {s['w'][1]:.2f} [{ci95[0,5]:.2f},{ci95[1,5]:.2f}] AUCn {s['w'][2]:.2f} [{ci95[0,6]:.2f},{ci95[1,6]:.2f}] AUCrawW50 {wraw}")
 print(f"Cl REL {s['cl'][0]:+.3f} [{ci95[0,1]:+.3f},{ci95[1,1]:+.3f}] CON {s['cl'][1]:+.3f} [{ci95[0,2]:+.3f},{ci95[1,2]:+.3f}] dCl {s['dcl']:+.3f} [{ci95[0,3]:+.3f},{ci95[1,3]:+.3f}] p {p_dcl:.4f}")
 out[str(k)]=dict(ci=s['ci'],ci95=ci95[:,0].tolist(),d=s['d'],w50=s['w'],cl=s['cl'],dcl=s['dcl'],
  cl_ci95=[ci95[:,1].tolist(),ci95[:,2].tolist()],dcl_ci95=ci95[:,3].tolist(),p_dcl=float(p_dcl),
  rel=s['rel'].tolist(),con=s['con'].tolist(),aucn=s['auc'].tolist(),ci_unclipped=sens['ci'])
# Holm 2
ps=sorted([(out[str(k)]['p_dcl'],k) for k in [8,16]])
print("\nHolm DeltaCl:",[(k,min(1,p*(2-i))) for i,(p,k) in enumerate(ps)])
json.dump(out,open(os.path.expanduser('~/workspace/proactivity/a5-st1-ci-cl/rezultati_st1_ci_cl.json'),'w'),indent=1)
