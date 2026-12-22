# Post-hoc: rerun repova s trenutnim kodom vs cache; C tt/vmask/expanded vs Python brute force.
import json, sys, time, numpy as np
sys.path.insert(0,'/home/hatch/workspace/proactivity/ct15c-pilot')
import test_ct15c_pilot as T
print("LABEL_NOISE", T.CT13.M.LABEL_NOISE, "ROUNDS", T.CT13.M.ROUNDS, "N_TRAIN", T.CT13.M.N_TRAIN, "BEAMS", T.CT13.BEAMS)
H='/home/hatch/workspace/proactivity/ct15c-pilot'
cache={k:json.load(open(f'{H}/cache_k{k}.json')) for k in (8,16)}
for k,reps in ((8,[0,1,57,199]),(16,[0,19,20,199])):
    for rep in reps:
        t0=time.time(); chk=T.run_rep((k,rep)); dt=time.time()-t0
        same = chk['cells']==cache[k][rep]['cells']
        print(f"rerun k{k} rep{rep}: identical_to_cache={same} ({dt:.1f}s)")
        if not same:
            for e in chk['cells']:
                for t in chk['cells'][e]:
                    for f in chk['cells'][e][t]:
                        if chk['cells'][e][t][f]!=cache[k][rep]['cells'][e][t][f]:
                            print("  diff",e,t,f,chk['cells'][e][t][f],cache[k][rep]['cells'][e][t][f])
# tt/vmask/expanded brute force on one search, both modes
k,rep,truth,env=8,3,'ANDOR3','OLD'
nc=T.CT10.TRUTHS[truth][0]
draws=T.CT10.base_draws(k,rep,nc,T.BASE)
d,envB,Xtr,ytr,evals,decoy=T.CT10.dataset(k,truth,env,draws)
acorr=T.CT11.acorr_of(d,nc+k)
for mode in (0,2):
    S=T.search_mode(d,nc+k,128,acorr,mode,expanded=True,nc=nc)
    op,left,right,var,neg,size,seq=[a.astype(int) for a in S['node_arrs']]
    full=(1<<(1<<nc))-1
    tt=np.zeros(len(op),dtype=np.int64); vm=np.zeros(len(op),dtype=np.int64)
    for n in range(len(op)):  # nodes created after children -> topological
        if op[n]==0:
            t=sum(((i>>var[n])&1)<<i for i in range(1<<nc)) if var[n]<nc else 0
            if neg[n]: t^=full
            tt[n]=t; vm[n]=1<<var[n]
        elif op[n]==3: tt[n]=tt[left[n]]^full; vm[n]=vm[left[n]]
        elif op[n]==1: tt[n]=tt[left[n]]&tt[right[n]]; vm[n]=vm[left[n]]|vm[right[n]]
        else: tt[n]=tt[left[n]]|tt[right[n]]; vm[n]=vm[left[n]]|vm[right[n]]
    print(f"mode{mode}: nnodes={len(op)} ne={len(S['scores'])} tt_match={bool((tt==S['tt'].astype(np.int64)).all())} vmask_match={bool((vm==S['vmask'].astype(np.int64)).all())}")
    # expanded brute force: per entry mask, nodes minsz<size<=minsz+6 sorted size,seq cap16
    # need node masks: not exported; reconstruct entry of node via mask? Use reps+exp sets sanity:
    # check exp nodes sizes in (minsz, minsz+6], count<=16+reps, sorted size/seq within exp part
    bad=0
    for i in range(len(S['scores'])):
        nodes_i=S['exp_reps'][S['exp_off'][i]:S['exp_off'][i]+S['exp_cnt'][i]]
        reps_i=S['reps'][S['rep_off'][i]:S['rep_off'][i]+S['rep_cnt'][i]]
        if not (nodes_i[:len(reps_i)]==reps_i).all(): bad+=1; continue
        extra=nodes_i[len(reps_i):]
        if len(extra)>16: bad+=1; continue
        if len(extra):
            sz=size[extra]; sq=seq[extra]
            if not ((sz>S['minsz'][i])&(sz<=S['minsz'][i]+6)).all(): bad+=1; continue
            if list(zip(sz.tolist(),sq.tolist()))!=sorted(zip(sz.tolist(),sq.tolist())): bad+=1
        if len(reps_i) and not (size[reps_i]==S['minsz'][i]).all(): bad+=1
    print(f"mode{mode}: expanded/reps structural violations={bad}/{len(S['scores'])} entries")
