import numpy as np, sys
sys.path.insert(0,'/home/hatch/workspace/your_files/omega-pi')
from ref_statistika import bootstrap_ci

# Izmišljeni primjer iz prijedloga, označen kao ilustracija, ne mjerenje
data = {
 5:(22.0,0.03,0.32,(21.4,22.7)),
 10:(22.1,0.05,0.24,(21.5,22.8)),
 25:(22.9,0.11,0.12,(22.1,23.7)),
 50:(23.2,0.29,0.04,(22.4,24.0)),
 75:(29.8,0.72,0.01,(29.0,30.7)),
}
best=min(v[0] for v in data.values()); best_ci=data[5][3]
acceptable=[q for q,v in data.items() if v[3][0]<=best_ci[1] and v[1]<0.5]
chosen=max(acceptable)
for q,(rl,nr,fa,ci) in data.items(): print(f"P{q} RL {rl} NR {nr} FA {fa} CI{ci}")
print("Prihvatljivi",acceptable,"odabrani P",chosen)
