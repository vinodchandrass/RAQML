"""Read existing results only; no learning, solver, simulation or hardware execution."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MultipleLocator

root=Path(__file__).resolve().parent
out=root.parent/'figures'
out.mkdir(exist_ok=True)
c4=pd.read_csv(root/'C4/results/aggregate.csv')
c5=pd.read_csv(root/'C5/results/aggregate_joint_worst.csv')
hardware=pd.read_csv(root/'raqml_hardware_replay.csv')
finite=pd.read_csv(root/'raqml_finite_shot.csv')
key=['instance','scenario','regime','target','policy','prior']
x=hardware.merge(finite,on=key,validate='one_to_one',suffixes=('','_f'))
assert len(x)==2880 and not x.duplicated(key).any()
assert np.allclose(x.coverage,x.coverage_f,atol=1e-12)
assert (x.lower<=x.coverage+1e-10).all() and (x.coverage<=x.upper+1e-10).all()

# C7/C8 values transcribed from the user's PASS summaries, not computed by re-running.
targets=[.5,.7,.9]
sim={
  'Nominal adaptive':[.07561728395061729,.5335648148148148,.5779320987654321],
  'Robust adaptive':[.11419753086419752,.1284722222222222,.14699074074074073],
  'Robust fixed':[.10841049382716049,.14660493827160495,.1597222222222222],
  'Coverage-margin (both)':[0.,0.,0.],
}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'axes.titlesize':10,
                     'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,
                     'ps.fonttype':42,'legend.fontsize':8,'axes.linewidth':.75})
colors={'classical_selective':'#222222','adaptive_robust':'#007C83','adaptive_mean':'#2C6CBA',
        'fixed_hybrid':'#B05C19','adaptive_cost_blind':'#8351A2'}
markers={'classical_selective':'s','adaptive_robust':'o','adaptive_mean':'^','fixed_hybrid':'D'}
styles={'classical_selective':'-','adaptive_robust':'-','adaptive_mean':'--','fixed_hybrid':':'}
labels={'classical_selective':'Classical selective','adaptive_robust':'Robust adaptive',
        'adaptive_mean':'Mean adaptive','fixed_hybrid':'Fixed hybrid'}

fig,ax=plt.subplots(1,2,figsize=(7.25,3.15),sharey=True)
for a,df,col,title in [(ax[0],c4,'worst_objective','(a) Noise only (C4)'),
                        (ax[1],c5,'worst_joint_objective','(b) Noise + reweighting (C5)')]:
    ref=df[df.method=='classical_selective'].set_index('price')[col]
    for m in labels:
        z=df[df.method==m].sort_values('price')
        delta=z[col].to_numpy()-ref.loc[z.price].to_numpy()
        a.plot(range(3),delta*1000,color=colors[m],marker=markers[m],linestyle=styles[m],
               linewidth=1.55,markersize=4.6,label=labels[m])
    a.set_xticks(range(3),['0.002','0.02','0.10'])
    a.set_xlabel('Price per 512 total shots')
    a.set_title(title,loc='left',fontweight='bold')
    a.set_ylim(-.8,16)
    a.yaxis.set_major_locator(MultipleLocator(4))
    a.grid(axis='y',color='#DADFE0',linewidth=.6)
ax[0].set_ylabel(r'Excess worst objective ($\times 10^{-3}$)')
handles,ls=ax[0].get_legend_handles_labels()
fig.legend(handles,ls,loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.5,.005))
fig.subplots_adjust(left=.11,right=.985,top=.89,bottom=.24,wspace=.12)
fig.savefig(out/'RAQML_Fig02_Tabular_Comparisons.pdf',bbox_inches='tight')
fig.savefig(out/'RAQML_Fig02_Tabular_Comparisons_600dpi.png',dpi=600,bbox_inches='tight')
plt.close(fig)

fig,ax=plt.subplots(1,2,figsize=(7.25,3.65))
simstyle=[('#565656','^','--'),('#007C83','o','-'),('#B05C19','D',':'),('#2C6CBA','s','-')]
for (label,vals),(color,m,style) in zip(sim.items(),simstyle):
    ax[0].plot(targets,vals,marker=m,linestyle=style,color=color,linewidth=1.6,markersize=4.8,label=label)
ax[0].set_title('(a) Coverage shortfalls (C7/C8)',loc='left',fontweight='bold')
ax[0].set_xlabel('Minimum coverage target')
ax[0].set_ylabel('Fraction below target')
ax[0].set_xticks(targets)
ax[0].set_ylim(-.025,.65);ax[0].yaxis.set_major_formatter(PercentFormatter(1))
ax[0].grid(axis='y',color='#DADFE0',linewidth=.6)
ax[0].legend(loc='upper center',bbox_to_anchor=(.5,-.22),frameon=False,ncol=2,fontsize=7.4)
pols=['robust_adaptive','robust_fixed_schedule','policy_specific','robust_stop']
names=['Robust adaptive','Robust fixed','Coverage-margin (both)','Robust stop']
cs=['#007C83','#B05C19','#2C6CBA','#666666']
hatch=['','///','...','xx']
p=x.groupby(['target','policy']).certified.mean()
for i,pol in enumerate(pols):
    vals=[p.loc[t,pol] for t in targets]
    ax[1].bar(np.arange(3)+(i-1.5)*.20,vals,width=.18,color=cs[i],edgecolor='white',linewidth=.5,hatch=hatch[i],label=names[i])
ax[1].set_title('(b) Finite-shot certification (H2)',loc='left',fontweight='bold')
ax[1].set_xlabel('Minimum coverage target')
ax[1].set_ylabel('Fraction certified')
ax[1].set_xticks(np.arange(3),['0.5','0.7','0.9'])
ax[1].set_ylim(0,1.08);ax[1].yaxis.set_major_formatter(PercentFormatter(1))
ax[1].grid(axis='y',color='#DADFE0',linewidth=.6);ax[1].set_axisbelow(True)
ax[1].legend(loc='upper center',bbox_to_anchor=(.5,-.22),frameon=False,ncol=2,fontsize=7.4)
fig.subplots_adjust(left=.09,right=.99,bottom=.29,top=.9,wspace=.32)
fig.savefig(out/'RAQML_Fig03_Coverage_Certification.pdf',bbox_inches='tight')
fig.savefig(out/'RAQML_Fig03_Coverage_Certification_600dpi.png',dpi=600,bbox_inches='tight')
plt.close(fig)
# Exact values plotted in an auditable CSV.
records=[]
for stage,df,col in [('C4',c4,'worst_objective'),('C5',c5,'worst_joint_objective')]:
    ref=df[df.method=='classical_selective'].set_index('price')[col]
    for m in labels:
        for z in df[df.method==m].itertuples():
            records.append({'figure':'2','stage':stage,'method':m,'x':z.price,'value':getattr(z,col)-ref[z.price]})
for method,vals in sim.items():
    records.extend({'figure':'3a','stage':'C7/C8','method':method,'x':t,'value':v} for t,v in zip(targets,vals))
for pol in pols:
    records.extend({'figure':'3b','stage':'H2','method':pol,'x':t,'value':p.loc[t,pol]} for t in targets)
pd.DataFrame(records).to_csv(out/'RAQML_W07_Plot_Data.csv',index=False)
print('Figures saved',[(p.name,p.stat().st_size) for p in out.iterdir()])
