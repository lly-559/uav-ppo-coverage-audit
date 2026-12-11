"""Publication figures from recomputed records; no manually entered scores."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.analysis import read_csv,write_csv

OUT=ROOT/'papers'/'figures';OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,
 'axes.titlesize':9,'legend.fontsize':7,'xtick.labelsize':7,'ytick.labelsize':7,
 'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
 'savefig.dpi':220})
COLORS=['#264653','#2A9D8F','#E76F51','#8A729A']
groups=read_csv(ROOT/'results'/'groups.csv')
reps=read_csv(ROOT/'results'/'replicates.csv')

def get(batch,kind,group,mode):
 return next(r for r in groups if r['batch']==batch and r['kind']==kind and r['group']==group and r['action_mode']==mode)
def save(fig,name):
 fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight');fig.savefig(OUT/(name+'.png'),bbox_inches='tight');plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(7,2.35),layout='constrained')
labels=['Mean','Attention','Mean\nno neighbors','Attention\nno neighbors']
for ax,metric,title in zip(axes,['acs','fairness'],['Coverage (ACS)','Jain fairness']):
 for j,(mode,color) in enumerate(zip(['deterministic','sampled'],COLORS)):
  rr=[get('E1','trained',g,mode) for g in ['mean','attention','mean_no_neighbors','attention_no_neighbors']]
  ax.bar(np.arange(4)+(j-.5)*.36,[float(r[metric+'_mean']) for r in rr],.36,
    yerr=[float(r[metric+'_std']) for r in rr],capsize=2,color=color,
    label='Latent mean' if j==0 else 'Sampled')
 ax.set_xticks(range(4),labels);ax.set_title(title);ax.set_ylim(0,.55);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
axes[0].legend(loc='upper left');save(fig,'execution')

fig,axes=plt.subplots(1,2,figsize=(7,2.4),layout='constrained')
for ax,metric,title in zip(axes,['acs','fairness'],['Coverage (ACS)','Jain fairness']):
 for j,(kind,color) in enumerate(zip(['trained','untrained'],[COLORS[2],COLORS[1]])):
  rr=[get('E3',kind,g,'sampled') for g in ['polar','cartesian','cartesian_small_head']]
  ax.bar(np.arange(3)+(j-.5)*.34,[float(r[metric+'_mean']) for r in rr],.34,
    yerr=[float(r[metric+'_std']) for r in rr],capsize=2,color=color,label=kind.capitalize())
 ax.axhline(float(get('E3','uniform_random','uniform_random','uniform_random')[metric+'_mean']),color=COLORS[0],ls='--',lw=1,label='Uniform physical')
 ax.axhline(float(get('E3','greedy','greedy','deterministic_rule')[metric+'_mean']),color=COLORS[3],ls=':',lw=1,label='Greedy')
 ax.set_xticks(range(3),['Polar','Cartesian','Cartesian\nsmall head']);ax.set_title(title);ax.set_ylim(0,1.04);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
axes[0].legend(ncol=2,loc='upper left');save(fig,'initialization')

d=read_csv(ROOT/'results'/'paired_deltas.csv')
fig,axes=plt.subplots(1,2,figsize=(3.4,2.0),layout='constrained')
for ax,metric in zip(axes,['acs','fairness']):
 rr=[r for r in d if r['contrast']=='small_minus_default' and r['metric']==metric]
 ax.bar([r['seed'] for r in rr],[float(r['delta']) for r in rr],color=[COLORS[1] if float(r['delta'])>0 else COLORS[2] for r in rr])
 ax.axhline(0,color='#333333',lw=.7);ax.set_title('ACS' if metric=='acs' else 'Fairness');ax.set_xlabel('Training seed');ax.set_ylabel('Small head - default')
save(fig,'paired_seeds')

fig,ax=plt.subplots(figsize=(3.4,2.3),layout='constrained')
for kind,mark in [('trained','o'),('untrained','^')]:
 for g,c in zip(['polar','cartesian','cartesian_small_head'],COLORS):
  rr=[r for r in reps if r['batch']=='E3' and r['kind']==kind and r['group']==g and r['action_mode']=='sampled']
  ax.scatter([float(r['boundary_fraction_of_uav_steps']) for r in rr],[float(r['acs']) for r in rr],
   color=c,marker=mark,s=27,label=g.replace('cartesian_small_head','Small head').replace('cartesian','Cartesian').replace('polar','Polar')+' '+('T' if kind=='trained' else 'U'))
ax.set_xlabel('Boundary occupancy (fraction of UAV steps)');ax.set_ylabel('ACS');ax.set_xlim(0,1);ax.set_ylim(0,.72);ax.grid(alpha=.2)
ax.legend(ncol=2,fontsize=5.8,loc='upper right');save(fig,'boundary')

dist=read_csv(ROOT/'results'/'action_distribution.csv')
fig,axes=plt.subplots(1,2,figsize=(7,2.15),layout='constrained')
for mode,c in zip(['polar','cartesian'],COLORS):
 rr=[r for r in dist if r['mode']==mode]
 axes[0].plot([float(r['std']) for r in rr],[float(r['heading_resultant']) for r in rr],'o-',c=c,label=mode.capitalize())
 axes[1].plot([float(r['std']) for r in rr],[float(r['mean_speed']) for r in rr],'o-',c=c,label=mode.capitalize())
axes[0].set_ylabel('Heading resultant length');axes[1].set_ylabel('Mean commanded speed (m/s)')
for ax in axes:ax.set_xlabel('Latent Gaussian standard deviation');ax.grid(alpha=.2);ax.legend()
save(fig,'distribution')

curves=read_csv(ROOT/'results'/'training_dynamics_curves.csv')
fig,axes=plt.subplots(1,2,figsize=(7,2.45),layout='constrained')
style_map=[
 ('mean','Mean (polar)',COLORS[0],'-'),
 ('attention','Attn. (polar)',COLORS[3],'--'),
 ('cartesian','Attn. (Cart., default)',COLORS[1],'-.'),
 ('cartesian_small_head','Attn. (Cart., small head)',COLORS[2],'-'),
]
for group,label,color,ls in style_map:
 rr=[r for r in curves if r['group']==group]
 eps=np.array([int(r['episode']) for r in rr])
 acs_m=np.array([float(r['acs_mean']) for r in rr])
 acs_lo=np.array([float(r['acs_min']) for r in rr])
 acs_hi=np.array([float(r['acs_max']) for r in rr])
 vl_m=np.array([float(r['value_loss_mean']) for r in rr])
 vl_lo=np.array([float(r['value_loss_min']) for r in rr])
 vl_hi=np.array([float(r['value_loss_max']) for r in rr])
 axes[0].plot(eps,acs_m,color=color,ls=ls,lw=1.5,label=label)
 axes[0].fill_between(eps,acs_lo,acs_hi,color=color,alpha=0.14,lw=0)
 axes[1].plot(eps,vl_m,color=color,ls=ls,lw=1.5)
 axes[1].fill_between(eps,np.maximum(vl_lo,1e-3),vl_hi,color=color,alpha=0.14,lw=0)
axes[0].set_xlabel('Training episode');axes[0].set_ylabel('Rollout coverage (ACS)')
axes[0].set_xlim(1,100);axes[0].set_ylim(0.0,0.68);axes[0].grid(alpha=.2)
axes[1].set_xlabel('Training episode');axes[1].set_ylabel('Critic value loss (log scale)')
axes[1].set_xlim(1,100);axes[1].set_yscale('log');axes[1].set_ylim(0.02,120);axes[1].grid(alpha=.2,which='both')
fig.legend(loc='outside upper center',ncol=4,frameon=False,fontsize=7.2)
save(fig,'training_dynamics')

def fmt(row,key):return f"{float(row[key+'_mean']):.4f} $\\pm$ {float(row[key+'_std']):.4f}"
tab=ROOT/'papers'/'tables';tab.mkdir(exist_ok=True)
for batch in ['E1','E2','E3']:
 rows=[r for r in groups if r['batch']==batch]
 lines=[]
 for r in rows:
  name={'mean':'Mean','attention':'Attn.','mean_no_neighbors':'Mean--N','attention_no_neighbors':'Attn.--N','cartesian':'Cart.','cartesian_small_head':'Cart., small','uniform_random':'Uniform'}.get(r['group'],r['group'].capitalize())
  mode={'deterministic':'M','sampled':'S','deterministic_rule':'Rule','uniform_random':'Random'}[r['action_mode']]
  kind={'trained':'T','untrained':'U','greedy':'G','uniform_random':'R'}[r['kind']]
  label=f'{name} ({kind}/{mode})' if kind in ('T','U') else f'{name} ({kind})'
  lines.append(f"{label} & {fmt(r,'acs')} & {fmt(r,'fairness')} \\\\")
 header=r'\begin{tabular}{@{}lcc@{}}\toprule'+'\n'+r'Controller & ACS & Jain fairness\\\midrule'+'\n'
 footer='\n'+r'\bottomrule\end{tabular}'+'\n'
 (tab/(batch+'.tex')).write_text(header+'\n'.join(lines)+footer,encoding='utf-8')
print('Generated 6 figures and 3 result tables from results/groups.csv and training_dynamics_curves.csv')
