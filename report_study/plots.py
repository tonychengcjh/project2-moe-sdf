"""Run from the archive root. All plots use the archived data only."""
import os,sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src import final_figures as base
out=Path(__file__).parent/'figures'
out.mkdir(exist_ok=True)
base.OUT=out
base.LABELS[base.LARGE]='Wide MLP (132.9k params)'
base.LABELS[base.MOE]='Modulated MoE (15.6k params)'
base.fig_main(pd.read_csv('results/final/main_100ep.csv'))
base.fig_experts()
(out/'fig3_experts.pdf').replace(out/'experts.pdf')
names={100028:'Three blocks',789077:'Cuckoo clock',66479:'PCB vise',48495:'Star flake',509312:'Wireframe'}
shapes=list(names)[:4]
def label(i):return f'{names[i]} ({i})'
colors=['#1669B1','#C75B19','#00816E','#7656A9','#A8345A','#677584','#A38936','#387D99','#292B50']
ink='#16374E'
mpl.rcParams.update({'font.size':9,'axes.titlesize':9,'axes.labelsize':8.5,'axes.titleweight':'bold','axes.titlecolor':ink,'text.color':ink,'axes.labelcolor':ink,'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'axes.prop_cycle':mpl.cycler(color=colors),'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#AFBDCA','grid.color':'#e4e9ef','grid.linewidth':.6,'axes.axisbelow':True,'lines.linewidth':1.55,'lines.markersize':4})
def save(f,name):
    f.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.045)
    plt.close(f)
def finish(f,a,name,ncol,space=.16):
    for ax in a.flat:ax.grid(axis='y')
    h,l=a.flat[0].get_legend_handles_labels()
    f.legend(h,l,loc='lower center',frameon=False,ncol=ncol,columnspacing=1.1,handlelength=1.8,handletextpad=.45,bbox_to_anchor=(.5,-.01))
    f.tight_layout(pad=.45,rect=(0,space,1,1))
    save(f,name)
def load(n):return pd.read_csv('results/'+n+'.csv')
s=load('attention_ablation/attention_stats')
r=load('attention_ablation/sweep/runs').groupby(['variant','shape_id'])[['test_mae','chamfer_ratio']].mean()
vs=['softmax','distance','laplace','cauchy','compact','learned','gaussian_per_expert','gaussian_tau0.25','gaussian_tau4']
labs=['Plain MoE','Distance only','Laplace','Cauchy','Wendland','Learned decay','Per-expert width','Temperature 0.25','Temperature 4']
f,a=plt.subplots(1,2,figsize=(8.65,3.55),sharey=True)
y=np.arange(len(vs))[::-1]
for ax,metric,title in zip(a,r.columns,['Test MAE','Chamfer / floor']):
    v=np.array([(r.loc[m,metric]/r.loc['gaussian',metric]).loc[shapes] for m in vs])
    ax.axvline(1,color=ink,lw=1)
    for j,i in enumerate(shapes):
        ax.scatter(v[:,j],y+(j-1.5)*.115,marker='os^D'[j],s=21,facecolors='white',edgecolors=colors[j],label=label(i),zorder=3)
    ax.scatter(np.exp(np.log(v).mean(1)),y,c=ink,marker='|',s=105,linewidth=1.9,label='Geometric mean',zorder=4)
    ax.set_xscale('log')
    ax.set_xticks([.6,.8,1,1.5,2,3,4],['0.6','0.8','1','1.5','2','3','4'])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_title(title+' relative to modulated MoE')
    ax.set_yticks(y,labs);ax.set_ylim(-.5,len(y)-.5)
finish(f,a,'kernel_ratios',5,.12)
f,a=plt.subplots(1,4,figsize=(8.8,2.48),sharey=True)
for ax,i in zip(a,shapes):
    v=s[(s.shape_id==i)&(s.seed==42)].set_index('variant')
    x=np.linspace(0,6,301)
    for j,(key,name) in enumerate(zip(['gaussian','laplace','cauchy','compact','learned'],['Gaussian','Laplace','Cauchy','Wendland','Learned decay'])):
        row=v.loc[key];d=x*row.anchor_spacing/row.sigma_mean
        if j==0:g=np.exp(-d*d/2)
        if j==1:g=np.exp(-d)
        if j==2:g=(1+d*d/4)**-2
        if j==3:
            t=d/np.sqrt(20);g=np.maximum(0,1-t)**4*(1+4*t)
        if j==4:g=np.exp(-sum(row[f'coef_d{m}']*d**m for m in range(1,5)))
        ax.plot(x,g,label=name,ls=['-','--','-','-.',':'][j])
    ax.set_title(label(i));ax.set_yscale('log');ax.set_ylim(1e-6,1.45);ax.set_xlabel('Distance / spacing')
a[0].set_ylabel('Relative weight')
finish(f,a,'decays',5,.18)
w=load('attention_ablation/per_expert_sigma').set_index('shape_id').loc[shapes]
f,a=plt.subplots(1,2,figsize=(8.6,2.12),gridspec_kw={'width_ratios':[1.13,1]})
y=np.arange(4)[::-1];m=w.sigma_j_median
a[0].errorbar(m,y,xerr=[m-w.sigma_j_p10,w.sigma_j_p90-m],fmt='o',capsize=3,label='Median and 10th–90th percentiles')
a[0].scatter(w.sigma_shared,y,marker='D',s=26,c=colors[1],label='Shared width')
a[0].set_yticks(y,[label(i) for i in shapes]);a[0].set_title('Learned width by shape');a[0].set_ylim(-.5,3.5)
a[1].axvline(0,lw=.8,c=ink)
for i,(col,n) in enumerate([('spearman_sigma_spacing','Anchor spacing'),('spearman_sigma_curvature','Normal variation')]):
    a[1].barh(y+(1-2*i)*.16,w[col],height=.27,label=n,color=colors[i+2])
a[1].set_yticks(y,[]);a[1].set_title('Spearman correlation with width');a[1].set_xlim(-.2,.2)
for ax in a:ax.grid(axis='x');ax.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.19),fontsize=7.45)
f.subplots_adjust(wspace=.16)
save(f,'widths')
f,a=plt.subplots(1,3,figsize=(8.6,2.55))
for j,i in enumerate(shapes):
    v=s[s.shape_id==i].groupby('variant').mean(numeric_only=True).loc[['gaussian_tau0.25','gaussian','gaussian_tau4']]
    for ax,values in zip(a,[v.test_mae*1000,v.effective_experts,v.content_logit_std/v.distance_logit_std]):
        ax.plot([0,1,2],values,marker='os^D'[j],label=label(i))
for ax,title in zip(a,['Test MAE (×10⁻³)','Effective experts','Content / distance spread']):
    ax.set_xticks(range(3),['0.25','1','4']);ax.set_title(title);ax.set_xlabel('Temperature')
finish(f,a,'temps',4,.17)
d=load('attention_diagnostics/dynamics')
f,a=plt.subplots(2,3,figsize=(8.5,4.45),sharex=True)
for j,i in enumerate([100028,509312,789077]):
    a[0,j].set_title(label(i))
    for k,(kind,legend) in enumerate([('modulated','Modulated MoE'),('plain','Plain MoE'),('plain_tau_0.1','Plain, τ = 0.1'),('plain_tau_0.03','Plain, τ = 0.03'),('plain_keys_x10','Plain, initial keys ×10'),('plain_no_residual','Plain, no residual')]):
        v=d[(d.shape_id==i)&(d.experiment==kind)]
        for ax,col in zip(a[:,j],['effective_experts','attended_distance']):
            ax.plot(v.epoch,v[col],label=legend,ls=['-','-','--',':','-.','--'][k],lw=1.45)
    a[0,j].set_yscale('log');a[1,j].set_xlabel('Epoch')
    a[1,j].plot(v.epoch,v.nearest_distance,c='#999999',lw=.8,ls=':')
a[0,0].set_ylabel('Effective experts');a[1,0].set_ylabel('Weighted distance')
finish(f,a,'routing',3,.16)
d=load('efficient_attention/scaling')
f,a=plt.subplots(1,2,figsize=(8.5,3.42),sharey=True)
for ax,dev in zip(a,['cpu','mps']):
    data=d[d.device==dev]
    for j,(key,name) in enumerate([('moe_mod (brute force)','Modulated MoE'),('moe_mod top-32','Top 32'),('moe_mod top-64','Top 64'),('moe_sep (softmax)','Separable softmax'),('moe_favor r=128','FAVOR+ (128)'),('moe_favor r=512','FAVOR+ (512)'),('moe_mod top-8','Top 8'),('moe_mod top-16','Top 16')]):
        v=data[data.model==key]
        ax.plot(v.experts,v.query_ms,marker='os^DPXv<'[j],ls='--' if j>3 else '-',label=name)
    ax.axhline(data[data.model=='mlp_matched_k256'].query_ms.iloc[0],color=ink,ls=':',label='Matched MLP')
    ax.set_xscale('log',base=2);ax.set_yscale('log')
    t=[32,64,128,256,512,1024,2048];ax.set_xticks(t,list(map(str,t)));ax.set_xlabel('Experts');ax.set_title('Apple M2 '+dev.upper())
a[0].set_ylabel('Time per batch (ms)')
finish(f,a,'scale',3,.275)
d=load('final/figures/fig4_tradeoff_data')
f,ax=plt.subplots(figsize=(6.4,3.52))
for k,((x,y),name,off) in enumerate(zip(d[['cpu_query_ms','mae_ratio_geomean']].to_numpy(),
 ['Matched MLP','Wide MLP','Plain MoE','Modulated MoE','Top 64','Top 32','Separable softmax','FAVOR+ (128)','FAVOR+ (512)'],
 [(5,7),(5,7),(-6,0),(-5,9),(6,-12),(-6,-13),(6,6),(0,10),(5,-9)])):
    ax.scatter(x,y,color=[colors[1],colors[2],colors[5],colors[0],colors[0],colors[0],colors[3],colors[4],colors[4]][k],marker='s^DoooPXX'[k],s=38,zorder=3)
    ax.annotate(name,(x,y),xytext=off,textcoords='offset points',ha='right' if off[0]<0 else 'left',va='center',fontsize=8.3)
ax.axhline(1,ls='--',lw=.9,color='#9EABB3')
v=d.iloc[[3,4,5]];ax.plot(v.cpu_query_ms,v.mae_ratio_geomean,lw=1)
ax.set_xscale('log');ax.set_xlim(2.25,580);ax.set_ylim(.45,1.61);ax.grid()
ax.set_xticks([3,10,30,100,300],['3','10','30','100','300'])
ax.set_xlabel('Apple M3 CPU time per 8,192 queries (ms)');ax.set_ylabel('MAE / matched MLP')
save(f,'cost')
d=pd.read_csv(Path(__file__).with_name('anchor_check.csv'))
v=d.groupby(['shape','method']).near_plane.mean().unstack()
v=v.div(v['random'],axis=0).sort_values('refined')
allnames=dict(zip(pd.read_csv('results/final/main_100ep.csv').shape_id,pd.read_csv('results/final/main_100ep.csv')['shape']))
allnames.update({'509312':'Wireframe','101636':'Harmonic sphere','100028':'Three blocks','1336194':'PiGRRL case'})
f,ax=plt.subplots(figsize=(6.6,3.5));y=np.arange(11)[::-1]
ax.hlines(y,v.fps,v.refined,color='#9aabb2',lw=1.7)
for m,nam,c,mark in [('fps','FPS',colors[0],'s'),('position','Position only',colors[3],'^'),('refined','Refined FPS',colors[2],'o')]:
    ax.scatter(v[m],y,label=nam,c=c,s=27,marker=mark,zorder=3)
ax.axvline(1,ls='--',c=ink,lw=1,label='Random')
ax.set_yticks(y,[allnames[str(i)] for i in v.index]);ax.set_xlabel('Near-surface tangent-plane MAE / random sampling');ax.grid(axis='x')
ax.legend(ncol=4,frameon=False,loc='lower right',bbox_to_anchor=(1,1))
save(f,'refinement')

# M2 profiling uses separate timings. Avoid treating them as additive.
d=load('efficient_attention/breakdown')
f,ax=plt.subplots(figsize=(8.4,2.8))
y=np.arange(4)[::-1]
for i,(col,legend) in enumerate([('full_moe','Modulated MoE'),('expert_values','Expert values'),('attention_softmax','Attention incl. softmax'),('matched_mlp','Matched MLP')]):
    ax.scatter(d[col], y+.25-i*.165, marker='os^D'[i],s=26,label=legend,zorder=3)
for v,row in enumerate(d.itertuples()):
    ax.annotate(f'{row.full_moe:.1f} ms',(row.full_moe, y[v]+.25),xytext=(7,0),textcoords='offset points',va='center',fontsize=8.5)
ax.set_yticks(y,[f'{row.device.upper()}, K = {row.experts}' for row in d.itertuples()])
ax.set_xscale('log');ax.set_xlim(.9,1700);ax.set_ylim(-.5,3.56);ax.set_xticks([1,3,10,30,100,300,1000],['1','3','10','30','100','300','1,000'])
ax.grid(axis='x');ax.set_xlabel('Time per 8,192 queries (ms)')
ax.legend(loc='lower center',bbox_to_anchor=(.47,1.01),ncol=4,frameon=False,handletextpad=.2,columnspacing=1.2)
save(f,'m2_profile')

d=load('efficient_attention/topk')
d['ratio']=d.test_mae/d.groupby(['shape_id','seed']).test_mae.transform('last')
assert (d.groupby(['shape_id','seed']).k.last()==256).all()
g=d.groupby('k')
f,a=plt.subplots(1,2,figsize=(8.4,3.14))
for col,title,marker in [(g.ratio.mean(),'Mean','o'),(g.ratio.max(),'Worst run','s')]:
    a[0].plot(col.index,col,marker=marker,label=title)
a[0].set_yscale('log');a[0].set_yticks([1,2,5,10,20,50],['1','2','5','10','20','50'])
a[0].legend(frameon=False);a[0].set_title('Test MAE relative to full model')
mass=g.kept_mass_mean.mean()
a[1].plot(mass.index,mass*100,marker='^',color=colors[2])
a[1].set_title('Mean attention mass retained (%)')
a[1].set_ylim(40,104)
for ax in a:
    ax.set_xscale('log',base=2)
    ax.set_xticks(mass.index,[str(x) for x in mass.index])
    ax.set_xlabel('Experts retained per query')
    ax.grid(axis='y')
    ax.axvline(32,color=ink,ls=':',lw=.9)
f.tight_layout(pad=.35);save(f,'truncation')
d=load('efficient_attention/favor_posthoc').groupby(['sigma_scale','features']).mean(numeric_only=True)
f,a=plt.subplots(1,2,figsize=(8.55,3.4))
for j,scale in enumerate([1,2,4,8,16]):
    t=d.loc[scale]
    for ax,col in zip(a,['tv_mean','test_mae_favor']):
        ax.plot(t.index,t[col],marker='os^DP'[j],label='Fitted width' if j==0 else f'{scale}× width')
for ax,title in zip(a,['Total variation in attention','Test MAE with approximate attention']):
    ax.set_xscale('log',base=2);ax.set_xticks(t.index,[f'{i:,}' for i in t.index]);ax.set_xlabel('Random features');ax.set_title(title)
finish(f,a,'favor_width',5,.18)

# Seed-paired effects of the normal-aware update relative to each original control.
from paired import load_errors, SHAPES, SEEDS
data=load_errors()
f,axes=plt.subplots(1,2,sharex=True,sharey=True,figsize=(8.3,3.8))
labels=[f'{name} ({i})' for i,name in SHAPES.items()]
for j,ax in enumerate(axes):
    for k,(control,name,color) in enumerate([('random','vs. random',colors[1]),('fps','vs. FPS',colors[0])]):
        for ix,shape in enumerate(SHAPES):
            a,b=[np.array([data[shape,m,t][j] for t in SEEDS]) for m in ('refined',control)]
            effects=100*(a/b-1)
            y=3-ix+.14-.28*k
            ax.hlines(y,effects.min(),effects.max(),lw=1.2,color=color,alpha=.6)
            ax.scatter(effects,[y]*3,marker='o',s=23,color='white',edgecolors=color,zorder=3)
            ax.scatter(100*(a.mean()/b.mean()-1),y,marker='D',s=26,color=color,zorder=4,label=name if not ix else None)
    ax.set_yticks(range(4),labels[::-1])
    ax.set_title(['Whole-field MAE','Near-surface MAE'][j])
    ax.set_xlabel('Change with refined FPS (%)')
    ax.axvline(0,color=ink,lw=1,ls='--')
    ax.grid(axis='x')
    ax.set_ylim(-.45,3.45)
f.subplots_adjust(wspace=.09,bottom=.24)
h,l=axes[0].get_legend_handles_labels()
f.legend(h,l,ncol=2,frameon=False,loc='lower center',bbox_to_anchor=(.49,.009))
save(f,'fit_changes')
