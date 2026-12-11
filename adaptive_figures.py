"""Generate publication figures and LaTeX tables from the recorded experiment JSON files."""
from pathlib import Path
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, FancyArrowPatch
from matplotlib.colors import Normalize
from scipy.spatial.distance import cdist
from collections import defaultdict
P=Path(__file__).parent
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150,'savefig.bbox':'tight','pdf.fonttype':42,'font.family':'DejaVu Sans'})
colors={'Global NNGP':'#767676','Regional NNGP':'#315c8a','Regional radial':'#7c91a5','Fixed taper dense':'#c57a3c','Fixed taper blocks':'#a56a38','Adaptive radius':'#8a6bb0','AT-NNGP':'#48a1a0','AT-NNGP residual':'#126b50','Exact regional GP':'#222222','Adaptive residual':'#126b50','Adaptive Wendland':'#48a1a0','Reference':'#315c8a','Forced two-block residual':'#d6a64d'}
def read(n): return json.loads((P/n).read_text())
def save(fig,name): fig.savefig(P/(name+'.pdf'),bbox_inches='tight',pad_inches=.08); fig.savefig(P/(name+'.png'),dpi=200,bbox_inches='tight',pad_inches=.08); plt.close(fig)
# workflow, compact vertical orientation
fig,ax=plt.subplots(figsize=(9,4.4)); ax.set_xlim(0,10); ax.set_ylim(0,5); ax.axis('off')
def box(x,y,w,h,txt,fc='#edf2f7',ec='#315c8a',fs=10):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.08,rounding_size=.09',facecolor=fc,edgecolor=ec,linewidth=1.4)); ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=fs)
def arrow(x,y,X,Y): ax.add_patch(FancyArrowPatch((x,y),(X,Y),arrowstyle='-|>',mutation_scale=12,color='#536275',lw=1.2))
box(.15,3.65,2.05,.95,'Training data\nCoordinates + responses'); box(2.65,3.65,2.05,.95,'Regional partition\nLocal covariance'); box(5.15,3.65,2.05,.95,'Ordered reference\n$k_{\\max}$ predecessors'); box(7.65,3.65,2.15,.95,'Candidate radii\n$r_i$, $\\gamma_i$, $k_i$')
for x in [2.2,4.7,7.2]: arrow(x,4.13,x+.43,4.13)
box(.3,1.8,2.45,.95,'Untapered prefix\n(radius-only option)','#f1edf7','#8a6bb0'); box(3.77,1.8,2.45,.95,'Wendland taper\nactive covariance blocks','#f8eee4','#c57a3c'); box(7.25,1.8,2.45,.95,'Residual-block taper\npreserve target covariance','#e2f2ea','#126b50')
for x in [1.525,4.995,8.475]: arrow(8.72,3.57,x,2.83)
box(2.1,.15,5.8,.92,'Select minimum work among feasible candidates\n$\\max_{\\theta\\in\\mathcal{V}}\\mathcal{D}_i\\leq\\epsilon_i$; freeze plan; evaluate posterior / predictions','#e8f3ef','#126b50',10)
for x in [1.525,4.995,8.475]: arrow(x,1.72,5,1.15)
save(fig,'adaptive_workflow')
# block diagram, exact data geometry
rng=np.random.default_rng(32); k=24; x=np.r_[rng.normal([-.72,0],[.035,.055],(k//2,2)),rng.normal([.72,0],[.035,.055],(k//2,2))]; d=np.linalg.norm(x,axis=1); D=cdist(x,x); A=np.exp(-D)+.1*np.eye(k); c=np.exp(-d); a=1.1; S=A-np.outer(c,c)/a; H=np.equal.outer(np.arange(k)>=k//2,np.arange(k)>=k//2); g=1.; T=lambda d: np.maximum(1-d/g,0)**4*(1+4*d/g); Aw=A*T(D); cw=c*T(d); SH=S*H; AH=SH+np.outer(c,c)/a
fig,axs=plt.subplots(2,3,figsize=(10,6.2),gridspec_kw={'height_ratios':[1,1]}); ax=axs[0,0]; ax.add_patch(Circle((0,0),1,ls='--',fill=False,ec='#666')); ax.scatter(x[:12,0],x[:12,1],s=17,c='#315c8a'); ax.scatter(x[12:,0],x[12:,1],s=17,c='#c57a3c'); ax.scatter(0,0,c='#126b50',marker='*',s=150,zorder=3); ax.annotate('target',(0,0),xytext=(-.13,.2),fontsize=9); ax.set(xlim=(-1.1,1.1),ylim=(-1.1,1.1),aspect='equal',title='(a) Two predecessor groups'); ax.set_xlabel('x'); ax.set_ylabel('y')
for ax,mat,title in [(axs[0,1],A,'(b) Parent neighbor covariance $A$'),(axs[0,2],Aw,'(c) Ordinary tapered $A^*$'),(axs[1,0],S,'(d) Conditional residual $S$'),(axs[1,1],SH,'(e) Block-diagonal $S_H$'),(axs[1,2],AH,'(f) Block + rank-one $A_H$')]:
 im=ax.imshow(mat,cmap='viridis',vmin=0,vmax=1.1,interpolation='nearest'); ax.set_title(title,fontsize=9); ax.set_xticks([]); ax.set_yticks([]); ax.axhline(11.5,color='white',lw=.7); ax.axvline(11.5,color='white',lw=.7)
fig.subplots_adjust(wspace=.24,hspace=.32,right=.90); cax=fig.add_axes([.92,.16,.016,.68]); fig.colorbar(im,cax=cax,label='Covariance (unit scale)'); save(fig,'adaptive_blocks')
# separate target covariances + block complexity figure
fig,ax=plt.subplots(1,2,figsize=(9.5,3.3)); ax[0].plot(np.arange(1,k+1),c,label='Parent / residual taper',color='#126b50',lw=2); ax[0].plot(np.arange(1,k+1),cw,label='Ordinary Wendland',color='#c57a3c',lw=2); ax[0].set(xlabel='Predecessor index',ylabel='Target covariance',title='(a) Target covariance is preserved'); ax[0].legend(fontsize=8); ks=np.array([20,30,40,50,75,100]);
for b in [1,2,4,5]: ax[1].plot(ks,ks**3/b**2,marker='o',label=f'{b} block'+('s' if b>1 else ''))
ax[1].set(yscale='log',xlabel='Neighbors $k$',ylabel='Cubic cost proxy',title='(b) Balanced-block factorization'); ax[1].legend(fontsize=8); fig.tight_layout(); save(fig,'adaptive_theory')
Adata=read('adaptive_results.json'); Rdata=read('residual_results.json'); Sdata=read('stress_results.json'); Bdata=read('solver_results.json'); Gdata=read('grid_results.json'); D=Adata+Rdata
main=[r for r in D if r['design']=='clustered' and r['k']==50 and r['eps']==.005 and r['seed']==20261205]
by={(r['n'],r['model']):r for r in main}; models=['Global NNGP','Regional NNGP','Fixed taper dense','Adaptive radius','AT-NNGP residual']; ns=[5000,20000,50000,100000]
fig,axs=plt.subplots(2,2,figsize=(10,6.5));
for m in models:
 rs=[by[n,m] for n in ns if (n,m) in by]; X=[r['n'] for r in rs]; label='AT-NNGP (residual-enabled)' if m=='AT-NNGP residual' else m
 for ax,key in [(axs[0,0],'evaluation'),(axs[0,1],'rmspe'),(axs[1,0],'coverage'),(axs[1,1],'calibration')]: ax.plot(X,[r[key]*(100 if key=='coverage' else 1) for r in rs],marker='o',ms=4,lw=1.6,label=label,color=colors[m])
for ax in axs.ravel(): ax.set_xscale('log'); ax.set_xticks(ns,labels=['5k','20k','50k','100k']); ax.set_xlabel('Total locations'); ax.grid(alpha=.2)
axs[0,0].set(yscale='log',ylabel='Median evaluation (s)',title='(a) Repeated train + test evaluation'); axs[0,1].set(ylabel='RMSPE',title='(b) Predictive accuracy'); axs[1,0].axhline(95,ls='--',lw=1,c='#777'); axs[1,0].set(ylabel='95% interval coverage (%)',title='(c) Known-parameter calibration'); axs[1,1].set(yscale='log',ylabel='Plan preparation (s)',title='(d) One-time calibration cost'); handles,labels=axs[0,0].get_legend_handles_labels(); fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False,fontsize=9); fig.tight_layout(rect=[0,.09,1,1]); save(fig,'adaptive_scaling')
# matched solver and stress
fig,axs=plt.subplots(1,3,figsize=(11,3.4));
for kind,marker in [('Wendland','o'),('Residual block','s')]:
 rr=[r for r in Bdata if r['kind']==kind]; axs[0].plot([r['k'] for r in rr],[r['dense_s']/r['block_s'] for r in rr],marker=marker,label=kind)
axs[0].axhline(1,color='#777',ls='--'); axs[0].set(xlabel='Neighbors',ylabel='Dense time / block time',title='(a) Identical-model solver'); axs[0].legend(fontsize=8)
for m in ['Reference','Adaptive radius','Adaptive residual','Forced two-block residual']:
 rr=[r for r in Sdata if r['model']==m]; axs[1].plot([r['k'] for r in rr],[r['cubic'] for r in rr],marker='o',label=m,color=colors[m]); axs[2].plot([r['k'] for r in rr],[r['rmspe'] for r in rr],marker='o',label=m,color=colors[m]);
axs[1].set(xlabel='Reference neighbors',ylabel='Mean cubic proxy',yscale='log',title='(b) Two-lobe experiment'); axs[2].set(xlabel='Reference neighbors',ylabel='RMSPE',title='(c) Prediction'); axs[1].legend(fontsize=7); fig.tight_layout(); save(fig,'adaptive_stress')
# sensitivity
fig,axs=plt.subplots(1,2,figsize=(9,3.4));
for m in ['Regional NNGP','Fixed taper dense','Adaptive radius','AT-NNGP','AT-NNGP residual']:
 rr=sorted([r for r in D if r['model']==m and r['n']==5000 and r['seed']==20261205 and r['design']=='clustered' and r['eps']==.005],key=lambda r:r['k']); axs[0].plot([r['k'] for r in rr],[r['evaluation'] for r in rr],marker='o',label=m,color=colors[m]);
rr=sorted([r for r in D if r['model']=='AT-NNGP residual' and r['n']==5000 and r['seed']==20261205 and r['design']=='clustered' and r['k']==50],key=lambda r:r['eps']); ax=axs[1]; a2=ax.twinx(); ax.plot([r['eps'] for r in rr],[r['rmspe'] for r in rr],color='#126b50',marker='o',label='RMSPE'); a2.plot([r['eps'] for r in rr],[r['mean_neighbors'] for r in rr],color='#8a6bb0',marker='s',label='Mean neighbors'); ax.set(xscale='log',xlabel='Local KL tolerance (nats)',ylabel='RMSPE',title='(b) Tolerance sensitivity'); a2.set_ylabel('Mean neighbors',color='#8a6bb0'); a2.spines['right'].set_visible(True); ax.legend(loc='upper left',fontsize=8); a2.legend(loc='lower left',fontsize=8); axs[0].set(xlabel='Reference cap $k$',ylabel='Evaluation time (s)',yscale='log',title='(a) Neighborhood-size sensitivity'); axs[0].legend(fontsize=8); fig.tight_layout(); save(fig,'adaptive_sensitivity')
# separate Bayesian chart
fig,axs=plt.subplots(1,3,figsize=(10,3.2)); mds=['Regional NNGP','Adaptive radius','AT-NNGP residual']; x0=np.arange(2); w=.23
for i,m in enumerate(mds):
 rr=sorted([r for r in Gdata if r['model']==m],key=lambda r:r['n']); lab=m if m!='AT-NNGP residual' else 'AT-NNGP';
 for ax,vals in [(axs[0],[r['coverage']*100 for r in rr]),(axs[1],[sum(x['eval_grid'] for x in r['regions']) for r in rr]),(axs[2],[r['time'] for r in rr])]: ax.bar(x0+(i-1)*w,vals,width=w,color=colors[m],label=lab)
for ax in axs: ax.set_xticks(x0,labels=['10k','40k']); ax.set_xlabel('Training locations'); ax.grid(axis='y',alpha=.15)
axs[0].set(ylabel='Coverage (%)',ylim=(90,100),title='(a) Posterior coverage'); axs[0].axhline(95,color='#555',ls='--',lw=1); axs[1].set(ylabel='Seconds',title='(b) Nine grid evaluations'); axs[2].set(ylabel='Seconds',title='(c) Total fit and scoring'); h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=3,frameon=False,fontsize=9); fig.tight_layout(rect=[0,.1,1,1]); save(fig,'adaptive_bayesian')
# tables
name={'Regional NNGP':'Regional NNGP','Global NNGP':'Global NNGP','Regional radial':'Regional radial','Fixed taper dense':'Fixed T (dense)','Fixed taper blocks':'Fixed T (blocks)','Adaptive radius':'Adaptive radius','AT-NNGP':'Adaptive Wendland','AT-NNGP residual':'AT-NNGP','Exact regional GP':'Exact regional GP','Reference':'Reference','Adaptive residual':'AT-NNGP','Adaptive Wendland':'Adaptive Wendland','Forced two-block residual':'Forced residual blocks'}
def row(vals): return ' & '.join(str(v) for v in vals)+r' \\'+'\n'
def tab(caption,label,header,rows,fmt,small=True): return r'\begin{table}[htbp]'+'\n'+r'\centering\footnotesize\setlength{\tabcolsep}{3.4pt}\renewcommand{\arraystretch}{0.87}'+'\n'+r'\caption{'+caption+'}\n'+r'\label{'+label+'}\n'+r'\begin{tabular}{'+fmt+'}'+r'\toprule'+'\n'+row(header)+r'\midrule'+'\n'+''.join(rows)+r'\bottomrule\end{tabular}'+'\n'+r'\end{table}'+'\n'
rows=[]
for d in ['regular','irregular','clustered']:
 for m in ['Exact regional GP','Global NNGP','Regional NNGP','Regional radial','Fixed taper dense','Fixed taper blocks','Adaptive radius','AT-NNGP','AT-NNGP residual']:
  rr=[r for r in D if r['n']==5000 and r['k']==50 and r['eps']==.005 and r['design']==d and r['model']==m]; a=np.array([r['rmspe'] for r in rr]); rows.append(row([d.capitalize() if m=='Exact regional GP' else '',name[m],f'{a.mean():.4f} ({a.std(ddof=1):.4f})',f'{np.mean([r["coverage"] for r in rr])*100:.2f}',f'{np.mean([r["width"] for r in rr]):.3f}',f'{np.mean([r["crps"] for r in rr]):.4f}',f'{np.mean([r["evaluation"] for r in rr]):.3f}']))
T=tab('Known-parameter comparisons ($n=5,000$, $k=50$, three independent fields per design). RMSPE is mean (between-field SD); other metrics are means. Coverage is percent; evaluation time is seconds. Exact GP timing is prediction-only.','tab:atreplicates',['Design','Model','RMSPE (SD)','Cov.','Width','CRPS','Eval.'],rows,'llrrrrr')
rows=[]
for n in ns:
 for m in ['Regional NNGP','Fixed taper dense','Adaptive radius','AT-NNGP residual']:
  if (n,m) not in by: continue
  r=by[n,m]; rows.append(row([f'{n:,}' if m=='Regional NNGP' else '',name[m],f'{r["rmspe"]:.4f}',f'{r["coverage"]*100:.2f}',f'{r["mean_neighbors"]:.1f}',f'{r["evaluation"]:.3f}',f'{r["calibration"]:.2f}',f'{r["cubic"]/r["ref_cubic"]*100:.2f}']))
T+=tab('Clustered-design scalability with the generating regional parameters and $k=50$, one field per size. Eval.: median train + test conditional evaluation, seconds; Prep.: plan preparation excluding search, seconds; cubic: percentage of reference cubic proxy.','tab:atscale',['$n$','Model','RMSPE','Cov.','Mean $k_i$','Eval.','Prep.','Cubic (\%)'],rows,'llrrrrrr')
rows=[]
for k in [20,30,50,100]:
 for m in ['Reference','Adaptive radius','Adaptive residual','Forced two-block residual']:
  r=next(r for r in Sdata if r['k']==k and r['model']==m); rows.append(row([k if m=='Reference' else '',name[m],f'{r["rmspe"]:.4f}',f'{r["coverage"]*100:.1f}',f'{r["kl"]:.5f}',f'{r["max_kl"]:.5f}',f'{r["cubic"]:,.0f}',f'{100*r["residual"]:.1f}']))
T+=tab('Two-lobe experiment: 250 independent local neighborhoods per $k$, tolerance 0.005 nats for adaptive models. Forced residual blocks retain all reference predecessors. KL is relative to the full reference conditional.','tab:atstress',['$k$','Model','RMSPE','Cov.','Mean KL','Max KL','Cubic','Res. (\%)'],rows,'llrrrrrr')
rows=[]
for r in Bdata: rows.append(row([r['k'],r['kind'],f'{r["dense_s"]*1000:.2f}',f'{r["block_s"]*1000:.2f}',f'{r["dense_s"]/r["block_s"]:.2f}',f'{r["max_abs_error"]:.2e}']))
T+=tab('Matched solver experiment: median of five runs on 1,000 two-block local covariance systems, identical candidate covariance in each dense/block pair. Times are milliseconds; error is the maximum absolute coefficient or variance difference.','tab:atsolver',['$k$','Covariance','Dense (ms)','Block (ms)','Speedup','Max. error'],rows,'llrrrr')
rows=[]
for r in Gdata:
 rows.append(row([f'{r["ntrain"]:,}' if r['model']=='Regional NNGP' else '',name[r['model']],f'{r["rmspe"]:.4f}',f'{r["coverage"]*100:.2f}',f'{r["width"]:.3f}',f'{r["crps"]:.4f}',f'{sum(a["eval_grid"] for a in r["regions"]):.2f}',f'{r["time"]:.2f}']))
T+=tab('Bayesian finite-grid posterior comparisons. Cov.: 95\% coverage in percent. Eval.: all nine parameter-grid evaluations; total includes search, calibration, posterior draws and scoring. Times are seconds.','tab:atbayes',['Train','Model','RMSPE','Cov.','Width','CRPS','Eval.','Total'],rows,'llrrrrrr')
(P/'adaptive_tables.tex').write_text(T)
