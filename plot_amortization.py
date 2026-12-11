"""Replot Table 2 timings; no new benchmark is performed."""
import numpy as np
import matplotlib.pyplot as plt
L=np.arange(0,41)
fig,ax=plt.subplots(figsize=(7.5,4.1),layout='constrained')
for name,p,t,ls in [('Regional NNGP',.38,2.762,'-'),('Adaptive radius only',5.63,.180,'--'),('AT-NNGP',40.99,.183,'-')]:
    ax.plot(L,p+t*L,label=name,linestyle=ls,linewidth=2.2)
x=(40.99-.38)/(2.762-.183)
y=.38+2.762*x
ax.axvline(x,color='0.45',ls=':',lw=1)
ax.scatter([x],[y],color='0.2',zorder=5,s=22)
ax.annotate('Break-even vs. regional NNGP\n≈ 16 evaluations',xy=(x,y),xytext=(19,25),arrowprops={'arrowstyle':'->','color':'0.35'},fontsize=10)
ax.set(xlabel='Number of repeated train + test conditional evaluations',ylabel='Estimated cumulative time (s)',xlim=(0,40),ylim=(0,116))
ax.grid(alpha=.22);ax.legend(loc='upper left',frameon=False,fontsize=10)
fig.savefig('adaptive_amortization.pdf');fig.savefig('adaptive_amortization.png',dpi=220)
