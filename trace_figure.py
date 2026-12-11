import numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig,ax=plt.subplots(2,2,figsize=(9,4.5))
for j in range(2):
 d=np.load(f'adaptive_mcmc_region{j}.npz')['draws']
 for i,idx in enumerate([0,2]):
  a=ax[j,i]
  for ch in range(2): a.plot(np.arange(750,1500),d[ch,:,idx],lw=.65,alpha=.75,label=f'Chain {ch+1}')
  a.axhline(([6,20][j] if idx==0 else .1),color='black',ls='--',lw=.8); a.set_title(f'Region {j+1}: '+('$\\phi$' if idx==0 else '$\\tau^2$')); a.set_xlabel('Iteration'); a.spines[['top','right']].set_visible(False)
ax[0,0].legend(fontsize=8);fig.tight_layout(); fig.savefig('adaptive_mcmc_trace.pdf',bbox_inches='tight');fig.savefig('adaptive_mcmc_trace.png',dpi=200,bbox_inches='tight')
