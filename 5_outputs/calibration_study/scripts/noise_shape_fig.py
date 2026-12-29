"""Figure: measured noise against the expected score, with the three candidate shapes. Usage: noise_shape_fig.py SHAPE.json OUT.png"""
import sys,json
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d=json.load(open(sys.argv[1])); g=lambda k:np.array([r[k] for r in d],float)
x,h,lo,hi=100*g("x"),g("sd"),g("q5"),g("q95"); W=1/np.log(hi/lo)**2
# each curve gets its own best overall level (weighted on the log scale): only the shape is compared
lev=lambda k:np.exp(np.average(np.log(h/g(k)),weights=W)); m=np.linspace(.002,.998,800)
INK,MUT="#191919","#666666"; plt.rcParams.update({"font.family":["Helvetica Neue","Arial","DejaVu Sans"],"font.size":11,"text.color":INK,"axes.edgecolor":"#cccccc","xtick.color":MUT,"ytick.color":MUT,"axes.labelcolor":MUT})
F=[("arcsin","Arcsinus / base (exposant 0,5)",.5,"#257de0","-"),("gamma","Exposant inféré (0,82)",.818,"#f47230","-"),("logit","Logit (exposant 1)",1.,"#00b894","-")]
fig,ax=plt.subplots(1,2,figsize=(12.5,5.6),dpi=170,gridspec_kw=dict(wspace=.2))
for i,a in enumerate(ax):
    for k,n,e,c,s in F: a.plot(100*m,lev(k)*(4*m*(1-m))**e,color=c,lw=2,label=n,zorder=3)
    a.errorbar(x,h,yerr=[np.clip(h-lo,0,None),np.clip(hi-h,0,None)],fmt="o",ms=8,color=INK,mec="white",mew=1.5,ecolor=INK,elinewidth=1.2,label="Bruit mesuré (intervalle à 90 %)",zorder=5)
    a.set_xlim(0,100); a.set_xlabel("Score attendu (%)"); a.grid(axis="y",color="#e8e8e8",lw=.8); a.set_axisbelow(True)
    for s in ("top","right"): a.spines[s].set_visible(False)
ax[0].set_ylim(0,None); ax[0].set_ylabel("Écart-type du bruit propre, relatif au milieu de l'échelle"); ax[0].set_title("Échelle linéaire",loc="left",fontsize=11,color=MUT)
ax[1].set_yscale("log"); ax[1].set_ylim(.7*min(lo.min(),h.min()),1.35*hi.max()); ax[1].set_title("Échelle logarithmique : les bords se voient mieux",loc="left",fontsize=11,color=MUT)
from matplotlib.ticker import FuncFormatter,NullFormatter,FixedLocator
ax[1].yaxis.set_major_locator(FixedLocator([.05,.1,.2,.5,1])); ax[1].yaxis.set_minor_formatter(NullFormatter()); fr=FuncFormatter(lambda v,_:f"{v:g}".replace(".",",")); [a.yaxis.set_major_formatter(fr) for a in ax]
H,Lb=ax[0].get_legend_handles_labels(); fig.legend(H,Lb,loc="upper left",bbox_to_anchor=(.075,.955),ncol=4,frameon=False,fontsize=10.5)
fig.suptitle("Forme du bruit selon le score attendu (K=1, scores retirés un à un)",x=.08,y=1.0,ha="left",fontsize=14,fontweight="bold"); fig.subplots_adjust(top=.84,bottom=.12,left=.08,right=.98)
fig.savefig(sys.argv[2],facecolor="white",bbox_inches="tight")
