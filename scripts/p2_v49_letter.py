"""Reproduce the Letter figures and key numerical checks from the measurement tables."""
import json
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm
from p2_v49_checks import validate
root=Path(__file__).resolve().parents[1]
data=root/'data'
v=data/'v49'
out=root/'apjl'
out.mkdir(exist_ok=True)
v.mkdir(exist_ok=True)
s,a,g=validate(data/'v48',v)
def table(folder,pattern):
    p,=list((data/folder).glob('*'+pattern+'.csv'))
    return pd.read_csv(p)
colors=['#ac4026','#006c96','#00755a','#8558a1']
red,blue,green,purple=colors
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
 'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans','pdf.fonttype':42,
 'legend.fontsize':8,'legend.frameon':False,'axes.labelsize':9,'axes.titlesize':9.3,
 'xtick.labelsize':8,'ytick.labelsize':8,'axes.linewidth':.75,'lines.linewidth':1.35})
def finish(f,n):
    f.savefig(out/f'f{n}.pdf',bbox_inches='tight',pad_inches=.04,dpi=300,metadata={'CreationDate':None})
    plt.close(f)
def title(ax,t):
    ax.set_title(t,loc='left',fontweight='bold',pad=6)
def grid(ax):
    ax.grid(axis='y',color='.90',lw=.6)
    ax.set_axisbelow(True)
r=np.load(next((data/'v43_l1_causal/ramps').glob('*f087.npz')))
sw=table('v43_l1_causal','causal_asteroids')
ctrl=table('v43_l1_causal','causal_stars')
target=sw[sw.v4_id.str.endswith('0144')].sort_values('filter')
assert len(ctrl)==150 and ctrl.star_id.nunique()==60
print('switch',target.dm_def_minus_nj.tolist(),10**(.4*(target.dm_def_minus_nj.iloc[2]-target.dm_def_minus_nj.iloc[-1])),ctrl.dm_def_minus_nj.median())
print('DU closer, tail',sum(g.dm_du_minus_lfd.abs()<g.dm_def_minus_lfd.abs()),sum(g.dm_du_minus_lfd.abs()>.1))
print('stationary',s.dm_du_lfd.abs().quantile([.5,.95]).values)
fig=plt.figure(figsize=(7.4,5.05))
gs=fig.add_gridspec(2,2,left=.095,right=.905,bottom=.105,top=.935,wspace=.25,hspace=.26,height_ratios=[1.,1.12])
ax_a,ax_b,ax_c,ax_d=fig.add_subplot(gs[0,0]),fig.add_subplot(gs[0,1]),fig.add_subplot(gs[1,0]),fig.add_subplot(gs[1,1])
fig.canvas.draw()
bbox_a=ax_a.get_position()
y_span=31.0*(bbox_a.height*fig.get_figheight())/(bbox_a.width*fig.get_figwidth())
ylim_img=(22.0-y_span/2.0,22.0+y_span/2.0)
for k,(ax,key) in enumerate([(ax_a,'ast_def'),(ax_b,'ast_nj')]):
    im=ax.imshow(r[key],origin='lower',cmap='magma',interpolation='nearest',norm=AsinhNorm(.18,vmin=.64,vmax=7.8),aspect='equal')
    ax.set(xlim=(6.5,37.5),ylim=ylim_img,xticks=[],yticks=[])
    for sp in ax.spines.values():
        sp.set_visible(True);sp.set_linewidth(.75)
    if k==0:
        ax.contour((r['ast_def_dq']&4)>0,levels=[.5],colors=['#70f9ff'],linewidths=.65)
    ax.plot([9,14],[ylim_img[0]+2.3,ylim_img[0]+2.3],color='white',lw=1.4)
    ax.text(11.5,ylim_img[0]+3.2,'5 px',ha='center',color='white',size=8)
    title(ax,['(a)  F087   /   jump detection on','(b)  F087   /   jump detection off'][k])
fig.canvas.draw()
pb=ax_b.get_position()
cax=fig.add_axes([pb.x1+.015,pb.y0,.018,pb.height])
fig.colorbar(im,cax=cax,ticks=[.7,1,2,4,7],format='%g',label=r'DN s$^{-1}$')
ax=ax_c
t=np.array([np.mean(q)*float(r['frame_time_s']) for q in json.loads(str(r['read_pattern_json']))])
mask=np.ones((45,45),bool);mask[10:35,10:35]=False
sky=np.nanmedian(r['ast_cube'][:,mask],axis=1)
for (x,y),col,fmt,tag in zip([(18,25),(22,22),(26,19)],colors,'os^',['Early','Middle','Late']):
    z=r['ast_cube'][:,y,x]-sky
    z-=z[0]
    fl=r['ast_jump_cube'][:,y,x]>0
    ax.plot(t,z,'-'+fmt,c=col,ms=3.5,label=tag)
    ax.scatter(t[fl],z[fl],s=58,facecolors='none',edgecolors='k',lw=.85,zorder=5)
ax.legend(ncol=3,loc='upper left',columnspacing=1,handlelength=1.4)
ax.set(xlabel='Mean read time (s)',ylabel='Cumulative signal (DN)',xticks=[0,30,60,90,120],ylim=(-25,540))
title(ax,'(c)  Pixels along the trail');grid(ax)
ax=ax_d
ax.spines['right'].set_visible(True)
x=np.arange(5)
xlabels=list(target['filter'])
ax.bar(x,target.dm_def_minus_nj,width=.52,color=red,alpha=.82,label=r'$m_{\rm on}-m_{\rm off}$ (67658)',zorder=2)
for i,h in enumerate(target.dm_def_minus_nj):ax.text(i,h+.055,f'{h:.2f}',ha='center',va='bottom',size=7.5,color='#6b1e0f',fontweight='bold')
ax.axhline(0,color='.35',lw=.7)
q05,q95=ctrl.dm_def_minus_nj.quantile([.05,.95])
ax.axhspan(q05,q95,color='.5',alpha=.35,label='60 static stars (90%)')
ax.set(xticks=x,xticklabels=xlabels,xlim=(-.55,4.55),ylim=(-.12,3.25),ylabel=r'$m_{\rm on}-m_{\rm off}$ (mag)')
ax.yaxis.label.set_color(red);ax.tick_params(axis='y',colors=red)
ax2=ax.twinx()
ax2.spines['top'].set_visible(False);ax2.spines['right'].set_color(blue)
ax2.plot(x,target.f_jump_excess_def.values*100.,'-s',color=blue,ms=4.5,lw=1.4,label=r'Excess $f_{\rm jump}$ (%)',zorder=5)
ax2.set(ylim=(-3,81));ax2.set_ylabel(r'Excess $f_{\rm jump}$ (%)',color=blue);ax2.tick_params(axis='y',colors=blue)
h1,l1=ax.get_legend_handles_labels();h2,l2=ax2.get_legend_handles_labels()
ax.legend(h1+h2,l1+l2,loc='upper center',ncol=2,fontsize=6.4,columnspacing=.6,handletextpad=.3,borderaxespad=.15,labelspacing=.25)
title(ax,'(d)  Magnitude loss & jump fraction');grid(ax)
finish(fig,1)
e=table('v46','multiband_dumo_epochs')
p=table('v49','7band')
assert len(e)==5534 and e.track_id.nunique()==426 and p.is_primary_unique.sum()==425
p=p[p.is_primary_unique.eq(1)].dropna(subset=[f'mag_{f}_{b}' for f,b in product(['F106','F213'],['def','du'])]).copy()
p['dc']=p.mag_F106_def-p.mag_F213_def-p.mag_F106_du+p.mag_F213_du
p['dj']=100*(p.fjump_F106_def-p.fjump_F213_def)
sel=p[(p.snr_F106_du>=5)&(p.snr_F213_du>=5)].copy()
assert len(sel)==158 and (sel.dc>0).sum()==134
for name,df in [('all-positive',p),('main',sel),('default',p.query('snr_F106_def>=5 & snr_F213_def>=5')),('DU-only',sel.query('snr_F106_def<5 | snr_F213_def<5')),('both',sel.query('snr_F106_def>=5 & snr_F213_def>=5')),
    ('secure',sel.query('match_grade=="SECURE_EXACT"')),('one',sel.query('n_F106_du==1 & n_F213_du==1')),
    ('repeat',sel.query('n_F106_du>=2 & n_F213_du>=2')),*sel.groupby('ma_table')]:
    print(name,len(df),df.dc.median(),sum(df.dc>0),spearmanr(df.dc,df.dj).statistic)
print('leave-one-field-out',pd.Series([sel[sel.field_id!=f].dc.median() for f in sel.field_id.unique()]).agg(['min','max']))
ep=e[e.v4_id.isin(sel.v4_id)&e.star_contam.eq(0)&e['filter'].isin(['F106','F213'])].copy()
assert len(ep)==650
print('epochs',ep.groupby('filter').size().to_dict())
for mode in ['native','def','du','equal','wide']:
    z=ep.copy()
    flux={}
    for b in ['def','du']:
        wt=1./z['e26_'+(b if mode=='native' else mode)+'_ujy']**2 if mode not in ['equal','wide'] else np.ones(len(z))
        z['wt']=wt
        z['weighted']=wt*z['f'+('34' if mode=='wide' else '26')+'_'+b+'_ujy']
        sm=z.groupby(['v4_id','filter'])[['wt','weighted']].sum()
        flux[b]=(sm.weighted/sm.wt).unstack()
    ratio=flux['def']/flux['du']
    diff=-2.5*np.log10(ratio.F106/ratio.F213)
    if mode=='native':assert np.allclose(diff,sel.set_index('v4_id').dc.sort_index())
    print(mode,len(diff),diff.median(),sum(diff>0))
fig,axes=plt.subplots(1,2,figsize=(7.35,3.22),layout='constrained',gridspec_kw={'width_ratios':[1.0,1.38]})
ax=axes[0]
for i,(b,name) in enumerate(zip(['def','du','nj','mgd'],['Default','DU','NJ','MGD'])):
    val=np.sort(g[f'dm_{b}_minus_lfd'].abs())
    ax.step(np.r_[.00008,val,4],np.r_[0,np.arange(1,len(val)+1)/len(val),1],where='post',color=colors[i],ls=['-','--','-.',':'][i],label=f'{name}  {np.median(val):.3f}')
    ax.plot(np.median(val),21/41,'o',color=colors[i],ms=4)
ax.legend(loc='upper left',bbox_to_anchor=(0,.99),handlelength=2)
ax.set(xscale='log',xlim=(.00008,4),ylim=(0,1.05),xlabel=r'$|m-m_{\rm LFD}|$ (mag)',ylabel='Cumulative fraction')
title(ax,'(a)  41 moving-source measurements');grid(ax)
ax=axes[1]
ax.spines['right'].set_visible(True);ax.spines['top'].set_visible(True)
ax.grid(True,axis='both',color='.90',lw=.6);ax.set_axisbelow(True)
ax.axhline(0,color='.45',ls=':',lw=.85,zorder=1)
ax.axhline(sel.dc.median(),color='.25',ls='--',lw=.9,zorder=1)
ax.text(-16.8,sel.dc.median()+.12,f'Med +{sel.dc.median():.2f} mag',fontsize=6.9,color='.25',ha='left',va='bottom')
sc_ref=None
for m,mk,sz in [(120,'o',23),(307,'s',19)]:
    u=sel[sel.ma_table.str.contains(str(m))]
    sc_ref=ax.scatter(u.dj,u.dc,c=u.mag_F106_du,cmap='inferno_r',vmin=21.5,vmax=25.5,s=sz,marker=mk,alpha=.88,edgecolors='.2',lw=.32,zorder=3)
    ax.scatter([],[],c='.45',s=sz,marker=mk,edgecolors='.2',lw=.35,label=f'{m} s ({len(u)})')
edges=[-15,5,15,22,28,55]
bx,by,bq25,bq75=[],[],[],[]
for lo,hi in zip(edges[:-1],edges[1:]):
    sub=sel[(sel.dj>=lo)&(sel.dj<hi)]
    bx.append(sub.dj.median());by.append(sub.dc.median());bq25.append(sub.dc.quantile(.25));bq75.append(sub.dc.quantile(.75))
ax.errorbar(bx,by,yerr=[np.array(by)-np.array(bq25),np.array(bq75)-np.array(by)],fmt='-s',color=blue,ms=4.8,lw=1.8,elinewidth=1.0,capsize=2.2,markeredgecolor='white',markeredgewidth=.4,zorder=5,label='Binned median (IQR)')
for _,row in sel[sel.dj<-18].iterrows():
    ax.annotate(f'1 track\n({row.dj:.0f} pp)',xy=(-17.4,row.dc),xytext=(-15.0,row.dc-.35),fontsize=6.4,color='.3',ha='left',va='top',arrowprops=dict(arrowstyle='->',color='.35',lw=.8))
rho_all=spearmanr(sel.dj,sel.dc).statistic
ax.set(xlim=(-18,54),ylim=(-4.1,2.6),xlabel=r'$f_{\rm jump,106}-f_{\rm jump,213}$ (percentage points)',ylabel=r'$C_{\rm default}-C_{\rm DU}$ (mag)')
ax.legend(loc='lower right',fontsize=7.0,handletextpad=.3,borderpad=.35,frameon=True,facecolor='white',framealpha=.90,edgecolor='.82')
ax.text(.03,.96,f'Spearman $\\rho = {rho_all:.3f}$\n85% redder (134/158)',transform=ax.transAxes,ha='left',va='top',fontsize=7.0,bbox=dict(boxstyle='round,pad=0.28',fc='white',ec='.82',alpha=.90))
cb=fig.colorbar(sc_ref,ax=ax,pad=.02,aspect=24)
cb.set_label(r'Reconstructed $m_{\rm F106,DU}$ (AB)',fontsize=8.0);cb.ax.tick_params(labelsize=7.5)
title(ax,'(b)  158 tracks in 11 fields')
finish(fig,2)
t=pd.concat([pd.read_csv(p) for p in sorted((data/'v48').glob('*strict_inj*.csv'))],ignore_index=True)
tr=t[t.L_px>=5].copy()
br=tr[tr.mag_true<=23.5]
assert len(br)==560 and len(tr)==980
for prefix in ['ratio_','s2_ratio_','raw_ratio_','s2_raw_']:
    print(prefix,[sum(br[prefix+b].between(.9,1.1)) for b in ['def','du','nj','lfd']])
fig=plt.figure(figsize=(7.35,5.15))
gs=fig.add_gridspec(2,2,left=.11,right=.98,bottom=.095,top=.94,wspace=.27,hspace=.31)
ax=fig.add_subplot(gs[0,0])
for i,(b,name) in enumerate(zip(['def','du'],['Default','DU'])):
    u=br.groupby('label')['ratio_'+b].median()
    y=np.arange(len(u))[::-1]
    ax.scatter(u,y+(.09 if i else -.09),s=25,marker=['o','s'][i],color=colors[i],label=name,zorder=3)
ax.set(yticks=y,yticklabels=[f"{k.split('_')[1]} s  {k.split('_')[-1]}" for k in u.index],xlim=(0,1.15),ylim=(-.55,7.55),xlabel='Median paired flux / input')
ax.axvline(1,color='.4',ls='--',lw=.8);grid(ax)
ax.legend(loc='upper left',ncol=2,handletextpad=.1,columnspacing=.65,fontsize=7.2)
title(ax,'(a)  80 bright trails per ramp')
ax=fig.add_subplot(gs[0,1])
for b,tag,c,marker in [('du','DU',blue,'s'),('def','Default',red,'o')]:
    for prefix,style,kind in [('ratio_','-','paired'),('raw_ratio_','--','local')]:
        hits=tr[prefix+b].between(.9,1.1).groupby(tr.mag_true).sum()
        print(b,kind,hits.to_list())
        ax.plot(hits.index,hits/140,ls=style,marker=marker,c=c,mfc='white' if style=='--' else c,ms=3.8,label=f'{tag}, {kind}')
ax.set(ylim=(-.04,1.06),xticks=[21,22,23,24,25,26],xlabel='Input AB magnitude',ylabel='Fraction within 10%')
ax.legend(loc='lower left',bbox_to_anchor=(.0,.22),fontsize=7.0,handlelength=1.6)
title(ax,'(b)  140 trails per magnitude');grid(ax)
L_styles=[(0.,green,'--','o','L = 0 px (static)'),(2.,'.4','-','p','L = 2 px'),(5.,blue,'-','^','L = 5 px'),(10.,'#7c3f99','-','s','L = 10 px'),(20.,'#d97706','-','D','L = 20 px'),(35.,red,'-','v','L = 35 px')]
for col_i,(fn_pat,ttl,show_leg) in enumerate([('*strict_inj*120*F106.csv','(c)  120 s F106 (7 resultants)',True),('*strict_inj*307*F106.csv','(d)  307 s F106 (15 resultants)',False)]):
    ax=fig.add_subplot(gs[1,col_i])
    df_f=pd.read_csv(next((data/'v48').glob(fn_pat)))
    ax.axhline(0,color='.4',ls=':',lw=.8)
    for L,col,ls,mk,lab in L_styles:
        gL=df_f[df_f.L_px==L]
        mags,vals=[],[]
        for m,gm in gL.groupby('mag_true'):
            rr=gm.ratio_def/gm.ratio_nj
            pos=rr[rr>0]
            mags.append(m);vals.append(np.median(-2.5*np.log10(pos)) if len(pos) else np.nan)
        ax.plot(mags,vals,ls=ls,marker=mk,c=col,ms=3.8,lw=1.35,label=lab)
    ax.set(xlim=(20.2,26.3),ylim=(-.15,3.55),xticks=[21,22,23,24,25,26],xlabel='Input AB magnitude (F106)',ylabel=r'Paired $\Delta m = m_{\rm def} - m_{\rm NJ}$ (mag)')
    if show_leg:ax.legend(loc='upper right',fontsize=6.8,handlelength=1.5,labelspacing=.25,borderaxespad=.2)
    title(ax,ttl);grid(ax)
finish(fig,3)
# Single-epoch sensitivity. Rebuild the omission tables directly from epoch fluxes.
import runpy
runpy.run_path(str(Path(__file__).with_name('p2_v49_sensitivity.py')))
z=pd.read_csv(v/'influence.csv').merge(sel[['v4_id','snr_F213_du']],validate='1:1')
w=pd.read_csv(v/'omissions_both.csv')
assert len(w)==75 and w.all_pass.sum()==50 and (z.snr_du.dropna()<5).all()
w=w[w.all_pass].sort_values('dc')
assert (w.lo>0).sum()==45
fig,axes=plt.subplots(1,2,figsize=(7.05,3.1),layout='constrained')
ax=axes[0]
x=np.arange(1,len(w)+1)
ax.axhline(0,color='.3',ls='--',lw=.8)
ax.vlines(x,w.lo,w.hi,color=np.where(w.lo>0,blue,red),lw=1.25)
ax.scatter(x,w.dc,c='black',s=7,zorder=3)
ax.set(xlim=(0,51),xlabel='Track rank by full-data color shift',ylabel=r'$\Delta C$ (mag)',xticks=[1,10,20,30,40,50])
grid(ax);title(ax,'(a)  50 tracks passing every omission')
ax=axes[1]
x=np.arange(len(z))
ax.axhline(5,color='.25',ls='--',lw=.9)
ax.vlines(x,z.snr_du,z.snr_F213_du,color='.55',lw=1)
ax.scatter(x,z.snr_F213_du,color=blue,s=22,label='All epochs',zorder=3)
ax.scatter(x,z.snr_du,color=red,s=23,marker='v',label='One omitted',zorder=3)
for i in x[z.n_remaining==0]:
    ax.text(i,.22,'No data',rotation=90,ha='center',va='center',color='.25',fontsize=7)
ax.set(yscale='log',ylim=(.009,120),xticks=x,xticklabels=z.v4_id.str[-4:],xlabel='Track ID',ylabel='F213 signal-to-noise ratio (DU)')
ax.tick_params(axis='x',labelrotation=45)
ax.legend(loc='lower right',handletextpad=.1,fontsize=7.3)
title(ax,r'(b)  Nine tracks with $\Delta C < -1$ mag')
finish(fig,4)
