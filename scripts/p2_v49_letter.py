"""Reproduce the Letter figures and key numerical checks from the measurement tables."""
import json
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from scipy.ndimage import shift
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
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
print('UW closer, tail',sum(g.dm_du_minus_lfd.abs()<g.dm_def_minus_lfd.abs()),sum(g.dm_du_minus_lfd.abs()>.1))
print('stationary',s.dm_du_lfd.abs().quantile([.5,.95]).values)
# Build solar-white-balanced 5-band visible-spectrum RGB cutouts of (67658) on WFI03 (SCA03)
rgb_bands=[
    ('F062','f062',0.62,np.array([0.08,0.22,1.00])),
    ('F087','f087',0.87,np.array([0.00,0.72,0.85])),
    ('F106','f106',1.06,np.array([0.18,0.95,0.15])),
    ('F184','f184',1.84,np.array([1.00,0.45,0.00])),
    ('F213','f213',2.13,np.array([1.00,0.06,0.02])),
]
W_raw=np.array([b[3] for b in rgb_bands])
W_rgb=W_raw/W_raw.sum(axis=0,keepdims=True)
solar_sca03=pd.read_csv(data/'v45/p2_v45_solar_ab_18sca.csv').set_index('SCA').loc['SCA03']
sun_f={nm:10.**(-.4*(solar_sca03[nm]-solar_sca03['F106'])) for nm,*_ in rgb_bands}
yy,xx=np.mgrid[:45,:45]
border=np.ones((45,45),bool);border[10:35,10:35]=False
al_def_b,al_nj_b,band_shifts={},{},{}
rgb_def_lin=np.zeros((45,45,3),dtype=float)
rgb_nj_lin=np.zeros((45,45,3),dtype=float)
for i,(nm,flt,_,_) in enumerate(rgb_bands):
    rb=np.load(next((data/'v43_l1_causal/ramps').glob(f'*_{flt}.npz')))
    a_def=rb['ast_def'].astype(float);a_nj=rb['ast_nj'].astype(float)
    sc_b=float(rb['nj_to_ujy'])/sun_f[nm]
    img_nj=(a_nj-np.nanmedian(a_nj[border]))*sc_b
    img_def=(a_def-np.nanmedian(a_def[border]))*sc_b
    th=float(rb['theta'])
    u_tr=(xx-22.)*np.cos(th)+(yy-22.)*np.sin(th)
    v_tr=-(xx-22.)*np.sin(th)+(yy-22.)*np.cos(th)
    wt=np.clip(np.where((np.abs(u_tr)<=8.5)&(np.abs(v_tr)<=2.8),img_nj,0.),0.,None)
    dx=22.-(wt*xx).sum()/wt.sum();dy=22.-(wt*yy).sum()/wt.sum()
    band_shifts[nm]=(dx,dy)
    al_nj_b[nm]=shift(np.nan_to_num(img_nj,nan=0.),shift=(dy,dx),order=1,mode='nearest')
    al_def_b[nm]=shift(np.nan_to_num(img_def,nan=0.),shift=(dy,dx),order=1,mode='nearest')
    for c_i in range(3):
        rgb_nj_lin[...,c_i]+=W_rgb[i,c_i]*al_nj_b[nm]
        rgb_def_lin[...,c_i]+=W_rgb[i,c_i]*al_def_b[nm]
def lupton_rgb(rgb_lin,stretch=.14,Q=4.5,vmax=.68,floor=.008):
    ch=[np.clip(rgb_lin[...,c_i]-floor,0.,None) for c_i in range(3)]
    I=(ch[0]+ch[1]+ch[2])/3.
    fI=np.arcsinh(Q*I/stretch)/np.arcsinh(Q*vmax/stretch)
    sc=np.where(I>1e-12,fI/np.maximum(I,1e-12),0.)
    out_rgb=np.stack([c*sc for c in ch],axis=-1)
    mx=out_rgb.max(axis=-1,keepdims=True)
    return np.clip(np.where(mx>1.,out_rgb/np.maximum(mx,1.),out_rgb),0.,1.)
def single_band_tinted(img,hvec,vmax=.95,stretch=.16,Q=4.5,floor=.01):
    z=np.clip(img-floor,0.,None)
    val=np.clip(np.arcsinh(Q*z/stretch)/np.arcsinh(Q*vmax/stretch),0.,1.)
    return np.clip(val[...,None]*(hvec/hvec.max())[None,None,:],0.,1.)
rgb_def=lupton_rgb(rgb_def_lin)
rgb_nj=lupton_rgb(rgb_nj_lin)
# Figure 1: Visual 5-band RGB comparison (a, b) and single-band decomposition (c)
fig=plt.figure(figsize=(7.4,5.42))
gs_top=fig.add_gridspec(1,2,left=.055,right=.985,bottom=.515,top=.942,wspace=.075)
ax_a,ax_b=fig.add_subplot(gs_top[0,0]),fig.add_subplot(gs_top[0,1])
fig.canvas.draw()
bbox_a=ax_a.get_position()
y_span=25.0*(bbox_a.height*fig.get_figheight())/(bbox_a.width*fig.get_figwidth())
ylim_img=(22.0-y_span/2.0,22.0+y_span/2.0)
dx87,dy87=band_shifts['F087']
pts_spec=[
    ((18+dx87,25+dy87),'o','#ff8a70','Early',(15.6,28.2)),
    ((22+dx87,22+dy87),'s','#5cc8ff','Middle',(18.9,17.5)),
    ((26+dx87,19+dy87),'^','#52e0b8','Late',(24.0,15.0)),
]
for k,(ax,rgb_img) in enumerate([(ax_a,rgb_def),(ax_b,rgb_nj)]):
    ax.imshow(rgb_img,origin='lower',interpolation='nearest',aspect='equal')
    ax.set(xlim=(9.5,34.5),ylim=ylim_img,xticks=[],yticks=[])
    for sp in ax.spines.values():
        sp.set_visible(True);sp.set_linewidth(.8)
    ax.plot([11.0,16.0],[ylim_img[0]+1.4,ylim_img[0]+1.4],color='white',lw=1.5)
    ax.text(13.5,ylim_img[0]+1.95,'5 px (0.55")',ha='center',va='bottom',color='white',size=7.8)
    title(ax,['(a)  5-band RGB / jump detection on','(b)  5-band RGB / jump detection off'][k])
    for (px,py),mk,col_hi,tag,(tx,ty) in pts_spec:
        ax.plot(px,py,marker=mk,ms=7.0,mfc='none',mec='black',mew=2.3,zorder=6)
        ax.plot(px,py,marker=mk,ms=7.0,mfc='none',mec=col_hi,mew=1.25,zorder=7)
        ax.annotate(tag,xy=(px,py),xytext=(tx,ty),color=col_hi,fontsize=6.9,fontweight='bold',
                    ha='center',va='center',path_effects=[pe.withStroke(linewidth=1.6,foreground='black')],
                    arrowprops=dict(arrowstyle='-',color=col_hi,lw=.75,shrinkA=1.5,shrinkB=4.8,alpha=.9))
ax_a.annotate('F184 cosmic ray\n(rejected)',xy=(31.2,22.8),xytext=(28.8,27.5),color='#cbd5e1',fontsize=7.0,ha='center',
              arrowprops=dict(arrowstyle='->',color='#94a3b8',lw=.8))
ax_b.annotate('F184 cosmic ray\n(unrejected)',xy=(31.2,23.2),xytext=(28.8,27.5),color='#fb923c',fontsize=7.0,ha='center',
              arrowprops=dict(arrowstyle='->',color='#fb923c',lw=.8))
fig.canvas.draw()
pa,pb=ax_a.get_position(),ax_b.get_position()
ax_key=fig.add_axes([pa.x0,pa.y0-.052,pb.x1-pa.x0,.038])
ax_key.set_axis_off()
key_x=[.008,.175,.342,.509,.676]
for xp,(nm,_,lam,hvec) in zip(key_x,rgb_bands):
    ax_key.scatter([xp],[.5],s=42,color=tuple(hvec/hvec.max()),edgecolors='.25',linewidths=.55)
    ax_key.text(xp+.016,.5,f'{nm} ({lam:.2f} '+r'$\mu$m)',va='center',ha='left',fontsize=7.6,color='.15')
ax_key.scatter([.845],[.5],s=42,color='white',edgecolors='.15',linewidths=.75)
ax_key.text(.861,.5,'Solar = white',va='center',ha='left',fontsize=7.6,color='.15',fontweight='bold')
ax_key.set(xlim=(0,1.0),ylim=(0,1))
fig.text(pa.x0,.420,'(c)  Single-band decomposition (F062–F213)',fontweight='bold',fontsize=9.3,ha='left',va='bottom')
gs_bot=fig.add_gridspec(2,5,left=.055,right=.985,bottom=.025,top=.372,wspace=.05,hspace=.065)
dm_map=dict(zip(target['filter'],target.dm_def_minus_nj))
for col,(nm,_,lam,hvec) in enumerate(rgb_bands):
    for row_i,(img_dict,rlab) in enumerate([(al_def_b,'Jump on'),(al_nj_b,'Jump off')]):
        ax_s=fig.add_subplot(gs_bot[row_i,col])
        ax_s.imshow(single_band_tinted(img_dict[nm],hvec),origin='lower',interpolation='nearest',aspect='equal')
        ax_s.set(xlim=(11.5,32.5),ylim=(15.2,28.8),xticks=[],yticks=[])
        for sp in ax_s.spines.values():
            sp.set_visible(True);sp.set_linewidth(.7)
        if row_i==0:
            ax_s.set_title(f'{nm} ({lam:.2f} '+r'$\mu$m)',fontsize=7.9,fontweight='bold',color='.18',pad=3.5)
            ax_s.text(.96,.08,f'+{dm_map[nm]:.2f} mag',transform=ax_s.transAxes,color='white',fontsize=7.0,
                      ha='right',va='bottom',bbox=dict(boxstyle='round,pad=0.16',fc='black',ec='none',alpha=.72))
        if col==0:
            ax_s.set_ylabel(rlab,fontsize=8.2,fontweight='bold',color='.15',labelpad=5)
finish(fig,1)
# Figure 2: Physical mechanism (F087 single-pixel ramps) and wavelength-dependent loss
fig=plt.figure(figsize=(7.35,3.05))
gs=fig.add_gridspec(1,2,left=.095,right=.905,bottom=.165,top=.895,wspace=.28)
ax_c,ax_d=fig.add_subplot(gs[0,0]),fig.add_subplot(gs[0,1])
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
title(ax,'(a)  F087 pixels along the trail');grid(ax)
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
ax.legend(h1+h2,l1+l2,loc='upper center',ncol=2,fontsize=6.4,columnspacing=.9,handletextpad=.35,borderaxespad=.15,labelspacing=.25)
title(ax,'(b)  Magnitude loss & jump fraction');grid(ax)
finish(fig,2)
e=table('v46','multiband_dumo_epochs')
p=table('v49','7band')
assert len(e)==5534 and e.track_id.nunique()==426 and p.is_primary_unique.sum()==425
p=p[p.is_primary_unique.eq(1)].dropna(subset=[f'mag_{f}_{b}' for f,b in product(['F106','F213'],['def','du'])]).copy()
p['dc']=p.mag_F106_def-p.mag_F213_def-p.mag_F106_du+p.mag_F213_du
p['dj']=100*(p.fjump_F106_def-p.fjump_F213_def)
sel=p[(p.snr_F106_du>=5)&(p.snr_F213_du>=5)].copy()
assert len(sel)==158 and (sel.dc>0).sum()==134
for name,df in [('all-positive',p),('main',sel),('default',p.query('snr_F106_def>=5 & snr_F213_def>=5')),('UW-only',sel.query('snr_F106_def<5 | snr_F213_def<5')),('both',sel.query('snr_F106_def>=5 & snr_F213_def>=5')),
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
for i,(b,name) in enumerate(zip(['def','du','nj','mgd'],['Default','UW','NJ','MGD'])):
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
ax.set(xlim=(-18,54),ylim=(-4.1,2.6),xlabel=r'$f_{\rm jump,106}-f_{\rm jump,213}$ (percentage points)',ylabel=r'$C_{\rm default}-C_{\rm UW}$ (mag)')
ax.legend(loc='lower right',fontsize=7.0,handletextpad=.3,borderpad=.35,frameon=True,facecolor='white',framealpha=.90,edgecolor='.82')
ax.text(.03,.96,f'Spearman $\\rho = {rho_all:.3f}$\n85% redder (134/158)',transform=ax.transAxes,ha='left',va='top',fontsize=7.0,bbox=dict(boxstyle='round,pad=0.28',fc='white',ec='.82',alpha=.90))
cb=fig.colorbar(sc_ref,ax=ax,pad=.02,aspect=24)
cb.set_label(r'Reconstructed $m_{\rm F106,UW}$ (AB)',fontsize=8.0);cb.ax.tick_params(labelsize=7.5)
title(ax,'(b)  158 tracks in 11 fields')
finish(fig,3)
t=pd.concat([pd.read_csv(p) for p in sorted((data/'v48').glob('*strict_inj*.csv'))],ignore_index=True)
tr=t[t.L_px>=5].copy()
br=tr[tr.mag_true<=23.5]
assert len(br)==560 and len(tr)==980
for prefix in ['ratio_','s2_ratio_','raw_ratio_','s2_raw_']:
    print(prefix,[sum(br[prefix+b].between(.9,1.1)) for b in ['def','du','nj','lfd']])
fig=plt.figure(figsize=(7.35,5.15))
gs=fig.add_gridspec(2,2,left=.11,right=.98,bottom=.095,top=.94,wspace=.27,hspace=.31)
ax=fig.add_subplot(gs[0,0])
for i,(b,name) in enumerate(zip(['def','du'],['Default','UW'])):
    u=br.groupby('label')['ratio_'+b].median()
    y=np.arange(len(u))[::-1]
    ax.scatter(u,y+(.09 if i else -.09),s=25,marker=['o','s'][i],color=colors[i],label=name,zorder=3)
ax.set(yticks=y,yticklabels=[f"{k.split('_')[1]} s  {k.split('_')[-1]}" for k in u.index],xlim=(0,1.15),ylim=(-.55,7.55),xlabel='Median paired flux / input')
ax.axvline(1,color='.4',ls='--',lw=.8);grid(ax)
ax.legend(loc='upper left',ncol=2,handletextpad=.1,columnspacing=.65,fontsize=7.2)
title(ax,'(a)  80 bright trails per ramp')
ax=fig.add_subplot(gs[0,1])
for b,tag,c,marker in [('du','UW',blue,'s'),('def','Default',red,'o')]:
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
finish(fig,4)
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
ax.set(yscale='log',ylim=(.009,120),xticks=x,xticklabels=z.v4_id.str[-4:],xlabel='Track ID',ylabel='F213 signal-to-noise ratio (UW)')
ax.tick_params(axis='x',labelrotation=45)
ax.legend(loc='lower right',handletextpad=.1,fontsize=7.3)
title(ax,r'(b)  Nine tracks with $\Delta C < -1$ mag')
finish(fig,5)
