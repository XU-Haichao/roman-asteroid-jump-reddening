from pathlib import Path
import numpy as np,pandas as pd
d=Path('data')
s=pd.read_csv(d/'v49/color_sample.csv').set_index('v4_id')
ep=pd.read_csv(next((d/'v46').glob('*multiband_dumo_epochs.csv')))
ep=ep[ep.v4_id.isin(s.index)&ep['filter'].isin(['F106','F213'])&ep.star_contam.eq(0)].copy()
# Alternative algebra. Subtract each contribution from the total weighted sums.
for k in ['def','du']:
    w=1/ep['e26_'+k+'_ujy']**2
    f=ep['f26_'+k+'_ujy']
    group=[ep.v4_id,ep['filter']]
    z=w.groupby(group).transform('sum')-w
    z=z.mask(z<1.e-8)
    F=((w*f).groupby(group).transform('sum')-w*f)/z
    ep['pass_'+k]=F>0 if k=='def' else F*np.sqrt(z)>=5
    ep['new_'+k]=F
    ep['old_'+k]=[s.loc[i,'f_'+b+'_ujy_'+k] for i,b in zip(ep.v4_id,ep['filter'])]
ep['ok']=ep.pass_def&ep.pass_du
ep['dc']=s.dc_f106_f213.loc[ep.v4_id].values + np.where(ep['filter']=='F106',-2.5,2.5)*np.log10((ep.new_def*ep.old_du/(ep.new_du*ep.old_def)).where(ep.ok))
j=pd.read_csv(d/'v49/single_omissions.csv')
p=ep.merge(j,left_on=['v4_id','fn'],right_on=['v4_id','omitted'],validate='1:1')
assert len(p)==650 and p.ok.eq(p.eligible).all() and np.allclose(p.dc_x,p.dc_after,equal_nan=True)
print('650 matched omissions. Maximum difference in mag',np.nanmax(abs(p.dc_x-p.dc_after)))
g=ep.groupby('v4_id')
ok=g.ok.all()
m=g.dc.min()[ok]
print('survivors',len(m),'positive minima',sum(m>0),'median minimum',m.median())
assert len(m)==50 and sum(m>0)==45
b=ep[ep.v4_id.isin(s[s.dc_f106_f213 < -1].index)&ep['filter'].eq('F213')&ep.nj_cap.gt(0)]
assert len(b)==9 and b.v4_id.nunique()==9 and not b.ok.any()
print('Negative tail checked',len(b))
assert (d/'v49/DATA_DICTIONARY.md').is_file()
print('Letter data dictionary present')

# Recover selection statistics from the individual exposures, without using
# the precomputed S/N or magnitudes of the seven-band catalog.
epochs=pd.read_csv(d/'v46/p2_v46_m2_multiband_dumo_epochs.csv')
ids=pd.read_csv(d/'v49/p2_v49_m2_object_default_vs_dumo_7band.csv')
ids=ids.loc[ids.is_primary_unique.eq(1),'v4_id']
assert len(ids)==425 and ids.is_unique
z=epochs[epochs.v4_id.isin(ids)&epochs.star_contam.eq(0)&epochs['filter'].isin(['F106','F213'])]
f,sn={},{}
for k in ('def','du'):
    weight=1/z[f'e26_{k}_ujy']**2
    sums=pd.DataFrame({'w':weight,'fw':weight*z[f'f26_{k}_ujy']}).groupby([z.v4_id,z['filter']]).sum()
    f[k]=(sums.fw/sums.w).unstack()
    sn[k]=(sums.fw/np.sqrt(sums.w)).unstack()
ok=(f['def'].gt(0)&f['du'].gt(0)).all(axis=1)
ratio=f['def'][ok]/f['du'][ok]
dc=-2.5*np.log10(ratio.F106/ratio.F213)
default=sn['def'][ok].ge(5).all(axis=1)
du=sn['du'][ok].ge(5).all(axis=1)
assert set(dc[du].index)==set(s.index)
assert np.allclose(dc[du],s.loc[dc[du].index,'dc_f106_f213'])
for name,keep,expect in [('positive',dc.notna(),(322,260,.358,9)),('DU',du,(158,134,.631,9)),
                         ('default',default,(151,138,.684,2)),('both',du&default,(141,128,.688,2)),
                         ('DU only',du&~default,(17,6,-.373,7))]:
    v=dc[keep]
    actual=(len(v),int((v>0).sum()),round(float(v.median()),3),int((v< -1).sum()))
    assert actual==expect,(name,actual)
    print(name,'N, positive, median (mag), extreme negative',actual)

# Illustrative follow-up selection at fixed membership, independent of color.
secure=dc[du&default].index.intersection(s.index[s.match_grade.eq('SECURE_EXACT')])
assert (len(secure),s.loc[secure,'mpc_name'].nunique(),s.loc[secure,'field_id'].nunique())==(71,71,10)
solar=pd.read_csv(d/'v45/p2_v45_solar_ab_18sca.csv').set_index('SCA')
sun=(solar.F106-solar.F213).mean()
assert len(solar)==18 and round(sun,5)==-.57913
excess=pd.DataFrame({k:-2.5*np.log10(v.loc[s.index,"F106"]/v.loc[s.index,"F213"])-sun for k,v in f.items()})
all_pass=excess.gt(.50)
assert tuple(all_pass.sum())==(111,25)
assert ((~all_pass['def'])&all_pass.du).sum()==7
for cut,expected in [(.30,(66,14)),(.50,(62,4)),(.70,(58,3))]:
    passed=excess.loc[secure].gt(cut)
    assert tuple(passed.sum())==expected and not ((~passed['def'])&passed.du).any()
    print('Secure matches, both cuts, N=71, excess threshold (mag), default and DU',cut,expected)
sub=z.loc[z.v4_id.isin(secure)].copy()
# Hold the 71 objects, unflagged epochs, and mean solar color fixed.
group=[sub.v4_id,sub['filter']]
for radius,mode,expected in [(26,'def',(62,4)),(26,'du',(62,4)),
                             (26,'equal',(62,4)),(34,'equal',(61,5))]:
    w=pd.Series(1.,index=sub.index) if mode=='equal' else sub[f'e26_{mode}_ujy']**-2
    totals=w.groupby(group).sum()
    counts=[]
    for k in ('def','du'):
        flux=sub[f'f{radius}_{k}_ujy']
        assert np.isfinite(flux).all()
        means=((flux*w).groupby(group).sum()/totals).unstack().loc[secure]
        assert (means>0).all().all()
        selected=-2.5*np.log10(means.F106/means.F213)-sun > .50
        counts.append(int(selected.sum()))
        if radius==26:
            assert selected.equals(excess.loc[secure,k].gt(.50))
    assert tuple(counts)==expected
    print('Fixed 71, aperture radius (px), common weights, default and DU counts',radius/10,mode,counts)

# Use the same exposure weights for the source and reference in each band.
sub['solar_density']=[10**(-.4*solar.loc['SCA'+det[-2:],band]) for det,band in zip(sub.det,sub['filter'])]
for k in ('def','du'):
    w=sub['e26_'+k+'_ujy']**-2
    ref=((w*sub.solar_density).groupby(group).sum()/w.groupby(group).sum()).unstack()
    fixed=excess.loc[secure,k]
    local=(fixed+sun+2.5*np.log10(ref.F106/ref.F213)).loc[secure]
    changed=secure[fixed.gt(.50)!=local.gt(.50)]
    assert list(changed)==([] if k=='def' else ['ROMAN-V4MP-0245'])
    if k=='du':
        i=changed[0]
        assert s.loc[i,'mpc_name']=='2022 WM44'
        assert (round(fixed[i],4),round(local[i],4))==(.5004,.4990)
    print('Detector-weighted solar reference',k,int(local.gt(.50).sum()),'changed',list(changed))

g=pd.read_csv(d/'v49/c1_epochs.csv')
assert (len(g),g.fn_uncal.nunique(),g.v4_id.nunique())==(41,10,20)
for a,b,expected in [('def','lfd',.705),('du','lfd',.046),('nj','lfd',.020),('mgd','lfd',.037),('du','mgd',.045)]:
    dm=-2.5*np.log10(g[f'f_{a}_ujy']/g[f'f_{b}_ujy'])
    assert np.allclose(dm,g[f'dm_{a}_minus_{b}']) and round(dm.abs().median(),3)==expected
    print(a,b,'median absolute magnitude difference',expected)
r=g[g.v4_id.str.endswith('0144')]
q=r.f_mgd_ujy/r.f_lfd_ujy
assert len(q)==5 and np.allclose([q.min(),q.max()],[.9497,.9742],atol=.00005)
noise=pd.read_csv(d/'v49/mgd_read_averaging.csv')
assert np.allclose(noise.mgd/noise.lfd,noise.mgd_over_lfd)
for mode,limits in [('averaged',[.9802,.9913]),('instantaneous',[1.0001,1.0036])]:
    test=noise[noise.sampling.eq(mode)]
    assert len(test)==5 and set(test['filter'])==set(r['filter'])
    assert np.allclose(test.mgd_over_lfd.agg(['min','max']).round(4),limits)
    print('Noiseless MGD/LFD',mode,limits)
stars=pd.read_csv(d/'v46/p2_v46_m2_field_stars_dumo.csv').query('snr26_def>=20')
moving=epochs[epochs.fn.isin(stars.fn)&epochs.star_contam.eq(0)].dropna(subset=['dm_def_minus_du'])
stars=stars[stars.fn.isin(moving.fn)]
assert (moving.fn.nunique(),len(stars),len(moving))==(143,825,298)
def field_medians(t):
    return t.dm_def_minus_du.abs().groupby(t.field_id).median()
cs=field_medians(stars)
ms=field_medians(moving)
assert len(cs)==12 and (ms>cs).all()
other=cs[~cs.index.str.startswith('F16_')]
assert len(other)==11 and np.allclose(other.agg(['min','max']).round(4),[.0013,.0032])
assert round(cs.loc[cs.index.str.startswith('F16_')].iloc[0],3)==.165
print('Co-exposed measurements verified, larger moving-source median absolute shift in all 12 fields.')
files=sorted((d/'v47').glob('p2_v47_paired_jitter_IM_*.csv'))
jitter=pd.concat([pd.read_csv(file) for file in files],ignore_index=True)
slots=['ma_table','filter','slot_id']
assert len(files)==6 and len(jitter)==2400 and jitter.groupby(slots).ngroups==480
assert jitter.groupby(slots)[['x0','y0','theta_rad','mag_true','L_px']].nunique().eq(1).all().all()
case=jitter.query("mag_true==21.5 and jitter_mode=='zero_0mas' and ma_table=='IM_120_8'")
values=case.pivot_table(index='filter',columns='L_px',values='ratio_def',aggfunc='median')
assert np.allclose(values[10].round(3),[.123,.172,.386])
assert np.allclose(values[0].agg(['min','max']).round(3),[.992,1.009])
v=jitter.query('mag_true<=22.5 and L_px>=5').pivot(index=slots,columns='jitter_mode',values='ratio_def')
assert v.shape==(270,5) and v.notna().all().all()
delta=v.sub(v.zero_0mas,axis=0).abs()
modes=['flight_dec_3mas','req_8mas','comm_15mas_0p1hz','stress_50mas']
assert np.allclose(delta[modes].median().round(4),[.0060,.0074,.0067,.0220])
assert round(delta.flight_dec_3mas.max(),3)==.280
print('Jitter trials verified. 480 placements, 2400 trials, 270 bright moving placements per mode.')
