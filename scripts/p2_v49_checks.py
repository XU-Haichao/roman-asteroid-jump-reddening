"""Check the frozen flight tables and derive the paired comparisons in the text."""
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd

def validate(data,out):
    data,out=Path(data),Path(out)
    s,a=[pd.read_csv(data/f'p2_v48_c1_l1_independent_{k}.csv') for k in ('stars','asteroids')]
    labels={m+'_'+f for m,fs in [('IM_120_8_wfi03','F062 F087 F106 F184 F213'),
             ('IM_294_16_wfi05','F106 F158'),('IM_307_16_wfi04','F062 F106 F213')] for f in fs.split()}
    assert set(a.label)==set(s.label)==labels and s.label.value_counts().eq(30).all()
    assert len(a)==63 and not a.duplicated(['v4_id','fn_uncal']).any() and not s.duplicated(['label','star_id']).any()
    assert a.fn_uncal.nunique()==10 and a.groupby('label').fn_uncal.nunique().eq(1).all()
    m=pd.read_csv(next((data.parent/'v46').glob('*multiband_dumo_epochs.csv')))
    l=pd.read_csv(next((data.parent/'v47').glob('*p1083_dumo_lcs.csv')))
    p=pd.concat([m,l],ignore_index=True)
    p['fn_uncal']=p.fn.str.replace('_cal','_uncal',regex=False)
    p=p[p.fn_uncal.isin(a.fn_uncal)&((p.det=='wfi03')|(p.star_contam==0))]
    assert len(p)==len(a.merge(p,on=['fn_uncal','v4_id','star_contam'],validate='1:1'))==63
    a[['label','fn_uncal','ma_table','field_id','det','filter']].drop_duplicates().to_csv(out/'exposures.csv',index=False)
    g=a[a.snr_lfd>=5].copy()
    assert len(g)==41 and g.v4_id.nunique()==20
    keys=[]
    for i,j in [('def','lfd'),('du','lfd'),('nj','lfd'),('du','mgd'),('mgd','lfd')]:
        key=f'dm_{i}_minus_{j}'
        keys.append(key)
        g[key]=-2.5*np.log10(g[f'f_{i}_ujy']/g[f'f_{j}_ujy'])
    assert np.isfinite(g[keys]).all().all()
    g.to_csv(out/'c1_epochs.csv',index=False)
    q=g[g['filter'].isin(['F106','F213'])].pivot(index='v4_id',columns='filter',values=keys)
    colors=(q.xs('F106',axis=1,level=1)-q.xs('F213',axis=1,level=1)).dropna()
    assert len(colors)==4
    colors.rename(columns=lambda k:k.replace('dm_','dc_')).to_csv(out/'c1_colors.csv')
    groups=[('all',g),('unflagged',g[g.star_contam.eq(0)]),('secure',g[g.match_grade.eq('SECURE_EXACT')]),
            ('without0144',g[~g.v4_id.str.endswith('0144')]),('snr10',g[g.snr_lfd>=10]),('equal_track',g),*g.groupby('ma_table')]
    rows=[]
    for name,t in groups:
        d=t[keys].abs()
        if name=='equal_track': d=d.groupby(t.v4_id).median()
        rows.append(dict(sample=name,n_epochs=len(t),n_tracks=t.v4_id.nunique(),**d.median().to_dict()))
    pd.DataFrame(rows).to_csv(out/'c1_median_absolute.csv',index=False)
    expected={i+'_'+j for i in ('IM_120_8','IM_307_16') for j in ('F062','F106','F213')}|{'IM_294_16_F106'}
    grid=set(product([20.5,21.5,22.5,23.5,24.5,25.5,26.0],[0,2,5,10,20,35],range(5)))
    files=sorted(data.glob('*strict_inj_*.csv'))
    assert len(files)==7 and len(list(data.glob('*c2_skipped_*.csv')))==7
    for fp in files:
        t=pd.read_csv(fp)
        lab=t.label.iloc[0]
        expected.remove(lab)
        assert t.label.eq(lab).all() and fp.stem.endswith(lab)
        skipped=data/f'p2_v48_c2_skipped_{lab}.csv'
        assert skipped.read_text().strip()==''
        assert len(t)==len(grid) and set(zip(t.mag_true,t.L_px,t.trial))==grid
        for b in ('def','du','nj','lfd'):
            for prefix,pair,ee in [('ratio_',1,1),('raw_ratio_',0,1),('s2_ratio_',1,t.ee_strict/t.ee_step2),('s2_raw_',0,t.ee_strict/t.ee_step2)]:
                r=(t[f'f_inj_{b}_ujy']-pair*t[f'f_blank_{b}_ujy'])*ee/t.f_true_ujy
                assert np.isfinite(r).all() and (r.between(.9,1.1)==t[prefix+b].between(.9,1.1)).all()
    assert not expected
    return s,a,g
