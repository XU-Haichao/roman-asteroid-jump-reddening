"""Post hoc influence of omitting the single jump-flagged F213 epoch in each negative tail case."""
from pathlib import Path
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[1]
v=root/'data/v49'
ep=pd.read_csv(next((root/'data/v46').glob('*multiband_dumo_epochs.csv')))
ep=ep[ep.star_contam.eq(0)&ep['filter'].eq('F213')]
p=pd.read_csv(v/'color_sample.csv')
t=pd.read_csv(next((root/'data/v47').glob('*outliers_pixel_forensics.csv')))
rows=[]
for _,r in p[p.dc_f106_f213 < -1].iterrows():
    x=ep[ep.v4_id.eq(r.v4_id)]
    flagged=x[x.nj_cap>0]
    assert len(flagged)==1
    f=flagged.iloc[0]
    rec=t[t.fn.eq(f.fn)&t.v4_id.eq(r.v4_id)]
    assert len(rec)==1 and 4<=f.nj_cap<=7
    d=dict(v4_id=r.v4_id,fn_removed=f.fn,dm=f.dm_def_minus_du,n_jump=f.nj_cap,top3=rec.top3_dum_frac.iloc[0],
           n_remaining=len(x)-1,dc_before=r.dc_f106_f213)
    for b in ['def','du']:
        for all_ in (True,False):
            m=x if all_ else x[x.nj_cap==0]
            if m.empty:continue
            w=m['e26_'+b+'_ujy']**-2
            F=np.average(m['f26_'+b+'_ujy'],weights=w)
            if all_:
                assert np.isclose(F,r['f_F213_ujy_'+b])
            else:
                d['F_'+b]=F
                d['snr_'+b]=F*np.sqrt(w.sum())
    if d['n_remaining'] and min(d['F_def'],d['F_du'])>0:
        d['dc_after']=r.mag_F106_def-r.mag_F106_du+2.5*np.log10(d['F_def']/d['F_du'])
    rows.append(d)
z=pd.DataFrame(rows)
assert len(z)==9
z.to_csv(v/'influence.csv',index=False)
print(z.drop(columns='fn_removed').round(4).to_string(index=False))
# Drop exactly one exposure at a time in one band only, holding the other band fixed.
e=pd.read_csv(next((root/'data/v46').glob('*multiband_dumo_epochs.csv')))
e=e[e.star_contam.eq(0)&e['filter'].isin(['F106','F213'])]
rows=[]
for r in p.itertuples():
    g=e[e.v4_id.eq(r.v4_id)]
    for flt,f in g.groupby('filter'):
        assert f.fn.nunique()==len(f)==getattr(r,'n_'+flt+'_du')==getattr(r,'n_'+flt+'_def')
        for idx,epoch in f.iterrows():
            u=f.drop(idx)
            rec=dict(v4_id=r.v4_id,band=flt,omitted=epoch.fn,n_this=len(f),nj_removed=epoch.nj_cap,dc=r.dc_f106_f213,
                     both_repeat=min(r.n_F106_du,r.n_F213_du)>=2,tail=r.dc_f106_f213 < -1,eligible=False)
            if len(u):
                for b in ['def','du']:
                    w=u['e26_'+b+'_ujy'].to_numpy()**-2
                    F=np.average(u['f26_'+b+'_ujy'].to_numpy(),weights=w)
                    rec['flux_'+b]=F
                    rec['snr_'+b]=F*np.sqrt(w.sum())
                rec['eligible']=rec['flux_def']>0 and rec['snr_du']>=5
                if rec['eligible']:
                    delta=-2.5*np.log10(rec['flux_def']/rec['flux_du'])
                    rec['dc_after']=delta-r.mag_F213_def+r.mag_F213_du if flt=='F106' else r.mag_F106_def-r.mag_F106_du-delta
            rows.append(rec)
j=pd.DataFrame(rows)
assert len(j)==650
j.to_csv(v/'single_omissions.csv',index=False)
print('All omissions in a given band preserve selection?')
for b in ['F106','F213','both']:
    sub=j[(j.band==b)&(j.n_this>1)] if b!='both' else j[j.both_repeat]
    w=sub.groupby('v4_id').agg(n=('band','size'),all_pass=('eligible','all'),dc=('dc','first'),lo=('dc_after','min'),hi=('dc_after','max'),tail=('tail','first'))
    keep=w[w.all_pass]
    print(b,len(w),len(keep),sum(keep.lo>0),sum(keep.dc>0),w['tail'].sum(),w.groupby('tail').all_pass.agg(['sum','size']).to_dict(),keep[['dc','lo','hi']].median().to_dict())
    w.to_csv(v/f'omissions_{b}.csv')
