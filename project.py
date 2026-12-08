"""Chicago issued permits: label-mature chronological capacity replay."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline

SOURCE='https://data.cityofchicago.org/Buildings/Building-Permits/ydr8-5enu'
API='https://data.cityofchicago.org/resource/ydr8-5enu.json'
QUARTERS=pd.date_range('2022-01-01','2025-07-01',freq='QS')
WINDOWS=[*zip(QUARTERS,QUARTERS[1:]),*(zip(pd.date_range('2026-01-01','2026-06-01',freq='MS'),pd.date_range('2026-02-01','2026-06-01',freq='MS')))]
DAYS=180
TARGET=30
CUTS=('2024-08-01','2026-01-01')
HOLDOUT_STOP='2026-06-01'
N=20000
CATS=['permit_type']
NUM=['sin_year','cos_year','dow']
BUDGETS=(5,10,20,35,50)

def query(start,stop):
    return API+'?'+urlencode({'$select':'id,application_start_date,issue_date,permit_type,processing_time',
          '$where':f"application_start_date >= '{start}T00:00:00' and application_start_date < '{stop}T00:00:00'",
          '$limit':N,'$order':'application_start_date,id'})

def chunks(cache,refresh=False):
    cache.mkdir(parents=True,exist_ok=True)
    def fetch(a,b):
        a,b=map(lambda x:x.date().isoformat(),(a,b))
        file=cache/(a+'_'+b+'.json')
        quarter=str((pd.Timestamp(a)+pd.offsets.QuarterBegin(startingMonth=1)).date())==b
        prior=cache/(a+'.json')
        if quarter and prior.exists() and not refresh:
            file=prior
        u=query(a,b)
        if not file.exists() or refresh:
            with urlopen(Request(u,headers={'Accept':'application/json'}),timeout=25) as response:
                data=response.read()
            file.write_bytes(data)
        raw=file.read_bytes()
        values=json.loads(raw)
        if not isinstance(values,list) or not 0<len(values)<N:
            raise ValueError('Empty/truncated source partition: '+a)
        return values,dict(start=a,stop=b,url=u,rows=len(values),sha256=hashlib.sha256(raw).hexdigest())
    def guarded(pair):
        a,b=pair
        try:
            return [fetch(a,b)]
        except (TimeoutError,URLError,ValueError) as exc:
            if isinstance(exc,HTTPError) and exc.code not in (500,502,503,504):
                raise
            months=pd.date_range(a,b,freq='MS')
            if len(months)<3:
                raise
            return [fetch(c,d) for c,d in zip(months,months[1:])]
    with ThreadPoolExecutor(max_workers=4) as ex:
        return [r for group in ex.map(guarded,WINDOWS) for r in group]


def prep(records):
    d=pd.DataFrame(records)
    d['started']=pd.to_datetime(d.application_start_date,errors='coerce').dt.normalize()
    d['issued']=pd.to_datetime(d.issue_date,errors='coerce').dt.normalize()
    d['duration']=(d.issued-d.started).dt.days
    d['source_days']=pd.to_numeric(d.processing_time,errors='coerce')
    ok=(d.duration>=0)&(d.duration<=DAYS)&(d.source_days==d.duration)&d.permit_type.notna()
    clean=d.loc[ok].copy()
    if clean.id.duplicated().any():
        raise ValueError('Duplicate source ID in eligible data')
    clean=clean.sort_values(['started','id'])
    clean['label']=(clean.duration>TARGET).astype(int)
    clean['dow']=clean.started.dt.dayofweek
    angle=2*np.pi*(clean.started.dt.dayofyear-1)/365.25
    clean['sin_year']=np.sin(angle); clean['cos_year']=np.cos(angle)
    return clean

def historical(fit,test):
    avg=fit.label.mean()
    counts=fit.groupby('permit_type').label.agg(['sum','count'])
    rates=(counts['sum']+50*avg)/(counts['count']+50)
    return test.permit_type.map(rates).fillna(avg).to_numpy()

def model(fit,test):
    cols=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),CATS)],remainder='passthrough')
    clf=HistGradientBoostingClassifier(max_iter=140,max_leaf_nodes=15,l2_regularization=2,learning_rate=.06,
                                      min_samples_leaf=80,early_stopping=False,random_state=421)
    pipeline=make_pipeline(cols,clf)
    pipeline.fit(fit[CATS+NUM],fit.label)
    return pipeline.predict_proba(test[CATS+NUM])[:,1]

def replay(df,pred,n):
    work=df[['started','label']].copy()
    work['score']=np.asarray(pred)
    work['week']=work.started.dt.to_period('W-SUN').dt.start_time
    out=[]
    for day,group in work.groupby('week',sort=True):
        order=group.sort_values('score',ascending=False,kind='stable').head(n)
        out.append({'date':str(day.date()),'total':len(group),'late':int(group.label.sum()),
                    'selected':len(order),'captured':int(order.label.sum())})
    return out

def aggregate(rows):
    s={k:sum(r[k] for r in rows) for k in ('total','late','selected','captured')}
    return {**s,'precision':s['captured']/max(1,s['selected']),'recall':s['captured']/max(1,s['late'])}

def paired_interval(model_rows,baseline_rows):
    d=np.array([x['captured']-y['captured'] for x,y in zip(model_rows,baseline_rows)],dtype=float)
    if len(d)<8: return None
    rng=np.random.default_rng(421)
    idx=(rng.integers(0,len(d),size=(2500,(len(d)+2)//3,1))+np.arange(3))%len(d)
    boots=d[idx.reshape(len(idx),-1)[:,:len(d)]].mean(axis=1)
    return {'mean_delta_per_week':float(d.mean()),'block_length_weeks':3,'repetitions':2500,
            'interval_95':np.quantile(boots,[.025,.975]).tolist()}

def eval_scores(df,p):
    return {'average_precision':float(average_precision_score(df.label,p)),
            'brier':float(brier_score_loss(df.label,p)),'roc_auc':float(roc_auc_score(df.label,p))}

def evaluate(d, raw_count, source):
    first,pivot=map(pd.Timestamp,CUTS)
    train=d[(d.started<first-pd.Timedelta(days=DAYS))&(d.issued<first)]
    val=d[(d.started>=first)&(d.started<pivot-pd.Timedelta(days=DAYS))&(d.issued<pivot)]
    re_train=d[(d.started<pivot-pd.Timedelta(days=DAYS))&(d.issued<pivot)]
    test=d[(d.started>=pivot)&(d.started<pd.Timestamp(HOLDOUT_STOP))]
    if min(len(train),len(val),len(test))<500 or any(p.label.nunique()<2 for p in (train,val,test)):
        raise ValueError('Insufficient matured split or late cases')
    bv,mv=historical(train,val),model(train,val)
    vat={k:aggregate(replay(val,p,20)) for k,p in {'type_rate':bv,'gradient_boosting':mv}.items()}
    chosen='gradient_boosting' if vat['gradient_boosting']['captured']>vat['type_rate']['captured'] else 'type_rate'
    estimates={'fifo':np.zeros(len(test)),'type_rate':historical(re_train,test),'gradient_boosting':model(re_train,test)}
    res={}
    for n in BUDGETS:
        rows={name:replay(test,scores,n) for name,scores in estimates.items()}
        res[n]={'weeks':rows,'summary':{k:aggregate(v) for k,v in rows.items()},'paired_capture_gain_interval':paired_interval(rows['gradient_boosting'],rows['type_rate'])}
    return {'source':SOURCE,'source_partitions':source,'raw_count':raw_count,'eligible_count':len(d),
            'model':'histogram gradient boosting','target_days':TARGET,'cohort_issue_by_days':DAYS,
            'train_rows':len(train),'val_rows':len(val),'refit_rows':len(re_train),'test_rows':len(test),
            'test_late':int(test.label.sum()),'selection_pinned':chosen,'val_at_20':vat,
            'test_metrics':{k:eval_scores(test,v) for k,v in estimates.items() if k!='fifo'},'results':res}

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--cache',type=Path,default=Path('cache'))
    a.add_argument('--refresh',action='store_true')
    a.add_argument('--output',type=Path,default=Path('docs'))
    args=a.parse_args()
    items=chunks(args.cache,args.refresh)
    rows=[r for p,_ in items for r in p]
    r=evaluate(prep(rows),len(rows),[v for _,v in items])
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'replay.js').write_text('window.REPLAY='+json.dumps(r,separators=(',',':'))+';\n')
    small={**r,'results':{k:{**v['summary'],'paired_capture_gain_interval':v['paired_capture_gain_interval']} for k,v in r['results'].items()}}
    (args.output/'results.json').write_text(json.dumps(small,indent=2)+'\n')
    print(json.dumps({k:v for k,v in small.items() if k!='source_partitions'},indent=2))
if __name__=='__main__':
    main()
