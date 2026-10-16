"""v10: explicitly permitted input contract; no acc_samp, duration or calendar predictor."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from scipy.special import expit

M5=['c1_sample_count','GPS_raw_point_count','same_direction_raw_reference_p95_m','same_direction_raw_fraction_points_within50m','same_direction_raw_reference_span_fraction']
def meta5(df):
    x=df[M5].to_numpy(float,copy=True);assert (x[:,:2]>0).all();x[:,:2]=np.log(x[:,:2]);return x

def assemble(df,matrices,definitions,spec):
    sig=matrices[spec['signal']][df.matrix_row_index.to_numpy(int)].astype(np.float64)
    blocks=[list(b) for b in definitions[spec['signal']]['blocks']]
    for fid in spec.get('addons',[]):
        v=matrices[fid][df.matrix_row_index.to_numpy(int)].astype(np.float64);blocks.append(list(range(sig.shape[1],sig.shape[1]+v.shape[1])));sig=np.c_[sig,v]
    if spec['representation']=='S':return sig,blocks
    m=meta5(df)
    if spec['representation']=='M5':return m,[list(range(5))]
    return np.c_[m,sig],[list(range(5))]+[[i+5 for i in b] for b in blocks]

def base_transform(b,x):
    z=(np.asarray(x,float)[:,b['keep']]-b['mean'])/b['scale']
    return np.clip(z,-b['clip_z'],b['clip_z']) if b.get('clip_z') else z

def transform(b,x):
    z=base_transform(b,x)
    if 'kernel' in b:
        k=b['kernel'];dist=np.maximum((z*z).sum(1)[:,None]+(k['anchors']**2).sum(1)[None,:]-2*z@k['anchors'].T,0)
        u=np.exp(-k['gamma']*dist)@k['inv'];z=np.c_[z,k['scaler'].transform(u)]
    return z

def predict(b,x):return b['estimator'].decision_function(transform(b,x))

def train(x,y,blocks,spec,hook):
    x=np.asarray(x,float);y=np.asarray(y,int);assert np.isfinite(x).all() and set(y)=={0,1}
    # Relative standard deviation, not variance. Fixed numerical criterion uses training only.
    keep=x.std(0)>1e-6*np.maximum(1,np.abs(x.mean(0)));assert keep.any();orig=x.copy();x=x[:,keep]
    hook('TrainingNumericalPreprocessor',len(x));mean=x.mean(0);std=x.std(0);scale=std.copy()
    if spec['preprocess']=='block':
        global_scale=np.ones(orig.shape[1])
        for block in blocks:
            ix=np.asarray(block)[keep[block]]
            if len(ix):global_scale[ix]=max(float(np.sqrt(np.sum(orig[:,ix].var(0)))),1e-12)
        scale=global_scale[keep]
    b={'keep':keep,'mean':mean,'scale':scale,'blocks':blocks,'spec':spec,'clip_z':spec.get('clip_z')}
    z=base_transform(b,orig);details={'removed_columns':np.flatnonzero(~keep).tolist(),'original_dimensions':orig.shape[1],'retained_dimensions':x.shape[1]}
    if spec['model'] in ['kernel_rank','rbf_svc']:
        dist=np.maximum((z*z).sum(1)[:,None]+(z*z).sum(1)[None,:]-2*z@z.T,0)
        nonzero=dist[np.triu_indices(len(z),1)];nonzero=nonzero[nonzero>1e-12];assert len(nonzero)
        median=float(np.median(nonzero));gamma=spec['gamma_multiplier']/median
        if spec['model']=='kernel_rank':
            hook('TrainingRBFAnchorMap',len(z));k=np.exp(-gamma*dist);e,u=np.linalg.eigh(k);inv=(u*(1/np.sqrt(np.maximum(e,1e-8))))@u.T;kn=k@inv
            hook('TrainingKernelColumnScaler',len(z));ks=StandardScaler().fit(kn);b['kernel']={'anchors':z.copy(),'gamma':gamma,'inv':inv,'scaler':ks}
            z=np.c_[z,ks.transform(kn)]
        details.update(training_median_squared_distance=median,gamma=gamma)
    if spec['model']=='rbf_svc':
        C=spec['C']*112/len(y);hook('RBF_SVC',len(y));est=SVC(C=C,gamma=gamma,kernel='rbf',probability=False,tol=1e-6,max_iter=20000,random_state=20261015).fit(z,y)
        details.update(effective_C=C,n_iter=int(est.n_iter_.max()),support_vectors=len(est.support_),numerically_eligible=bool(est.fit_status_==0),fit_status=int(est.fit_status_))
    else:
        dif=(z[y==1,None,:]-z[None,y==0,:]).reshape(-1,z.shape[1]);xx=np.r_[dif,-dif];yy=np.r_[np.ones(len(dif)),np.zeros(len(dif))].astype(int)
        C=spec['C']*3822/len(xx);ratio=spec.get('l1_ratio',.25);hook('PairwiseLogistic',len(xx))
        est=LogisticRegression(C=C,l1_ratio=ratio,fit_intercept=False,solver='saga',tol=1e-7,max_iter=20000,random_state=20261014).fit(xx,yy)
        w=est.coef_.ravel();l1=ratio/(C*len(xx));g=-(dif*expit(-dif@w)[:,None]).mean(0)+(1-ratio)/(C*len(xx))*w
        residual=np.where(w!=0,np.abs(g+l1*np.sign(w)),np.maximum(np.abs(g)-l1,0))
        details.update(effective_C=C,derived_pair_rows=len(xx),n_iter=int(est.n_iter_[0]),kkt_max=float(residual.max()),active_coefficients=int(np.count_nonzero(w)),numerically_eligible=bool(residual.max()<=1e-4))
    b['estimator']=est;details['final_dimensions']=z.shape[1]
    return b,details
