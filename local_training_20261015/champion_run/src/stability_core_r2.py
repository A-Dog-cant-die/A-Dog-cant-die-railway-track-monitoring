"""v12 train-only stability interventions; no data reads or fitting on import."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from fast_pair_solver import solve_pair_differences, DEFAULT_OPTIONS, PairLinearEstimator

def date_weights(y, dates):
    dates=np.asarray(dates); pos=y==1; neg=y==0
    up,cp=np.unique(dates[pos],return_counts=True); un,cn=np.unique(dates[neg],return_counts=True)
    assert not set(up)&set(un)
    a=dict(zip(up,cp));b=dict(zip(un,cn));P=int(pos.sum()*neg.sum())
    q=P/(len(up)*len(un)*np.array([a[d] for d in dates[pos]],dtype=float)[:,None]*np.array([b[d] for d in dates[neg]],dtype=float)[None,:])
    assert np.isclose(q.sum(),P,atol=1e-10,rtol=0)
    return q.ravel(),2/(1/len(up)+1/len(un))

def assemble(df, mats, branch):
    ix=df.matrix_row_index.to_numpy(int);raw=mats['RAW'][ix].astype(float)
    x=raw if branch=='RAW' else np.c_[raw,mats['PCA_COMPONENT'][ix].astype(float)]
    assert np.isfinite(x).all();return x

def transform(b,x):
    a=np.asarray(x,float)[:,b['keep']]
    if b.get('asinh_scale') is not None:a=np.arcsinh(a/b['asinh_scale'])
    z=(a-b['mean'])/b['scale']
    if b.get('clip_z'):z=np.clip(z,-b['clip_z'],b['clip_z'])
    if b.get('post')=='support_asinh' and b['post_alpha']>0:z=np.arcsinh(b['post_alpha']*z)/b['post_alpha']
    if b.get('post')=='softclip8':z=8*np.tanh(z/8)
    if b.get('components') is not None:z=z@b['components'].T
    return z

def predict(b,x):
    if 'members' in b:
        return np.mean([predict(k,x)/s for k,s in zip(b['members'],b['score_scales'])],axis=0)
    return b['estimator'].decision_function(transform(b,x))

def group_loss_gradient(w,dif,g,ng,tau,l2):
    margin=dif@w;counts=np.bincount(g,minlength=ng)
    losses=np.bincount(g,weights=np.logaddexp(0.,-margin),minlength=ng)/counts
    logits=losses/tau; weights=np.exp(logits-logsumexp(logits))
    v=tau*(logsumexp(logits)-np.log(ng))+.5*l2*(w@w)
    grad=-(dif.T@(weights[g]/counts[g]*expit(-margin)))+l2*w
    return float(v),grad,losses,weights

def dro_fit(dif,dates,y,C,ratio,tau):
    names=np.array([str(a)+'|'+str(b) for a in np.asarray(dates)[y==1] for b in np.asarray(dates)[y==0]])
    _,g=np.unique(names,return_inverse=True);ng=int(g.max()+1);d=dif.shape[1]
    l1=ratio/(C*3822);l2=(1-ratio)/(C*3822)
    def fun(uv):
        v,gr,_,_=group_loss_gradient(uv[:d]-uv[d:],dif,g,ng,tau,l2)
        return v+l1*uv.sum(),np.r_[gr+l1,-gr+l1]
    r=minimize(fun,np.zeros(2*d),jac=True,method='L-BFGS-B',bounds=[(0,None)]*(2*d),options=DEFAULT_OPTIONS)
    w=r.x[:d]-r.x[d:];v,gr,losses,weights=group_loss_gradient(w,dif,g,ng,tau,l2)
    residual=np.where(w!=0,np.abs(gr+l1*np.sign(w)),np.maximum(np.abs(gr)-l1,0))
    diag={'numerically_eligible':bool(r.success and residual.max()<=1e-4),'kkt_max':float(residual.max()),
          'optimizer_success':bool(r.success),'optimizer_message':str(r.message),'n_iter':int(r.nit),
          'group_count':ng,'group_loss_min':float(losses.min()),'group_loss_max':float(losses.max()),
          'final_group_weight_min':float(weights.min()),'final_group_weight_max':float(weights.max()),
          'objective_value':float(v+l1*np.abs(w).sum()),'lambda1':l1,'lambda2':l2}
    return PairLinearEstimator(w[None,:],np.array([r.nit])),diag

def train_single(x,y,dates,unlabeled,spec,hook,full_support):
    x=np.asarray(x,float);y=np.asarray(y,int);dates=np.asarray(dates)
    assert set(y)=={0,1} and np.isfinite(x).all()
    scope=spec.get('scaler_scope','members');fitx=x if scope=='members' else np.asarray(unlabeled,float)
    assert np.isfinite(fitx).all()
    keep=fitx.std(0)>1e-6*np.maximum(1,np.abs(fitx.mean(0)));assert keep.any()
    hook('TrainingNumericalPreprocessor',len(fitx))
    b={'keep':keep,'asinh_scale':None,'clip_z':spec.get('clip_z'),'components':None,'spec':spec}
    a=fitx[:,keep]
    if spec.get('asinh'):
        b['asinh_scale']=np.maximum(np.median(np.abs(a),axis=0),1e-6*np.maximum(1,np.abs(a.mean(0))))
        a=np.arcsinh(a/b['asinh_scale'])
    b['mean']=a.mean(0);b['scale']=a.std(0);assert (b['scale']>0).all()
    b['post']=spec.get('post');b['post_alpha']=max(0.,1-len(np.unique(dates))/32.)
    z=transform(b,x)
    if spec.get('pca_variance'):
        hook('TrainingPCA',len(fitx));za=transform(b,fitx);_,s,v=np.linalg.svd(za,full_matrices=False)
        k=int(np.searchsorted(np.cumsum(s*s)/(s*s).sum(),spec['pca_variance'])+1)
        b['components']=v[:k];z=transform(b,x)
    details={'original_dimensions':x.shape[1],'retained_dimensions':int(keep.sum()),'model_dimensions':z.shape[1],
             'preprocessor_records':len(fitx),'additional_unlabeled_records':len(fitx)-len(x),
             'training_max_abs_z':float(np.abs(z).max()),'scaler_scope':scope}
    if spec.get('model')=='lda':
        hook('ShrinkageLDA',len(x));e=LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto').fit(z,y)
        b['estimator']=e;details['numerically_eligible']=bool(np.isfinite(e.coef_).all());return b,details
    q,support=date_weights(y,dates)
    C=spec.get('C',.00225)*(len(np.unique(dates))/32.)**spec.get('support_power',0)
    if spec.get('date_centroids'):
        ud=np.unique(dates);zz=np.array([z[dates==d].mean(0) for d in ud]);yy=np.array([y[dates==d][0] for d in ud])
        for d in ud:assert len(np.unique(y[dates==d]))==1
        z=zz;y=yy;dates=ud;q=np.ones(int((y==1).sum()*(y==0).sum()))
    blend=spec.get('date_blend',1.);q=blend*q+(1-blend)*np.ones(len(q))
    if spec.get('date_multiplier'):
        v=spec['date_multiplier'];weights=np.array([v[str(d)] for d in dates])
        q=q*(weights[y==1,None]*weights[None,y==0]).ravel();q=q/q.mean()
    dif=(z[y==1,None,:]-z[None,y==0,:]).reshape(-1,z.shape[1])
    assert len(dif)==len(q)
    hook('GroupPairLogistic' if spec.get('dro_tau') else 'PairLogisticSplitLBFGSB',2*len(dif))
    if spec.get('dro_tau'):
        e,numerical=dro_fit(dif,dates,y,C,spec.get('l1_ratio',.1),spec['dro_tau'])
    else:
        e,numerical=solve_pair_differences(dif,q,C*3822/(2*len(dif)),spec.get('l1_ratio',.1),DEFAULT_OPTIONS)
    b['estimator']=e
    details.update(numerical);details.update(base_C=C,support_harmonic_dates=float(support),record_pair_count=len(dif))
    return b,details


def train(x,y,dates,unlabeled,spec,hook,full_support):
    if not spec.get('ensemble_weights'):
        return train_single(x,y,dates,unlabeled,spec,hook,full_support)
    members=[];scales=[];details=[]
    for index,weights in enumerate(spec['ensemble_weights']):
        child={k:v for k,v in spec.items() if k!='ensemble_weights'}
        child['date_multiplier']=weights
        b,d=train_single(x,y,dates,unlabeled,child,hook,full_support)
        score=predict(b,x);scale=float(np.std(score))
        if scale<1e-12:scale=1.
        members.append(b);scales.append(scale);details.append(d)
    bundle={'members':members,'score_scales':scales,'spec':spec}
    return bundle,{'numerically_eligible':all(d['numerically_eligible'] for d in details),
       'ensemble_members':len(members),'ensemble_score_scales':scales,'member_fit_details':details,
       'ensemble_normalization':'training-member decision-score standard deviation only',
       'original_dimensions':x.shape[1],'retained_dimensions':members[0]['keep'].sum().item()}
