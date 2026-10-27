"""Comparable toy/CSV tabular Gaussian VAE vs GMM-prior VAE (no LLM).
Usage: python vae_gaussian_vs_gmm.py [--csv path.csv] [--epochs 12] [--output out]
"""
import argparse, copy, json, os, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def toy_data(n=2400, seed=42):
    rng=np.random.default_rng(seed)
    group=rng.choice(5,size=n,p=[.35,.25,.20,.12,.08])
    asin=[f'item_{g}_{rng.integers(0,[40,30,30,20,20][g]):03d}' for g in group]
    rating=np.clip(np.rint(rng.normal(np.array([4.5,3.9,3.2,4.1,2.7])[group],.85)),1,5).astype(int)
    helpful=rng.poisson(np.array([1,2,5,3,7])[group])
    verified=rng.choice(['True','False'],size=n,p=[.8,.2])
    return pd.DataFrame({'asin':asin,'rating':rating.astype(str),'verified_purchase':verified,'helpful_vote':helpful})


def prepare(df, cat_cols, num_cols, seed=42, max_categories=400):
    selected=df[cat_cols+num_cols].copy()
    for c in cat_cols: selected[c]=selected[c].fillna('__MISSING__').astype(str)
    for c in num_cols: selected[c]=pd.to_numeric(selected[c],errors='coerce')
    train,hold=train_test_split(selected,test_size=.2,random_state=seed)
    train=train.reset_index(drop=True); hold=hold.reset_index(drop=True)
    vocab={}; cats_train=[]; cats_hold=[]; x_train=[]; x_hold=[]
    for c in cat_cols:
        # Categories are selected from TRAIN only. Holdout unseen IDs become __OTHER__.
        counts=train[c].value_counts()
        if len(counts)>max_categories:
            keep=set(counts.head(max_categories-1).index)
            train[c]=train[c].where(train[c].isin(keep),'__OTHER__')
            hold[c]=hold[c].where(hold[c].isin(keep),'__OTHER__')
        unique=sorted(train[c].unique().tolist()); mapping={v:i for i,v in enumerate(unique)}
        vocab[c]=unique
        a=train[c].map(mapping).to_numpy(np.int64)
        b=hold[c].map(mapping).fillna(-1).to_numpy(np.int64)
        cats_train.append(a); cats_hold.append(b)
        x_train.append(np.eye(len(unique),dtype=np.float32)[a]); x_hold.append(np.eye(len(unique),dtype=np.float32)[np.maximum(b,0)])
    num_stats={}; scales={}; ntrain=[]; nhold=[]
    for c in num_cols:
        tr=train[c].to_numpy(float); ho=hold[c].to_numpy(float)
        med=float(np.nanmedian(tr)) if np.isfinite(tr).any() else 0.
        tr=np.nan_to_num(tr,nan=med); ho=np.nan_to_num(ho,nan=med)
        # log transform for nonnegative count-like inputs
        log=bool(np.nanmin(tr)>=0 and ('vote' in c.lower() or 'count' in c.lower()))
        if log: tr=np.log1p(tr); ho=np.log1p(np.maximum(0,ho))
        scaler=StandardScaler().fit(tr.reshape(-1,1))
        ntrain.append(scaler.transform(tr.reshape(-1,1)).astype('float32'))
        nhold.append(scaler.transform(ho.reshape(-1,1)).astype('float32'))
        scales[c]=scaler; num_stats[c]={'log1p':log,'min':float(np.nanmin(train[c])),'max':float(np.nanmax(train[c]))}
    def catarr(a):return np.column_stack(a).astype('int64') if a else np.empty((len(train),0),dtype='int64')
    ctr=np.column_stack(cats_train).astype('int64') if cats_train else np.empty((len(train),0),dtype='int64')
    cho=np.column_stack(cats_hold).astype('int64') if cats_hold else np.empty((len(hold),0),dtype='int64')
    ntr=np.column_stack(ntrain).astype('float32') if ntrain else np.zeros((len(train),0),dtype='float32')
    nho=np.column_stack(nhold).astype('float32') if nhold else np.zeros((len(hold),0),dtype='float32')
    xtr=np.column_stack(x_train+[ntr]).astype('float32') if x_train else ntr
    return train,hold,vocab,scales,num_stats,(xtr,ctr,ntr),(cho,cho,nho)


class TabVAE(nn.Module):
    def __init__(self,cat_sizes,n_num,latent=8,hidden=128):
        super().__init__();self.cat_sizes=cat_sizes;self.n_num=n_num;self.latent=latent
        input_dim=sum(cat_sizes)+n_num
        self.encoder=nn.Sequential(nn.Linear(input_dim,hidden),nn.ReLU(),nn.Linear(hidden,hidden),nn.ReLU())
        self.mu=nn.Linear(hidden,latent);self.logvar=nn.Linear(hidden,latent)
        self.decoder=nn.Sequential(nn.Linear(latent,hidden),nn.ReLU(),nn.Linear(hidden,hidden),nn.ReLU())
        self.heads=nn.ModuleList([nn.Linear(hidden,k) for k in cat_sizes]);self.num_head=nn.Linear(hidden,n_num) if n_num else None

    def encode(self,x):
        h=self.encoder(x);return self.mu(h),self.logvar(h).clamp(-8,6)
    def decode(self,z):
        h=self.decoder(z);return [head(h) for head in self.heads],self.num_head(h) if self.num_head else None
    def forward(self,x):
        mu,lv=self.encode(x);z=mu+torch.randn_like(mu)*torch.exp(.5*lv)
        return z,mu,lv,*self.decode(z)

class GMMPrior(nn.Module):
    def __init__(self,weights,means,variances,learnable=False):
        super().__init__();self.logits=nn.Parameter(torch.log(torch.tensor(weights,dtype=torch.float32)),requires_grad=learnable)
        self.means=nn.Parameter(torch.tensor(means,dtype=torch.float32),requires_grad=learnable)
        self.logvars=nn.Parameter(torch.log(torch.tensor(variances,dtype=torch.float32).clamp_min(.05)),requires_grad=learnable)
    def log_prob(self,z):
        # [batch, components, latent]
        lv=self.logvars.clamp(-7,7)
        log_components=-.5*((z[:,None,:]-self.means[None,:,:]).square()/lv.exp()[None,:,:]+lv[None,:,:]+np.log(2*np.pi)).sum(-1)
        return torch.logsumexp(log_components+F.log_softmax(self.logits,dim=0),dim=1)
    def sample(self,n):
        comp=torch.distributions.Categorical(logits=self.logits).sample((n,))
        return self.means[comp]+torch.randn(n,self.means.shape[1],device=self.means.device)*torch.exp(.5*self.logvars[comp].clamp(-7,7))


def loss_fn(model,prior,batch,beta=0.15):
    x,cat,num=[v.to(next(model.parameters()).device) for v in batch]
    z,mu,lv,cat_logits,num_pred=model(x)
    recon=sum(F.cross_entropy(logit,cat[:,i]) for i,logit in enumerate(cat_logits))
    if num_pred is not None: recon=recon+F.mse_loss(num_pred,num)
    if prior is None:
        kl=-.5*(1+lv-mu.square()-lv.exp()).sum(-1).mean()
    else:
        logq=-.5*(((z-mu).square()/lv.exp())+lv+np.log(2*np.pi)).sum(-1)
        kl=(logq-prior.log_prob(z)).mean() # MC KL estimate can fluctuate batch-to-batch
    return recon+beta*kl,recon.detach(),kl.detach()


def train_model(model, prior, loader, epochs, lr, beta, name):
    params=list(model.parameters())+(list(prior.parameters()) if prior is not None else [])
    optim=torch.optim.Adam([p for p in params if p.requires_grad],lr=lr)
    hist=[]
    for ep in range(epochs):
        model.train(); totals=[]
        for batch in loader:
            optim.zero_grad();loss,recon,kl=loss_fn(model,prior,batch,beta)
            loss.backward();nn.utils.clip_grad_norm_(params,5.0);optim.step()
            totals.append([float(loss.detach()),float(recon),float(kl)])
        vals=np.mean(totals,axis=0)
        hist.append({'model':name,'epoch':ep+1,'loss':vals[0],'recon':vals[1],'kl':vals[2]})
        if ep==0 or (ep+1)%5==0 or ep+1==epochs: print(f'{name} epoch {ep+1}/{epochs}: loss={vals[0]:.3f}, recon={vals[1]:.3f}, KL~={vals[2]:.3f}')
    return hist


def synthesize(model,prior,n,cat_cols,num_cols,vocab,scales,num_stats,seed=42):
    torch.manual_seed(seed);model.eval();device=next(model.parameters()).device
    with torch.no_grad():
        z= torch.randn(n,model.latent,device=device) if prior is None else prior.sample(n)
        logits,num=model.decode(z)
        cats=[torch.distributions.Categorical(logits=l).sample().cpu().numpy() for l in logits]
        values=num.cpu().numpy() if num is not None else np.empty((n,0))
    result={}
    for i,c in enumerate(cat_cols): result[c]=np.array(vocab[c],dtype=object)[cats[i]]
    for i,c in enumerate(num_cols):
        raw=scales[c].inverse_transform(values[:,[i]]).ravel()
        if num_stats[c]['log1p']:raw=np.expm1(np.clip(raw,-15,15))
        result[c]=np.clip(raw,num_stats[c]['min'],num_stats[c]['max'])
        if num_stats[c]['log1p']:result[c]=np.rint(result[c]).astype(int)
    return pd.DataFrame(result)


def total_variation(a,b):
    pa=a.value_counts(normalize=True);pb=b.value_counts(normalize=True)
    idx=pa.index.union(pb.index)
    return .5*(pa.reindex(idx,fill_value=0)-pb.reindex(idx,fill_value=0)).abs().sum()


def evaluate(real,synth,cat_cols,num_cols):
    scores={}
    for c in cat_cols:
        # Holdout unseen/rare category IDs mapped to OTHER under train-only vocabulary
        scores[c+'_TV']=float(total_variation(real[c].astype(str),synth[c].astype(str)))
    if len(cat_cols)>=2:
        ca,cb=cat_cols[:2]
        scores[f'{ca}_{cb}_joint_TV']=float(total_variation(real[ca].astype(str)+'|'+real[cb].astype(str),synth[ca].astype(str)+'|'+synth[cb].astype(str)))
    for c in num_cols: scores[c+'_mean_error']=float(abs(real[c].mean()-synth[c].mean()))
    return scores


def run(args):
    seed_all(args.seed)
    if args.csv:
        data=pd.read_csv(args.csv)
        cat_cols=[s.strip() for s in args.cats.split(',') if s.strip()]
        num_cols=[s.strip() for s in args.nums.split(',') if s.strip()]
        missing=[c for c in cat_cols+num_cols if c not in data.columns]
        if missing:raise ValueError(f'CSV에 없는 컬럼: {missing}. 존재: {list(data.columns)}')
        if not cat_cols: raise ValueError('범주형 컬럼을 --cats 에 하나 이상 지정하세요')
        if not num_cols: print('숫자형 변수 없이 진행합니다.')
        data=data.sample(n=min(len(data),args.max_rows),random_state=args.seed).reset_index(drop=True)
    else:
        data=toy_data(seed=args.seed);cat_cols=['asin','rating','verified_purchase'];num_cols=['helpful_vote']
        print('CSV를 지정하지 않아 모형 검증용 인공 데이터 사용 (연구 결과 아님).')
    if len(data)<100: raise ValueError('최소 100행 이상 데이터를 추천합니다.')
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    train,hold,vocab,scales,stats,tr,ho=prepare(data,cat_cols,num_cols,args.seed,args.max_categories)
    x,ct,nt=tr
    loader=DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(ct),torch.from_numpy(nt)),batch_size=args.batch,shuffle=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=TabVAE([len(vocab[c]) for c in cat_cols],len(num_cols),latent=args.latent).to(device)
    print('device:',device,'Train:',len(train),'Holdout:',len(hold),'input_dimension:',x.shape[1])
    print('Category sizes:',{c:len(vocab[c]) for c in cat_cols})
    # shared Gaussian warmup, then two equal-length training branches
    history=train_model(model,None,loader,args.warmup,args.lr,args.beta,'shared_Gaussian_warmup')
    gaussian=copy.deepcopy(model);gmm_vae=copy.deepcopy(model)
    with torch.no_grad():
        model.eval();means=[]
        for (bx,_,__) in DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(ct),torch.from_numpy(nt)),batch_size=512):
            mu,_=model.encode(bx.to(device));means.append(mu.cpu().numpy())
        encoded=np.concatenate(means)
    # PCA of encoder latent means for diagnostics and initialization (retain latent dimension)
    pca=PCA(n_components=args.latent,random_state=args.seed)
    pca_lat=pca.fit_transform(encoded)
    # fit GMM directly in decoder-aligned latent coordinates; PCA solely for diagnostics
    candidates=[k for k in [1,2,3,5,8] if k<=len(encoded)//20]
    selection=[]; fits={}
    for k in candidates:
        gm=GaussianMixture(n_components=k,covariance_type='diag',reg_covar=0.2,random_state=args.seed,n_init=2,max_iter=150).fit(encoded)
        fits[k]=gm;selection.append({'components':k,'BIC':gm.bic(encoded),'AIC':gm.aic(encoded)})
    pd.DataFrame(selection).to_csv(out/'gmm_selection.csv',index=False)
    best=min(selection,key=lambda r:r['BIC'])['components'];gm=fits[best]
    prior=GMMPrior(gm.weights_,gm.means_,np.maximum(gm.covariances_,0.5),learnable=args.learn_gmm).to(device)
    print('GMM selected by BIC:',best,'(fitted to warmup encoder means; no LLM)')
    history+=train_model(gaussian,None,loader,args.epochs,args.lr,args.beta,'M1_Gaussian')
    history+=train_model(gmm_vae,prior,loader,args.epochs,args.lr,args.beta,'M2_GMM')
    pd.DataFrame(history).to_csv(out/'training_history.csv',index=False)
    s1=synthesize(gaussian,None,len(hold),cat_cols,num_cols,vocab,scales,stats,args.seed+1)
    s2=synthesize(gmm_vae,prior,len(hold),cat_cols,num_cols,vocab,scales,stats,args.seed+2)
    s1.to_csv(out/'synthetic_M1_gaussian.csv',index=False);s2.to_csv(out/'synthetic_M2_gmm.csv',index=False)
    score=pd.DataFrame([{'model':'M1_Gaussian',**evaluate(hold,s1,cat_cols,num_cols)}, {'model':'M2_GMM',**evaluate(hold,s2,cat_cols,num_cols)}])
    score.to_csv(out/'comparison.csv',index=False)
    torch.save({'model_state':gaussian.cpu().state_dict(),'cat_sizes':[len(vocab[c]) for c in cat_cols],'latent':args.latent},out/'model_M1.pt')
    torch.save({'model_state':gmm_vae.cpu().state_dict(),'prior_state':prior.cpu().state_dict(),'cat_sizes':[len(vocab[c]) for c in cat_cols],'latent':args.latent},out/'model_M2.pt')
    np.savez(out/'prior_M2.npz',weights=prior.logits.detach().softmax(-1).numpy(),means=prior.means.detach().numpy(),variances=prior.logvars.detach().exp().numpy(),pca_explained_variance_ratio=pca.explained_variance_ratio_)
    (out/'config.json').write_text(json.dumps({'seed':args.seed,'cat_cols':cat_cols,'num_cols':num_cols,'latent':args.latent,'warmup':args.warmup,'extra_epochs_each':args.epochs,'beta':args.beta,'gmm_components':int(best),'gmm_trainable':bool(args.learn_gmm),'note':'Prototype. No LLM; GMM fitted to warmup encoder means, not independent LLM embeddings.'},ensure_ascii=False,indent=2),encoding='utf-8')
    print('\nComparison (lower is better for error metrics):\n',score.to_string(index=False));print('Saved to',out)
    return score

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--csv',default=None,help='Optional CSV; default synthetic toy dataset')
    p.add_argument('--cats',default='asin,rating,verified_purchase',help='Comma separated categorical columns')
    p.add_argument('--nums',default='helpful_vote',help='Comma separated numeric columns')
    p.add_argument('--output',default='vae_comparison_outputs')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--warmup',type=int,default=5)
    p.add_argument('--epochs',type=int,default=8)
    p.add_argument('--latent',type=int,default=8)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--beta',type=float,default=.15)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--max-rows',type=int,default=20000)
    p.add_argument('--max-categories',type=int,default=400,help='Maximum categorical vocabulary size per column, train-derived; remainder mapped to __OTHER__')
    p.add_argument('--learn-gmm',action='store_true',help='Train prior mixture parameters jointly after GMM initialization')
    run(p.parse_args())
