"""A small action-conditioned model with competing calibration explanations.

Each hypothesis predicts how the requested hand position maps to a measured
position. The correction state stores a probability for each explanation
and a Gaussian posterior over its active coefficients. The planner chooses
an interaction by integrating over possible measurements from this mixture.
At execution time only the chosen observation updates the shared memory.
"""
from __future__ import annotations
from typing import NamedTuple
from functools import lru_cache
import numpy as np

HYPOTHESES=("nominal","base","reach","wrist","combined")
# Std deviations of the response coefficient groups in millimeters.
SCALES=np.array([[0.,0.,0.],[9.,0.,0.],[0.,9.,0.],[0.,0.,14.],[4.,5.,8.]])
ORDER=11
NOISE=.7


class Belief(NamedTuple):
    probability:np.ndarray
    mean:np.ndarray
    cov:np.ndarray

    def estimate(self):
        return np.einsum("k,ki->i",self.probability,self.mean)

    def variance(self):
        d=self.mean-self.estimate()
        return np.einsum("k,kij->ij",self.probability,self.cov+d[:,:,None]*d[:,None,:])

    def risk(self,metric):
        return float(np.einsum("ij,ji",metric,self.variance()))


class GaussianPrediction(NamedTuple):
    mean:np.ndarray
    cov:np.ndarray
    precision:np.ndarray
    normalizer:np.ndarray
    gain:np.ndarray
    posterior:np.ndarray


def prior(pooled=False):
    """Match the first two moments when comparing to a single Gaussian."""
    v=np.square(np.repeat(SCALES,2,axis=1))
    if pooled:v=v.mean(0,keepdims=True)
    return Belief(np.ones(len(v))/len(v),np.zeros_like(v),np.array([np.diag(a) for a in v]))


def predict(b,x,std=NOISE):
    """Predict the next measurement for each proposed pose, including noise."""
    if std<=0 or x.ndim!=3 or x.shape[1:]!=(2,6):raise ValueError("Invalid measurement design")
    mean=np.einsum("cij,kj->cki",x,b.mean)
    cross=np.einsum("kij,caj->ckia",b.cov,x)
    v=np.einsum("cai,ckib->ckab",x,cross)+np.eye(2)*std**2
    inv=np.linalg.inv(v)
    gain=np.einsum("ckia,ckab->ckib",cross,inv)
    after=b.cov[None]-np.einsum("ckia,ckja->ckij",gain,cross)
    after=.5*(after+after.swapaxes(-1,-2))
    w=np.log(np.maximum(b.probability,1.e-300))-.5*np.linalg.slogdet(v)[1]
    return GaussianPrediction(mean,v,inv,w,gain,after)


def conditional(b,p,y):
    """Return component weights and means per candidate and possible reading."""
    if y.ndim!=3 or y.shape[0]!=len(p.mean) or y.shape[2]!=2:raise ValueError("Unexpected observation")
    diff=y[:,:,None,:]-p.mean[:,None,:,:]
    d2=np.einsum("cnka,ckab,cnkb->cnk",diff,p.precision,diff)
    log=p.normalizer[:,None,:]-.5*d2
    w=np.exp(log-log.max(-1,keepdims=True))
    w/=w.sum(-1,keepdims=True)
    mu=b.mean[None,None]+np.einsum("ckia,cnka->cnki",p.gain,diff)
    return w,mu


def update(b,x,y,std=NOISE):
    p=predict(b,x[None],std)
    w,mu=conditional(b,p,y[None,None])
    return Belief(w[0,0],mu[0,0],p.posterior[0])


@lru_cache(maxsize=10)
def normal_rule(order):
    """Product Gauss-Hermite rule for a standard bivariate Gaussian."""
    if order<1:raise ValueError("Quadrature order must be positive")
    x,w=np.polynomial.hermite.hermgauss(order)
    z=np.stack(np.meshgrid(x,x,indexing="ij"),axis=-1)
    return np.sqrt(2.)*z.reshape(-1,2),np.outer(w,w).ravel()/np.pi


def score(b,x,metric,std=NOISE,order=ORDER):
    """Expected future squared error averaged over an independent pose sample.

    The first term is the mean covariance remaining within each model. By
    total expectation the pre-measurement weights integrate exactly. The
    second measures remaining disagreement about the physical mechanism.
    Lower predicted risk means a more useful calibration experiment.
    """
    pred=predict(b,x,std)
    base=np.einsum("k,ckij,ij->c",b.probability,pred.posterior,metric)
    if len(b.probability)==1:return base
    z,weights=normal_rule(order)
    samples=pred.mean[:,:,None,:]+np.einsum("ckij,nj->ckni",np.linalg.cholesky(pred.cov),z)
    y=samples.reshape(len(x),-1,2)
    w,mu=conditional(b,pred,y)
    center=np.einsum("cnk,cnki->cni",w,mu)
    d=mu-center[:,:,None,:]
    # Evaluate the quadratic form in two contractions to limit peak memory.
    v=np.einsum("cnki,ij->cnkj",d,metric)
    loss=np.einsum("cnk,cnkj,cnkj->cn",w,v,d)
    prob=(b.probability[:,None]*weights[None]).reshape(-1)
    return base+np.einsum("cn,n->c",loss,prob)


def disagreement(b,x):
    """Expected variation in the two coordinates of this measurement."""
    return np.einsum("cai,ij,caj->c",x,b.variance(),x)


def metric(x):
    return np.einsum("nai,naj->ij",x,x)/len(x)


def entropy_gain_approx(b,x,std=NOISE):
    """Information gain under a moment-matched predictive Gaussian."""
    aug=np.einsum("cai,ij,cbj->cab",x,b.variance(),x)/std**2
    return .5*np.linalg.slogdet(aug+np.eye(2))[1]
