"""Independent normalization, joint integration, and update-order checks."""
import numpy as np
import pytest
from scipy.integrate import quad,dblquad
from scipy.special import logsumexp
from scipy.stats import norm
import joint_evidence as evidence
import joint_prefix as prefix


def windows(n=3,s=12,k=4):
    rng=np.random.default_rng(991)
    u=np.cumsum(rng.normal(0.,.025,(n,s+1,7)),axis=1)
    q=1.+np.cumsum(rng.normal(0.,.02,(n,k+1,7)),axis=1)
    y=u+rng.normal(0.,.003,u.shape);z=q+rng.normal(0.,.003,q.shape)
    return u,y,q,z


def independent_prediction(command,initial,b,g):
    rho=np.exp(-1/(1.5*(1+g)));error=initial-command[0];out=[]
    for t in range(1,len(command)):
        error=rho*error+(1-rho)*(b-1.5*g*(command[t]-command[t-1]))
        out.append(command[t]+error)
    return np.array(out)


def numerical_evidence(windows,noise,return_mean=False):
    """Integrate each joint's two-window likelihood, then the shared family."""
    likelihood=np.empty((7,3))
    for j in range(7):
        def density(b,g):
            return np.exp(sum(norm.logpdf(y[1:,j],loc=independent_prediction(q[:,j],y[0,j],b,g),scale=noise).sum()
                              for q,y in windows))
        likelihood[j,0]=quad(lambda b:density(b,0.),-.012,.012,epsrel=1.e-10)[0]/.024
        likelihood[j,1]=quad(lambda g:density(0.,g),-.4,.6,epsrel=1.e-10)[0]
        likelihood[j,2]=dblquad(lambda b,g:density(b,g),-.4,.6,lambda _: -.012,lambda _: .012,epsrel=1.e-10)[0]/.024
        if j==3 and return_mean:
            bm=[quad(lambda b:b*density(b,0.),-.012,.012,epsrel=1.e-10)[0]/.024,0.,
                dblquad(lambda b,g:b*density(b,g),-.4,.6,lambda _: -.012,lambda _: .012,epsrel=1.e-10)[0]/.024]
            gm=[0.,quad(lambda g:g*density(0.,g),-.4,.6,epsrel=1.e-10)[0],
                dblquad(lambda b,g:g*density(b,g),-.4,.6,lambda _: -.012,lambda _: .012,epsrel=1.e-10)[0]/.024]
    log_family=np.log([.25,.25,.5])+np.log(likelihood).sum(0)
    log=logsumexp(log_family)
    if return_mean:
        posterior=np.exp(log_family-log)
        return log,np.array([np.sum(posterior*np.asarray(bm)/likelihood[3]),
                             np.sum(posterior*np.asarray(gm)/likelihood[3])])
    return log


def test_joint_conditional_evidence_matches_independent_numerical_integrals():
    u,y,q,z=windows(1,2,3)
    memory=evidence.prepare_support(u,y,noise=.02)
    theta,logp=evidence.condition(memory,q,z,np.array([[0]]))
    support=numerical_evidence([(u[0],y[0])],.02)
    joint,mean=numerical_evidence([(u[0],y[0]),(q[0],z[0])],.02,return_mean=True)
    assert memory.log_evidence[0]==pytest.approx(support,abs=1.e-9)
    assert logp[0,0]==pytest.approx(joint-support,abs=1.e-9)
    assert theta.shape==(1,1,2,7)
    np.testing.assert_allclose(theta[0,0,:,3],mean,atol=1.e-10,rtol=0.)


@pytest.mark.parametrize('noise',[.001,.002])
def test_single_window_cache_reproduces_unconditioned_prefix_evidence(noise):
    u,y,_,_=windows()
    memory=evidence.prepare_support(u,y,noise=noise,altered=False)
    _,expected=prefix.infer(u,y,noise=noise,nodes=evidence.NODES,return_log=True)
    np.testing.assert_allclose(memory.log_evidence,expected,atol=1.e-9,rtol=0.)


@pytest.mark.parametrize('k',[1,4,12])
def test_altered_conditioning_obeys_total_probability(k):
    _,_,q,z=windows(2,k=k)
    altered,la=evidence.novel(q,z,noise=.003,altered=True)
    full,lf=evidence.novel(q,z,noise=.003,altered=False)
    nominal=prefix.candidate_log_likelihood(q,z,np.zeros((2,1,2,7)),noise=.003)[:,0]
    np.testing.assert_allclose(lf,np.logaddexp(np.log(.12)+nominal,np.log(.88)+la),atol=1.e-9,rtol=0.)
    np.testing.assert_allclose(full,altered*np.exp(np.log(.88)+la-lf)[:,None,None],atol=1.e-11,rtol=0.)


def test_joint_update_commutes_with_independent_initial_states_and_distinct_noise():
    u,y,q,z=windows(3,12,2)
    left,ll=evidence.infer(u,y,q,z,noise=.002,query_noise=.001)
    right,lr=evidence.infer(q,z,u,y,noise=.001,query_noise=.002)
    su=evidence.prepare_support(u,y,noise=.002).log_evidence
    sq=evidence.prepare_support(q,z,noise=.001).log_evidence
    np.testing.assert_allclose(left,right,atol=1.e-12,rtol=0.)
    np.testing.assert_allclose(ll+su,lr+sq,atol=1.e-10,rtol=0.)
    np.testing.assert_allclose(ll-sq,lr-su,atol=1.e-10,rtol=0.)


def test_candidate_indexing_and_repetition_preserve_results():
    u,y,q,z=windows(4)
    memory=evidence.prepare_support(u,y)
    ids=np.array([[3,0],[2,2],[1,3],[0,1]])
    theta,lp=evidence.condition(memory,q,z,ids)
    for i in range(4):
        for j in range(2):
            expected,log=evidence.infer(u[ids[i,j]:ids[i,j]+1],y[ids[i,j]:ids[i,j]+1],q[i:i+1],z[i:i+1])
            np.testing.assert_allclose(theta[i,j],expected[0],atol=1.e-12,rtol=0.)
            assert lp[i,j]==pytest.approx(log[0],abs=1.e-10)


def test_support_cache_has_no_writable_arrays():
    u,y,_,_=windows(1)
    memory=evidence.prepare_support(u,y)
    assert memory.nbytes>0 and memory.a.shape==(1,7,evidence.NODES+1)
    with pytest.raises(ValueError):memory.a[0,0,0]=0.


def test_query_gaussian_density_upper_bound():
    u,y,q,z=windows(2)
    _,logp=evidence.infer(u,y,q,z,noise=.002)
    maximum=-7*(q.shape[1]-1)*np.log(.002*np.sqrt(2*np.pi))
    assert np.all(logp<=maximum+1.e-9)


def test_same_arm_bayes_factor_favors_matching_support_on_excited_synthetic_windows():
    u,_,q,_=windows(1,12,4)
    b=np.linspace(-.01,.01,7);g=np.linspace(-.3,.5,7)
    def observations(cmd,offset):
        result=np.empty_like(cmd);result[0]=cmd[0]
        for j in range(7):result[1:,j]=independent_prediction(cmd[:,j],result[0,j],offset[j],g[j])
        return result
    support=observations(u[0],b)[None];query=observations(q[0],b)[None]
    bad=observations(u[0],-b)[None]
    _,good=evidence.infer(u,support,q,query,noise=.001)
    _,wrong=evidence.infer(u,bad,q,query,noise=.001)
    _,novel=evidence.novel(q,query,noise=.001,altered=True)
    assert good[0]>novel[0] and good[0]>wrong[0]


@pytest.mark.parametrize('ids',[np.array([0]),np.array([[0.]]),np.array([[-1]]),np.array([[2]])])
def test_invalid_candidate_indices_fail(ids):
    u,y,q,z=windows(1)
    memory=evidence.prepare_support(u,y)
    with pytest.raises(ValueError):evidence.condition(memory,q,z,ids)
