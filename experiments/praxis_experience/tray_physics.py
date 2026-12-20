"""An intentionally simple sliding-tray test with independent physical checks.

Distances use millimetres at the interface. All speeds and accelerations use SI.
The actuator brakes uniformly until the tray stops. Under sticking, the parcel
and tray have the same trajectory. After slipping starts, friction decelerates
the parcel at a constant lower rate until it stops. The two travel distances
differ by v**2 / 2 * (1 / kinetic - 1 / applied) in metres.

This analytic test bed isolates mechanism learning. Real contact, compliance,
sensor delays and three-dimensional motion are outside this model.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

PROBES=np.array([1.75,2.25,2.75,3.30,3.80,4.40,5.00,5.65,6.35,7.15,8.20])
FIRST=4
V0=.46
SPEEDS=np.array([.315,V0,.725])
SPEED_RANGE=(.17,1.18)
COMMAND_RANGE=(1.18,8.58)
REFERENCE=np.linspace(*COMMAND_RANGE,61)
EVALUATE=np.linspace(1.217,8.523,33)
EVALUATE_SPEED=.57
BRAKES=.5*(REFERENCE[1:]+REFERENCE[:-1])
DELIVER=BRAKES[[6,11,17,23,29,35,41,47,53,59]]
RESOLUTION=np.array([.05,2.])  # measured deceleration ratio, displacement in mm
EFFICIENCY=.85
TOLERANCE=5.
TARGET_RANGE=(22.,72.)
RNG=dict(train=2103061,development=2103062,test=2103063,nonlinear=2103064,noisy=2103065)
SIZES=dict(train=16384,development=1024,test=4096,nonlinear=2048,noisy=2048)


@dataclass(frozen=True)
class Worlds:
    gain:np.ndarray
    static:np.ndarray
    kinetic:np.ndarray
    curvature:np.ndarray

    def __len__(self):
        return len(self.gain)

    def acceleration(self,command):
        u=np.broadcast_arrays(np.asarray(command,float),self.gain[:,None])[0]
        if not np.all((u>=COMMAND_RANGE[0]-1.e-9)&(u<=COMMAND_RANGE[1]+1.e-9)):
            raise ValueError("Brake command outside the declared range")
        return self.gain[:,None]*u/(1.+self.curvature[:,None]*(u/COMMAND_RANGE[1])**2)

    def outcome(self,command,speed):
        """Rows are independent settings. Columns are alternative actions."""
        a=self.acceleration(command)
        v=np.asarray(speed,float)
        if not np.all((v>=SPEED_RANGE[0]-1.e-9)&(v<=SPEED_RANGE[1]+1.e-9)):
            raise ValueError("Initial speed outside the declared range")
        common=500.*v**2
        slide=np.where(a>self.static[:,None],common*(1./self.kinetic[:,None]-1./a),0.)
        return common/a,slide

    def calibrations(self,noise_seed=None):
        stop,slip=self.outcome(PROBES,V0)
        ratio=500.*V0**2/(stop*PROBES)
        measured=np.stack([ratio,slip],axis=-1)
        if noise_seed is not None:
            g=np.random.default_rng(noise_seed)
            measured=measured+g.normal(size=measured.shape)*np.array([.014,1.1])
            measured[...,1]=np.maximum(measured[...,1],0.)
        return np.rint(measured/RESOLUTION).astype("i2")

    def best_safe(self):
        # The response is monotone for all sampled curvatures.
        return np.minimum(self.static,self.acceleration(np.array([COMMAND_RANGE[1]]))[:,0])

    def grade(self,transport,speed_a,brake_b,speed_b,target):
        a=self.acceleration(transport[:,None])[:,0]
        stop,move=self.outcome(transport[:,None],speed_a[:,None])
        _,place=self.outcome(brake_b[:,None],speed_b[:,None])
        ratio=a/self.best_safe()
        stable=(move[:,0]==0.)
        fast=ratio>=EFFICIENCY
        achieved=stable&fast
        delivered=np.abs(place[:,0]-target)<=TOLERANCE
        return dict(safe=stable,fast=fast,transport=achieved,delivery=delivered,
                joint=achieved&delivered,stop_mm=stop[:,0],
                effective_speed=np.where(stable,ratio,0.),slide_mm=move[:,0],
                placement_mm=place[:,0],delivery_error=np.abs(place[:,0]-target))


def generate(part):
    rng=np.random.default_rng(RNG[part])
    n=SIZES[part]
    gain=rng.uniform(.85,1.15,n)
    static=rng.uniform(1.55,6.45,n)
    kinetic=static*rng.uniform(.58,.96,n)
    nonlinear=rng.uniform(.10,.30,n) if part=="nonlinear" else np.zeros(n)
    return Worlds(gain,static,kinetic,nonlinear)


def goals(part):
    """A separate random stream generates objectives after probe selection."""
    rng=np.random.default_rng([RNG[part],719910])
    return rng.uniform(.36,.78,SIZES[part]),rng.uniform(*TARGET_RANGE,SIZES[part])


def observations(part):
    return generate(part).calibrations(RNG[part]+733 if part=="noisy" else None)


def reference_library():
    """Publish only measured outcomes to the response-memory learner."""
    w=generate("train")
    fx=[w.outcome(REFERENCE,v) for v in SPEEDS]
    return w.calibrations(),np.stack([r[0] for r in fx],-1),np.stack([r[1] for r in fx],-1)


def integrate_test(n=256,dt=.0002):
    """Check against independent fixed-step velocity integration with sticking.

    This calculation never uses a stopping-distance or slide-distance formula.
    A final partial step has velocity zero. Bound the numerical error in mm.
    """
    r=np.random.default_rng(3782448)
    g=r.uniform(.85,1.15,n)
    s=r.uniform(1.55,6.45,n)
    k=s*r.uniform(.58,.96,n)
    w=Worlds(g,s,k,r.uniform(0,.3,n))
    u=r.uniform(*COMMAND_RANGE,n)
    speed=r.uniform(*SPEED_RANGE,n)
    a=w.acceleration(u[:,None])[:,0]
    v=speed.copy()
    p=speed.copy()
    x=np.zeros(n)
    y=np.zeros(n)
    slipping=np.zeros(n,bool)
    for _ in range(int(np.ceil(speed.max()/min(np.min(k),np.min(a))/dt))+2):
        slipping|=(a>s)&(v>0.)
        v_next=np.maximum(v-a*dt,0.)
        p_next=np.where(slipping,np.maximum(p-k*dt,0.),v_next)
        x+=.5*dt*(v+v_next)
        y+=.5*dt*(p+p_next)
        v,p=v_next,p_next
        if not np.any(p>0.) and not np.any(v>0.):break
    assert np.all((v==0.)&(p==0.))
    stop,slide=w.outcome(u[:,None],speed[:,None])
    errors=np.column_stack([np.abs(x*1000.-stop[:,0]),np.abs((y-x)*1000.-slide[:,0])])
    if errors.max()>.001:
        raise AssertionError("Numerical trajectory disagrees with analytic motion")
    return dict(trials=n,dt=dt,maximum_error_mm=float(errors.max()),slipping=int(slipping.sum()))


if __name__=="__main__":
    print(integrate_test())
