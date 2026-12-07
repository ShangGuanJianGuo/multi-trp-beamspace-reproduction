"""Rate-constrained phase-coherent precoding on a small forecast ensemble."""
import numpy as np

from coordination import ADJ, DET, GRAM, IDENTITY, INV, NUM_STREAMS, NUM_USERS, RECEIVERS
from hybrid_precoding import NOISE, project


def rate_jacobian(h,pre,w,differentiate):
    """Exact derivative of each user's average linear-MMSE design rate."""
    v = w.reshape(len(w),-1,NUM_STREAMS)
    shape = (*h.shape[:2],NUM_USERS,2,NUM_STREAMS)
    g = (h@v[:,None]).reshape(shape)
    total = GRAM(g) + NOISE*IDENTITY
    log_total = np.log2(DET(total))
    terms = []
    rate = np.zeros_like(log_total)
    for k in (0,1):
        diagonal = np.moveaxis(g[...,RECEIVERS,:,2*RECEIVERS+k],0,-2)[...,None]
        covariance = total-GRAM(diagonal)
        rate += log_total - np.log2(DET(covariance))
        terms.append((diagonal,covariance))
    averaged = (rate*pre[...,None]).mean(axis=(0,1))
    if not differentiate:
        return averaged

    inv = INV(total)
    left = np.zeros_like(inv)
    addition = []
    for ys,cov in terms:
        reduced = INV(cov)
        left += inv-reduced
        addition.append((reduced@ys)[...,0])
    gradient = left@g
    for k,y in enumerate(addition):
        for user in range(NUM_USERS):
            gradient[...,user,:,2*user+k] += y[...,user,:]
    gradient *= pre[...,None,None,None]
    # Each receive block only contributes to its own rate. Keep one Jacobian
    # row per user so the constraint test can protect their rates explicitly.
    grad = (ADJ(h.reshape(*h.shape[:2],NUM_USERS,2,-1))@gradient).mean(axis=1)
    grad = grad.swapaxes(0,1).reshape(NUM_USERS,*w.shape)/(len(w)*np.log(2))
    return averaged,grad


def evaluate(hypotheses,pre,w,derivative=False):
    if derivative:
        values = [rate_jacobian(h,pre,w,True) for h in hypotheses]
        return np.stack([r for r,_ in values]),np.stack([g for _,g in values])
    return np.stack([rate_jacobian(h,pre,w,False) for h in hypotheses])


def constrained_start(hypotheses, pre, ref, alternatives, role, weak,
                      fraction=.90, mean_slack=.02, iterations=24):
    """Projected line search with a hard check of every modeled service floor."""
    keep_users = np.arange(NUM_USERS)!=weak
    anchor = evaluate(hypotheses,pre,ref)
    floor = fraction*anchor[:,keep_users]
    net = anchor.mean(axis=1)-mean_slack

    def margins(rates):
        return np.column_stack((rates[:,keep_users]-floor,rates.mean(axis=1)-net))

    def target(rate):
        return rate[:,weak].min()

    selected = ref
    best = target(anchor)
    for w in alternatives:
        detail = evaluate(hypotheses,pre,w)
        if margins(detail).min()>=-1e-10 and target(detail)>best:
            selected,best = w,target(detail)

    step = .72
    accepted = 0
    for _ in range(iterations):
        r,g = evaluate(hypotheses,pre,selected,True)
        grad = g[:,weak].mean(axis=0) if len(hypotheses)>1 else g[0,weak]
        # Where the predicted floors are nearly active, stay tangent to them
        # to first order. Exact feasibility is checked after projection.
        jac = np.concatenate((g[:,keep_users],g.mean(axis=1,keepdims=True)),axis=1)
        normals = jac[margins(r)<.055]*role
        norms = np.sqrt(np.sum(abs(normals)**2,axis=(1,2,3,4),keepdims=True))
        normals /= np.maximum(norms,1e-20)
        d = grad*role
        for _ in range(6):
            for normal in normals:
                component = np.vdot(normal,d).real
                if component<0:
                    d -= component*normal
        length = np.linalg.norm(d)
        if length<1e-15:
            break
        d /= length
        for _ in range(11):
            candidate = project(selected+step*d,ref,role)
            check = evaluate(hypotheses,pre,candidate)
            improvement = target(check)
            if margins(check).min()>=-1e-10 and improvement>best+1e-7:
                selected,best = candidate,improvement
                accepted += 1
                step = min(1.1,step*1.35)
                break
            step *= .5
        else:
            break
    assert margins(evaluate(hypotheses,pre,selected)).min()>=-1e-10
    return selected,accepted
