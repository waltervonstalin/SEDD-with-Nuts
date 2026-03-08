import abc
import torch
from pyro.contrib.oed.glmm import epsilon

import losses
import numpy as np
import torch.nn.functional as F
from catsample import sample_categorical

from model import utils as mutils

from transformers import GPT2TokenizerFast

_PREDICTORS = {}


def register_predictor(cls=None, *, name=None):
    """A decorator for registering predictor classes."""

    def _register(cls):
        if name is None:
            local_name = cls.__name__
        else:
            local_name = name
        if local_name in _PREDICTORS:
            raise ValueError(
                f'Already registered model with name: {local_name}')
        _PREDICTORS[local_name] = cls
        return cls

    if cls is None:
        return _register
    else:
        return _register(cls)


def get_predictor(name):
    return _PREDICTORS[name]


class Predictor(abc.ABC):
    """The abstract class for a predictor algorithm."""

    def __init__(self, graph, noise):
        super().__init__()
        self.graph = graph
        self.noise = noise

    @abc.abstractmethod
    def update_fn(self, score_fn, x, t, step_size, p):
        """One update of the predictor.

        Args:
            score_fn: score function
            x: A PyTorch tensor representing the current state
            t: A Pytorch tensor representing the current time step.

        Returns:
            x: A PyTorch tensor of the next state.
        """
        pass


@register_predictor(name="euler")
class EulerPredictor(Predictor):
    def update_fn(self, score_fn, x, t, step_size, p=None, log_score_fn=None):
        sigma, dsigma = self.noise(t)
        score = score_fn(x, sigma)

        rev_rate = step_size * dsigma[..., None] * self.graph.reverse_rate(x, score)
        x = self.graph.sample_rate(x, rev_rate)

        return x, p


@register_predictor(name="none")
class NonePredictor(Predictor):
    def update_fn(self, score_fn, x, t, step_size, p=None):
        return x, p


@register_predictor(name="analytic")
class AnalyticPredictor(Predictor):
    def update_fn(self, score_fn, x, t, step_size, p=None, log_score_fn=None):
        curr_sigma = self.noise(t)[0]
        next_sigma = self.noise(t - step_size)[0]
        dsigma = curr_sigma - next_sigma

        score = score_fn(x, curr_sigma)

        stag_score = self.graph.staggered_score(score, dsigma)
        probs = stag_score * self.graph.transp_transition(x, dsigma)
        return sample_categorical(probs), p


@register_predictor(name="hamiltonian")
class HamiltonianPredictor(Predictor):
    def update_fn(self, score_fn, x, t, step_size, p, log_score_fn=None):
        sigma, dsigma = self.noise(t)
        score = score_fn(x, sigma)

        rev_rate = step_size / 2 * dsigma[..., None] * self.graph.reverse_rate(x, score)
        p = self.graph.sample_rate(x, rev_rate)

        sigma, dsigma = self.noise(t + step_size / 2)
        rev_rate = step_size ** 2 * dsigma[..., None] * self.graph.rate(p)
        x = self.graph.sample_rate(p, rev_rate)

        if (x != p).sum() > 0:
            print((x != p).sum())

        sigma, dsigma = self.noise(t + step_size / 2 - step_size ** 2)
        score = score_fn(x, sigma)

        rev_rate = (step_size / 2 + step_size ** 2) * dsigma[..., None] * self.graph.reverse_rate(x, score)
        p = self.graph.sample_rate(x, rev_rate)

        return x, p


@register_predictor(name="nuts")
class NutsPredictor(Predictor):
    def __init__(self, graph, noise, **kwargs):
        super().__init__(graph, noise)
        self.current_doubling_level = 0
        self.temp = kwargs.get('temp', 0.002)
        self.batch_dims = kwargs.get('batch_dims', (1, 1024))
        self.eps = kwargs.get('eps', 1e-5)
        self.device = kwargs.get('device', torch.device('cuda'))

        self.taken_steps = 0
        self.final_steps = 0
        self.step_size = kwargs.get('steps', self.temp)
        self.proj_fun = lambda x: x
        self.projector = self.proj_fun

        self.accept_count = 0
        self.reject_count = 0

        self.previous_x = None
        self.previous_p = None
        self.previous_t = None
        self.latest_x = None
        self.latest_p = None
        self.latest_t = None

    def _init_state(self, x, p, t):
        self.previous_x = None
        self.previous_p = None
        self.previous_t = None
        self.latest_x = x.clone()
        self.latest_p = p.clone()
        self.latest_t = t.clone()

    def _update_state(self, x, p, t):
        """更新无U-turn状态变量"""
        self.previous_x = self.latest_x.clone()
        self.previous_p = self.latest_p.clone()
        self.previous_t = self.latest_t.clone()
        self.latest_x = x.clone()
        self.latest_p = p.clone()
        self.latest_t = t.clone()

    def _hamiltonian_step3(self, score_fn, x, t, step_size, p):
        sigma, dsigma = self.noise(t)
        score = score_fn(x, sigma)

        rev_rate = step_size / 2 * dsigma[..., None] * self.graph.reverse_rate(x, score)
        p = self.graph.sample_rate(x, rev_rate)

        sigma, dsigma = self.noise(t + step_size / 2)
        rev_rate = step_size * dsigma[..., None] * self.graph.rate(p)
        x = self.graph.sample_rate(p, rev_rate)

        sigma, dsigma = self.noise(t + step_size / 2 - step_size)
        score = score_fn(x, sigma)

        rev_rate = (step_size / 2 + step_size) * dsigma[..., None] * self.graph.reverse_rate(x, score)
        p = self.graph.sample_rate(x, rev_rate)

        return x, p

    def _hamiltonian_step2(self,score_fn, x, t,step_size, p):
        sigma, dsigma = self.noise(t)
        score = score_fn(x, sigma)
        epsilon = step_size ** 2
        rev_rate = (step_size + epsilon) * dsigma[..., None] * self.graph.reverse_rate(x, score)
        #rev_rate = (step_size + step_size ** 2) * dsigma[..., None] * self.graph.reverse_rate(x, score)
        p = self.graph.sample_rate(x, rev_rate)

        #sigma, dsigma = self.noise(t + step_size + step_size ** 2)
        sigma, dsigma = self.noise(t + step_size + epsilon)
        #rev_rate = step_size ** 2 * dsigma[..., None] * self.graph.rate(p)
        rev_rate = epsilon * dsigma[..., None] * self.graph.rate(p)
        x = self.graph.sample_rate(p, rev_rate)

        return x, p

    def _hamiltonian_step(self, score_fn, x, t, step_size, p):
        sigma, dsigma = self.noise(t)
        score = score_fn(x, sigma)

        rev_rate = step_size / 2 * dsigma[..., None] * self.graph.reverse_rate(x, score)
        p = self.graph.sample_rate(x, rev_rate)

        sigma, dsigma = self.noise(t + step_size / 2)
        rev_rate = step_size ** 2 * dsigma[..., None] * self.graph.rate(p)
        x = self.graph.sample_rate(p, rev_rate)

        sigma, dsigma = self.noise(t + step_size / 2 - step_size ** 2)
        score = score_fn(x, sigma)

        rev_rate = (step_size / 2 + step_size ** 2) * dsigma[..., None] * self.graph.reverse_rate(x, score)
        p = self.graph.sample_rate(x, rev_rate)

        return x, p

    def _euler_step(self, score_fn, x, t, step_size, p):
        sigma, dsigma = self.noise(t)
        score = score_fn(x, sigma)

        rev_rate = step_size * dsigma[..., None] * self.graph.reverse_rate(x, score)
        x = self.graph.sample_rate(x, rev_rate)

        return x, p

    def forward_prob(self,original_x,original_t, current_t, score_fn):
        original_sigma = self.noise(original_t)[0]
        current_sigma = self.noise(current_t)[0]
        dsigma = original_sigma - current_sigma

        score = score_fn(original_x, original_sigma)

        stag_score = self.graph.staggered_score(score, dsigma)
        probs = stag_score * self.graph.transp_transition(original_x, dsigma)

        return probs

    def reverse_prob(self,original_t, current_x, current_t,score_fn):
        original_sigma = self.noise(original_t)[0]
        current_sigma = self.noise(current_t)[0]
        dsigma = current_sigma - original_sigma

        score = score_fn(current_x, current_sigma)

        stag_score = self.graph.staggered_score(score, dsigma)
        probs = stag_score * self.graph.transp_transition(current_x, dsigma)

        return probs

    def metropolis_hastings(self, original_x, original_p, original_t, current_x, current_p, current_t, log_score_fn,score_fn):
        """Metropolis-Hastings接受/拒绝步骤"""
        x1, p1, t1 = current_x.clone(), current_p.clone(),current_t.clone()
        org_t = original_t.clone()

        device = x1.device
        d = (x1 != original_x)
        batch_size, seq_len = x1.shape

        # 找出不同位置
        di = torch.arange(0, seq_len, device=device).view(1, -1).expand(batch_size, -1)[d]
        dv = x1[d]

        reject_num = 0

        # 计算提议分布比值
        forward_prob = self.forward_prob(original_x, original_t, current_t, score_fn)
        reverse_prob = self.reverse_prob(original_t, current_x, current_t,score_fn)

        # 遍历所有不同位置
        for i in range(d.sum().item()):
            sigma = self.noise(torch.tensor(self.temp, device=device))[0]
            score = log_score_fn(original_x, sigma)


            # 计算接受率
            if len(score.shape) == 3:
                batch_idx = 0
                pai = torch.exp(score[batch_idx,di[i],dv[i]])
                original_val = original_x[batch_idx,di[i]]
                forward_prob_val = forward_prob[batch_idx,di[i],original_val]
                reverse_prob_val = reverse_prob[batch_idx,di[i],dv[i]]
                ratio = forward_prob_val / reverse_prob_val
                alpha = (pai*ratio).clamp(max=1)
                #alpha = (torch.exp(score[batch_idx, di[i], dv[i]])).clamp(max=1)
            else:
                batch_idx = 0
                pai = torch.exp(score[batch_idx,di[i]])
                forward_prob_val = forward_prob[batch_idx,di[i]]
                reverse_prob_val = reverse_prob[batch_idx,di[i]]
                ratio = forward_prob_val / reverse_prob_val
                alpha = (pai*ratio).clamp(max=1)
                #alpha = (torch.exp(score[batch_idx, di[i]])).clamp(max=1)

            # 接受/拒绝
            if torch.rand(1, device=device) > alpha:
                reject_num += 1
                pos_idx = di[i]
                x1[0, pos_idx] = original_x[0, pos_idx]
                p1[0, pos_idx] = original_p[0, pos_idx]
                #return current_x, current_p, True

        return x1, p1, reject_num > 0
        #return x1, p1, False

    def total_step(self, score_fn, x, t, p, step_size, timesteps, log_score_fn):
        proposed_steps = 1

        current_x = x.clone()
        current_p = p.clone()
        current_t = t.clone()

        # 执行步进
        for step_idx in range(proposed_steps):
            current_step = self.taken_steps + step_idx
            if current_step >= self.steps:
                self.final_steps = current_step
                break

            current_t = timesteps[current_step] * torch.ones(current_x.shape[0], 1, device=self.device)
            current_x = self.projector(current_x)
            current_x, current_p = self._hamiltonian_step(score_fn, current_x, current_t, step_size, current_p)
            #current_x, current_p = self._euler_step(score_fn, current_x, current_t, step_size, current_p)

        self._update_state(current_x, current_p, current_t)

        (current_x, current_p, rejected) = self.metropolis_hastings(self.previous_x, self.previous_p,self.previous_t, self.latest_x,
                                                                    self.latest_p,self.latest_t, log_score_fn,score_fn)


        #执行accept+reject = total 时使用
        self.taken_steps += proposed_steps

        if not rejected:
            #self.taken_steps += proposed_steps
            self.accept_count += 1
            #return current_x, current_t, current_p, rejected
        else:
            self.reject_count += 1
            #return current_x, self.previous_t, current_p, rejected

        return current_x, current_t, current_p, rejected


    def update_fn(self, score_fn, x, t, p, step_size, steps, log_score_fn):
        current_x = x.clone()
        current_p = p.clone()
        current_t = t.clone()
        self._init_state(x, p, t)
        self.steps = steps
        step_size = (1 - self.eps) / steps
        timesteps = torch.linspace(1, self.eps, steps + 1, device=x.device)

        while self.taken_steps < steps:
            current_x, current_t, current_p, rejected = self.total_step(score_fn, current_x, current_t, current_p,
                                                                        step_size, timesteps, log_score_fn)
            self._update_state(current_x, current_p, current_t)
            #print(self.taken_steps, self.final_steps, self.accept_count, self.reject_count)\

        print(self.taken_steps, self.final_steps, self.accept_count, self.reject_count)

        return current_x, current_p



class Denoiser:
    def __init__(self, graph, noise):
        self.graph = graph
        self.noise = noise

    def update_fn(self, score_fn, x, t):
        sigma = self.noise(t)[0]

        score = score_fn(x, sigma)
        stag_score = self.graph.staggered_score(score, sigma)
        probs = stag_score * self.graph.transp_transition(x, sigma)
        # truncate probabilities
        if self.graph.absorb:
            probs = probs[..., :-1]

        # return probs.argmax(dim=-1)
        return sample_categorical(probs)


def get_sampling_fn(config, graph, noise, batch_dims, eps, device):
    sampling_fn = get_pc_sampler(graph=graph,
                                 noise=noise,
                                 batch_dims=batch_dims,
                                 predictor=config.sampling.predictor,
                                 steps=config.sampling.steps,
                                 denoise=config.sampling.noise_removal,
                                 eps=eps,
                                 device=device)

    return sampling_fn


def get_pc_sampler(graph, noise, batch_dims, predictor, steps, denoise=True, eps=1e-5, device=torch.device('cuda'),
                   proj_fun=lambda x: x, threshold=False, N=10, temp=0.002, **kwargs):
    predictor = get_predictor(predictor)(graph, noise, **kwargs)
    projector = proj_fun
    denoiser = Denoiser(graph, noise)

    @torch.no_grad()
    def pc_sampler(model):
        sampling_score_fn = mutils.get_score_fn(model, train=False, sampling=True)
        log_score_fn = mutils.get_score_fn(model, train=False)
        x = graph.sample_limit(*batch_dims).to(device)
        p = graph.sample_limit(*batch_dims).to(device)
        if threshold:
            timesteps = torch.linspace(1, eps, N * steps + 1, device=device)
            dt = (1 - eps) / (N * steps)
            for j in range(N):
                p_ = p.clone()
                x_ = x.clone()
                for i in range(steps):
                    t = timesteps[i + steps * j] * torch.ones(x.shape[0], 1, device=device)
                    x = projector(x)
                    x, p = predictor.update_fn(sampling_score_fn, x, t, dt, p, log_score_fn)

                d = (x != x_)
                di = torch.arange(0, batch_dims[1], device=device).view(1, batch_dims[1])[d]
                dv = x[d]

                reset = False
                for i in range(d.sum()):
                    sigma = noise(torch.tensor(temp, device=device))[0]
                    score = log_score_fn(x_, sigma)

                    alpha = torch.exp(score[0, di[i], dv[i]]).clamp(max=1)
                    # alpha2 = (p_[0, di[i]] == (graph.dim-1)).clamp(min = eps) / (p[0, di[i]] == (graph.dim-1)).clamp(min = eps)
                    # alpha = (alpha1 * alpha2).clamp(max = 1)
                    u = torch.rand(1, device=device)

                    if u > alpha:
                        print(alpha, u)
                        reset = True
                        x[0, di[i]] = x_[0, di[i]]
                        p[0, di[i]] = p_[0, di[i]]

                if reset:
                    j -= 1
        else:
            if predictor.__class__.__name__ == 'NutsPredictor':
                kwargs['steps'] = steps
                print("do nuts")
                timesteps = torch.linspace(1, eps, steps + 1, device=device)
                dt = (1 - eps) / steps
                t = timesteps[0] * torch.ones(x.shape[0], 1, device=device)
                x = projector(x)
                x, p = predictor.update_fn(sampling_score_fn, x, t, p, dt, steps, log_score_fn)
            else:
                timesteps = torch.linspace(1, eps, steps + 1, device=device)
                dt = (1 - eps) / steps
                for i in range(steps):
                    t = timesteps[i] * torch.ones(x.shape[0], 1, device=device)
                    x = projector(x)
                    x, p = predictor.update_fn(sampling_score_fn, x, t, dt, p, log_score_fn)

        if denoise:
            # denoising step
            x = projector(x)
            t = timesteps[-1] * torch.ones(x.shape[0], 1, device=device)
            x = denoiser.update_fn(sampling_score_fn, x, t)

        return x

    return pc_sampler
