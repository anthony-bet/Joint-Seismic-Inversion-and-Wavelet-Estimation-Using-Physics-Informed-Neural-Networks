"""Bounded loss-progress controllers; no gradients, labels or validation inputs.

ReLoBRaLo: Bischof & Kraus, arXiv:2110.09813v2. DWA: Liu et al., CVPR 2019,
section 4.1.3, Eq. (7). Project adaptations: training-only warmup means,
fixed minibatch windows, one-window-delayed updates, prior-relative bounds and
constant total coefficient budget. These are not exact paper reproductions.
"""
import copy
import numpy as np


class LossBalancer:
    def __init__(self, base_weights, options=None, seed=31):
        self.base = np.asarray(base_weights, dtype=np.float64).copy()
        if self.base.ndim != 1 or not len(self.base) or not np.isfinite(self.base).all() or (self.base < 0).any() or not self.base.sum() > 0:
            raise ValueError('Base loss weights must be finite, nonnegative and nonzero')
        if options is not None and not isinstance(options, dict):
            raise ValueError('loss_balancing must be a mapping')
        options = dict(options or {})
        method = options.get('method', 'fixed')
        self.options = dict(method=method, warmup_steps=64, update_every=16,
            temperature=2. if method == 'dwa' else .5, alpha=.9,
            lookback_probability=.99, min_factor=.25, max_factor=4., epsilon=1e-12)
        unknown = set(options)-set(self.options)
        if unknown:
            raise ValueError(f'Unknown loss_balancing options: {sorted(unknown)}')
        self.options.update(options)
        o = self.options
        if method not in ('fixed', 'dwa', 'relobralo'):
            raise ValueError('Loss balancing method must be fixed, dwa or relobralo')
        for key, minimum in (('warmup_steps', 0), ('update_every', 1)):
            if isinstance(o[key], bool) or not isinstance(o[key], int) or o[key] < minimum:
                raise ValueError(f'{key} must be an integer >= {minimum}')
        for key in ('temperature', 'epsilon', 'min_factor', 'max_factor', 'alpha', 'lookback_probability'):
            if not np.isfinite(o[key]):
                raise ValueError(f'{key} must be finite')
        if o['temperature'] <= 0 or o['epsilon'] <= 0 or not 0 < o['min_factor'] <= 1 <= o['max_factor']:
            raise ValueError('Need positive temperature/epsilon and min_factor <= 1 <= max_factor')
        if not 0 <= o['alpha'] < 1 or not 0 <= o['lookback_probability'] <= 1:
            raise ValueError('Need alpha in [0,1) and lookback_probability in [0,1]')
        if not np.isfinite(self.base.sum()*o['max_factor']):
            raise ValueError('Base weight budget is too large')
        self.active = np.flatnonzero(self.base > 0)
        self.method = method
        self.steps = self.updates = self.window_count = 0
        self.observations = self.skipped = 0
        self.warmup_mean = np.zeros(len(self.active))
        self.window_mean = np.zeros(len(self.active))
        self.initial = self.previous = None
        self.factors = np.ones(len(self.active))
        self.weights = self.base.copy()
        self.rng = np.random.default_rng(int(seed)+104729)

    @property
    def adaptive(self):
        return self.method != 'fixed'

    def _relative_softmax(self, current, reference):
        # The relative floor avoids dividing by a numerically satisfied loss.
        floor = np.maximum(self.initial*1e-6, self.options['epsilon'])
        with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
            ratio = current/np.maximum(reference, floor)
        ratio = np.clip(np.nan_to_num(ratio, nan=0., posinf=1e6), 0., 1e6)
        logits = ratio/self.options['temperature']
        probabilities = np.exp(logits-logits.max())
        return len(self.active)*probabilities/probabilities.sum()

    def _bounded_weights(self):
        p = self.base[self.active]
        low, high = p*self.options['min_factor'], p*self.options['max_factor']
        raw = p*np.clip(self.factors, self.options['min_factor'], self.options['max_factor'])
        left, right = 0., 1/self.options['min_factor']
        for _ in range(52):
            middle = (left+right)/2
            if np.clip(raw*middle, low, high).sum() < p.sum():
                left = middle
            else:
                right = middle
        result = np.zeros_like(self.base)
        result[self.active] = np.clip(raw*((left+right)/2), low, high)
        return result

    def observe(self, losses, available=None):
        """Observe detached TRAIN losses after an optimizer update.

        Current weights apply to the next batch/window. Never backpropagate
        through controller state or use validation/test/reference-shift values.
        """
        if not self.adaptive:
            self.steps += 1
            self.observations += 1
            return
        values = np.asarray(losses, dtype=np.float64)
        if values.shape != self.base.shape or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError('Need one finite nonnegative training loss per base weight')
        self.steps += 1
        if available is not None:
            valid = np.asarray(available, dtype=bool)
            if valid.shape != self.base.shape:
                raise ValueError('Availability flags must match the losses')
            if not valid[self.active].all():
                self.skipped += 1
                return
        self.observations += 1
        x = values[self.active]
        if self.observations <= self.options['warmup_steps']:
            self.warmup_mean += (x-self.warmup_mean)/self.observations
            if self.observations == self.options['warmup_steps']:
                self.initial = self.warmup_mean.copy()
                self.previous = self.initial.copy()
            return
        self.window_count += 1
        self.window_mean += (x-self.window_mean)/self.window_count
        if self.window_count < self.options['update_every']:
            return
        current = self.window_mean.copy()
        if self.initial is None:
            self.initial = current.copy()
        else:
            recent = self._relative_softmax(current, self.previous)
            if self.method == 'dwa':
                self.factors = recent
            else:
                alpha = self.options['alpha']
                keep_history = self.rng.random() < self.options['lookback_probability']
                long_term = self.factors if keep_history else self._relative_softmax(current, self.initial)
                self.factors = alpha*long_term+(1-alpha)*recent
            self.weights = self._bounded_weights()
            self.updates += 1
        self.previous = current
        self.window_mean.fill(0.)
        self.window_count = 0

    def state_dict(self):
        array = lambda value: None if value is None else value.tolist()
        return dict(version=1, options=dict(self.options), base_weights=self.base.tolist(),
            steps=self.steps, updates=self.updates, window_count=self.window_count,
            observations=self.observations, skipped=self.skipped,
            warmup_mean=array(self.warmup_mean), window_mean=array(self.window_mean),
            initial=array(self.initial), previous=array(self.previous), factors=array(self.factors),
            next_weights=self.weights.tolist(), rng=copy.deepcopy(self.rng.bit_generator.state))

    def load_state_dict(self, state):
        if state.get('version') != 1 or state['options'] != self.options or not np.array_equal(state['base_weights'], self.base):
            raise ValueError('Loss-balancer state does not match its configuration')
        for name in ('steps', 'updates', 'window_count', 'observations', 'skipped'):
            value = state[name]
            if not isinstance(value, int) or value < 0:
                raise ValueError('Invalid loss-balancer counter')
            setattr(self, name, value)
        for name in ('warmup_mean', 'window_mean', 'initial', 'previous', 'factors'):
            value = None if state[name] is None else np.asarray(state[name], dtype=np.float64)
            if value is not None and (value.shape != (len(self.active),) or not np.isfinite(value).all() or (value < 0).any()):
                raise ValueError('Invalid loss-balancer history')
            setattr(self, name, value)
        weights = np.asarray(state['next_weights'], dtype=np.float64)
        if weights.shape != self.base.shape or not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError('Invalid restored weights')
        if not np.allclose(weights.sum(), self.base.sum(), rtol=1e-12, atol=1e-12):
            raise ValueError('Restored weights violate the coefficient budget')
        if (weights < self.base*self.options['min_factor']-1e-12).any() or (weights > self.base*self.options['max_factor']+1e-12).any():
            raise ValueError('Restored weights violate prior-relative bounds')
        self.weights = weights
        self.rng.bit_generator.state = copy.deepcopy(state['rng'])
