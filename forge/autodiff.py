"""A minimal reverse-mode autodiff engine over numpy arrays, carried over from Day 36 (Atom) with
one change that matters for LoRA: frozen tensors (requires_grad=False) are skipped.

An op's output requires a gradient only if one of its inputs does, and each backward closure only
computes the gradients its inputs actually need. So when the base model's weights are frozen, the
engine never spends a matmul on dW for them, and never back-propagates into the frozen embedding
table. That is where LoRA's compute and memory savings come from; they are measured, not assumed.
Every primitive is still checked against finite differences in the tests.
"""
import numpy as np


def _unbroadcast(grad, shape):
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for i, dim in enumerate(shape):
        if dim == 1 and grad.shape[i] != 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad


def _as_tensor(x):
    return x if isinstance(x, Tensor) else Tensor(x, requires_grad=False)


class Tensor:
    def __init__(self, data, children=(), requires_grad=True):
        self.data = np.asarray(data, dtype=np.float64)
        self.requires_grad = requires_grad
        self.grad = np.zeros_like(self.data) if requires_grad else None
        self._prev = children
        self._backward = lambda: None

    @classmethod
    def _op(cls, data, children):
        return cls(data, children, requires_grad=any(c.requires_grad for c in children))

    @property
    def shape(self):
        return self.data.shape

    # ---- elementwise binary ops (broadcast-aware) ----
    def __add__(self, other):
        other = _as_tensor(other)
        out = Tensor._op(self.data + other.data, (self, other))

        def _backward():
            if self.requires_grad:
                self.grad += _unbroadcast(out.grad, self.shape)
            if other.requires_grad:
                other.grad += _unbroadcast(out.grad, other.shape)

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = _as_tensor(other)
        out = Tensor._op(self.data * other.data, (self, other))

        def _backward():
            if self.requires_grad:
                self.grad += _unbroadcast(out.grad * other.data, self.shape)
            if other.requires_grad:
                other.grad += _unbroadcast(out.grad * self.data, other.shape)

        out._backward = _backward
        return out

    def __truediv__(self, other):
        other = _as_tensor(other)
        out = Tensor._op(self.data / other.data, (self, other))

        def _backward():
            if self.requires_grad:
                self.grad += _unbroadcast(out.grad / other.data, self.shape)
            if other.requires_grad:
                other.grad += _unbroadcast(-out.grad * self.data / other.data ** 2, other.shape)

        out._backward = _backward
        return out

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-_as_tensor(other))

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __rsub__(self, other):
        return _as_tensor(other) - self

    def __rtruediv__(self, other):
        return _as_tensor(other) / self

    # ---- matmul (batched, broadcasts leading dims) ----
    def __matmul__(self, other):
        other = _as_tensor(other)
        out = Tensor._op(self.data @ other.data, (self, other))

        def _backward():
            if self.requires_grad:
                self.grad += _unbroadcast(out.grad @ np.swapaxes(other.data, -1, -2), self.shape)
            if other.requires_grad:
                other.grad += _unbroadcast(np.swapaxes(self.data, -1, -2) @ out.grad, other.shape)

        out._backward = _backward
        return out

    # ---- reductions ----
    def sum(self, axis=None, keepdims=False):
        out = Tensor._op(self.data.sum(axis=axis, keepdims=keepdims), (self,))

        def _backward():
            g = out.grad
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            self.grad += np.broadcast_to(g, self.shape)

        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims=False):
        n = self.data.size if axis is None else self.data.shape[axis]
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / n)

    # ---- unary ops ----
    def exp(self):
        out = Tensor._op(np.exp(self.data), (self,))

        def _backward():
            self.grad += out.grad * out.data

        out._backward = _backward
        return out

    def log(self):
        out = Tensor._op(np.log(self.data), (self,))

        def _backward():
            self.grad += out.grad / self.data

        out._backward = _backward
        return out

    def sqrt(self):
        out = Tensor._op(np.sqrt(self.data), (self,))

        def _backward():
            self.grad += out.grad * 0.5 / out.data

        out._backward = _backward
        return out

    def relu(self):
        out = Tensor._op(np.maximum(self.data, 0.0), (self,))

        def _backward():
            self.grad += out.grad * (self.data > 0)

        out._backward = _backward
        return out

    # ---- shape ops ----
    def reshape(self, *shape):
        out = Tensor._op(self.data.reshape(*shape), (self,))

        def _backward():
            self.grad += out.grad.reshape(self.shape)

        out._backward = _backward
        return out

    def permute(self, *axes):
        out = Tensor._op(np.transpose(self.data, axes), (self,))
        inverse = np.argsort(axes)

        def _backward():
            self.grad += np.transpose(out.grad, inverse)

        out._backward = _backward
        return out

    def swap_last(self):
        axes = list(range(self.data.ndim))
        axes[-1], axes[-2] = axes[-2], axes[-1]
        return self.permute(*axes)

    # ---- composite ops ----
    def softmax(self, axis=-1):
        shifted = self - Tensor(self.data.max(axis=axis, keepdims=True), requires_grad=False)
        e = shifted.exp()
        return e / e.sum(axis=axis, keepdims=True)

    def log_softmax(self, axis=-1):
        shifted = self - Tensor(self.data.max(axis=axis, keepdims=True), requires_grad=False)
        return shifted - shifted.exp().sum(axis=axis, keepdims=True).log()

    # ---- backprop ----
    def backward(self):
        topo, visited = [], set()

        def build(v):
            if id(v) in visited or not v.requires_grad:
                return
            visited.add(id(v))
            for child in v._prev:
                build(child)
            topo.append(v)

        build(self)
        self.grad = np.ones_like(self.data)
        for v in reversed(topo):
            v._backward()


def embedding_lookup(table, indices):
    indices = np.asarray(indices)
    out = Tensor._op(table.data[indices], (table,))

    def _backward():
        np.add.at(table.grad, indices, out.grad)

    out._backward = _backward
    return out


def cross_entropy(logits, targets):
    """Mean next-token cross-entropy. logits: (..., V); targets: int array (...)."""
    return masked_cross_entropy(logits, targets, np.ones(np.asarray(targets).shape))


def masked_cross_entropy(logits, targets, mask):
    """Next-token cross-entropy averaged over positions where mask == 1 only.

    Instruction tuning scores the model on the *answer* tokens, not on re-predicting the prompt it
    was given, so prompt and padding positions get mask 0.
    """
    logp = logits.log_softmax(axis=-1)
    targets = np.asarray(targets)
    mask = np.asarray(mask, dtype=np.float64)
    onehot = np.zeros(logits.shape)
    np.put_along_axis(onehot, targets[..., None], 1.0, axis=-1)
    picked = (logp * Tensor(onehot, requires_grad=False)).sum(axis=-1)
    return -(picked * Tensor(mask, requires_grad=False)).sum() * (1.0 / max(mask.sum(), 1.0))
