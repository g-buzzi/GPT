from numpy import ndarray

from .attention import MultiHeadAttention
from .feedforward import FeedForward
from .layerNorm import LayerNorm
from .module import Module


class TransformerBlock(Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, accelerated: bool = False):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads, accelerated=accelerated)
        self.ln1 = LayerNorm(d_model, accelerated=accelerated)
        self.ffn = FeedForward(d_model, d_ff, accelerated=accelerated)
        self.ln2 = LayerNorm(d_model, accelerated=accelerated)

    def forward(self, X: ndarray, mask: ndarray | None = None) -> ndarray:
        ln1_out = self.ln1(X)
        attn_out = self.attn(ln1_out, mask)
        X = X + attn_out

        ln2_out = self.ln2(X)
        ffn_out = self.ffn(ln2_out)
        X = X + ffn_out

        return X

    def backward(self, dZ: ndarray) -> ndarray:
        # Residual: y = x + f(x), so ∂L/∂x = ∂L/∂y * I + ∂L/∂f(x) · ∂f/∂x
        # gradient flows through both paths
        dffn_out = dZ.copy()
        dX1 = dZ.copy()

        dffn_in = self.ffn.backward(dffn_out)
        dln2_out = dffn_in
        dX2 = self.ln2.backward(dln2_out)

        dX1 += dX2  # Sum both paths

        dattn_out = dX1.copy()
        dX3 = dX1.copy()

        dattn_in = self.attn.backward(dattn_out)
        dln1_out = dattn_in
        dX4 = self.ln1.backward(dln1_out)

        dX3 += dX4  # Sum both paths

        return dX3

    def params(self) -> dict[str, ndarray]:
        params = {}
        params.update({f"attn.{k}": v for k, v in self.attn.params().items()})
        params.update({f"ln1.{k}": v for k, v in self.ln1.params().items()})
        params.update({f"ffn.{k}": v for k, v in self.ffn.params().items()})
        params.update({f"ln2.{k}": v for k, v in self.ln2.params().items()})
        return params

    def grads(self) -> dict[str, ndarray | None]:
        grads: dict[str, ndarray | None] = {}
        grads.update({f"attn.{k}": v for k, v in self.attn.grads().items()})
        grads.update({f"ln1.{k}": v for k, v in self.ln1.grads().items()})
        grads.update({f"ffn.{k}": v for k, v in self.ffn.grads().items()})
        grads.update({f"ln2.{k}": v for k, v in self.ln2.grads().items()})
        return grads
