from numpy import ndarray

from .module import Module


class PositionalEncoding(Module):
    def __init__(self, max_len: int, d_model: int, accelerated: bool = False) -> None:
        super().__init__()
        if accelerated:
            import GPT.operator.GPU as operator
        else:
            import GPT.operator.Sequential as operator

        self.max_len: int = max_len
        self.d_model: int = d_model
        self.accelerated = accelerated
        self.operator = operator
        self.W: ndarray = self.operator.random_randn(max_len, d_model) * 0.02
        self.dW: ndarray | None = None
        self.cache_input: ndarray | None = None

    def forward(self, X: ndarray) -> ndarray:
        self.cache_input = X
        B, T, C = X.shape

        pos_emb = self.W[:T, :]  # (T, C)
        out = X + pos_emb  # (B, T, C)
        return out

    def backward(self, dZ: ndarray) -> ndarray:
        B, T, C = dZ.shape
        self.dW = self.operator.zeros_like(self.W)

        # out = X + W[:T, :], so ∂out/∂W[t] = 1 for every batch element at position t
        # ∂L/∂W[t] = sum over all batch gradients at position t
        self.dW[:T, :] = self.operator.sum(dZ, axis=0)
        return dZ

    def params(self) -> dict[str, ndarray]:
        return {"W": self.W}

    def grads(self) -> dict[str, ndarray | None]:
        return {"W": self.dW}
