from numpy import ndarray

from GPT.nn.modules.module import Module


class Softmax(Module):
    def __init__(self, accelerated: bool = False) -> None:
        super().__init__()
        if accelerated:
            import GPT.operator.GPU as operator
        else:
            import GPT.operator.Sequential as operator
        self.operator = operator
        self.accelerated = accelerated
        self.cache_output: ndarray | None = None

    def forward(self, X: ndarray) -> ndarray:
        X_shifted = X - self.operator.max(
            X, axis=-1, keepdims=True
        )  # (*, d) softmax trick for numerical stability
        exp_X = self.operator.exp(X_shifted)  # (*, d)
        softmax_output = exp_X / self.operator.sum(exp_X, axis=-1, keepdims=True)  # (*, d)
        self.cache_output = softmax_output
        return softmax_output

    def backward(self, dZ_or_Y_true: ndarray, Y_true: ndarray | None = None) -> ndarray:
        if Y_true is not None:
            Y_hat = self.cache_output
            assert Y_hat is not None, "forward must be called before backward"
            Y = self.operator.zeros_like(Y_hat)
            Y[self.operator.arange(Y_true.size), Y_true] = 1
            # CrossEntropy + Softmax derivative simplifies beautifully to:
            # Note: PyTorch's cross_entropy averages over batch, so we need to divide by batch size
            batch_size = Y_hat.shape[0]
            return (
                (Y_hat - Y) / batch_size
            )  # ∂(CE○Softmax)/∂x = (ŷ - y) / N  (see: https://www.parasdahal.com/softmax-crossentropy)
        else:
            # Otherwise, compute gradient using the full Softmax Jacobian to backpropagate through softmax outputs
            # (see: https://tombolton.io/2018/08/25/softmax-back-propagation-solved-i-think/)
            dZ = dZ_or_Y_true
            softmax_output = self.cache_output
            assert softmax_output is not None, "forward must be called before backward"
            # Softmax Jacobian: ∂σ_i/∂x_j = σ_i(δ_ij - σ_j)
            return softmax_output * (
                dZ - self.operator.sum(dZ * softmax_output, axis=-1, keepdims=True)
            )  # ∂L/∂x_i = σ_i(∂L/∂σ_i - Σ_j ∂L/∂σ_j·σ_j)

    def params(self) -> dict[str, ndarray]:
        return {}

    def grads(self) -> dict[str, ndarray | None]:
        return {}


class ReLU(Module):
    def __init__(self, accelerated: bool= False) -> None:
        if accelerated:
            import GPT.operator.GPU as operator
        else:
            import GPT.operator.Sequential as operator
        super().__init__()
        self.operator = operator
        self.accelerated = accelerated
        self.cache_input: ndarray | None = None

    def forward(self, X: ndarray) -> ndarray:
        self.cache_input = X
        return self.operator.maximum(0, X)

    def backward(self, dZ: ndarray) -> ndarray:
        X = self.cache_input
        assert X is not None, "forward must be called before backward"
        # ReLU derivative: 1 if x > 0, else 0
        grad = (X > 0).astype(self.operator.float32)  # ∂ReLU/∂x = 1 if x > 0, else 0
        return dZ * grad  # ∂L/∂x = ∂L/∂ReLU · ∂ReLU/∂x

    def params(self) -> dict[str, ndarray]:
        return {}

    def grads(self) -> dict[str, ndarray | None]:
        return {}