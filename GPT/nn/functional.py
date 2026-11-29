from numpy import ndarray


def cross_entropy_loss(logits: ndarray, targets: ndarray, eps: float = 1e-7, accelerated: bool = False) -> float:
    if accelerated:
        import GPT.operator.GPU as operator
    else:
        import GPT.operator.Sequential as operator
    
    N = targets.shape[0]

    max_logits = operator.max(logits, axis=-1, keepdims=True) 
    shifted = logits - max_logits
    log_softmax = shifted - operator.log(operator.sum(operator.exp(shifted), axis=-1, keepdims=True) + eps)

    # negative log-likelihood: -log P(correct_class)
    nll = -log_softmax[operator.arange(N), targets]

    return float(operator.mean(nll))
