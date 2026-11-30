from GPT.operator.GPU import exp, custom_exp
import cupy as cp
from cupyx.profiler import benchmark 

M, N = 8224, 8224
# Initialize host matrices (must be contiguous float32)
A = cp.random.randn(M, N).astype(cp.float32)
#B = cp.random.randn(K, N).astype(cp.float32)


C1 = custom_exp(A)
C2 = exp(A)
print(A)
print(C1)
assert C1.all() == C2.all()

print(benchmark(custom_exp, (A, ), n_repeat=1000))
print(benchmark(exp, (A,), n_repeat=1000))

#print(benchmark(matmul, (A, B)))
#print(benchmark(custom_matmul_smem, (A, B)))