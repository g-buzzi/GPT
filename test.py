from GPT.operator.GPU import matmul, custom_matmul_smem_2, custom_matmul_smem_3
import cupy as cp
from cupyx.profiler import benchmark 

M, K, N = 2056, 1028, 2056
# Initialize host matrices (must be contiguous float32)
A = cp.random.randn(M, K).astype(cp.float32)
B = cp.random.randn(K, N).astype(cp.float32)


C1 = custom_matmul_smem_2(A,B)
C2 = matmul(A,B)
assert C1.all() == C2.all()

print(benchmark(custom_matmul_smem_3, (A, B), n_repeat=1000))
print(benchmark(matmul, (A, B), n_repeat=1000))

#print(benchmark(matmul, (A, B)))
#print(benchmark(custom_matmul_smem, (A, B)))