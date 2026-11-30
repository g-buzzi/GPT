from GPT.operator.GPU import matmul, custom_matmul_smem_3
import cupy as cp
from cupyx.profiler import benchmark 

M, K, N = 2048, 256 ,2048
# Initialize host matrices (must be contiguous float32)
A = cp.random.randn(M, K).astype(cp.float32)
B = cp.random.randn(K, N).astype(cp.float32)


C1 = custom_matmul_smem_3(A, B)
print(f'C1.shape = {C1.shape}')
C2 = matmul(A, B)
print(f'C2.shape = {C2.shape}')
assert C1.all() == C2.all()

print(benchmark(matmul, (A, B), n_repeat=100))
print(benchmark(custom_matmul_smem_3, (A, B), n_repeat=100))

#print(benchmark(matmul, (A, B)))
#print(benchmark(custom_matmul_smem, (A, B)))