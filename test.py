from GPT.operator.GPU import matmul, custom_matmul_smem
import cupy as cp
from cupyx.profiler import benchmark 

for shape_a, shape_b in [((5, 7), (7, 3)), ((130, 129), (129, 131)),
                         ((4, 100, 37), (37, 90)), ((3, 1, 64, 50), (2, 50, 70))]:

    # Initialize host matrices (must be contiguous float32)
    print(f"SHAPE_A: {shape_a}, SHAPE_B: {shape_b}")
    A = cp.random.randn(*shape_a).astype(cp.float32)
    B = cp.random.randn(*shape_b).astype(cp.float32)
    C2 = matmul(A, B)
    print(f'C2.shape = {C2.shape}')
    C1 = custom_matmul_smem(A, B)
    print(f'C1.shape = {C1.shape}')
    assert cp.allclose(custom_matmul_smem(A, B), A @ B, atol=1e-3), (A.shape, B.shape)

    print(benchmark(matmul, (A, B), n_repeat=1000))
    print(benchmark(custom_matmul_smem, (A, B), n_repeat=1000))