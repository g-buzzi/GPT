from GPT.operator.GPU import matmul, custom_matmul_smem
import cupy as cp
from cupyx.profiler import benchmark 

for shape_a, shape_b, shape_c in [((5, 7), (7, 3), (3, 5)), ((130, 129), (129, 131), (131, 130)),
                         ((4, 100, 37), (37, 90), (100, 90)), ((3, 1, 64, 50), (2, 50, 70), (64, 70))]:

    # Initialize host matrices (must be contiguous float32)
    print(f"SHAPE_A: {shape_a}, SHAPE_B: {shape_b}")
    A = cp.random.randn(*shape_a).astype(cp.float32)
    B = cp.random.randn(*shape_b).astype(cp.float32)
    C = cp.random.randn(*shape_c).astype(cp.float32)
    M_1 = matmul(A, B)
    print(f'C2.shape = {M_1.shape}')
    M_2 = matmul(M_1, C)
    C_1 = custom_matmul_smem(A, B)
    C_2 = custom_matmul_smem(C_1, C)
    print(f'M_2: {M_2}')
    print(f'C_2: {C_2}')
    assert cp.allclose(M_2, C_2, atol=1e-3), (A.shape, B.shape)
    print("A")

    print(benchmark(matmul, (A, B), n_repeat=1000))
    print(benchmark(custom_matmul_smem, (A, B), n_repeat=1000))