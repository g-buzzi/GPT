import cupy as cp
import numpy as np
import os
import math

custom_kernel = os.environ.get('GPTCustomKernel', False) == "True"
print(f"using custom_kernel: {custom_kernel}")


# ================== Custom Kernels

_MATMUL_KERNEL_CODE = r"""
#define BM 128
#define BN 128
#define BK 8
#define TM 8
#define TN 8
#define NT ((BM * BN) / (TM * TN))   // 256 threads por bloco

extern "C" __global__ void __launch_bounds__(NT)
matmul_smem(const float* __restrict__ A, const float* __restrict__ B,
            float* C, int M, int N, int K,
            long long strideA, long long strideB)
{
    __shared__ __align__(16) float As[BM * BK]; // Cria um espaço de memória compartilhada para armazer a memória do warp
    __shared__ __align__(16) float Bs[BK * BN];

    const int threadCol = threadIdx.x % (BN / TN); // A primeira coluna pela qual a thread é responsável.
    const int threadRow = threadIdx.x / (BN / TN); // A primeira linha pela qual a thread é responsável.

    // Offsets em 64 bits; Inicializa os blocos no Batch (strides) e colunas/linhas corretas
    const long long z = blockIdx.z;
    A += z * strideA + (long long)blockIdx.y * BM * K;
    B += z * strideB + (long long)blockIdx.x * BN;
    C += z * (long long)M * N + (long long)blockIdx.y * BM * N + (long long)blockIdx.x * BN;

    const int innerRowA = threadIdx.x / BK;
    const int innerColA = threadIdx.x % BK;
    constexpr int strideAload = NT / BK;   // Linhas de A por passada
    const int innerRowB = threadIdx.x / BN;
    const int innerColB = threadIdx.x % BN;
    constexpr int strideBload = NT / BN;   // Linhas de B por passada

    float acc[TM * TN] = {0.0f}; // Acumulador para calcular todos os resultados da saída.
    float regM[TM], regN[TN]; // Registros para armazenar os valores relevantes da memória compartilhada.

    // Para cada bloco 
    for (int bk = 0; bk < K; bk += BK) {
        // Carregar em memória compartilhada As os valores de A de forma cooperativa
        for (int off = 0; off < BM; off += strideAload) {
            int r = innerRowA + off;
            int globalRow = blockIdx.y * BM + r;
            int globalCol = bk + innerColA;
            As[r * BK + innerColA] =
                (globalRow < M && globalCol < K) ? A[(long long)r * K + innerColA] : 0.0f;
        }

        // Carregar em memória compartilhada Bs os valores de B de forma cooperativa
        for (int off = 0; off < BK; off += strideBload) {
            int r = innerRowB + off;
            int globalRow = bk + r;
            int globalCol = blockIdx.x * BN + innerColB;
            Bs[r * BN + innerColB] =
                (globalRow < K && globalCol < N) ? B[(long long)r * N + innerColB] : 0.0f;
        }

        __syncthreads();
        // Avançar posição de A e B para a próxima passada.
        A += BK;
        B += (long long)BK * N;

        // Realiza as consultas a memória compartilhada e preenchimento do acumulador com unroll, executando essas consultas em paralelo
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                regM[i] = As[(threadRow * TM + i) * BK + k];
            #pragma unroll
            for (int j = 0; j < TN; ++j)
                regN[j] = Bs[k * BN + threadCol * TN + j];
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i * TN + j] += regM[i] * regN[j];
            }
        }
        __syncthreads();
    }

    // Preenche o bloco de C pelo qual a thread é responsável com os valores do acumulador
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        int row = threadRow * TM + i;
        if (blockIdx.y * BM + row < M) {
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                int col = threadCol * TN + j;
                if (blockIdx.x * BN + col < N)
                    C[(long long)row * N + col] = acc[i * TN + j];
            }
        }
    }
}
"""

_matmul_kernel = cp.RawKernel(_MATMUL_KERNEL_CODE, "matmul_smem")


def custom_matmul_smem(A: cp.ndarray, B: cp.ndarray):
     # Valores utilizados para fazer o 2D-Tilling. BM, BN, BK definem as dimensões de leitura. TM e TN definem quanto cada thread processa da saída.
    _BM, _BN, _BK, _TM, _TN = 128, 128, 8, 8, 8
    _MAX_GRID_Z = 65535 #Tamanho máximo da dimensão Z do grid. Limita o tamanho de matrix que podemos processar simultaneamente.
    if A.ndim < 2 or B.ndim < 2:
        raise ValueError("A e B precisam ter pelo menos 2 dimensões")

    M, K = A.shape[-2:] # As dimensões da multiplicação em si vem das duas últimas dimensões de A e B
    if K != B.shape[-2]:
        raise ValueError(f"Dimensões incompatíveis: A {A.shape} x B {B.shape}")
    N = B.shape[-1]

    batch_shape = tuple(np.broadcast_shapes(A.shape[:-2], B.shape[:-2])) #O formato do batch depende das outras dimensões (Sem contar as duas últimas)
    BATCH = math.prod(batch_shape) 
    output_shape = batch_shape + (M, N)

    if BATCH == 0 or M == 0 or N == 0:
        return cp.zeros(output_shape, dtype=cp.float32)

    # Converte para um array contínuo, evitando problema com operações de transposição.
    A = cp.ascontiguousarray(A, dtype=cp.float32)
    B = cp.ascontiguousarray(B, dtype=cp.float32)

    # Formata os arrays e retorna o tamnho do stride de cada Matrix (A e B) a serem multiplicadas
    def prep(X, rows, cols):
        if X.ndim == 2:
            return X, 0
        if X.shape[:-2] != batch_shape:
            X = cp.ascontiguousarray(cp.broadcast_to(X, batch_shape + (rows, cols)))
        return X.reshape(BATCH, rows, cols), rows * cols

    A3, sA = prep(A, M, K)
    B3, sB = prep(B, K, N)

    # Inícia um Array de saída C
    C = cp.empty((BATCH, M, N), dtype=cp.float32)

    # Calcula a quantidade de threads, pela dimensão do bloco de leitura dividido pela dimensão de escrita por thread.
    block_dim = ((_BM * _BN) // (_TM * _TN), 1, 1) 

    # grid.z é limitado a 65535: processa o batch em blocos
    for start in range(0, BATCH, _MAX_GRID_Z):
        n = min(_MAX_GRID_Z, BATCH - start)
        grid_dim = ((N + _BN - 1) // _BN, (M + _BM - 1) // _BM, n)
        a_chunk = A3 if sA == 0 else A3[start:start + n]
        b_chunk = B3 if sB == 0 else B3[start:start + n]
        _matmul_kernel(
            grid_dim, block_dim,
            (a_chunk, b_chunk, C[start:start + n],
             cp.int32(M), cp.int32(N), cp.int32(K),
             cp.int64(sA), cp.int64(sB)),
        )
    return C.reshape(output_shape)

_SQRT_KERNEL_CODE = r"""
extern "C" __global__
void sqrt_kernel(const float* __restrict__ A, float* B, long long N) {
    long long idx = threadIdx.x + (long long)blockIdx.x * blockDim.x;
    long long stride = (long long)blockDim.x * gridDim.x;

    for (long long i = idx; i < N; i += stride) {
        B[i] = sqrtf(A[i]);
    }
}
"""
_sqrt_kernel = cp.RawKernel(_SQRT_KERNEL_CODE, "sqrt_kernel")

def custom_sqrt(A: cp.ndarray):
    if(isinstance(A, (float, int))):
        return math.sqrt(A)

    A = cp.ascontiguousarray(cp.asarray(A, dtype=cp.float32))
    N = A.size
    B = cp.empty_like(A)
    if N == 0:
        return B

    # Configure 2D thread block and grid dimensions
    BLOCK_SIZE = 256 # Múltiplo de 32 para tomar proveito dos Warps
    GRID_SIZE = min((N + BLOCK_SIZE - 1) // BLOCK_SIZE, 256) # Prioriza trabalho por thread ao invés de thread por trabalho
    block_dim = (BLOCK_SIZE, 1, 1)
    grid_dim = (
        (GRID_SIZE),
        1,
        1
    )
    _sqrt_kernel(
        grid_dim, 
        block_dim,
        (A, B, cp.int64(N))
    )

    return B

_exp_KERNEL_CODE = r"""
extern "C" __global__
void exp_kernel(const float* __restrict__ A, float* B, long long N) {
    long long idx = threadIdx.x + (blockIdx.x * blockDim.x);
    long long stride = (blockDim.x * gridDim.x);

    for (int i = idx; i < N; i += stride){
        B[i] = expf(A[i]);
    }
}
"""
_exp_kernel = cp.RawKernel(_exp_KERNEL_CODE, "exp_kernel")

def custom_exp(A: cp.ndarray):
    # Matrix dimensions: A (M x K), B (K x N) -> C (M x N)
    A = cp.ascontiguousarray(cp.asarray(A, dtype=cp.float32))
    N = A.size
    B = cp.empty_like(A)
    if N == 0:
        return B

    # Configure 2D thread block and grid dimensions
    BLOCK_SIZE = 256 # Múltiplo de 32 para tomar proveito dos Warps
    GRID_SIZE = min((N + BLOCK_SIZE - 1) // BLOCK_SIZE, 256) # Prioriza trabalho por thread ao invés de thread por trabalho
    block_dim = (BLOCK_SIZE, 1, 1)
    grid_dim = (
        (GRID_SIZE),
        1,
        1
    )
    _exp_kernel(
        grid_dim, 
        block_dim,
        (A, B, N)
    )
    return B

#==================== Cupy

def matmul(*args, **kwargs):
    if custom_kernel:
        return custom_matmul_smem(*args)
    return cp.matmul(*args, **kwargs)

def sqrt(*args, **kwargs):
    if custom_kernel:
        return custom_sqrt(*args)
    return cp.sqrt(*args, **kwargs)

def exp(*args, **kwargs):
    if custom_kernel:
        return custom_exp(*args)
    return cp.exp(*args, **kwargs)

def fromfile(*args, **kwargs):
    return cp.fromfile(*args, **kwargs)

def array(*args, **kwargs):
    return cp.array(*args, **kwargs)

def linalg_norm(*args, **kwargs):
    return cp.linalg.norm(*args, **kwargs)

def mean(*args, **kwargs):
    return cp.mean(*args, **kwargs)
    
def diff(*args, **kwargs):
    return cp.diff(*args, **kwargs)

def random_randint(*args, **kwargs):
    return cp.random.randint(*args, **kwargs)

def random_randn(*args, **kwargs):
    return cp.random.randn(*args, **kwargs)

def stack(*args, **kwargs):
    return cp.stack(*args, **kwargs)

def ones(*args, **kwargs):
    return cp.ones(*args, **kwargs)

def zeros(*args, **kwargs):
    return cp.zeros(*args, **kwargs)

def max(*args, **kwargs):
    return cp.max(*args, **kwargs)

def log(*args, **kwargs):
    return cp.log(*args, **kwargs)

def sum(*args, **kwargs):
    return cp.sum(*args, **kwargs)

def arange(*args, **kwargs):
    return cp.arange(*args, **kwargs)

def zeros_like(*args, **kwargs):
    return cp.zeros_like(*args, **kwargs)

def var(*args, **kwargs):
    return cp.var(*args, **kwargs)

def subtract(*args, **kwargs):
    return cp.subtract(*args, **kwargs)

def add_at(*args, **kwargs):
    return cp.add.at(*args, **kwargs)

def triu(*args, **kwargs):
    return cp.triu(*args, **kwargs)

def random_choice(*args, **kwargs):
    return cp.random.choice(*args, **kwargs)

def concatenate(*args, **kwargs):
    return cp.concatenate(*args, **kwargs)

def maximum(*args, **kwargs):
    return cp.maximum(*args, **kwargs)

uint16 = cp.uint16
int64 = cp.int64
float32 = cp.float32
ndarray = cp.ndarray
