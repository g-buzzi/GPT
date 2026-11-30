import cupy as cp
import numpy as np
import os
import math

custom_kernel = os.environ.get('GPTCustomKernel', False) == "True"
print(f"using custom_kernel: {custom_kernel}")


# ================== Custom Kernels

def custom_matmul_smem(A: cp.ndarray, B: cp.ndarray):
    kernel_code = """
    
    #define TILE 32

    extern "C" __global__ void matmul_smem(float *A, float *B, float *C, int M, int N, int K) {
        __shared__ float As[TILE][TILE]; // Creates shared memory for the 32x32 block from A
        __shared__ float Bs[TILE][TILE]; // Creates shared memory for the 32x32 block from B

        int row = blockIdx.y * TILE + threadIdx.y; // Decides wich row of C this thread calculates
        int col = blockIdx.x * TILE + threadIdx.x; // Decides wich column of C this thread calculates
        float sum = 0.0f;

        for (int t = 0; t < K; t += TILE) {
            // Cooperative load: each thread loads one element
            // Creates a loading request, that gets bundled for all threads
            As[threadIdx.y][threadIdx.x] = A[row * K + t + threadIdx.x];
            Bs[threadIdx.y][threadIdx.x] = B[(t + threadIdx.y) * N + col];
            __syncthreads(); // Syncs, so that all of As and Bs has loaded

            // Compute from shared memory
            for (int k = 0; k < TILE; k++)
                sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
            __syncthreads();
        }
        C[row * N + col] = sum;
    }"""
    matmul_kernel = cp.RawKernel(kernel_code, 'matmul_smem')
    # Matrix dimensions: A (M x K), B (K x N) -> C (M x N)
    M = A.shape[0]
    K = A.shape[1]
    if K != B.shape[0]:
        raise Exception("Matrix multiplication with different factors")
    N = B.shape[1]

    C = cp.zeros((M, N), dtype=np.float32)

    # Configure 2D thread block and grid dimensions
    BLOCK_SIZE = 32
    block_dim = (BLOCK_SIZE, BLOCK_SIZE, 1)
    grid_dim = (
        (N + BLOCK_SIZE - 1) // BLOCK_SIZE,
        (M + BLOCK_SIZE - 1) // BLOCK_SIZE,
        1
    )
    matmul_kernel(
        grid_dim, 
        block_dim,
        (A, B, C, M, N, K)
    )
    return C

def custom_matmul_smem_2(A: cp.ndarray, B: cp.ndarray):
    kernel_code = """
    
    #define BM 64
    #define BN 64
    #define BK 8
    #define TM 8 

    extern "C" __global__ void matmul_smem(float *A, float *B, float *C, int M, int N, int K) {
        __shared__ float As[BM * BK];
        __shared__ float Bs[BK * BN];

        const int threadCol = threadIdx.x % BN; 
        const int threadRow = threadIdx.x / BN;

        A += blockIdx.y * BM * K ;
        B += blockIdx.x * BN;
        C += blockIdx.y * BM * N + blockIdx.x * BN;

        // With these sizes BM*BK == BK*BN == blockDim.x, one element per thread each.
        const int innerColA = threadIdx.x % BK, innerRowA = threadIdx.x / BK;
        const int innerColB = threadIdx.x % BN, innerRowB = threadIdx.x / BN;

        float acc[TM] = {0.0f};
        for (int bk = 0; bk < K; bk += BK) {
            As[innerRowA * BK + innerColA] = A[innerRowA * K + innerColA];
            Bs[innerRowB * BN + innerColB] = B[innerRowB * N + innerColB];
            __syncthreads();
            A += BK;
            B += BK * N;

            for (int k = 0; k < BK; ++k) {
            const float b = Bs[k * BN + threadCol];        // one load, reused TM times
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                acc[i] += As[(threadRow * TM + i) * BK + k] * b;
            }
            __syncthreads();
        }
        for (int i = 0; i < TM; ++i) {
            float* c = &C[(threadRow * TM + i) * N + threadCol];
            *c = acc[i];
        }
}"""
    matmul_kernel = cp.RawKernel(kernel_code, 'matmul_smem')
    # Matrix dimensions: A (M x K), B (K x N) -> C (M x N)
    M = A.shape[0]
    K = A.shape[1]
    if K != B.shape[0]:
        raise Exception("Matrix multiplication with different factors")
    N = B.shape[1]

    C = cp.zeros((M, N), dtype=np.float32)

    # Configure 2D thread block and grid dimensions
    BM = 64
    BN = BM
    BK = 8
    TM = 8 
#Launch: block (BM*BN/TM), grid (N/BN, M/BM). Not executed here.
    block_dim = (
        ((BM*BN) + TM -1) // TM, 1, 1)
    grid_dim = (
        ( (N + BN -1) // BN ),
        ( (M + BM - 1) // BM),
        1
    )
    matmul_kernel(
        grid_dim, 
        block_dim,
        (A, B, C, M, N, K)
    )
    return C

def custom_matmul_smem_3(A: cp.ndarray, B: cp.ndarray):
    kernel_code = """
    
    #define BM 128
    #define BN 128
    #define BK 8
    #define TM 8 
    #define TN 8

    extern "C" __global__ void matmul_smem(float *A, float *B, float *C, int M, int N, int K) {
        constexpr int NT = (BM * BN) / (TM * TN);          // threads per block
        __shared__ float As[BM * BK];
        __shared__ float Bs[BK * BN];

        const int threadCol = threadIdx.x % (BN / TN);
        const int threadRow = threadIdx.x / (BN / TN);
        
        A += (blockIdx.y * BM * K) + (blockIdx.z * M * K);
        B += (blockIdx.x * BN) + (blockIdx.z * N * K);
        C +=  (blockIdx.y * BM * N) + (blockIdx.x * BN) + (blockIdx.z * M * N);

        const int innerRowA = threadIdx.x / BK, innerColA = threadIdx.x % BK;
        constexpr int strideA = NT / BK;                   // rows of A per pass
        const int innerRowB = threadIdx.x / BN, innerColB = threadIdx.x % BN;
        constexpr int strideB = NT / BN;                   // rows of B per pass

        float acc[TM * TN] = {0.0f};
        float regM[TM], regN[TN];

        for (int bk = 0; bk < K; bk += BK) {
            for (int off = 0; off < BM; off += strideA)
            As[(innerRowA + off) * BK + innerColA] = A[(innerRowA + off) * K + innerColA];
            for (int off = 0; off < BK; off += strideB)
            Bs[(innerRowB + off) * BN + innerColB] = B[(innerRowB + off) * N + innerColB];
            __syncthreads();
            A += BK;
            B += BK * N;

            #pragma unroll
            for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int i = 0; i < TM; ++i) regM[i] = As[(threadRow * TM + i) * BK + k];
            #pragma unroll
            for (int j = 0; j < TN; ++j) regN[j] = Bs[k * BN + threadCol * TN + j];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                acc[i * TN + j] += regM[i] * regN[j];      // TM*TN FMAs from TM+TN loads
            }
            __syncthreads();
        }

        #pragma unroll
        for (int i = 0; i < TM; ++i)
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
            float* c = &C[(threadRow * TM + i) * N + threadCol * TN + j];
            *c = acc[i * TN + j];
            }
    }"""
    matmul_kernel = cp.RawKernel(kernel_code, 'matmul_smem')
    # Matrix dimensions: A (M x K), B (K x N) -> C (M x N)

    M = A.shape[-2]
    K = A.shape[-1]
    if K != B.shape[-2]:
        raise Exception("Matrix multiplication with different factors")
    N = B.shape[-1]

    BATCH = list(A.shape[:-2])
    BATCH = math.prod(BATCH)
    output_shape = list(A.shape[:-2]) + [ M ] + [ N ]

    C = cp.zeros(output_shape, dtype=np.float32)

    # Configure 2D thread block and grid dimensions
    BM = 128
    BN = BM
    BK = 8
    TM = 8 
    TN = 8
#Launch: block (BM*BN/TM), grid (N/BN, M/BM). Not executed here.
    block_dim = (
        ((BM*BN) + (TM*TN)  -1) // (TM*TN), 1, 1)
    grid_dim = (
        ( (N + BN -1) // BN ),
        ( (M + BM - 1) // BM),
        BATCH
    )
    matmul_kernel(
        grid_dim, 
        block_dim,
        (A, B, C, M, N, K)
    )
    return C

def custom_sqrt(A: cp.ndarray):
    kernel_code = """
    extern "C" __global__ void sqrt_kernel(float *A, float *B, int N) {
        int idx = threadIdx.x + (blockIdx.x * blockDim.x);
        int stride = (blockDim.x * gridDim.x);

        for (int i = idx; i < N; i += stride){
            B[i] = sqrtf(A[threadIdx.x]);
        }
    }"""
    if(isinstance(A, (float, int))):
        return math.sqrt(A)

    sqrt_kernel = cp.RawKernel(kernel_code, 'sqrt_kernel')
    N = [i for i in A.shape]
    N = math.prod(N)
    B = cp.zeros(A.shape, dtype=np.float32)

    # Configure 2D thread block and grid dimensions
    BLOCK_SIZE = 32
    GRID_SIZE = 256
    block_dim = (BLOCK_SIZE, 1, 1)
    grid_dim = (
        (GRID_SIZE),
        1,
        1
    )
    sqrt_kernel(
        grid_dim, 
        block_dim,
        (A, B, N)
    )
    return B

def custom_exp(A: cp.ndarray):
    kernel_code = """
    extern "C" __global__ void exp_kernel(float *A, float *B, int N) {
        int idx = threadIdx.x + (blockIdx.x * blockDim.x);
        int stride = (blockDim.x * gridDim.x);

        for (int i = idx; i < N; i += stride){
            B[i] = expf(A[threadIdx.x]);
        }
    }"""
    exp_kernel = cp.RawKernel(kernel_code, 'exp_kernel')
    # Matrix dimensions: A (M x K), B (K x N) -> C (M x N)
    M = A.shape[0]
    N = A.shape[1]

    B = cp.zeros((M, N), dtype=np.float32)

    # Configure 2D thread block and grid dimensions
    BLOCK_SIZE = 32
    GRID_SIZE = 256
    block_dim = (BLOCK_SIZE, 1, 1)
    grid_dim = (
        (GRID_SIZE),
        1,
        1
    )
    exp_kernel(
        grid_dim, 
        block_dim,
        (A, B, M * N)
    )
    return B

#==================== Cupy

def matmul(*args, **kwargs):
    if custom_kernel:
        return custom_matmul_smem_3(*args)
    #return custom_matmul_smem(*args)
    return cp.matmul(*args, **kwargs)

def sqrt(*args, **kwargs):
    #if custom_kernel:
    #    return custom_sqrt(*args)
    return cp.sqrt(*args, **kwargs)

def exp(*args, **kwargs):
    #if custom_kernel:
    #    return custom_exp(*args)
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
