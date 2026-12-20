// 行优先的 A[M,K] 乘 B[K,N]，结果写入 C[M,N]。TILE 由编译选项指定。
extern "C" __global__ void naive(const float* A, const float* B, float* C,
                                 int M, int K, int N) {
    // 线程的 x 坐标选列，y 坐标选行。一个线程负责一个输出元素。
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;

    float sum = 0.0f;
    for (int p = 0; p < K; ++p) {
        sum += A[row * K + p] * B[p * N + col];
    }
    C[row * N + col] = sum;
}


extern "C" __global__ void tiled(const float* A, const float* B, float* C,
                                 int M, int K, int N) {
    // 同一线程块共用两块小矩阵。每个线程仍然只负责 C 中的一个数。
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;
    float sum = 0.0f;

    for (int base = 0; base < K; base += TILE) {
        // 每个线程各搬一个 A 和 B 的元素。边界外填零，所有线程都参加同步。
        As[ty][tx] = (row < M && base + tx < K) ? A[row * K + base + tx] : 0.0f;
        Bs[ty][tx] = (base + ty < K && col < N) ? B[(base + ty) * N + col] : 0.0f;
        __syncthreads();

        // 读取共享内存中的一行和一列，累加这一段点积。
        #pragma unroll
        for (int p = 0; p < TILE; ++p) {
            sum += As[ty][p] * Bs[p][tx];
        }
        // 等所有线程读完，下一轮才能覆盖这一对小矩阵。
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = sum;
}


// 16 × 8 个线程合作算 64 × 64 个输出，每个线程在寄存器里维护 8 × 4 个累加值。
extern "C" __global__ void register_tile(const float* A, const float* B, float* C,
                                         int M, int K, int N) {
    __shared__ float As[64][33];  // 每行多留一格，错开相邻行的共享内存地址。
    __shared__ float Bs[32][64];
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * 16 + tx;
    int row0 = blockIdx.y * 64;
    int col0 = blockIdx.x * 64;
    float acc[8][4] = {};

    for (int base = 0; base < K; base += 32) {
        // A 块和 B 块各有 2048 个数，128 个线程每人从每块搬 16 个。
        for (int pos = tid; pos < 2048; pos += 128) {
            int ar = pos / 32, ak = pos % 32;
            int bk = pos / 64, bc = pos % 64;
            As[ar][ak] = (row0 + ar < M && base + ak < K)
                ? A[(row0 + ar) * K + base + ak] : 0.0f;
            Bs[bk][bc] = (base + bk < K && col0 + bc < N)
                ? B[(base + bk) * N + col0 + bc] : 0.0f;
        }
        __syncthreads();

        // 取 8 个 A 值、4 个 B 值，两两相乘并累加，得到 32 次乘加。
        #pragma unroll 4
        for (int p = 0; p < 32; ++p) {
            float left[8], right[4];
            #pragma unroll
            for (int i = 0; i < 8; ++i) left[i] = As[ty + 8 * i][p];
            #pragma unroll
            for (int j = 0; j < 4; ++j) right[j] = Bs[p][tx + 16 * j];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] += left[i] * right[j];
            }
        }
        __syncthreads();
    }

    // 线程之间交错分工，每个输出位置只写一次。
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int row = row0 + ty + 8 * i;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int col = col0 + tx + 16 * j;
            if (row < M && col < N) C[row * N + col] = acc[i][j];
        }
    }
}
