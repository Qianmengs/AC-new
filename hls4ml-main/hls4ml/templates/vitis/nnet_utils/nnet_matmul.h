#ifndef NNET_MATMUL_H_
#define NNET_MATMUL_H_



namespace nnet {

// 基类 config
struct matmul_config {
    static const unsigned M = 1;
    static const unsigned N = 1;
    static const unsigned K = 1;
    static const unsigned reuse_factor = 1;
    static const bool transpose_a = false;
    static const bool transpose_b = false;
};

// A(i,k) 访问（支持转置）
template<class TA, typename CONFIG_T>
TA getA(const TA A[CONFIG_T::M][CONFIG_T::K], int i, int k) {
#pragma HLS INLINE
    if (CONFIG_T::transpose_a) return A[k][i];
    return A[i][k];
}

// B(k,j) 访问（支持转置）
template<class TB, typename CONFIG_T>
TB getB(const TB B[CONFIG_T::K][CONFIG_T::N], int k, int j) {
#pragma HLS INLINE
    if (CONFIG_T::transpose_b) return B[j][k];
    return B[k][j];
}

// 二输入 MatMul
template<class TA, class TB, class TC, typename CONFIG_T>
void matmul(
    const TA A[CONFIG_T::M][CONFIG_T::K],
    const TB B[CONFIG_T::K][CONFIG_T::N],
    TC       C[CONFIG_T::M][CONFIG_T::N]
) {
#pragma HLS INLINE off

    const int RF = (CONFIG_T::reuse_factor < 1) ? 1 : CONFIG_T::reuse_factor;
    const int K_CHUNK = (CONFIG_T::K + RF - 1) / RF;

    for (int i = 0; i < (int)CONFIG_T::M; i++) {
        for (int j = 0; j < (int)CONFIG_T::N; j++) {
#pragma HLS PIPELINE II=1
            // 累加器建议更宽：工程上应由 config 控制，这里给出安全基线
            ap_fixed<32, 12> acc = 0;

            for (int r = 0; r < RF; r++) {
                for (int kk = 0; kk < K_CHUNK; kk++) {
#pragma HLS UNROLL factor=1
                    int k = r * K_CHUNK + kk;
                    if (k < (int)CONFIG_T::K) {
                        acc += (ap_fixed<32, 12>)getA<TA, CONFIG_T>(A, i, k) *
                               (ap_fixed<32, 12>)getB<TB, CONFIG_T>(B, k, j);
                    }
                }
            }
            C[i][j] = (TC)acc;
        }
    }
}

} // namespace nnet

#endif
