#ifndef NNET_MATMUL_H_
#define NNET_MATMUL_H_

#include "nnet_common.h"

namespace nnet {

struct matmul_config {
    static const unsigned M = 1;
    static const unsigned N = 1;
    static const unsigned K = 1;
    static const unsigned reuse_factor = 1;
    static const bool transpose_a = false;
    static const bool transpose_b = false;
    typedef float accum_t;
};

template <class input1_T, typename CONFIG_T>
input1_T get_input1(input1_T input1[CONFIG_T::M * CONFIG_T::K], unsigned row, unsigned col) {
    #pragma HLS INLINE

    if (CONFIG_T::transpose_a) {
        return input1[col * CONFIG_T::M + row];
    }

    return input1[row * CONFIG_T::K + col];
}

template <class input2_T, typename CONFIG_T>
input2_T get_input2(input2_T input2[CONFIG_T::K * CONFIG_T::N], unsigned row, unsigned col) {
    #pragma HLS INLINE

    if (CONFIG_T::transpose_b) {
        return input2[col * CONFIG_T::K + row];
    }

    return input2[row * CONFIG_T::N + col];
}

template <class input1_T, class input2_T, class result_T, typename CONFIG_T>
void matmul(
    input1_T input1[CONFIG_T::M * CONFIG_T::K],
    input2_T input2[CONFIG_T::K * CONFIG_T::N],
    result_T output[CONFIG_T::M * CONFIG_T::N]
) {
    RowLoop:
    for (unsigned i = 0; i < CONFIG_T::M; i++) {
        ColLoop:
        for (unsigned j = 0; j < CONFIG_T::N; j++) {
            #pragma HLS PIPELINE II=1
            typename CONFIG_T::accum_t acc = 0;

            ProductLoop:
            for (unsigned k = 0; k < CONFIG_T::K; k++) {
                acc += static_cast<typename CONFIG_T::accum_t>(get_input1<input1_T, CONFIG_T>(input1, i, k)) *
                       static_cast<typename CONFIG_T::accum_t>(get_input2<input2_T, CONFIG_T>(input2, k, j));
            }

            output[i * CONFIG_T::N + j] = static_cast<result_T>(acc);
        }
    }
}

} // namespace nnet

#endif
