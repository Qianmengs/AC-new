#ifndef NNET_MULTI_HEAD_ATTENTION_H_
#define NNET_MULTI_HEAD_ATTENTION_H_

#include "nnet_activation.h"
#include "nnet_dense.h"

namespace nnet {

struct multi_head_attention_config {
    static const unsigned query_length = 1;
    static const unsigned key_length = 1;
    static const unsigned input_dim = 1;
    static const unsigned output_dim = 1;
    static const unsigned num_heads = 1;
    static const unsigned key_dim = 1;
    static const unsigned value_dim = 1;
    static const unsigned query_proj_size = num_heads * key_dim;
    static const unsigned value_proj_size = num_heads * value_dim;
    static const unsigned score_size = num_heads * query_length * key_length;
    static constexpr float inverse_sqrt_key_dim = 1.0f;

    typedef float query_t;
    typedef float key_t;
    typedef float value_t;
    typedef float score_t;
    typedef float attention_t;
    typedef float context_t;
    typedef float score_accum_t;
    typedef float context_accum_t;

    typedef float query_weight_t;
    typedef float query_bias_t;
    typedef float key_weight_t;
    typedef float key_bias_t;
    typedef float value_weight_t;
    typedef float value_bias_t;
    typedef float output_weight_t;
    typedef float output_bias_t;

    typedef void query_dense_config;
    typedef void key_dense_config;
    typedef void value_dense_config;
    typedef void output_dense_config;
    typedef void softmax_config;
};

template <class query_input_T, class key_input_T, class value_input_T, class output_T, typename CONFIG_T>
void multi_head_attention(
    query_input_T query[CONFIG_T::query_length * CONFIG_T::input_dim],
    key_input_T key[CONFIG_T::key_length * CONFIG_T::input_dim],
    value_input_T value[CONFIG_T::key_length * CONFIG_T::input_dim],
    output_T output[CONFIG_T::query_length * CONFIG_T::output_dim],
    typename CONFIG_T::query_weight_t query_weight[CONFIG_T::input_dim * CONFIG_T::query_proj_size],
    typename CONFIG_T::query_bias_t query_bias[CONFIG_T::query_proj_size],
    typename CONFIG_T::key_weight_t key_weight[CONFIG_T::input_dim * CONFIG_T::query_proj_size],
    typename CONFIG_T::key_bias_t key_bias[CONFIG_T::query_proj_size],
    typename CONFIG_T::value_weight_t value_weight[CONFIG_T::input_dim * CONFIG_T::value_proj_size],
    typename CONFIG_T::value_bias_t value_bias[CONFIG_T::value_proj_size],
    typename CONFIG_T::output_weight_t output_weight[CONFIG_T::value_proj_size * CONFIG_T::output_dim],
    typename CONFIG_T::output_bias_t output_bias[CONFIG_T::output_dim]
) {
    #pragma HLS INLINE off

    typename CONFIG_T::query_t query_projected[CONFIG_T::query_length * CONFIG_T::query_proj_size];
    typename CONFIG_T::key_t key_projected[CONFIG_T::key_length * CONFIG_T::query_proj_size];
    typename CONFIG_T::value_t value_projected[CONFIG_T::key_length * CONFIG_T::value_proj_size];
    typename CONFIG_T::score_t score_buffer[CONFIG_T::score_size];
    typename CONFIG_T::attention_t attention_buffer[CONFIG_T::score_size];
    typename CONFIG_T::context_t context_buffer[CONFIG_T::query_length * CONFIG_T::value_proj_size];

    for (unsigned q_idx = 0; q_idx < CONFIG_T::query_length; q_idx++) {
        nnet::dense<query_input_T, typename CONFIG_T::query_t, typename CONFIG_T::query_dense_config>(
            &query[q_idx * CONFIG_T::input_dim],
            &query_projected[q_idx * CONFIG_T::query_proj_size],
            query_weight,
            query_bias
        );
    }

    for (unsigned k_idx = 0; k_idx < CONFIG_T::key_length; k_idx++) {
        nnet::dense<key_input_T, typename CONFIG_T::key_t, typename CONFIG_T::key_dense_config>(
            &key[k_idx * CONFIG_T::input_dim],
            &key_projected[k_idx * CONFIG_T::query_proj_size],
            key_weight,
            key_bias
        );
        nnet::dense<value_input_T, typename CONFIG_T::value_t, typename CONFIG_T::value_dense_config>(
            &value[k_idx * CONFIG_T::input_dim],
            &value_projected[k_idx * CONFIG_T::value_proj_size],
            value_weight,
            value_bias
        );
    }

    for (unsigned head = 0; head < CONFIG_T::num_heads; head++) {
        for (unsigned q_idx = 0; q_idx < CONFIG_T::query_length; q_idx++) {
            for (unsigned k_idx = 0; k_idx < CONFIG_T::key_length; k_idx++) {
                #pragma HLS PIPELINE II=1
                typename CONFIG_T::score_accum_t accum = 0;
                for (unsigned dim = 0; dim < CONFIG_T::key_dim; dim++) {
                    const unsigned q_offset = q_idx * CONFIG_T::query_proj_size + head * CONFIG_T::key_dim + dim;
                    const unsigned k_offset = k_idx * CONFIG_T::query_proj_size + head * CONFIG_T::key_dim + dim;
                    typename CONFIG_T::score_accum_t q_value = query_projected[q_offset];
                    typename CONFIG_T::score_accum_t k_value = key_projected[k_offset];
                    accum += k_value * (q_value * typename CONFIG_T::score_accum_t(CONFIG_T::inverse_sqrt_key_dim));
                }
                const unsigned score_index = (head * CONFIG_T::query_length + q_idx) * CONFIG_T::key_length + k_idx;
                score_buffer[score_index] = typename CONFIG_T::score_t(accum);
            }
        }
    }

    nnet::softmax_multidim<typename CONFIG_T::score_t, typename CONFIG_T::attention_t, typename CONFIG_T::softmax_config>(
        score_buffer, attention_buffer
    );

    for (unsigned q_idx = 0; q_idx < CONFIG_T::query_length; q_idx++) {
        for (unsigned head = 0; head < CONFIG_T::num_heads; head++) {
            for (unsigned dim = 0; dim < CONFIG_T::value_dim; dim++) {
                #pragma HLS PIPELINE II=1
                typename CONFIG_T::context_accum_t accum = 0;
                for (unsigned k_idx = 0; k_idx < CONFIG_T::key_length; k_idx++) {
                    const unsigned score_index = (head * CONFIG_T::query_length + q_idx) * CONFIG_T::key_length + k_idx;
                    const unsigned value_index = k_idx * CONFIG_T::value_proj_size + head * CONFIG_T::value_dim + dim;
                    accum += attention_buffer[score_index] * value_projected[value_index];
                }
                const unsigned context_index = q_idx * CONFIG_T::value_proj_size + head * CONFIG_T::value_dim + dim;
                context_buffer[context_index] = typename CONFIG_T::context_t(accum);
            }
        }
    }

    for (unsigned q_idx = 0; q_idx < CONFIG_T::query_length; q_idx++) {
        nnet::dense<typename CONFIG_T::context_t, output_T, typename CONFIG_T::output_dense_config>(
            &context_buffer[q_idx * CONFIG_T::value_proj_size],
            &output[q_idx * CONFIG_T::output_dim],
            output_weight,
            output_bias
        );
    }
}

} // namespace nnet

#endif
