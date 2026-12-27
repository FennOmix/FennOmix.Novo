// CUDA implementation of FoxNovo's precursor-mass-constrained DP beam decoder.
//
// One CUDA thread decodes one spectrum: every spectrum's beam search (top_k
// beams, positions 0..L-1, precursor-mass checks at min_length..max_length)
// is independent, so a whole file of predicted logits can be decoded in
// parallel in a single kernel launch.  The algorithm mirrors
// decoders/dp_decoder.py::find_top_k_seqs_core exactly.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace {

__device__ __forceinline__ bool is_used(const int* used, int idx) {
    return ((used[idx >> 5] >> (idx & 31)) & 1) != 0;
}

__device__ __forceinline__ void mark_used(int* used, int idx) {
    used[idx >> 5] |= (1u << (idx & 31));
}

__device__ __forceinline__ void clear_used(int* used, int words) {
    for (int w = 0; w < words; ++w) {
        used[w] = 0;
    }
}

__global__ void dp_decode_kernel(
    const float* __restrict__ log_probs,       // [B, L, V]
    const float* __restrict__ precursor_mass,  // [B]
    const float* __restrict__ idx2mass,        // [V]
    const int* __restrict__ target_lengths,    // [NT]
    int B,
    int L,
    int V,
    int NT,
    int top_k,
    int top_k_output,
    int eos_idx,
    float mass_tol,
    float ppm,
    double water_mw,
    int max_pool,
    int used_words,
    // workspace (all [B, ...])
    int8_t* pool_seqs,
    float* pool_scores,
    int8_t* curr_seqs,
    int8_t* new_seqs,
    int* topk_idx,
    int* best_v,
    float* combined,
    int* top_idxes,
    float* cum_log,
    float* new_cum_log,
    float* cum_mass,
    float* new_cum_mass,
    int* used,
    // outputs
    int8_t* out_seqs,
    float* out_scores,
    int* out_counts) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) {
        return;
    }

    const float* lp = log_probs + static_cast<size_t>(b) * L * V;
    const float pm = precursor_mass[b];

    int8_t* pool_seqs_b = pool_seqs + static_cast<size_t>(b) * max_pool * L;
    float* pool_scores_b = pool_scores + static_cast<size_t>(b) * max_pool;
    int8_t* cur_ptr = curr_seqs + static_cast<size_t>(b) * top_k * L;
    int8_t* nxt_ptr = new_seqs + static_cast<size_t>(b) * top_k * L;
    int* topk_idx_b = topk_idx + static_cast<size_t>(b) * top_k;
    int* best_v_b = best_v + static_cast<size_t>(b) * top_k;
    float* combined_b = combined + static_cast<size_t>(b) * top_k * top_k;
    int* top_idxes_b = top_idxes + static_cast<size_t>(b) * top_k;
    float* cl = cum_log + static_cast<size_t>(b) * top_k;
    float* ncl = new_cum_log + static_cast<size_t>(b) * top_k;
    float* cm = cum_mass + static_cast<size_t>(b) * top_k;
    float* ncm = new_cum_mass + static_cast<size_t>(b) * top_k;
    int* used_b = used + static_cast<size_t>(b) * used_words;
    int8_t* out_seqs_b = out_seqs + static_cast<size_t>(b) * top_k_output * L;
    float* out_scores_b = out_scores + static_cast<size_t>(b) * top_k_output;

    // ---- first residue: top_k tokens at position 0 -------------------------
    clear_used(used_b, used_words);
    for (int k = 0; k < top_k; ++k) {
        float best = -INFINITY;
        int bi = -1;
        for (int v = 0; v < V; ++v) {
            if (is_used(used_b, v)) {
                continue;
            }
            const float val = lp[v];
            if (bi < 0 || val > best) {
                best = val;
                bi = v;
            }
        }
        topk_idx_b[k] = bi;
        mark_used(used_b, bi);
    }
    for (int k = 0; k < top_k; ++k) {
        int8_t* row = cur_ptr + k * L;
        for (int l = 0; l < L; ++l) {
            row[l] = 0;
        }
        const int tid = topk_idx_b[k];
        row[0] = static_cast<int8_t>(tid);
        cl[k] = lp[tid];
        cm[k] = idx2mass[tid];
    }

    int pool_ptr = 0;

    for (int i_aa = 1; i_aa < L; ++i_aa) {
        bool is_target = false;
        for (int t = 0; t < NT; ++t) {
            if (target_lengths[t] == i_aa) {
                is_target = true;
                break;
            }
        }
        if (is_target) {
            const float log_eos = lp[i_aa * V + eos_idx];
            for (int k = 0; k < top_k; ++k) {
                const double total_mass = static_cast<double>(cm[k]) + static_cast<double>(water_mw);
                const double mass_diff = total_mass - static_cast<double>(pm);
                const int delta_tol = static_cast<int>(nearbyint(mass_diff));
                if (fabs(static_cast<double>(delta_tol)) > static_cast<double>(mass_tol)) {
                    continue;
                }
                const double theo_mass = static_cast<double>(pm) + static_cast<double>(delta_tol);
                const double current_ppm = fabs(total_mass - theo_mass) / theo_mass * 1e6;
                if (current_ppm > static_cast<double>(ppm)) {
                    continue;
                }
                const float norm_score = static_cast<float>(
                    static_cast<double>(cl[k] + log_eos) /
                    static_cast<double>(i_aa + 1));
                if (pool_ptr < max_pool) {
                    int8_t* dst = pool_seqs_b + pool_ptr * L;
                    const int8_t* src = cur_ptr + k * L;
                    for (int l = 0; l < L; ++l) {
                        dst[l] = src[l];
                    }
                    dst[i_aa] = static_cast<int8_t>(eos_idx);
                    pool_scores_b[pool_ptr] = norm_score;
                }
                ++pool_ptr;
            }
        }

        // ---- top_k next residues (EOS disabled) ----------------------------
        clear_used(used_b, used_words);
        for (int c = 0; c < top_k; ++c) {
            float best = -INFINITY;
            int bi = -1;
            for (int v = 0; v < V; ++v) {
                if (is_used(used_b, v)) {
                    continue;
                }
                const float val = (v == eos_idx) ? -1e9f : lp[i_aa * V + v];
                if (bi < 0 || val > best) {
                    best = val;
                    bi = v;
                }
            }
            best_v_b[c] = bi;
            mark_used(used_b, bi);
        }

        // ---- cumulative scores of all (beam, next residue) pairs -----------
        for (int r = 0; r < top_k; ++r) {
            const float base = cl[r];
            for (int c = 0; c < top_k; ++c) {
                const int v = best_v_b[c];
                const float nv = (v == eos_idx) ? -1e9f : lp[i_aa * V + v];
                combined_b[r * top_k + c] = base + nv;
            }
        }
        const int ncomb = top_k * top_k;
        clear_used(used_b, used_words);
        for (int k = 0; k < top_k; ++k) {
            float best = -INFINITY;
            int bi = -1;
            for (int j = 0; j < ncomb; ++j) {
                if (is_used(used_b, j)) {
                    continue;
                }
                const float val = combined_b[j];
                if (bi < 0 || val > best) {
                    best = val;
                    bi = j;
                }
            }
            top_idxes_b[k] = bi;
            mark_used(used_b, bi);
        }

        for (int i = 0; i < top_k; ++i) {
            const int idx = top_idxes_b[i];
            const int r = idx / top_k;
            const int c = idx % top_k;
            const int tid = best_v_b[c];
            int8_t* dst = nxt_ptr + i * L;
            const int8_t* src = cur_ptr + r * L;
            for (int l = 0; l < L; ++l) {
                dst[l] = src[l];
            }
            dst[i_aa] = static_cast<int8_t>(tid);
            ncl[i] = combined_b[idx];
            ncm[i] = cm[r] + idx2mass[tid];
        }
        int8_t* tmp8 = cur_ptr;
        cur_ptr = nxt_ptr;
        nxt_ptr = tmp8;
        float* tmpf = cl;
        cl = ncl;
        ncl = tmpf;
        tmpf = cm;
        cm = ncm;
        ncm = tmpf;
    }

    // ---- final top_k_output candidates -------------------------------------
    const int valid_num = pool_ptr;
    const int out_n = valid_num < top_k_output ? valid_num : top_k_output;
    if (out_n > 0) {
        clear_used(used_b, used_words);
        for (int k = 0; k < out_n; ++k) {
            float best = -INFINITY;
            int bi = -1;
            for (int j = 0; j < valid_num; ++j) {
                if (is_used(used_b, j)) {
                    continue;
                }
                const float val = pool_scores_b[j];
                if (bi < 0 || val > best) {
                    best = val;
                    bi = j;
                }
            }
            mark_used(used_b, bi);
            out_scores_b[k] = pool_scores_b[bi];
            int8_t* dst = out_seqs_b + k * L;
            const int8_t* src = pool_seqs_b + bi * L;
            for (int l = 0; l < L; ++l) {
                dst[l] = src[l];
            }
        }
    }
    out_counts[b] = out_n;
}

}  // namespace

std::vector<torch::Tensor> decode_cuda(
    torch::Tensor log_probs,
    torch::Tensor precursor_mass,
    torch::Tensor idx2mass,
    torch::Tensor target_lengths,
    int64_t top_k,
    int64_t top_k_output,
    int64_t eos_idx,
    double mass_tol,
    double ppm,
    double water_mw) {
    TORCH_CHECK(log_probs.is_cuda(), "log_probs must be a CUDA tensor");
    TORCH_CHECK(log_probs.dtype() == torch::kFloat32, "log_probs must be float32");
    TORCH_CHECK(log_probs.dim() == 3, "log_probs must have shape [B, L, V]");
    const c10::cuda::CUDAGuard guard(log_probs.device());
    TORCH_CHECK(precursor_mass.device() == log_probs.device() &&
                idx2mass.device() == log_probs.device() &&
                target_lengths.device() == log_probs.device(), "CUDA device mismatch");
    log_probs = log_probs.contiguous();
    precursor_mass = precursor_mass.to(torch::kFloat32).contiguous();
    idx2mass = idx2mass.to(torch::kFloat32).contiguous();
    if (target_lengths.scalar_type() != torch::kInt32) {
        target_lengths = target_lengths.to(torch::kInt32);
    }
    target_lengths = target_lengths.contiguous();

    const int B = static_cast<int>(log_probs.size(0));
    const int L = static_cast<int>(log_probs.size(1));
    const int V = static_cast<int>(log_probs.size(2));
    const int NT = static_cast<int>(target_lengths.numel());
    TORCH_CHECK(B > 0 && L > 0 && V > 1 && V <= 128, "Invalid dimensions for int8 DP");
    TORCH_CHECK(top_k > 0 && top_k <= V && top_k_output > 0, "Invalid beam size");
    TORCH_CHECK(idx2mass.numel() >= V && eos_idx >= 0 && eos_idx < V, "Invalid vocabulary");
    TORCH_CHECK(NT > 0, "target_lengths must be non-empty");
    TORCH_CHECK(precursor_mass.numel() == B, "precursor_mass must have B entries");

    const int max_pool = NT * static_cast<int>(top_k);
    const int max_n = std::max({V, static_cast<int>(top_k * top_k), max_pool});
    const int used_words = (max_n + 31) / 32;

    const auto dev = log_probs.device();
    const auto opt_i8 = torch::TensorOptions().dtype(torch::kInt8).device(dev);
    const auto opt_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    const auto opt_i32 = torch::TensorOptions().dtype(torch::kInt32).device(dev);

    auto pool_seqs = torch::empty({B, max_pool, L}, opt_i8);
    auto pool_scores = torch::empty({B, max_pool}, opt_f32);
    auto curr_seqs = torch::empty({B, top_k, L}, opt_i8);
    auto new_seqs = torch::empty({B, top_k, L}, opt_i8);
    auto topk_idx = torch::empty({B, top_k}, opt_i32);
    auto best_v = torch::empty({B, top_k}, opt_i32);
    auto combined = torch::empty({B, top_k * top_k}, opt_f32);
    auto top_idxes = torch::empty({B, top_k}, opt_i32);
    auto cum_log = torch::empty({B, top_k}, opt_f32);
    auto new_cum_log = torch::empty({B, top_k}, opt_f32);
    auto cum_mass = torch::empty({B, top_k}, opt_f32);
    auto new_cum_mass = torch::empty({B, top_k}, opt_f32);
    auto used = torch::empty({B, used_words}, opt_i32);
    auto out_seqs = torch::empty({B, top_k_output, L}, opt_i8);
    auto out_scores = torch::empty({B, top_k_output}, opt_f32);
    auto out_counts = torch::empty({B}, opt_i32);

    auto stream = at::cuda::getCurrentCUDAStream();
    const int threads = 128;
    const int blocks = (B + threads - 1) / threads;
    dp_decode_kernel<<<blocks, threads, 0, stream>>>(
        log_probs.data_ptr<float>(),
        precursor_mass.data_ptr<float>(),
        idx2mass.data_ptr<float>(),
        target_lengths.data_ptr<int>(),
        B,
        L,
        V,
        NT,
        static_cast<int>(top_k),
        static_cast<int>(top_k_output),
        static_cast<int>(eos_idx),
        static_cast<float>(mass_tol),
        static_cast<float>(ppm),
        water_mw,
        max_pool,
        used_words,
        pool_seqs.data_ptr<int8_t>(),
        pool_scores.data_ptr<float>(),
        curr_seqs.data_ptr<int8_t>(),
        new_seqs.data_ptr<int8_t>(),
        topk_idx.data_ptr<int>(),
        best_v.data_ptr<int>(),
        combined.data_ptr<float>(),
        top_idxes.data_ptr<int>(),
        cum_log.data_ptr<float>(),
        new_cum_log.data_ptr<float>(),
        cum_mass.data_ptr<float>(),
        new_cum_mass.data_ptr<float>(),
        used.data_ptr<int>(),
        out_seqs.data_ptr<int8_t>(),
        out_scores.data_ptr<float>(),
        out_counts.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {out_seqs, out_scores, out_counts};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("decode", &decode_cuda, "FoxNovo DP beam decode on CUDA");
}
