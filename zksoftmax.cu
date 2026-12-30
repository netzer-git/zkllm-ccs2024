#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <cmath>
#include "zksoftmax.cuh"
#include "zkfc.cuh"
#include "transcript.cuh"

DEVICE Fr_t zksoftmax_calculate_table_entry(uint x, double theta_k, double scaling_factor_in, double d, double Bk){
    unsigned long result = static_cast<unsigned long> (exp(log(theta_k) - ( Bk / (scaling_factor_in * sqrt(d))) * x) + 0.5);
    return {static_cast<uint> (result), static_cast<uint> (result >> 32), 0, 0, 0, 0, 0, 0};
}

KERNEL void zksoftmax_calculate_table(Fr_t* table, double theta_k, double scaling_factor_in, double d, double Bk, uint bk){
    uint x = blockIdx.x * blockDim.x + threadIdx.x;
    if(x < bk){
        table[x] = zksoftmax_calculate_table_entry(x, theta_k, scaling_factor_in, d, Bk);
    }
}


// 1 thread per row
// kernel to do first step of softmax, calculate hat{z} by row
// input: Fr_t *A, output: z hat as an array
KERNEL void zksoftmax_shift(const Fr_t *A, Fr_t *shift, Fr_t* out, uint rows, uint cols, double scaling_factor_in, double d){
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < rows) {
        double temp = 0.0;
        for (int i = 0; i < cols; ++i) {
            temp += exp(static_cast<double> (scalar_to_long(A[idx * cols + i])) / (scaling_factor_in * sqrt(d)));
        }
        shift[idx] = double_to_scalar(scaling_factor_in * sqrt(d) * log(temp), 1UL);
        for (int i = 0; i < cols; ++i) {
            out[idx * cols + i] = blstrs__scalar__Scalar_sub(A[idx * cols + i], shift[idx]);
        }
    }
}

// Bound on |sum_j Y[i, j] - theta| for an honest prover, with theta the product
// of the segment output scales. Notation: g = gamma * sqrt(d); the shifted input
// x_j = round(z_hat) - z_j >= 0 is split into digits x^(k) with weights B_k; the
// exact weights p_j = exp(-x_j / g) sum to exp((z_hat - round(z_hat)) / g).
//  - the shift is rounded to an integer (|error| <= 1/2 plus double error; we
//    allow 2 units): sum_j p_j lies in [exp(-sigma), exp(sigma)], sigma = 2/g;
//  - the L least significant segments are dropped (their output is taken as 1):
//    a factor in [1, exp(C0)], C0 = (B_L - 1)/g;
//  - each middle segment k returns round(theta_k * exp(-a_k)) with a_k in
//    [0, A_k], A_k = B_k (b_k - 1)/g, so its error is at most dmax = 1/2 plus
//    the double error of the table computation (we allow 1e-4);
//  - expanding prod_k (t_k + delta_k) - prod_k t_k over the nonempty subsets S
//    of segments whose rounding error is taken, the row sum of the term for S is
//    at most dmax^|S| * prod_{k not in S} theta_k * min(n, exp(sum_{k in S} A_k + C0 + sigma)),
//    because sum_j prod_{k not in S} exp(-a_k) <= exp(sum_{k in S} A_k) sum_j p_j exp(C0);
//  - the M most significant segments output 0 once their digit is nonzero,
//    which drops at most n * theta * exp(-B_{K-M}/g).
// The paper's Theorem 7.1 bounds the same quantity for its choice of theta_k
// (Eq. 32); the deployed parameters do not follow Eq. 32, so we bound them
// directly.
static long softmax_rowsum_tolerance(const vector<uint>& bs, uint K, uint L, uint M,
    const vector<double>& thetas, unsigned long scaling_factor_in, uint d, uint n)
{
    const long double g = static_cast<long double>(scaling_factor_in) * sqrtl(static_cast<long double>(d));
    vector<long double> Bs(K);
    Bs[0] = 1.0L;
    for (uint k = 1; k < K; ++k) Bs[k] = Bs[k - 1] * static_cast<long double>(bs[k - 1]);
    const long double sigma = 2.0L / g;
    const long double C0 = (Bs[L] - 1.0L) / g;
    const long double dmax = 0.5L + 1e-4L;
    long double theta = 1.0L;
    for (double t : thetas) theta *= static_cast<long double>(t);
    const uint r = K - M - L;
    vector<long double> A(r);
    for (uint i = 0; i < r; ++i) A[i] = Bs[L + i] * static_cast<long double>(bs[L + i] - 1) / g;

    long double E = theta * (expl(C0 + sigma) - 1.0L) + theta * (1.0L - expl(-sigma));
    for (uint mask = 1; mask < (1u << r); ++mask) {
        long double a = 0.0L, prod_out = 1.0L;
        int cnt = 0;
        for (uint i = 0; i < r; ++i) {
            if (mask & (1u << i)) { a += A[i]; ++cnt; }
            else prod_out *= static_cast<long double>(thetas[i]);
        }
        const long double ex = a + C0 + sigma;
        const long double s = (ex >= logl(static_cast<long double>(n))) ? static_cast<long double>(n) : expl(ex);
        E += powl(dmax, cnt) * prod_out * s;
    }
    if (M > 0) E += static_cast<long double>(n) * theta * expl(-Bs[K - M] / g);
    return static_cast<long>(ceill(E)) + 1;
}

zkSoftmax::zkSoftmax(const vector<uint>& bs, uint L, uint M, unsigned long scaling_factor_in, const vector<double>& thetas, uint m, uint n, uint d, uint E):
bs(bs), K(bs.size()), L(L), M(M), scaling_factor_in(scaling_factor_in), thetas(thetas), m(m), n(n), d(d), E(E),
least_significant_segments(), other_segments(),
E_rs(softmax_rowsum_tolerance(bs, bs.size(), L, M, thetas, scaling_factor_in, d, n)),
rs_range(0, 1u << 11)
{
    if (K - L - M != thetas.size()) throw std::invalid_argument("bs and thetas must have the same size");
    if (K <= L + M) throw std::invalid_argument("K must be greater than L + M");

    vector<unsigned long> Bs(K);
    Bs[0] = 1L;
    for (uint i = 1; i < bs.size(); i++)
        Bs[i] = Bs[i-1] * static_cast<unsigned long> (bs[i-1]);

    for (uint i = 0; i < L; ++ i)
    {
        least_significant_segments.push_back({0, bs[i]});
    }

    for (uint i = L; i < K - M; ++ i)
    {
        FrTensor mapped_values(bs[i]); 
        uint threads_per_block = 256;
        uint blocks_per_grid = (bs[i] + threads_per_block - 1) / threads_per_block;
        zksoftmax_calculate_table<<<blocks_per_grid, threads_per_block>>>(mapped_values.gpu_data, thetas[i - L], scaling_factor_in, d, Bs[i], bs[i]);
        cudaDeviceSynchronize();
        other_segments.push_back({0, bs[i], mapped_values});

        // cout << "======== Debug info for segment " << i << endl;
        // // copy mapped_values.gpu_data to cpu
        // Fr_t* mapped_values_cpu = new Fr_t[bs[i]];
        // cudaMemcpy(mapped_values_cpu, mapped_values.gpu_data, bs[i] * sizeof(Fr_t), cudaMemcpyDeviceToHost);
        // for (uint j = 0; j < bs[i]; ++ j)
        // {
        //     cout << "table[" << j << "] = " << mapped_values_cpu[j] << endl;
        //     cout << "comparison:" << thetas[i - L] / exp( (Bs[i] * j) / (scaling_factor_in * sqrt(d))) << endl;
        // }
        // delete[] mapped_values_cpu;
    }

    for (uint i = K - M; i < K; ++ i)
    {
        // Most significant segment (Protocol 2, Line 9): output 1 when the
        // digit is 0 and 0 otherwise, since exp(-x/g) vanishes for such x.
        int* mvals = new int[bs[i]];
        std::fill_n(mvals, bs[i], 0);
        mvals[0] = 1;
        FrTensor mapped_values(bs[i], mvals);
        delete[] mvals;
        other_segments.push_back({0, bs[i], mapped_values});
        // cout << "======== Debug info for segment " << i << endl;
        // // copy mapped_values.gpu_data to cpu
        // Fr_t* mapped_values_cpu = new Fr_t[bs[i]];
        // cudaMemcpy(mapped_values_cpu, mapped_values.gpu_data, bs[i] * sizeof(Fr_t), cudaMemcpyDeviceToHost);
        // for (uint j = 0; j < bs[i]; ++ j)
        // {
        //     cout << "table[" << j << "] = " << mapped_values_cpu[j] << endl;
        // }
        // delete[] mapped_values_cpu;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error (std::string("CUDA error at zkSoftmax::zkSoftmax:") + cudaGetErrorString(err));
    }

}

static const Fr_t SM_ZERO {0, 0, 0, 0, 0, 0, 0, 0};
static const Fr_t SM_ONE {1, 0, 0, 0, 0, 0, 0, 0};
static const Fr_t SM_HALF {2147483649, 2147483647, 2147429887, 2849952257, 80800770, 429714436, 2496577188, 972477353};
static const uint RS_BITS = 11;   // digit width; rs_range is [0, 2^RS_BITS)
static const uint RS_NDIG = 3;    // digits per difference, so each lies in [0, 2^33)

static Fr_t fr_from_u64(uint64_t x)
{
    return {static_cast<uint>(x & 0xFFFFFFFFu), static_cast<uint>(x >> 32), 0, 0, 0, 0, 0, 0};
}

static long rowsum_theta(const vector<double>& thetas)
{
    double t = 1.0;
    for (double x : thetas) t *= x;
    return static_cast<long>(t);
}

// Size of the digit tensor: 2 * RS_NDIG digit rows of length m, padded to a
// power of two that the range table divides.
static uint rowsum_digit_len(uint m, uint table_size)
{
    uint total = 1u << ceilLog2(2 * RS_NDIG * m);
    return total < table_size ? table_size : total;
}

void zkSoftmax::rowsum_commit(const FrTensor& Y, const Commitment& gen)
{
    if (Y.size != m * n) throw std::invalid_argument("zkSoftmax::rowsum_commit: Y must be m * n");
    std::vector<Fr_t> Yh(Y.size);
    cudaMemcpy(Yh.data(), Y.gpu_data, Y.size * sizeof(Fr_t), cudaMemcpyDeviceToHost);

    const long theta = rowsum_theta(thetas);
    const Fr_t lo_fr = fr_from_u64(static_cast<uint64_t>(theta - E_rs));
    const Fr_t hi_fr = fr_from_u64(static_cast<uint64_t>(theta + E_rs));
    const uint total = rowsum_digit_len(m, rs_range.table.size);
    const uint mask = (1u << RS_BITS) - 1;
    const char* forge = std::getenv("ZKLLM_FORGE_ROWSUM");    // "lie": claim every row sums to theta
    const bool malicious = forge || std::getenv("ZKLLM_FORGE_SHIFT");
    const Fr_t inv_top = SM_ONE / fr_from_u64(1ULL << (RS_BITS * (RS_NDIG - 1)));

    std::vector<Fr_t> G(total, SM_ZERO);
    std::vector<int> idx(total, 0);
    long maxdev = 0;
    uint maxrow = 0;
    for (uint i = 0; i < m; ++i) {
        Fr_t s = SM_ZERO;
        for (uint j = 0; j < n; ++j) s = fr_host_add(s, Yh[i * n + j]);
        long dev = 0;
        const bool fits = fr_host_to_long(fr_host_sub(s, fr_from_u64(static_cast<uint64_t>(theta))), dev);
        if (fits && (dev < 0 ? -dev : dev) > maxdev) { maxdev = dev < 0 ? -dev : dev; maxrow = i; }
        const bool in_range = fits && dev >= -E_rs && dev <= E_rs;
        if (!in_range && !malicious)
            throw std::runtime_error("zkSoftmax: row " + std::to_string(i) + " sums outside [theta - E, theta + E] (deviation "
                + (fits ? std::to_string(dev) : std::string("out of range")) + ", E = " + std::to_string(E_rs) + ")");
        Fr_t diffs[2];
        if (forge && std::strcmp(forge, "lie") == 0) {
            diffs[0] = fr_from_u64(static_cast<uint64_t>(E_rs));
            diffs[1] = fr_from_u64(static_cast<uint64_t>(E_rs));
        } else {
            diffs[0] = fr_host_sub(s, lo_fr);
            diffs[1] = fr_host_sub(hi_fr, s);
        }
        for (uint h = 0; h < 2; ++h) {
            // Digits from the low limbs; the top digit takes whatever remains,
            // so the digits always recombine to the difference. For an honest
            // prover the difference is below 2^33 and every digit is in range.
            const uint64_t low = static_cast<uint64_t>(diffs[h].val[0]) | (static_cast<uint64_t>(diffs[h].val[1]) << 32);
            Fr_t rest = diffs[h];
            for (uint k = 0; k + 1 < RS_NDIG; ++k) {
                const uint dk = static_cast<uint>((low >> (RS_BITS * k)) & mask);
                G[(h * RS_NDIG + k) * m + i] = fr_from_u64(dk);
                idx[(h * RS_NDIG + k) * m + i] = static_cast<int>(dk);
                rest = rest - fr_from_u64(static_cast<uint64_t>(dk) << (RS_BITS * k));
            }
            const Fr_t top = rest * inv_top;
            G[(h * RS_NDIG + RS_NDIG - 1) * m + i] = top;
            // multiplicities count the in-range part only; an out-of-range
            // digit has no table entry to count against
            idx[(h * RS_NDIG + RS_NDIG - 1) * m + i] = static_cast<int>(top.val[0] & mask);
        }
    }
    fprintf(stderr, "[softmax-rowsum] max |row sum - theta| = %ld (row %u), E = %ld, theta = %ld\n", maxdev, maxrow, E_rs, theta);

    int* idx_gpu;
    cudaMalloc(&idx_gpu, total * sizeof(int));
    cudaMemcpy(idx_gpu, idx.data(), total * sizeof(int), cudaMemcpyHostToDevice);
    FrTensor m_G = rs_range.prep(idx_gpu, total);
    cudaFree(idx_gpu);
    FrTensor G_t(total, G.data());
    rs_range.commit_witness(G_t, m_G, gen);
    rs_store.clear();
    rs_store.push_back(G_t);
    rs_store.push_back(m_G);
    rs_ready = true;
}

void zkSoftmax::rowsum_prove(const FrTensor& Y, const vector<FrTensor>& Y_segments, vector<Polynomial>& proof, const Commitment& gen)
{
    const uint log_n = ceilLog2(n), log_m = ceilLog2(m);
    const FrTensor& G = rs_store[0];
    const FrTensor& m_G = rs_store[1];
    const uint total = G.size;
    const uint s_bits = ceilLog2(total / m);

    // The sum of row i equals n * Y~(1/2, ..., 1/2, i), so the row sums at a
    // random point u are one evaluation of Y.
    auto u = fs_challenge_vec("zksoftmax/rowsum_u", log_m);
    vector<Fr_t> pt(log_n, SM_HALF);
    pt.insert(pt.end(), u.begin(), u.end());
    const Fr_t y_pt = Y(pt);
    const Fr_t rs_claim = fr_from_u64(n) * y_pt;

    Fr_t diff_claim[2] = {SM_ZERO, SM_ZERO};
    for (uint h = 0; h < 2; ++h) {
        for (uint k = 0; k < RS_NDIG; ++k) {
            const uint s = h * RS_NDIG + k;
            vector<Fr_t> q(u);
            for (uint b = 0; b < s_bits; ++b) q.push_back(((s >> b) & 1) ? SM_ONE : SM_ZERO);
            diff_claim[h] = diff_claim[h] + fr_from_u64(1ULL << (RS_BITS * k)) * G(q);
        }
    }
    const long theta = rowsum_theta(thetas);
    const Fr_t lo_fr = fr_from_u64(static_cast<uint64_t>(theta - E_rs));
    const Fr_t hi_fr = fr_from_u64(static_cast<uint64_t>(theta + E_rs));
    if (rs_claim != diff_claim[0] + lo_fr || rs_claim != hi_fr - diff_claim[1])
        throw std::runtime_error("zkSoftmax: row-sum check failed (committed digits do not match the row sums of Y)");

    // Reduce the claim on Y to claims on the segment outputs (Protocol 2, Line 36).
    vector<Fr_t> v_y(log_n + log_m, SM_ZERO);
    multi_hadamard_sumchecks(y_pt, Y_segments, pt, v_y, proof);

    // Range-check every digit (Protocol 2, Line 35).
    vector<Fr_t> u_d(ceilLog2(total), SM_ZERO), v_d(ceilLog2(total), SM_ZERO);
    rs_range.prove(G, m_G, SM_ZERO, SM_ZERO, u_d, v_d, proof, gen);
    rs_ready = false;
}

void zkSoftmax::commit_witness(const FrTensor& Y, const vector<FrTensor>& X_segments, const vector<FrTensor>& Y_segments,
    const vector<FrTensor>& m_segments, const FrTensor& shift, const Commitment& gen)
{
    for (uint i = 0; i < L; ++ i)
        least_significant_segments[i].commit_witness(X_segments[i], m_segments[i], gen);
    for (uint i = L; i < K; ++ i)
        other_segments[i - L].commit_witness(X_segments[i], Y_segments[i - L], m_segments[i], gen);

    // shift has one entry per row; pad it to a multiple of the generator size.
    // Its entries need not fit in 32 bits, so it is committed with full scalars.
    uint target = ((shift.size + gen.size - 1) / gen.size) * gen.size;
    FrTensor padded(target);
    cudaMemset(padded.gpu_data, 0, target * sizeof(Fr_t));
    cudaMemcpy(padded.gpu_data, shift.gpu_data, shift.size * sizeof(Fr_t), cudaMemcpyDeviceToDevice);
    G1TensorJacobian com = gen.commit(padded);
    std::vector<G1Jacobian_t> host(com.size);
    cudaMemcpy(host.data(), com.gpu_data, com.size * sizeof(G1Jacobian_t), cudaMemcpyDeviceToHost);
    fs_absorb_bytes("zksoftmax/shift", host.data(), host.size() * sizeof(G1Jacobian_t));

    // Row sums (Protocol 2, Lines 21-22): commit the digits of their distance
    // to the ends of the tolerance window. "norowsum" leaves the check out, as
    // the release does.
    if (!zkllm_abl("norowsum")) rowsum_commit(Y, gen);
}

void zkSoftmax::commit_tables(const Commitment& gen)
{
    for (auto& seg : least_significant_segments) {
        seg.commit_table(gen);
    }
    for (auto& seg : other_segments) {
        seg.commit_table(gen);
    }
}

KERNEL void zksoftmax_decompose_kernel(const Fr_t* X, const uint* bs, Fr_t* X_decomposed, uint N, uint K)
{
    uint gid = GET_GLOBAL_ID();
    if (gid >= N) return;
    auto minus_X = blstrs__scalar__Scalar_sub({0, 0, 0, 0, 0, 0, 0, 0}, X[gid]);
    if (!minus_X.val[7] && !minus_X.val[6] && !minus_X.val[5] && !minus_X.val[4] && !minus_X.val[3] && !minus_X.val[2])
    {
        unsigned long tmp = (static_cast<unsigned long> (minus_X.val[1]) << 32) | static_cast<unsigned long> (minus_X.val[0]);
        for (uint i = 0; i < K; ++ i)
        {
            X_decomposed[i * N + gid] = {static_cast <uint>(tmp % bs[i]), 0, 0, 0, 0, 0, 0, 0};
            tmp /= bs[i];
        }   
    }
}

// input should be m * n
FrTensor zkSoftmax::compute(const FrTensor& X, FrTensor& shift, FrTensor& X_shifted, vector<FrTensor>& X_segments, vector<FrTensor>& Y_segments, vector<FrTensor>& m_segments)
{
    if (X.size != m * n) throw std::invalid_argument("X must be m * n");
    if (shift.size != m) throw std::invalid_argument("shift must be m");
    if (X_shifted.size != X.size) throw std::invalid_argument("X_shifted must be the same size as X");

    // calculate shift
    uint threads_per_block = 256;
    uint blocks_per_grid = (m + threads_per_block - 1) / threads_per_block;
    zksoftmax_shift<<<blocks_per_grid, threads_per_block>>>(X.gpu_data, shift.gpu_data, X_shifted.gpu_data, m, n, scaling_factor_in, d);
    cudaDeviceSynchronize();

    // Adversarial test (ZKLLM_FORGE_SHIFT=<delta>): a malicious prover raises the
    // shift of one row by delta input units, which scales that row of the
    // softmax output by exp(-delta / (gamma sqrt d)). Every segment lookup stays
    // consistent; only the row-sum check can notice.
    if (const char* fs = std::getenv("ZKLLM_FORGE_SHIFT")) {
        const long delta = std::atol(fs);
        const char* fr_row = std::getenv("ZKLLM_FORGE_SHIFT_ROW");
        const uint row = fr_row ? static_cast<uint>(std::atol(fr_row)) : 0;
        const Fr_t delta_fr = {static_cast<uint>(delta & 0xFFFFFFFF), static_cast<uint>(static_cast<unsigned long>(delta) >> 32), 0, 0, 0, 0, 0, 0};
        Fr_t sh;
        cudaMemcpy(&sh, shift.gpu_data + row, sizeof(Fr_t), cudaMemcpyDeviceToHost);
        sh = fr_host_add(sh, delta_fr);
        cudaMemcpy(shift.gpu_data + row, &sh, sizeof(Fr_t), cudaMemcpyHostToDevice);
        std::vector<Fr_t> xs(n);
        cudaMemcpy(xs.data(), X_shifted.gpu_data + static_cast<size_t>(row) * n, n * sizeof(Fr_t), cudaMemcpyDeviceToHost);
        for (uint j = 0; j < n; ++j) xs[j] = fr_host_sub(xs[j], delta_fr);
        cudaMemcpy(X_shifted.gpu_data + static_cast<size_t>(row) * n, xs.data(), n * sizeof(Fr_t), cudaMemcpyHostToDevice);
        fprintf(stderr, "[forge] shift of softmax row %u raised by %ld\n", row, delta);
    }

    // decompose X into segments
    Fr_t* X_decomposed;
    cudaMalloc(&X_decomposed, m * n * sizeof(Fr_t) * K);

    Fr_t** X_decomposed_segments = new Fr_t*[K];
    for (uint i = 0; i < K; ++ i) X_decomposed_segments[i] = X_decomposed + i * m * n;

    uint* bs_gpu;
    cudaMalloc(&bs_gpu, K * sizeof(uint));
    cudaMemcpy(bs_gpu, bs.data(), K * sizeof(uint), cudaMemcpyHostToDevice);

    blocks_per_grid = (m * n + threads_per_block - 1) / threads_per_block;
    zksoftmax_decompose_kernel<<<blocks_per_grid, threads_per_block>>>(X_shifted.gpu_data, bs_gpu, X_decomposed, m * n, K);
    cudaDeviceSynchronize();

    FrTensor out(m * n);
    cudaMemset(out.gpu_data, 0, out.size * sizeof(Fr_t));
    out += {1, 0, 0, 0, 0, 0, 0, 0};

    for (uint i = 0; i < L; ++ i)
    {   
        X_segments.push_back({m * n});
        cudaMemcpy(X_segments[i].gpu_data, X_decomposed_segments[i], out.size * sizeof(Fr_t), cudaMemcpyDeviceToDevice);
        auto counts = least_significant_segments[i].prep(X_segments[i]);
        m_segments.push_back(counts);
    }

    for (uint i = L; i < K; ++ i)
    {
        X_segments.push_back({m * n});
        cudaMemcpy(X_segments[i].gpu_data, X_decomposed_segments[i], out.size * sizeof(Fr_t), cudaMemcpyDeviceToDevice);
        auto p = other_segments[i - L](X_segments[i]);
        Y_segments.push_back(p.first);
        m_segments.push_back(p.second);
        out *= p.first;
    }

    delete[] X_decomposed_segments;
    cudaFree(X_decomposed);
    cudaFree(bs_gpu);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error (std::string("CUDA error at zkSoftmax::compute:") + cudaGetErrorString(err));
    }

    // cout << "out.size = " << out.size << endl;

    return out;
}

Fr_t zkSoftmax::prove(const FrTensor& Y, const FrTensor& X, const FrTensor& shift, const FrTensor& X_shifted,
    const vector<FrTensor>& X_segments, const vector<FrTensor>& Y_segments, const vector<FrTensor>& m_segments,
    const vector<Fr_t>& u_Y, const vector<Fr_t>& v_Y,
    const Fr_t& r_seg, const Fr_t& alpha_seg, const Fr_t& beta_seg,
    vector<Polynomial>& proof,
    const Commitment& gen)
{
    uint N = Y.size;
    if (X.size != N) throw std::invalid_argument("X and Y must have the same size "+to_string(X.size)+" "+to_string(Y.size));

    // Row-sum normalization (Protocol 2, Lines 34-36), committed in commit_witness().
    if (rs_ready) rowsum_prove(Y, Y_segments, proof, gen);

    // Y and Y_segments
    auto claim_Y = Y(u_Y);
    auto claim_Y_segs = multi_hadamard_sumchecks(claim_Y, Y_segments, u_Y, v_Y, proof);
    vector<Fr_t> claim_lus;
    

    for (uint i = 0; i < L; ++ i)
    {
        // cout << "======== Proving segment "<< i << "========" << endl;
        claim_lus.push_back(least_significant_segments[i].prove(X_segments[i], m_segments[i], alpha_seg, beta_seg, u_Y, v_Y, proof, gen));
    }

    for (uint i = L; i < K; ++ i)
    {
        // cout << "======== Proving segment "<< i << "========" << endl;
        claim_lus.push_back(other_segments[i-L].prove(X_segments[i], Y_segments[i - L], m_segments[i], 
            r_seg, alpha_seg, beta_seg, u_Y, v_Y, proof, gen));
    }

    vector<Fr_t> Y_seg_claims, X_seg_claims;
    for (uint i = L; i < K; ++ i) Y_seg_claims.push_back(Y_segments[i - L](v_Y));
    for (uint i = 0; i < K; ++ i) X_seg_claims.push_back(X_segments[i](v_Y));

    Fr_t minus_X_shifted_claim = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = bs.size() - 1; i >= 0; -- i ){
        minus_X_shifted_claim = minus_X_shifted_claim * Fr_t({bs[i], 0, 0, 0, 0, 0, 0, 0}) + X_seg_claims[i];
    }

    // auto X_shifted_opening = X_shifted(v_Y);
    vector<Fr_t> v_Y_(v_Y.begin() + ceilLog2(n), v_Y.end()) ;
    auto shift_const_opening = shift(v_Y_);

    auto X_opening = X(v_Y);

    if (shift_const_opening - minus_X_shifted_claim != X_opening) throw std::runtime_error("X claim is not correct");
    return X_opening;
}

zkAttn::zkAttn(unsigned long sf_Q, unsigned long sf_K, const vector<uint>& bs, uint L, uint M, const vector<double>& thetas, uint m, uint n, uint d, uint E):
zkSoftmax(bs, L, M, sf_Q * sf_K, thetas, m, n, d, E) {}

FrTensor zkAttn::compute(const FrTensor& Q, const FrTensor& K, const FrTensor& V, FrTensor& sm_in, FrTensor& sm_out,
    FrTensor& sm_shift, FrTensor& sm_in_shifted, vector<FrTensor>& sm_in_segments, vector<FrTensor>& sm_out_segments, vector<FrTensor>& sm_m_segments)
{
    if (Q.size != m * d) throw std::invalid_argument("Q must be m * d");
    if (K.size != n * d) throw std::invalid_argument("K must be n * d");
    if (V.size != n * d) throw std::invalid_argument("V must be n * d");
    
    sm_in = FrTensor::matmul(Q, K.transpose(n, d), m, d, n);
    // cout << sm_in(0) << " " << sm_in(sm_in.size -1) << endl;
    sm_out = zkSoftmax::compute(sm_in, sm_shift, sm_in_shifted, sm_in_segments, sm_out_segments, sm_m_segments);
    // cout << sm_out(0) << " " << sm_out(sm_out.size -1) << endl;
    return FrTensor::matmul(sm_out, V, m, n, d);
}

vector<Claim> zkAttn::prove(const FrTensor& Q, const FrTensor& K, const FrTensor& V, const FrTensor& out,
        const FrTensor& sm_out, const FrTensor& sm_in, const FrTensor& sm_shift, const FrTensor& sm_in_shifted,
        const vector<FrTensor>& sm_in_segments, const vector<FrTensor>& sm_out_segments, const vector<FrTensor>& sm_m_segments,
        const Commitment& gen)
{
    // Challenges are derived from the Fiat-Shamir transcript (initialized by
    // the enclosing stage's main()). The caller is responsible for absorbing
    // Q, K, V, and out commitments into the transcript before invoking
    // prove().
    auto u_matmul_out = fs_challenge_vec("zkattn/u_matmul_out", ceilLog2(m));
    auto v_matmul_out = fs_challenge_vec("zkattn/v_matmul_out", ceilLog2(n));
    auto w_matmul_out = fs_challenge_vec("zkattn/w_matmul_out", ceilLog2(d));

    auto v_sm = fs_challenge_vec("zkattn/v_sm", ceilLog2(m) + ceilLog2(n));
    auto temp_rand = fs_challenge_vec("zkattn/seg_challenges", 3);
    auto &r_seg = temp_rand[0], &alpha_seg = temp_rand[1], &beta_seg = temp_rand[2];
    auto v_matmul_in = fs_challenge_vec("zkattn/v_matmul_in", ceilLog2(d));
    vector<Polynomial> proof;
    this -> prove(Q, K, V, out, sm_out, sm_in, sm_shift, sm_in_shifted, sm_in_segments, sm_out_segments, sm_m_segments, 
        u_matmul_out, v_matmul_out, w_matmul_out, v_sm, r_seg, alpha_seg, beta_seg, v_matmul_in, proof, gen);
    cout << "zkAttn proof complete." << endl;
    return {};
}

Fr_t zkAttn::prove(const FrTensor& Q, const FrTensor& K, const FrTensor& V, const FrTensor& out,
        const FrTensor& sm_out, const FrTensor& sm_in, const FrTensor& sm_shift, const FrTensor& sm_in_shifted,
        const vector<FrTensor>& sm_in_segments, const vector<FrTensor>& sm_out_segments, const vector<FrTensor>& sm_m_segments,
        const vector<Fr_t>& u_matmul_out, const vector<Fr_t>& v_matmul_out, const vector<Fr_t>& w_matmul_out, 
        const vector<Fr_t>& v_sm, const Fr_t& r_seg, const Fr_t& alpha_seg, const Fr_t& beta_seg, 
        const vector<Fr_t>& v_matmul_in,
        vector<Polynomial>& proof,
        const Commitment& gen)
{
    auto out_claim = out.multi_dim_me({u_matmul_out, w_matmul_out}, {m, d});
    auto out_vec0 = sm_out.partial_me(u_matmul_out, m, n);
    auto out_vec1 = V.partial_me(w_matmul_out, d, 1);
    // Round challenges are drawn inside zkip; v_mo is the point it ends at.
    vector<Fr_t> v_mo(v_matmul_out);
    auto out_matmul_claim = zkip(out_claim, out_vec0, out_vec1, v_mo, proof);

    

    auto V_claim = V.multi_dim_me({v_mo, w_matmul_out}, {n, d});
    auto sm_out_claim = sm_out.multi_dim_me({u_matmul_out, v_mo}, {m, n});

    if (out_matmul_claim != V_claim * sm_out_claim) throw std::runtime_error("out_matmul_claim is not correct");

    auto sm_in_claim = zkSoftmax::prove(sm_out, sm_in, sm_shift, sm_in_shifted, sm_in_segments, sm_out_segments, sm_m_segments,
        concatenate<Fr_t>({v_mo, u_matmul_out}), v_sm, r_seg, alpha_seg, beta_seg, proof, gen);

    vector<Fr_t> u_matmul_in (v_sm.end() - ceilLog2(m), v_sm.end());
    vector<Fr_t> w_matmul_in (v_sm.begin(), v_sm.end() - ceilLog2(m)); 
    auto q = Q.partial_me(u_matmul_in, m, d);
    auto k = K.partial_me(w_matmul_in, n, d); // TRANSPOSE!!! Es correcto!
    return zkip(sm_in_claim, q, k, v_matmul_in, proof);
}

zkAttnStacked::zkAttnStacked(uint num, unsigned long sf_Q, unsigned long sf_K, const vector<uint>& bs, uint L, uint M, const vector<double>& thetas, uint m, uint n, uint d, uint E): 
num(num), zkAttn(sf_Q, sf_K, bs, L, M, thetas, m, n, d, E) {}

Fr_t zkAttnStacked::prove(const FrTensor& Q, const FrTensor& K, const FrTensor& V, const FrTensor& out,
        const FrTensor& sm_out, const FrTensor& sm_in, const FrTensor& sm_shift, const FrTensor& sm_in_shifted,
        const vector<FrTensor>& sm_in_segments, const vector<FrTensor>& sm_out_segments, const vector<FrTensor>& sm_m_segments,
        const vector<Fr_t>& u_matmul_out_num, const vector<Fr_t>& v_matmul_out_num,
        const vector<Fr_t>& u_matmul_out, const vector<Fr_t>& v_matmul_out, const vector<Fr_t>& w_matmul_out, 
        const vector<Fr_t>& v_sm, const Fr_t& r_seg, const Fr_t& alpha_seg, const Fr_t& beta_seg, 
        const vector<Fr_t>& v_matmul_in_num, const vector<Fr_t>& v_matmul_in,
        vector<Polynomial>& proof,
        const Commitment& gen)
{
    auto out_claim = out.multi_dim_me({u_matmul_out_num, u_matmul_out, w_matmul_out}, {num, m, d});
    
    auto sm_out_reduced = sm_out.partial_me(u_matmul_out, m, n);
    auto V_reduced = V.partial_me(w_matmul_out, d, 1);
    vector<Fr_t> v_mo(v_matmul_out), v_mo_num(v_matmul_out_num);
    auto out_matmul_claim = zkip_stacked(out_claim, sm_out_reduced, V_reduced, u_matmul_out_num, v_mo, v_mo_num, num, n, proof);

    auto V_claim = V.multi_dim_me({v_mo_num, v_mo, w_matmul_out}, {num, n, d});
    auto sm_out_claim = sm_out.multi_dim_me({v_mo_num, u_matmul_out, v_mo}, {num, m, n});

    if (out_matmul_claim != V_claim * sm_out_claim) throw std::runtime_error("out_matmul_claim is not correct");

    auto sm_in_claim = zkSoftmax::prove(sm_out, sm_in, sm_shift, sm_in_shifted, sm_in_segments, sm_out_segments, sm_m_segments,
        concatenate<Fr_t>({v_mo, u_matmul_out, v_mo_num}), v_sm, r_seg, alpha_seg, beta_seg, proof, gen);

    vector<Fr_t> u_matmul_in_num (v_sm.end() - ceilLog2(num), v_sm.end());
    vector<Fr_t> u_matmul_in (v_sm.end() - ceilLog2(num) - ceilLog2(m), v_sm.end() - ceilLog2(num));
    vector<Fr_t> w_matmul_in (v_sm.begin(), v_sm.end() - ceilLog2(num) - ceilLog2(m)); 
    auto Q_reduced = Q.partial_me(u_matmul_in, m, d);
    auto K_reduced = K.partial_me(w_matmul_in, n, d);
    vector<Fr_t> v_mi(v_matmul_in), v_mi_num(v_matmul_in_num);
    return zkip_stacked(sm_in_claim, Q_reduced, K_reduced, u_matmul_in_num, v_mi, v_mi_num, num, d, proof);
}