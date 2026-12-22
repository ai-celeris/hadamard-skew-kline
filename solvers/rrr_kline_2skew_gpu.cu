// H200 PRIMAL UNCONSTRAINED ELSER RRR FOR KLINE THEOREM 4 (2-SKEW + 2-FREE, k = 2p)
// Finds circulant {+-1} matrices A1, A2, A3, A4 of prime order p with U = C_u(p) symmetry:
//   - A1 - I, A2 - I skew-symmetric (A1(0)=A2(0)=+1, A1(-x)=-A1(x), A2(-x)=-A2(x))
//   - A3, A4 arbitrary (free!)
//   - PA1(d) + PA2(d) + PA3(d) + PA4(d) = 4p * delta_0
// Exact orthonormal orbit-DFT Q (Q Q^T = I):
//   - q = 0:      yA1[0] = yA2[0] = 1/sqrt(p) (pinned!), yA3[0]^2 + yA4[0]^2 = (4p - 2)/p (2D circle!)
//   - q = 1..nl:  yA1[re] = yA2[re] = sqrt(2u/p) (pinned!),
//                 (yA1[im], yA2[im], yA3[re], yA3[im], yA4[re], yA4[im]) on 6D sphere of radius sqrt(2u*(4p-2)/p)!
// Calibrated Primal beta in {0.42, 0.46, 0.50, 0.54, 0.58} (gamma = 1.0)!
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <bits/stdc++.h>
using namespace std;

#define CHECK_CUDA(call) do { cudaError_t e = (call); if(e != cudaSuccess) { fprintf(stderr, "CUDA err %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while(0)
#define CHECK_CUBLAS(call) do { cublasStatus_t s = (call); if(s != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cuBLAS err %s:%d: %d\n", __FILE__, __LINE__, (int)s); exit(1); } } while(0)

static constexpr int MAX_ORB = 65;
static constexpr int MAX_LAG = 32;

__constant__ int c_n_orb;
__constant__ int c_n_lag;
__constant__ float c_sq_u;
__constant__ float c_yA0;      // 1 / sqrt(p)
__constant__ float c_rad0;     // sqrt((4p - 2) / p) for q=0 (yA3[0], yA4[0]) circle!
__constant__ float c_reA_pin;  // sqrt(2u / p)
__constant__ float c_rad6;     // sqrt(2u * (4p - 2) / p) for 6D sphere!
__constant__ uint8_t c_pair[MAX_LAG][2];

// Primal P_A(x) -> pa, ref = 2*pa - x (4 columns per trajectory: 0=A1 skew, 1=A2 skew, 2=A3 free, 3=A4 free)
__global__ void k_proj_A_kline(int B, const float *__restrict__ x, float *__restrict__ pa, float *__restrict__ ref) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if(col >= 4 * B) return;
    int s = col & 3;
    int no = c_n_orb, nl = c_n_lag;
    float squ = c_sq_u;
    const float *xc = x + (size_t)col * no;
    float *pac = pa + (size_t)col * no;
    float *refc = ref + (size_t)col * no;

    if(s < 2) {
        // Skew A1 or A2!
        pac[0] = 1.0f; refc[0] = 2.0f - xc[0];
        for(int q = 0; q < nl; q++) {
            int o1 = c_pair[q][0], o2 = c_pair[q][1];
            float sg = (xc[o1] >= xc[o2]) ? squ : -squ;
            pac[o1] = sg;  refc[o1] = 2.0f * sg - xc[o1];
            pac[o2] = -sg; refc[o2] = -2.0f * sg - xc[o2];
        }
    } else {
        // Free A3 or A4!
        float p0 = (xc[0] >= 0.0f) ? 1.0f : -1.0f;
        pac[0] = p0; refc[0] = 2.0f * p0 - xc[0];
        for(int i = 1; i < no; i++) {
            float v = xc[i], pv = (v >= 0.0f) ? squ : -squ;
            pac[i] = pv; refc[i] = 2.0f * pv - v;
        }
    }
}

__global__ void k_proj_F_kline(int B, float *__restrict__ Y) {
    int nl = c_n_lag, stride_q = nl + 1;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if(tid >= B * stride_q) return;
    int t = tid / stride_q, q = tid - t * stride_q;
    int no = c_n_orb;
    float *y0 = Y + (size_t)(4 * t + 0) * no;
    float *y1 = Y + (size_t)(4 * t + 1) * no;
    float *y2 = Y + (size_t)(4 * t + 2) * no;
    float *y3 = Y + (size_t)(4 * t + 3) * no;
    if(q == nl) {
        y0[0] = c_yA0; y1[0] = c_yA0;
        float n2 = y2[0]*y2[0] + y3[0]*y3[0];
        float sc = (n2 > 1e-12f) ? (c_rad0 * rsqrtf(n2)) : 0.0f;
        y2[0] *= sc; y3[0] *= sc;
        return;
    }
    int r = 1 + 2 * q, im = 2 + 2 * q;
    y0[r] = c_reA_pin; y1[r] = c_reA_pin;
    float v0 = y0[im], v1 = y1[im], v2 = y2[r], v3 = y2[im], v4 = y3[r], v5 = y3[im];
    float n2 = v0*v0 + v1*v1 + v2*v2 + v3*v3 + v4*v4 + v5*v5;
    float sc = (n2 > 1e-12f) ? (c_rad6 * rsqrtf(n2)) : 0.0f;
    y0[im] = v0*sc; y1[im] = v1*sc; y2[r] = v2*sc; y2[im] = v3*sc; y3[r] = v4*sc; y3[im] = v5*sc;
}

__global__ void k_rrr_step_kline(int B, const float *__restrict__ betas, float *__restrict__ x,
                                 const float *__restrict__ pa, const float *__restrict__ pf) {
    int t = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if(t >= B) return;
    int tot = 4 * c_n_orb;
    float beta = betas[t];
    float *xt = x + (size_t)(4 * t) * c_n_orb;
    const float *a = pa + (size_t)(4 * t) * c_n_orb;
    const float *b = pf + (size_t)(4 * t) * c_n_orb;
    for(int i = lane; i < tot; i += 32) xt[i] += beta * (b[i] - a[i]);
}

__global__ void k_check_pa_kline(
    int B, const float *__restrict__ Y_pa, const float *__restrict__ pa,
    float *__restrict__ spec_err2, int *__restrict__ found_traj, float *__restrict__ sol_pa
) {
    int t = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if(t >= B) return;
    int no = c_n_orb, nl = c_n_lag;
    const float *y0 = Y_pa + (size_t)(4 * t + 0) * no;
    const float *y1 = Y_pa + (size_t)(4 * t + 1) * no;
    const float *y2 = Y_pa + (size_t)(4 * t + 2) * no;
    const float *y3 = Y_pa + (size_t)(4 * t + 3) * no;
    float e = 0.0f;
    if(lane < nl) {
        int r = 1 + 2 * lane, im = 2 + 2 * lane;
        float n2 = y0[im]*y0[im] + y1[im]*y1[im] + y2[r]*y2[r] + y2[im]*y2[im] + y3[r]*y3[r] + y3[im]*y3[im];
        float diff = sqrtf(n2) - c_rad6;
        e = diff * diff;
    }
    if(lane == 0) {
        float n0 = sqrtf(y2[0]*y2[0] + y3[0]*y3[0]);
        float d0 = n0 - c_rad0;
        e += d0 * d0;
    }
    e += __shfl_xor_sync(0xffffffffU, e, 16);
    e += __shfl_xor_sync(0xffffffffU, e, 8);
    e += __shfl_xor_sync(0xffffffffU, e, 4);
    e += __shfl_xor_sync(0xffffffffU, e, 2);
    e += __shfl_xor_sync(0xffffffffU, e, 1);
    int won = 0;
    if(lane == 0) {
        spec_err2[t] = e;
        if(e < 1e-3f && atomicCAS(found_traj, -1, t) == -1) won = 1;
    }
    if(__shfl_sync(0xffffffffU, won, 0)) {
        int tot = 4 * no;
        const float *pat = pa + (size_t)(4 * t) * no;
        for(int i = lane; i < tot; i += 32) sol_pa[i] = pat[i];
    }
}

struct PrimeKline {
    int p, u, n_orb, n_lag;
    vector<vector<int>> orbits;
    vector<int> e2o, neg_orb;
    vector<pair<int,int>> pairs;
    vector<float> Q_col;

    void build(int p_, int u_) {
        p = p_; u = u_;
        int gen = 2;
        for(int g=2;g<p;g++) {
            set<int> s; int cur = 1;
            for(int k=0;k<p-1;k++) { s.insert(cur); cur = (cur * g) % p; }
            if((int)s.size() == p - 1) { gen = g; break; }
        }
        int gu = 1; for(int i=0;i<(p-1)/u;i++) gu = (gu * gen) % p;
        vector<int> U; int cur = 1;
        for(int k=0;k<u;k++) { U.push_back(cur); cur = (cur * gu) % p; }
        e2o.assign(p, -1); orbits.clear();
        for(int x=0;x<p;x++) {
            if(e2o[x] != -1) continue;
            int oid = (int)orbits.size();
            set<int> s; for(int m : U) s.insert((m * x) % p);
            vector<int> orb(s.begin(), s.end());
            for(int y : orb) e2o[y] = oid;
            orbits.push_back(orb);
        }
        n_orb = (int)orbits.size();
        neg_orb.resize(n_orb);
        for(int r=0;r<n_orb;r++) neg_orb[r] = e2o[(p - orbits[r][0]) % p];
        pairs.clear(); vector<bool> vis(n_orb, false); vis[0] = true;
        for(int r=1;r<n_orb;r++) if(!vis[r]) { vis[r]=vis[neg_orb[r]]=true; pairs.push_back({r, neg_orb[r]}); }
        n_lag = (int)pairs.size();
        assert(n_orb == 1 + 2 * n_lag && n_orb <= MAX_ORB && n_lag <= MAX_LAG);

        vector<double> Q(n_orb * n_orb, 0.0);
        Q[0] = 1.0 / sqrt((double)p);
        for(int r=1;r<n_orb;r++) Q[r] = sqrt((double)u / (double)p);
        double cfac = sqrt(2.0 / (double)p);
        for(int q=0;q<n_lag;q++) {
            int chi = orbits[pairs[q].first][0];
            Q[(1 + 2*q)*n_orb + 0] = sqrt(2.0 * u / (double)p);
            Q[(2 + 2*q)*n_orb + 0] = 0.0;
            for(int r=1;r<n_orb;r++) {
                double cs = 0.0, sn = 0.0;
                for(int x : orbits[r]) {
                    double ang = 2.0 * M_PI * ((double)((chi * x) % p)) / (double)p;
                    cs += cos(ang); sn += sin(ang);
                }
                Q[(1 + 2*q)*n_orb + r] = cfac * cs;
                Q[(2 + 2*q)*n_orb + r] = cfac * sn;
            }
        }
        double max_err = 0.0;
        for(int i=0;i<n_orb;i++) for(int j=0;j<n_orb;j++) {
            double s = 0.0; for(int k=0;k<n_orb;k++) s += Q[i*n_orb+k]*Q[j*n_orb+k];
            max_err = max(max_err, fabs(s - (i==j ? 1.0 : 0.0)));
        }
        assert(max_err < 1e-12);
        Q_col.resize(n_orb * n_orb);
        for(int i=0;i<n_orb;i++) for(int j=0;j<n_orb;j++) Q_col[j*n_orb + i] = (float)Q[i*n_orb + j];
    }

    int verify_exact_paf(const vector<float> &sol_pa, string outs[4]) const {
        vector<int> S[4];
        for(int k=0;k<4;k++) {
            S[k].resize(p);
            for(int x=0;x<p;x++) S[k][x] = (sol_pa[k*n_orb + e2o[x]] >= 0.0f) ? 1 : -1;
        }
        for(int k=0;k<2;k++) {
            if(S[k][0] != 1) return -1;
            for(int x=1;x<p;x++) if(S[k][x] != -S[k][p - x]) return -1;
        }
        int bad = 0;
        for(int d=0;d<p;d++) {
            int tot = 0;
            for(int k=0;k<4;k++) for(int x=0;x<p;x++) tot += S[k][x]*S[k][(x+d)%p];
            if(tot != (d==0 ? 4*p : 0)) bad++;
        }
        for(int k=0;k<4;k++) {
            outs[k].resize(p);
            for(int x=0;x<p;x++) outs[k][x] = S[k][x]>0 ? '+' : '-';
        }
        return bad;
    }
};

int main(int argc, char **argv) {
    int p = 97, u = 3, B = 16384, max_sec = 180, check_every = 10, restart_steps = 80000;
    uint64_t seed = 20261222ULL;
    string out_file = "";
    for(int i=1;i<argc;i++) {
        string a = argv[i];
        if(a == "--p" && i+1<argc) p = atoi(argv[++i]);
        else if(a == "--u" && i+1<argc) u = atoi(argv[++i]);
        else if(a == "--B" && i+1<argc) B = atoi(argv[++i]);
        else if(a == "--sec" && i+1<argc) max_sec = atoi(argv[++i]);
        else if(a == "--seed" && i+1<argc) seed = strtoull(argv[++i], nullptr, 10);
        else if(a == "--out" && i+1<argc) out_file = argv[++i];
    }

    PrimeKline inst;
    inst.build(p, u);
    int no = inst.n_orb, nl = inst.n_lag;
    printf("Primal Elser RRR Kline 2-Skew (Theorem 4, k=%d): G=Z_%d U=C_%d | n_orb=%d n_lag=%d n_var=%d | B=%d max_sec=%d\n",
           2*p, p, u, no, nl, 2*nl + 2*no, B, max_sec);
    fflush(stdout);

    float squ = sqrtf((float)u);
    float yA0 = 1.0f / sqrtf((float)p);
    float rad0 = sqrtf((4.0f*p - 2.0f) / (float)p);
    float reA = sqrtf(2.0f * u / (float)p);
    float rad6 = sqrtf(2.0f * u * (4.0f*p - 2.0f) / (float)p);
    uint8_t h_pair[MAX_LAG][2] = {};
    for(int q=0;q<nl;q++) { h_pair[q][0] = (uint8_t)inst.pairs[q].first; h_pair[q][1] = (uint8_t)inst.pairs[q].second; }

    CHECK_CUDA(cudaMemcpyToSymbol(c_n_orb, &no, sizeof(int)));
    CHECK_CUDA(cudaMemcpyToSymbol(c_n_lag, &nl, sizeof(int)));
    CHECK_CUDA(cudaMemcpyToSymbol(c_sq_u, &squ, sizeof(float)));
    CHECK_CUDA(cudaMemcpyToSymbol(c_yA0, &yA0, sizeof(float)));
    CHECK_CUDA(cudaMemcpyToSymbol(c_rad0, &rad0, sizeof(float)));
    CHECK_CUDA(cudaMemcpyToSymbol(c_reA_pin, &reA, sizeof(float)));
    CHECK_CUDA(cudaMemcpyToSymbol(c_rad6, &rad6, sizeof(float)));
    CHECK_CUDA(cudaMemcpyToSymbol(c_pair, h_pair, sizeof(h_pair)));

    const float beta_grid[5] = {0.42f, 0.46f, 0.50f, 0.54f, 0.58f};
    vector<float> h_betas(B);
    for(int t=0;t<B;t++) h_betas[t] = beta_grid[t % 5];

    mt19937_64 rng(seed);
    normal_distribution<float> ndist(0.0f, 1.0f);
    size_t mat_elems = (size_t)no * 4 * B;
    vector<float> h_x(mat_elems);
    auto init_x = [&]() {
        for(int t=0;t<B;t++) for(int s=0;s<4;s++) {
            float *col = &h_x[(size_t)(4*t + s)*no];
            col[0] = (s < 2) ? 1.0f : ndist(rng);
            for(int i=1;i<no;i++) col[i] = ndist(rng) * squ;
        }
    };
    init_x();

    float *d_Q, *d_x, *d_pa, *d_ref, *d_Y, *d_pf, *d_betas, *d_err2, *d_sol_pa;
    int *d_found;
    CHECK_CUDA(cudaMalloc(&d_Q, no * no * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_x, mat_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pa, mat_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ref, mat_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_Y, mat_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pf, mat_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_betas, B * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_err2, B * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_sol_pa, 4 * no * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_found, sizeof(int)));

    CHECK_CUDA(cudaMemcpy(d_Q, inst.Q_col.data(), no * no * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), mat_elems * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_betas, h_betas.data(), B * sizeof(float), cudaMemcpyHostToDevice));
    int neg1 = -1;
    CHECK_CUDA(cudaMemcpy(d_found, &neg1, sizeof(int), cudaMemcpyHostToDevice));

    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));
    const float alpha = 1.0f, zero = 0.0f;

    vector<float> h_err2(B);
    auto t0 = chrono::steady_clock::now();
    auto t_last_log = t0;
    long long step = 0;
    float global_min_err = 1e30f;

    while(true) {
        step++;
        k_proj_A_kline<<<(4*B + 255)/256, 256>>>(B, d_x, d_pa, d_ref);
        CHECK_CUBLAS(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, no, 4*B, no, &alpha, d_Q, no, d_ref, no, &zero, d_Y, no));
        k_proj_F_kline<<<(B*(nl+1) + 255)/256, 256>>>(B, d_Y);
        CHECK_CUBLAS(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, no, 4*B, no, &alpha, d_Q, no, d_Y, no, &zero, d_pf, no));
        k_rrr_step_kline<<<(B*32 + 255)/256, 256>>>(B, d_betas, d_x, d_pa, d_pf);

        if(step % check_every == 0) {
            CHECK_CUBLAS(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, no, 4*B, no, &alpha, d_Q, no, d_pa, no, &zero, d_Y, no));
            k_check_pa_kline<<<(B*32 + 255)/256, 256>>>(B, d_Y, d_pa, d_err2, d_found, d_sol_pa);
            int h_found = -1;
            CHECK_CUDA(cudaMemcpy(&h_found, d_found, sizeof(int), cudaMemcpyDeviceToHost));
            if(h_found >= 0) {
                vector<float> sol_pa(4 * no);
                CHECK_CUDA(cudaMemcpy(sol_pa.data(), d_sol_pa, 4 * no * sizeof(float), cudaMemcpyDeviceToHost));
                string outs[4];
                int bad = inst.verify_exact_paf(sol_pa, outs);
                double dt = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
                printf("\n*** JACKPOT!! EXACT KLINE k=%d SOLUTION at step=%lld (%.2fs, %.2fB traj-steps) traj=%d beta=%.2f bad_paf=%d ***\n",
                       2*p, step, dt, (double)step*B/1e9, h_found, h_betas[h_found], bad);
                if(bad == 0) {
                    printf("A1=%s\nA2=%s\nA3=%s\nA4=%s\n", outs[0].c_str(), outs[1].c_str(), outs[2].c_str(), outs[3].c_str());
                    if(!out_file.empty()) {
                        ofstream fout(out_file);
                        fout << "# Kline 2-skew k=" << 2*p << " G=Z_" << p << " U=C_" << u << " step=" << step << "\n";
                        fout << "A1=" << outs[0] << "\nA2=" << outs[1] << "\nA3=" << outs[2] << "\nA4=" << outs[3] << "\n";
                    }
                    return 0;
                } else {
                    CHECK_CUDA(cudaMemcpy(d_found, &neg1, sizeof(int), cudaMemcpyHostToDevice));
                }
            }
            auto now = chrono::steady_clock::now();
            double dt = chrono::duration<double>(now - t0).count();
            if(chrono::duration<double>(now - t_last_log).count() >= 5.0 || dt >= max_sec) {
                t_last_log = now;
                CHECK_CUDA(cudaMemcpy(h_err2.data(), d_err2, B * sizeof(float), cudaMemcpyDeviceToHost));
                float cur_min = 1e30f; int best_t = 0;
                for(int t=0;t<B;t++) if(h_err2[t] < cur_min) { cur_min = h_err2[t]; best_t = t; }
                global_min_err = min(global_min_err, cur_min);
                printf("[%6.1fs] step=%7lld (%.2fB traj-steps, %.2fB/s) | cur_min_spec2=%.3f (beta=%.2f) | best_spec2=%.3f\n",
                       dt, step, (double)step*B/1e9, ((double)step*B/1e9)/max(dt,1e-6), cur_min, h_betas[best_t], global_min_err);
                fflush(stdout);
                if(dt >= max_sec) break;
            }
        }
        if(restart_steps > 0 && step % restart_steps == 0) {
            init_x();
            CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), mat_elems * sizeof(float), cudaMemcpyHostToDevice));
        }
    }
    printf("Finished time budget without exact hit (global_min_spec2=%.3f).\n", global_min_err);
    return 2;
}
