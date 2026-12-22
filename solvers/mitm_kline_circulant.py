#!/usr/bin/env python3
"""
Self-contained exact meet-in-the-middle (MITM) solver reproducing all five circulant
2-skew + 2-free quadruples (A1, A2, A3, A4) found by MITM:
  - t = 49  (k =  98, Z_49,  U = C_3 = {1, 18, 30}, 8 lags)
  - t = 113 (k = 226, Z_113, U = C_7,               8 lags)
  - t = 163 (k = 326, Z_163, U = C_9,               9 lags)
  - t = 241 (k = 482, Z_241, U = C_15,              8 lags)
  - t = 309 (k = 618, Z_309 = Z_3 x Z_103, U = C_17, 10 lags, exact Z_3-quotient MITM)

Usage:
  python3 solvers/mitm_kline_circulant.py 49 113 241 309
  python3 solvers/mitm_kline_circulant.py all
"""
import os, sys, math, subprocess, tempfile, time

def factorize(n):
    res = {}; d = 2
    while d*d <= n:
        while n % d == 0: res[d] = res.get(d,0)+1; n //= d
        d += 1
    if n > 1: res[n] = res.get(n,0)+1
    return res

def prim_root(p):
    phi = p - 1; pf = list(factorize(phi).keys()); g = 2
    while any(pow(g, phi // f, p) == 1 for f in pf): g += 1
    return g

CPP_UNIFORM = r"""
#include <bits/stdc++.h>
using namespace std;
int V, U_ORD, N_ORB, N_LAG, S3, S4;
int pr[16][2], Cd[16], Cs[16][32][32];
struct Vec {
    int16_t p[16];
    bool operator==(const Vec &o) const { for(int i=0;i<N_LAG;i++) if(p[i]!=o.p[i]) return false; return true; }
};
struct VH {
    size_t operator()(const Vec &v) const {
        uint64_t h = 1469598103934665603ULL;
        for(int i=0;i<N_LAG;i++) h = (h ^ (uint16_t)v.p[i]) * 1099511628211ULL;
        return (size_t)h;
    }
};
inline void ep(const int8_t s[32], Vec &o) {
    for(int q=0;q<N_LAG;q++) {
        int a = Cd[q];
        for(int i=0;i<N_ORB;i++) {
            int si = s[i], r = 0;
            for(int j=i+1;j<N_ORB;j++) { int w = Cs[q][i][j]; if(w) r += w * s[j]; }
            a += si * r;
        }
        o.p[q] = (int16_t)a;
    }
}
int main(int argc, char **argv) {
    ifstream fin(argv[1]);
    fin >> V >> U_ORD >> N_ORB >> N_LAG >> S3 >> S4;
    for(int q=0;q<N_LAG;q++) fin >> pr[q][0] >> pr[q][1];
    for(int q=0;q<N_LAG;q++) {
        fin >> Cd[q];
        for(int i=0;i<N_ORB;i++) for(int j=0;j<N_ORB;j++) fin >> Cs[q][i][j];
    }
    unordered_map<Vec, uint32_t, VH> sk_uniq;
    for(uint32_t m=0; m < (1U << N_LAG); m++) {
        int8_t s[32]; s[0] = 1;
        for(int q=0;q<N_LAG;q++) { int8_t v = ((m>>q)&1) ? 1 : -1; s[pr[q][0]] = v; s[pr[q][1]] = -v; }
        Vec p; ep(s, p); sk_uniq.emplace(p, m);
    }
    vector<pair<uint32_t, Vec>> sk;
    for(auto &[p, m] : sk_uniq) sk.push_back({m, p});
    unordered_map<Vec, pair<uint32_t,uint32_t>, VH> ht;
    ht.reserve(sk.size() * sk.size());
    for(size_t i=0;i<sk.size();i++)
        for(size_t j=i;j<sk.size();j++) {
            Vec u; for(int q=0;q<N_LAG;q++) u.p[q] = (int16_t)(sk[i].second.p[q] + sk[j].second.p[q]);
            ht.emplace(u, make_pair(sk[i].first, sk[j].first));
        }
    unordered_map<Vec, uint32_t, VH> m3, m4;
    int m_orbs = N_ORB - 1;
    auto gen_sum = [&](int target_s, unordered_map<Vec, uint32_t, VH> &dst) {
        for(int s0 : {-1, 1}) {
            int rem = target_s - s0;
            if(rem % (2 * U_ORD) != 0) continue;
            int k = rem / (2 * U_ORD) + m_orbs / 2;
            if(k < 0 || k > m_orbs) continue;
            uint32_t comb = (k == 0) ? 0U : ((1U << k) - 1U);
            uint32_t lim = 1U << m_orbs;
            while(comb < lim) {
                uint32_t full_m = (comb << 1) | (s0 == 1 ? 1U : 0U);
                int8_t s[32]; s[0] = (int8_t)s0;
                for(int i=0;i<m_orbs;i++) s[i+1] = ((comb >> i) & 1U) ? 1 : -1;
                Vec p; ep(s, p); dst.emplace(p, full_m);
                if(k == 0) break;
                uint32_t c = comb & -comb, r = comb + c;
                comb = (((r ^ comb) >> 2) / c) | r;
            }
        }
    };
    gen_sum(S3, m3);
    if(S4 == S3) m4 = m3; else gen_sum(S4, m4);
    vector<pair<uint32_t, Vec>> v3, v4;
    for(auto &[p, m] : m3) v3.push_back({m, p});
    for(auto &[p, m] : m4) v4.push_back({m, p});
    int hits = 0;
    for(size_t i=0;i<v3.size();i++) {
        size_t j0 = (S3 == S4) ? i : 0;
        for(size_t j=j0;j<v4.size();j++) {
            Vec nd; for(int q=0;q<N_LAG;q++) nd.p[q] = (int16_t)(-(v3[i].second.p[q] + v4[j].second.p[q]));
            auto it = ht.find(nd);
            if(it != ht.end()) {
                hits++;
                if(hits == 1)
                    cout << "FIRST_HIT m1=" << it->second.first << " m2=" << it->second.second
                         << " m3=" << v3[i].first << " m4=" << v4[j].first << endl;
            }
        }
    }
    cout << "TOTAL_HITS=" << hits << endl;
    return hits > 0 ? 0 : 2;
}
"""

CPP_T309 = r"""
#include <bits/stdc++.h>
using namespace std;
int pr[10][2], qn[7], Cd[10], Cs[10][21][21];
struct V { int16_t p[10]; bool operator==(const V &o) const { return memcmp(p, o.p, 20) == 0; } };
struct VH {
    size_t operator()(const V &v) const {
        uint64_t h = 1469598103934665603ULL;
        for(int i=0;i<10;i++) h = (h ^ (uint16_t)v.p[i]) * 1099511628211ULL;
        return (size_t)h;
    }
};
inline void ep(const int8_t s[21], V &o) {
    for(int q=0;q<10;q++) {
        int a = Cd[q];
        for(int i=0;i<21;i++) for(int j=i+1;j<21;j++) if(Cs[q][i][j]) a += Cs[q][i][j]*s[i]*s[j];
        o.p[q] = (int16_t)a;
    }
}
vector<array<int8_t,7>> gf(int tgt) {
    vector<array<int8_t,7>> r;
    for(int m=0;m<128;m++) {
        array<int8_t,7> f; f[0] = (m & 1) ? 1 : -1; int s = f[0];
        for(int j=1;j<7;j++) { f[j] = ((m>>j)&1) ? 1 : -1; s += 17 * f[j]; }
        if(s == tgt) r.push_back(f);
    }
    return r;
}
int main(int argc, char **argv) {
    ifstream fin(argv[1]);
    for(int q=0;q<10;q++) fin >> pr[q][0] >> pr[q][1];
    for(int j=0;j<7;j++) fin >> qn[j];
    for(int q=0;q<10;q++) { fin >> Cd[q]; for(int a=0;a<21;a++) for(int b=0;b<21;b++) fin >> Cs[q][a][b]; }
    vector<pair<int,int>> p103; bool vis[7] = {true};
    for(int j=1;j<7;j++) if(!vis[j]) { vis[j]=vis[qn[j]]=true; p103.push_back({j, qn[j]}); }
    auto f1m = gf(-1), f1p = gf(1), f35 = gf(35);
    vector<pair<uint32_t, V>> sk, s3, s4;
    for(int m=0;m<8;m++) {
        int8_t s[21]; s[0] = 1;
        for(int k=0;k<3;k++) { int8_t v = ((m>>k)&1) ? 1 : -1; s[p103[k].first] = v; s[p103[k].second] = -v; }
        for(auto &f1 : f1m) {
            for(int j=0;j<7;j++) { s[7+j] = f1[j]; s[14+qn[j]] = -f1[j]; }
            uint32_t msk = 0; for(int i=0;i<21;i++) if(s[i] > 0) msk |= (1U << i);
            V p; ep(s, p); sk.push_back({msk, p});
        }
    }
    auto buildG = [&](const vector<array<int8_t,7>>&a0, const vector<array<int8_t,7>>&a1, const vector<array<int8_t,7>>&a2, vector<pair<uint32_t,V>>&out) {
        int8_t s[21];
        for(auto &x0 : a0) { for(int j=0;j<7;j++) s[j]=x0[j];
        for(auto &x1 : a1) { for(int j=0;j<7;j++) s[7+j]=x1[j];
        for(auto &x2 : a2) { for(int j=0;j<7;j++) s[14+j]=x2[j];
            uint32_t msk = 0; for(int i=0;i<21;i++) if(s[i] > 0) msk |= (1U << i);
            V p; ep(s, p); out.push_back({msk, p});
        }}}
    };
    buildG(f1m, f1p, f35, s3);
    buildG(f1p, f1p, f1p, s4);
    unordered_map<V, pair<uint32_t,uint32_t>, VH> ht; ht.reserve(sk.size() * s3.size() * 2);
    for(auto &[m1, p1] : sk) for(auto &[m3, p3] : s3) {
        V u; for(int q=0;q<10;q++) u.p[q] = (int16_t)(p1.p[q] + p3.p[q]);
        ht.emplace(u, make_pair(m1, m3));
    }
    int hits = 0;
    for(auto &[m2, p2] : sk) for(auto &[m4, p4] : s4) {
        V nd; for(int q=0;q<10;q++) nd.p[q] = (int16_t)(-(p2.p[q] + p4.p[q]));
        auto it = ht.find(nd);
        if(it != ht.end()) {
            hits++;
            if(hits == 1)
                cout << "FIRST_HIT m1=" << it->second.first << " m2=" << m2
                     << " m3=" << it->second.second << " m4=" << m4 << endl;
        }
    }
    cout << "TOTAL_HITS=" << hits << endl;
    return hits > 0 ? 0 : 2;
}
"""

def run_uniform(tmpd, bin_u, t, u, s3, s4, U_override=None):
    if U_override is None:
        g = prim_root(t); gu = pow(g, (t - 1) // u, t)
        U = [pow(gu, k, t) for k in range(u)]
    else:
        U = U_override
    e2o = [-1]*t; orbs = []
    for x in range(t):
        if e2o[x] != -1: continue
        oid = len(orbs); o = sorted({(m*x) % t for m in U})
        for y in o: e2o[y] = oid
        orbs.append(o)
    n_orb = len(orbs); orb_neg = [e2o[(-o[0]) % t] for o in orbs]
    pairs = []; vis = {0}
    for r in range(1, n_orb):
        if r in vis: continue
        rn = orb_neg[r]; vis.add(r); vis.add(rn); pairs.append((r, rn))
    n_lag = len(pairs)
    Cd = [0]*n_lag; Cs = [[[0]*n_orb for _ in range(n_orb)] for _ in range(n_lag)]
    for q, (rq, _) in enumerate(pairs):
        d = orbs[rq][0]
        for x in range(t):
            a = e2o[x]; b = e2o[(x + d) % t]
            if a == b: Cd[q] += 1
            elif a < b: Cs[q][a][b] += 1
            else: Cs[q][b][a] += 1
    dat = os.path.join(tmpd, f"t{t}.dat")
    with open(dat, "w") as f:
        f.write(f"{t} {u} {n_orb} {n_lag} {s3} {s4}\n")
        for r1, r2 in pairs: f.write(f"{r1} {r2}\n")
        for q in range(n_lag):
            f.write(f"{Cd[q]}\n")
            for a in range(n_orb): f.write(" ".join(str(Cs[q][a][b]) for b in range(n_orb)) + "\n")
    t0 = time.time()
    out = subprocess.check_output([bin_u, dat], text=True)
    print(f"[t={t:3d}, k={2*t:3d}, U=C_{u:2d}, lags={n_lag}] ({time.time()-t0:.2f}s) " + " | ".join(out.strip().splitlines()))

def run_t309(tmpd, bin_309):
    p1, p2, u2 = 3, 103, 17
    g2 = prim_root(p2); gu2 = pow(g2, (p2 - 1) // u2, p2); U2 = [pow(gu2, k, p2) for k in range(u2)]
    qe = [-1]*p2; qo = []
    for y in range(p2):
        if qe[y] != -1: continue
        oid = len(qo); o = sorted({(m*y) % p2 for m in U2})
        for z in o: qe[z] = oid
        qo.append(o)
    qn = [qe[(-o[0]) % p2] for o in qo]
    e2o = [[i*7 + qe[y] for y in range(p2)] for i in range(3)]
    orb_neg = [((-i) % 3)*7 + qn[j] for i in range(3) for j in range(7)]
    pairs = []; vis = {0}
    for r in range(1, 21):
        if r in vis: continue
        rn = orb_neg[r]; vis.add(r); vis.add(rn); pairs.append((r, rn))
    Cd = [0]*10; Cs = [[[0]*21 for _ in range(21)] for _ in range(10)]
    for qi, (rq, _) in enumerate(pairs):
        dx, dy = rq // 7, qo[rq % 7][0]
        for x in range(3):
            nx = (x + dx) % 3
            for y in range(p2):
                a = e2o[x][y]; b = e2o[nx][(y + dy) % p2]
                if a == b: Cd[qi] += 1
                elif a < b: Cs[qi][a][b] += 1
                else: Cs[qi][b][a] += 1
    dat = os.path.join(tmpd, "t309.dat")
    with open(dat, "w") as f:
        for r1, r2 in pairs: f.write(f"{r1} {r2}\n")
        f.write(" ".join(str(x) for x in qn) + "\n")
        for qi in range(10):
            f.write(f"{Cd[qi]}\n")
            for a in range(21): f.write(" ".join(str(Cs[qi][a][b]) for b in range(21)) + "\n")
    t0 = time.time()
    out = subprocess.check_output([bin_309, dat], text=True)
    print(f"[t=309, k=618, Z_3xZ_103, U=C_17, lags=10] ({time.time()-t0:.2f}s) " + " | ".join(out.strip().splitlines()))

def main():
    args = sys.argv[1:] if len(sys.argv) > 1 else ["49", "113", "241", "309"]
    if "all" in args: args = ["49", "113", "163", "241", "309"]
    wanted = {int(x) for x in args}
    with tempfile.TemporaryDirectory() as tmpd:
        cu = os.path.join(tmpd, "u.cpp"); bu = os.path.join(tmpd, "u")
        c3 = os.path.join(tmpd, "t309.cpp"); b3 = os.path.join(tmpd, "t309")
        with open(cu, "w") as f: f.write(CPP_UNIFORM)
        with open(c3, "w") as f: f.write(CPP_T309)
        subprocess.run(["g++", "-O3", "-march=native", cu, "-o", bu], check=True)
        subprocess.run(["g++", "-O3", "-march=native", c3, "-o", b3], check=True)
        if 49  in wanted: run_uniform(tmpd, bu, 49,  3,  5, 13, U_override=[1, 18, 30])
        if 113 in wanted: run_uniform(tmpd, bu, 113, 7, 15, 15)
        if 163 in wanted: run_uniform(tmpd, bu, 163, 9, 17, 19)
        if 241 in wanted: run_uniform(tmpd, bu, 241, 15, 1, 31)
        if 309 in wanted: run_t309(tmpd, b3)

if __name__ == "__main__":
    main()
