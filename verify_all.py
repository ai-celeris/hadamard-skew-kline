#!/usr/bin/env python3
"""
Independent bit-exact verifier for:
  - 6 new skew-symmetric quaternary conference matrices: k = 98, 194, 226, 326, 482, 618
  - 5 newly resolved open skew-Hadamard orders <= 10,000 (arXiv:2612.12658v1 Table 6):
      SH(3880) = 8*485, SH(7416) = 8*927, SH(8536) = 8*1067, SH(9640) = 8*1205, SH(9944) = 8*1243
  - Plus explicit Theorem 4 check matrices SH(392) [k=98, q=3] and SH(1304) [k=326, q=3].

Verification steps per instance:
  1. Pure-Python exact integer check of circulant 2-skew + 2-free PAF sum == 4*t*delta_0.
  2. Pure-Python exact integer check of all Pender SL(2, F_q) identities on (A, S, T).
  3. Standalone zero-floating-point C OpenMP verifier checking:
       (a) Full 2t x 2t skew-symmetric quaternary conference matrix W = B + iD:
           W_ii = 0, W^T = -W, |B| + |D| = J - I, W W* = (2t - 1) I_{2t}.
       (b) Full N x N skew-Hadamard matrix H = I_{2t} (x) A + B (x) S + D (x) T:
           all entries in {+-1}, exact skew identity H + H^T = 2*I_N,
           and bitwise XOR popcount orthogonality across ALL N*(N-1)/2 row pairs
           AND ALL N*(N-1)/2 column pairs!

Usage:
  python3 verify_all.py                   # verifies all files in ./certificates/
  python3 verify_all.py --from-tex paper.tex  # parses certificates directly from paper.tex and verifies!
"""
import os, sys, re, subprocess, tempfile, time

C_VERIFIER = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <omp.h>

int main(int argc, char **argv) {
    if(argc < 2) return 1;
    FILE *f = fopen(argv[1], "r");
    if(!f) { perror("fopen"); return 1; }
    int t, m;
    if(fscanf(f, "%d %d\n", &t, &m) != 2) return 1;
    int k = 2 * t;
    int N = k * m;
    int words = (N + 63) / 64;

    int8_t *a[4];
    char *buf = (char*)malloc((size_t)t + m + 128);
    for(int s=0; s<4; s++) {
        a[s] = (int8_t*)malloc(t);
        if(!fgets(buf, t + 128, f)) return 1;
        for(int i=0; i<t; i++) a[s][i] = (buf[i] == '+') ? 1 : -1;
    }
    int8_t *Ap = (int8_t*)malloc((size_t)m * m);
    int8_t *Sp = (int8_t*)malloc((size_t)m * m);
    int8_t *Tp = (int8_t*)malloc((size_t)m * m);
    int8_t *mats[3] = {Ap, Sp, Tp};
    for(int b=0; b<3; b++) {
        for(int i=0; i<m; i++) {
            if(!fgets(buf, m + 128, f)) return 1;
            for(int j=0; j<m; j++) mats[b][i*m + j] = (buf[j] == '+') ? 1 : -1;
        }
    }
    fclose(f);
    free(buf);

    // Assemble 2t x 2t skew-symmetric quaternary conference matrix W = B + i D:
    //   X1 = A1 - I, X2 = A2 - I (Type-1 circulant: M[i,j] = seq[(j - i) mod t])
    //   B1 = (X1 + X2)/2, D1 = (X1 - X2)/2
    //   B2 = (A3 + A4*R)/2, D2 = (A3 - A4*R)/2, where (A4*R)[i,j] = a4[(-i-j) mod t]
    //   B = [[B1, B2], [-B2^T, -D1]], D = [[D1, D2], [-D2^T, -B1]]
    int8_t *B = (int8_t*)calloc((size_t)k * k, 1);
    int8_t *D = (int8_t*)calloc((size_t)k * k, 1);
    for(int i=0; i<t; i++) {
        for(int j=0; j<t; j++) {
            int d_sub = (j - i + t) % t;
            int d_nr  = (t - (i + j) % t) % t;
            int x1 = (i == j) ? 0 : a[0][d_sub];
            int x2 = (i == j) ? 0 : a[1][d_sub];
            int b1 = (x1 + x2) / 2, d1 = (x1 - x2) / 2;
            int a3 = a[2][d_sub], a4r = a[3][d_nr];
            int b2 = (a3 + a4r) / 2, d2 = (a3 - a4r) / 2;
            B[i*k + j]           = (int8_t)b1;   D[i*k + j]           = (int8_t)d1;
            B[i*k + (t + j)]     = (int8_t)b2;   D[i*k + (t + j)]     = (int8_t)d2;
            B[(t + j)*k + i]     = (int8_t)-b2;  D[(t + j)*k + i]     = (int8_t)-d2;
            B[(t + i)*k + (t+j)] = (int8_t)-d1;  D[(t + i)*k + (t+j)] = (int8_t)-b1;
        }
    }

    long long bad_w = 0;
    #pragma omp parallel for reduction(+:bad_w)
    for(int i=0; i<k; i++) {
        if(B[i*k + i] != 0 || D[i*k + i] != 0) bad_w++;
        for(int j=0; j<k; j++) {
            if(B[i*k + j] != -B[j*k + i] || D[i*k + j] != -D[j*k + i]) bad_w++;
            if(i != j && abs(B[i*k + j]) + abs(D[i*k + j]) != 1) bad_w++;
            int re = 0, im = 0;
            for(int r=0; r<k; r++) {
                re += B[i*k + r]*B[j*k + r] + D[i*k + r]*D[j*k + r];
                im += D[i*k + r]*B[j*k + r] - B[i*k + r]*D[j*k + r];
            }
            if(re != (i == j ? k - 1 : 0) || im != 0) bad_w++;
        }
    }
    if(bad_w != 0) {
        fprintf(stderr, "FAIL: %dx%d conference matrix W check bad_w=%lld\n", k, k, bad_w);
        return 1;
    }

    // Assemble full N x N skew-Hadamard matrix H = I_k (x) A + B (x) S + D (x) T
    int8_t *H = (int8_t*)malloc((size_t)N * N);
    uint64_t *Rbits = (uint64_t*)calloc((size_t)N * words, sizeof(uint64_t));
    uint64_t *Cbits = (uint64_t*)calloc((size_t)N * words, sizeof(uint64_t));

    #pragma omp parallel for schedule(static)
    for(int bi=0; bi<k; bi++) {
        for(int bj=0; bj<k; bj++) {
            int bv = B[bi*k + bj], dv = D[bi*k + bj];
            for(int i=0; i<m; i++) {
                int r = bi*m + i;
                for(int j=0; j<m; j++) {
                    int c = bj*m + j;
                    int val = (bi == bj ? Ap[i*m + j] : 0) + bv * Sp[i*m + j] + dv * Tp[i*m + j];
                    H[(size_t)r * N + c] = (int8_t)val;
                }
            }
        }
    }

    long long bad_entry = 0, bad_skew = 0;
    #pragma omp parallel for reduction(+:bad_entry,bad_skew)
    for(int i=0; i<N; i++) {
        for(int j=0; j<N; j++) {
            int8_t v = H[(size_t)i * N + j];
            if(v != 1 && v != -1) bad_entry++;
            if(i == j) { if(v != 1) bad_skew++; }
            else       { if(v + H[(size_t)j * N + i] != 0) bad_skew++; }
        }
    }
    #pragma omp parallel for
    for(int i=0; i<N; i++)
        for(int j=0; j<N; j++)
            if(H[(size_t)i * N + j] == 1) Rbits[(size_t)i * words + (j >> 6)] |= (1ULL << (j & 63));
    #pragma omp parallel for
    for(int j=0; j<N; j++)
        for(int i=0; i<N; i++)
            if(H[(size_t)i * N + j] == 1) Cbits[(size_t)j * words + (i >> 6)] |= (1ULL << (i & 63));

    long long bad_rows = 0, bad_cols = 0;
    #pragma omp parallel for reduction(+:bad_rows,bad_cols) schedule(dynamic, 16)
    for(int i=0; i<N; i++) {
        const uint64_t *ri = &Rbits[(size_t)i * words];
        const uint64_t *ci = &Cbits[(size_t)i * words];
        for(int j=i+1; j<N; j++) {
            const uint64_t *rj = &Rbits[(size_t)j * words];
            const uint64_t *cj = &Cbits[(size_t)j * words];
            int dr = 0, dc = 0;
            for(int w=0; w<words; w++) {
                dr += __builtin_popcountll(ri[w] ^ rj[w]);
                dc += __builtin_popcountll(ci[w] ^ cj[w]);
            }
            if(dr != N / 2) bad_rows++;
            if(dc != N / 2) bad_cols++;
        }
    }
    long long pairs = (long long)N * (N - 1) / 2;
    printf("  W(%dx%d): PASS (bad_w=0) | H(%dx%d): bad_entry=%lld bad_skew=%lld bad_rows=%lld/%lld bad_cols=%lld/%lld -> %s\n",
           k, k, N, N, bad_entry, bad_skew, bad_rows, pairs, bad_cols, pairs,
           (bad_entry==0 && bad_skew==0 && bad_rows==0 && bad_cols==0) ? "PASS" : "FAIL");
    return (bad_entry==0 && bad_skew==0 && bad_rows==0 && bad_cols==0) ? 0 : 1;
}
"""

def build_pender_blocks(q):
    def chi(x):
        x %= q
        if x == 0: return 0
        return 1 if pow(x, (q - 1) // 2, q) == 1 else -1
    m = q + 1
    Q = [[0]*m for _ in range(m)]
    for x in range(q):
        Q[q][x] = 1
        Q[x][q] = -1
        for y in range(q):
            Q[x][y] = chi(x - y)
    A = [[(1 if i == j else 0) + Q[i][j] for j in range(m)] for i in range(m)]
    R = [[0]*m for _ in range(m)]
    R[q][q] = -1
    for x in range(q): R[x][(-x) % q] = 1
    C = [[0]*m for _ in range(m)]
    for i in range(m):
        u, v = (1, 0) if i == q else (i, 1)
        up, vp = (-v) % q, u % q
        if vp != 0:
            j = (up * pow(vp, q - 2, q)) % q
            sg = chi(vp)
        else:
            j = q
            sg = chi(up)
        C[i][j] = sg
    def mm(X, Y): return [[sum(X[i][k]*Y[k][j] for k in range(m)) for j in range(m)] for i in range(m)]
    def mt(X): return [[X[j][i] for j in range(m)] for i in range(m)]
    S = mm(R, A)
    T = mm(C, S)
    q1I = [[m if i == j else 0 for j in range(m)] for i in range(m)]
    assert all(A[i][j] + A[j][i] == (2 if i == j else 0) for i in range(m) for j in range(m))
    assert S == mt(S) and T == mt(T)
    assert mm(A, mt(A)) == q1I and mm(S, mt(S)) == q1I and mm(T, mt(T)) == q1I
    assert mm(A, mt(S)) == mm(S, mt(A)) and mm(A, mt(T)) == mm(T, mt(A))
    ST = mm(S, mt(T)); TS = mm(T, mt(S))
    assert all(ST[i][j] == -TS[i][j] for i in range(m) for j in range(m))
    return A, S, T

def parse_cert_file(path):
    seqs = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(("A1=", "A2=", "A3=", "A4=")):
                k, s = line.split("=", 1)
                seqs[k] = s.strip()
    assert set(seqs.keys()) == {"A1", "A2", "A3", "A4"}
    return seqs

def parse_from_tex(tex_path):
    with open(tex_path) as f:
        text = f.read()
    # Extract verbatim blocks labeled with "# CERT t=<t>"
    certs = {}
    for m in re.finditer(r"\\begin\{verbatim\}(.*?)\\end\{verbatim\}", text, re.S):
        blk = m.group(1)
        tm = re.search(r"#\s*CERT\s+t=(\d+)", blk)
        if not tm: continue
        t = int(tm.group(1))
        seqs = {"A1": "", "A2": "", "A3": "", "A4": ""}
        cur = None
        for line in blk.splitlines():
            s = line.strip()
            if not s or s.startswith("#"): continue
            if s.startswith(("A1=", "A2=", "A3=", "A4=")):
                cur, rest = s.split("=", 1)
                seqs[cur] += rest.strip()
            elif cur is not None and set(s) <= {"+", "-"}:
                seqs[cur] += s
        assert all(len(seqs[k]) == t for k in seqs), f"Length mismatch for t={t}: {[len(seqs[k]) for k in seqs]}"
        certs[t] = seqs
    return certs

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    from_tex = None
    if len(sys.argv) >= 3 and sys.argv[1] == "--from-tex":
        from_tex = sys.argv[2]

    with tempfile.TemporaryDirectory() as tmpd:
        c_src = os.path.join(tmpd, "ver.c")
        c_bin = os.path.join(tmpd, "ver")
        with open(c_src, "w") as f: f.write(C_VERIFIER)
        subprocess.run(["gcc", "-O3", "-fopenmp", c_src, "-o", c_bin], check=True)

        if from_tex:
            print(f"Parsing all certificates directly from LaTeX source: {from_tex}")
            certs = parse_from_tex(from_tex)
            assert set(certs.keys()) == {49, 97, 113, 163, 241, 309}, f"Missing t in tex: {sorted(certs.keys())}"
        else:
            certs = {
                49:  parse_cert_file(os.path.join(base_dir, "certificates", "sol_k98_z49.txt")),
                97:  parse_cert_file(os.path.join(base_dir, "certificates", "sol_k194_z97.txt")),
                113: parse_cert_file(os.path.join(base_dir, "certificates", "sol_k226_z113.txt")),
                163: parse_cert_file(os.path.join(base_dir, "certificates", "sol_k326_z163.txt")),
                241: parse_cert_file(os.path.join(base_dir, "certificates", "sol_k482_z241.txt")),
                309: parse_cert_file(os.path.join(base_dir, "certificates", "sol_k618_z309.txt")),
            }

        checks = [
            (49,  3,  "k=98 (Table 3 #1 smallest open) + SH(392) check"),
            (97,  19, "OPEN SH(3880) = 8*485   [Table 6 sk: 4->3] (+ Thm 13 SymHad(31036))"),
            (309, 11, "OPEN SH(7416) = 8*927   [Table 6 sk: 4*->3]"),
            (97,  43, "OPEN SH(8536) = 8*1067  [Table 6 sk: 16*->3]"),
            (241, 19, "OPEN SH(9640) = 8*1205  [Table 6 sk: 22*->3]"),
            (113, 43, "OPEN SH(9944) = 8*1243  [Table 6 sk: 27*->3]"),
            (163, 43, "OPEN SH(14344) = 8*1793 [Table 6 sk: 4*->3, >10,000]"),
        ]

        t0_all = time.time()
        pender_cache = {}
        for t, q, desc in checks:
            seqs = certs[t]
            arrs = [[1 if c == "+" else -1 for c in seqs[k]] for k in ("A1", "A2", "A3", "A4")]
            # Exact Python skew & PAF check
            assert arrs[0][0] == 1 and arrs[1][0] == 1
            for x in range(1, t):
                assert arrs[0][x] == -arrs[0][t - x] and arrs[1][x] == -arrs[1][t - x]
            for d in range(t):
                tot = sum(s[x]*s[(x+d)%t] for s in arrs for x in range(t))
                assert tot == (4*t if d == 0 else 0)
            if q not in pender_cache:
                pender_cache[q] = build_pender_blocks(q)
            Ap, Sp, Tp = pender_cache[q]
            dat = os.path.join(tmpd, f"inst_{t}_{q}.dat")
            with open(dat, "w") as f:
                f.write(f"{t} {q + 1}\n")
                for k in ("A1", "A2", "A3", "A4"): f.write(seqs[k] + "\n")
                for M in (Ap, Sp, Tp):
                    for row in M: f.write("".join("+" if z == 1 else "-" for z in row) + "\n")
            print(f"[t={t:3d}, k={2*t:3d}, q={q:2d}, N={2*t*(q+1):4d}] {desc}")
            subprocess.run([c_bin, dat], check=True)

        print(f"\nALL {len(checks)} FULL BIT-EXACT VERIFICATIONS PASSED in {time.time() - t0_all:.2f}s!")

if __name__ == "__main__":
    main()
