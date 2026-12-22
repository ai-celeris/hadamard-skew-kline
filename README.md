# New Skew-Symmetric Quaternary Conference Matrices and Five Skew Hadamard Matrices Below 10,000

Standalone certificate, writeup, and zero-floating-point verification bundle resolving:

1. **`k = 98`** — the **#1 smallest open skew-symmetric quaternary conference matrix** listed in Table 3 of Đoković, Kotsireas, Kumar, Ó Catháin, and Seberry (`arXiv:2612.12658v1`, Dec 8, 2026).
2. **Five previously open skew Hadamard orders $\le 10{,}000$** in Table 6 of `arXiv:2612.12658v1` (via Kline's Theorem 4 + Pender's quartic array; asterisks mark italic entries in Table 6 where no order $2^s v \le 10{,}000$ was previously known):
   - **`SH(3880) = 8 × 485`** (`v = 485`, Table 6 `sk: 4 → 3`; from `k = 194, q = 19`, found by H200 Primal Elser RRR in `70.85s`) — also implies **`SymHad(31,036)`** via Theorem 13 (Kumar / Kiyasu–Yamada, prime `q = 7757 ≡ 5 mod 8`).
   - **`SH(7416) = 8 × 927`** (`v = 927`, Table 6 `sk: 4* → 3`; from `k = 618, q = 11`).
   - **`SH(8536) = 8 × 1067`** (`v = 1067`, Table 6 `sk: 16* → 3`; from `k = 194, q = 43`).
   - **`SH(9640) = 8 × 1205`** (`v = 1205`, Table 6 `sk: 22* → 3`; from `k = 482, q = 19`).
   - **`SH(9944) = 8 × 1243`** (`v = 1243`, Table 6 `sk: 27* → 3`; from `k = 226, q = 43`).
3. **Additional new skew-symmetric quaternary conference matrix `k = 326`** (`t = 163`), giving **`SH(14,344) = 8 × 1793`** at `q = 43` and lowering the true known skew-Hadamard exponent for `v = 1793` from `4` to `3`.

*(Note: All five resolved orders below 10,000 are open **skew-Hadamard** orders in the survey's census; general Hadamard matrices at orders $8v \le 10{,}000$ were already known, and for $v \in \{1067, 1205, 1243\}$ Wallis's Theorem 3 already gave skew Hadamard matrices at $2^4 v > 10{,}000$, so our matrices lower the true known skew-Hadamard exponent from $4$ to $3$ in each case.)*

## Contents

- `paper.tex` / `paper.pdf` — Complete self-contained LaTeX preprint and compiled PDF with full algebraic proofs and all six circulant certificates embedded verbatim.
- `CITATION.cff` — Citation metadata.
- `verify_all.py` — Independent Python + standalone zero-FP C OpenMP bitwise XOR verifier checking every $2t \times 2t$ quaternary conference matrix $W$, every $(q+1) \times (q+1)$ Pender triple $(A, S, T)$, and every full $N \times N$ skew Hadamard matrix (`392, 3880, 7416, 8536, 9640, 9944, 14344`) across all $N(N-1)/2$ row pairs and column pairs.
- `certificates/` — Raw certificate text files (`sol_k98_z49.txt`, `sol_k194_z97.txt`, `sol_k226_z113.txt`, `sol_k326_z163.txt`, `sol_k482_z241.txt`, `sol_k618_z309.txt`) and `SHA256SUMS.txt`.
- `solvers/rrr_kline_2skew_gpu.cu` — H200 Primal Unconstrained Elser RRR CUDA solver that found `k = 194` (`t = 97`, `16` lags) in `70.85s` (and `k = 226` in `0.08s`).
- `solvers/mitm_kline_circulant.py` — Self-contained Python + C++ exact meet-in-the-middle solver reproducing all five MITM certificates (`t = 49, 113, 163, 241, 309`, including the exact $\mathbb{Z}_3$-quotient solver for `t = 309`).

## Quick Verification

```bash
# Verify all certificate files (reconstructs and checks all N*(N-1)/2 row & column pairs in C):
python3 verify_all.py

# Verify directly from the sequences embedded verbatim inside paper.tex:
python3 verify_all.py --from-tex paper.tex

# Check SHA-256 checksums:
(cd certificates && sha256sum -c SHA256SUMS.txt)

# Reproduce exact MITM searches (e.g., t=49, 113, 241, 309):
python3 solvers/mitm_kline_circulant.py 49 113 241 309
```
