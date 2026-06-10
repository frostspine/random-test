#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
NIST SP 800-22 随机性检测实现
参考: NIST Special Publication 800-22 Rev. 1a

检测项:
  1) Frequency (Monobit) Test
  2) Block Frequency Test
  3) Runs Test
  4) Longest Run of Ones Test
  5) Approximate Entropy Test
  6) Cumulative Sums Test
  7) Serial Test

显著性水平 alpha = 0.01 (NIST 推荐标准)
"""

import math
import time
from collections import Counter
from datetime import datetime
from scipy import special


# -- 辅助函数 --

def extract_bits_from_sequence(values, N, method="lsb"):
    """将 [0, N-1] 整数序列转换为二进制位序列
    method: "lsb" (最低位), "median" (以 N/2 为界), "bflip" (次低位)
    """
    bits = []
    if method == "lsb":
        for v in values:
            bits.append(v & 1)
    elif method == "median":
        half = N / 2.0
        for v in values:
            bits.append(1 if v >= half else 0)
    elif method == "bflip":
        for v in values:
            bits.append((v >> 1) & 1)
    return bits


def generate_bit_sequence(rng, N, num_bits, method="lsb"):
    values = [rng.rand_mod_n(N) for _ in range(num_bits)]
    return extract_bits_from_sequence(values, N, method)


def erfc(x):
    return math.erfc(x)


def igamc(a, x):
    return special.gammaincc(a, x)


def norm_cdf(x):
    return 0.5 * erfc(-x / math.sqrt(2))


# -- 检测 1: Frequency (Monobit) Test --

def frequency_test(bits):
    n = len(bits)
    if n == 0:
        return {"test": "Frequency (Monobit)", "p_value": 0, "passed": False}

    s = sum(2 * b - 1 for b in bits)
    s_obs = abs(s) / math.sqrt(n)
    p_value = erfc(s_obs / math.sqrt(2))

    return {
        "test": "Frequency (Monobit)", "n": n,
        "s_n": s, "s_obs": s_obs, "p_value": p_value,
        "passed": p_value >= 0.01,
        "verdict": "通过" if p_value >= 0.01 else f"未通过 (p={p_value:.6f})",
    }


# -- 检测 2: Block Frequency Test --

def block_frequency_test(bits, M=128):
    n = len(bits)
    N_blocks = n // M
    if N_blocks == 0:
        return {"test": "Block Frequency", "p_value": 0, "passed": False}

    proportions = []
    for i in range(N_blocks):
        block = bits[i * M:(i + 1) * M]
        proportions.append(sum(block) / M)

    chi_sq = 4.0 * M * sum((p - 0.5) ** 2 for p in proportions)
    p_value = 1.0 - igamc(N_blocks / 2.0, chi_sq / 2.0)

    return {
        "test": "Block Frequency", "n": n, "M": M,
        "N_blocks": N_blocks, "chi_square": chi_sq,
        "p_value": p_value, "passed": p_value >= 0.01,
        "verdict": "通过" if p_value >= 0.01 else f"未通过 (p={p_value:.6f})",
        "proportions": proportions,
    }


# -- 检测 3: Runs Test --

def runs_test(bits):
    n = len(bits)
    if n == 0:
        return {"test": "Runs", "p_value": 0, "passed": False}

    pi = sum(bits) / n

    tau = 2.0 / math.sqrt(n)
    if abs(pi - 0.5) >= tau:
        return {
            "test": "Runs", "n": n, "pi": pi,
            "p_value": 0, "passed": False,
            "verdict": f"未执行 (pi={pi:.4f} 偏离 0.5 过多)",
        }

    runs = 1
    for i in range(1, n):
        if bits[i] != bits[i - 1]:
            runs += 1

    num = abs(runs - 2.0 * n * pi * (1 - pi))
    denom = 2.0 * math.sqrt(2.0 * n) * pi * (1 - pi)
    p_value = erfc(num / denom) if denom != 0 else 0

    return {
        "test": "Runs", "n": n, "pi": pi,
        "runs_observed": runs,
        "runs_expected": 2 * n * pi * (1 - pi) + 1,
        "p_value": p_value, "passed": p_value >= 0.01,
        "verdict": "通过" if p_value >= 0.01 else f"未通过 (p={p_value:.6f})",
    }


# -- 检测 4: Longest Run of Ones --

def longest_run_ones_test(bits):
    n = len(bits)
    if n < 128:
        return {"test": "Longest Run of Ones", "p_value": 0, "passed": False,
                "verdict": "样本不足 (n < 128)"}
    if n < 6272:
        M = 8
    elif n < 750000:
        M = 128
    else:
        M = 10000

    N_blocks = n // M
    if N_blocks == 0:
        return {"test": "Longest Run of Ones", "p_value": 0, "passed": False}

    max_runs = []
    for i in range(N_blocks):
        block = bits[i * M:(i + 1) * M]
        max_run = cur_run = 0
        for b in block:
            if b == 1:
                cur_run += 1
                max_run = max(max_run, cur_run)
            else:
                cur_run = 0
        max_runs.append(max_run)

    if M == 8:
        categories = [1, 2, 3, 4]
        theoretical = [0.2148, 0.3672, 0.2305, 0.1875]
    else:
        categories = [1, 2, 3, 4]
        theoretical = [0.1174, 0.2430, 0.2493, 0.3903]

    observed = [0] * len(categories)
    for r in max_runs:
        if M == 8:
            if r <= 1: observed[0] += 1
            elif r == 2: observed[1] += 1
            elif r == 3: observed[2] += 1
            else: observed[3] += 1
        else:
            if r <= 4: observed[0] += 1
            elif r <= 6: observed[1] += 1
            elif r <= 8: observed[2] += 1
            else: observed[3] += 1

    chi_sq = 0
    for i in range(len(categories)):
        expected = theoretical[i] * N_blocks
        if expected > 0:
            chi_sq += (observed[i] - expected) ** 2 / expected

    dof = len(categories) - 1
    p_value = 1.0 - igamc(dof / 2.0, chi_sq / 2.0)

    return {
        "test": "Longest Run of Ones", "n": n, "M": M,
        "N_blocks": N_blocks, "chi_square": chi_sq, "dof": dof,
        "p_value": p_value, "passed": p_value >= 0.01,
        "verdict": "通过" if p_value >= 0.01 else f"未通过 (p={p_value:.6f})",
    }


# -- 检测 5: Approximate Entropy Test --

def approximate_entropy_test(bits, m=2):
    n = len(bits)
    if n < 2 * m:
        return {"test": "Approximate Entropy", "p_value": 0, "passed": False,
                "verdict": f"样本不足 (n < 2m={2*m})"}

    def phi(k):
        padded = bits + bits[:k - 1]
        total = n
        patterns = Counter()
        for i in range(total):
            patterns[tuple(padded[i:i + k])] += 1

        phi_val = 0.0
        for count in patterns.values():
            p = count / total
            if p > 0:
                phi_val += p * math.log(p)
        return phi_val

    phi_m = phi(m)
    phi_m1 = phi(m + 1)
    ap_en = phi_m - phi_m1

    chi_sq = 2.0 * n * (math.log(2) - ap_en)
    dof = 2 ** m
    p_value = 1.0 - igamc(dof / 2.0, chi_sq / 2.0)

    return {
        "test": "Approximate Entropy", "n": n, "m": m,
        "ap_en": ap_en, "chi_square": chi_sq, "dof": dof,
        "p_value": p_value, "passed": p_value >= 0.01,
        "verdict": "通过" if p_value >= 0.01 else f"未通过 (p={p_value:.6f})",
    }


# -- 检测 6: Cumulative Sums Test --

def cumulative_sums_test(bits, mode="forward"):
    n = len(bits)
    if n == 0:
        return {"test": "Cumulative Sums", "p_value": 0, "passed": False}

    x = [2 * b - 1 for b in bits]
    S = [0]
    for xi in x:
        S.append(S[-1] + xi)

    if mode == "forward":
        z = max(abs(s) for s in S)
    else:
        z = max(abs(s) for s in reversed(S))

    sum1 = 0
    for k in range(int((-n / z + 1) / 4), int((n / z - 1) / 4) + 1):
        sum1 += norm_cdf((4 * k + 1) * z / math.sqrt(n))
        sum1 -= norm_cdf((4 * k - 1) * z / math.sqrt(n))

    sum2 = 0
    for k in range(int((-n / z - 3) / 4), int((n / z - 1) / 4) + 1):
        sum2 += norm_cdf((4 * k + 3) * z / math.sqrt(n))
        sum2 -= norm_cdf((4 * k + 1) * z / math.sqrt(n))

    p_value = max(0, min(1, 1.0 - sum1 + sum2))

    return {
        "test": f"Cumulative Sums ({mode})", "n": n, "z": z,
        "p_value": p_value, "passed": p_value >= 0.01,
        "verdict": "通过" if p_value >= 0.01 else f"未通过 (p={p_value:.6f})",
        "partial_sums": S,
    }


# -- 检测 7: Serial Test --

def serial_test(bits, m=2):
    n = len(bits)
    if n < m:
        return {"test": "Serial", "p_value": 0, "passed": False,
                "verdict": f"样本不足 (n < m={m})"}

    def psi_sq(k):
        padded = bits + bits[:k - 1]
        patterns = Counter()
        for i in range(n):
            patterns[tuple(padded[i:i + k])] += 1
        return (2 ** k / n) * sum(cnt ** 2 for cnt in patterns.values()) - n

    psi_m = psi_sq(m)
    psi_m1 = psi_sq(m - 1)
    psi_m2 = psi_sq(m - 2) if m >= 2 else 0

    delta1 = psi_m - psi_m1
    delta2 = psi_m - 2 * psi_m1 + psi_m2
    dof1 = 2 ** (m - 1)
    dof2 = 2 ** (m - 2) if m >= 2 else 1

    p_value1 = 1.0 - igamc(dof1 / 2.0, delta1 / 2.0)
    p_value2 = 1.0 - igamc(dof2 / 2.0, delta2 / 2.0)

    return {
        "test": "Serial", "n": n, "m": m,
        "psi_sq_m": psi_m, "psi_sq_m1": psi_m1,
        "delta1": delta1, "delta2": delta2,
        "p_value_1": p_value1, "p_value_2": p_value2,
        "passed": p_value1 >= 0.01 and p_value2 >= 0.01,
        "verdict": "通过" if (p_value1 >= 0.01 and p_value2 >= 0.01) else "未通过",
    }


# -- NIST 测试套件 --

class NISTTestSuite:

    def __init__(self, bits, name="未知序列"):
        self.bits = bits
        self.name = name
        self.results = []

    def run_all(self):
        print(f"\n  [NIST] {self.name} ({len(self.bits)} bits)")

        tests = [
            ("Frequency (Monobit)", lambda: frequency_test(self.bits)),
            ("Block Frequency (M=128)", lambda: block_frequency_test(self.bits, M=128)),
            ("Runs", lambda: runs_test(self.bits)),
            ("Longest Run of Ones", lambda: longest_run_ones_test(self.bits)),
            ("Approximate Entropy (m=2)", lambda: approximate_entropy_test(self.bits, m=2)),
            ("Cumulative Sums (Forward)", lambda: cumulative_sums_test(self.bits, mode="forward")),
            ("Cumulative Sums (Backward)", lambda: cumulative_sums_test(self.bits, mode="backward")),
            ("Serial (m=2)", lambda: serial_test(self.bits, m=2)),
        ]

        self.results = []
        for name, test_fn in tests:
            try:
                result = test_fn()
                self.results.append(result)
                p = result.get("p_value", result.get("p_value_1", -1))
                if isinstance(p, (int, float)):
                    s = "PASS" if result.get("passed", False) else "FAIL"
                    print(f"    {name:40s}  p={p:.6f}  {s}")
                else:
                    print(f"    {name:40s}  {result.get('verdict', '?')}")
            except Exception as e:
                self.results.append({
                    "test": name, "p_value": 0, "passed": False,
                    "verdict": f"错误: {e}",
                })
                print(f"    {name:40s}  错误: {e}")
        return self.results

    def summary_table(self):
        lines = []
        lines.append(f"  {'检测项目':40s}  {'p-value':>10s}  {'结果':>6s}")
        lines.append("  " + "-" * 60)
        passed = total = 0
        for r in self.results:
            total += 1
            name = r.get("test", "?")
            pv = r.get("p_value", r.get("p_value_1", "N/A"))
            pv_str = f"{pv:.6f}" if isinstance(pv, float) else str(pv)
            verdict = "PASS" if r.get("passed", False) else "FAIL"
            if r.get("passed", False):
                passed += 1
            lines.append(f"  {name:40s}  {pv_str:>10s}  {verdict:>6s}")
        lines.append("  " + "-" * 60)
        lines.append(f"  通过率: {passed}/{total} ({passed/total*100:.1f}%)")
        return "\n".join(lines)


# -- 主程序 --

def run_nist_tests():
    print("\n  NIST SP 800-22 随机性检测 (alpha=0.01)")
    print()

    N = 256
    n_bits = 100000

    from random_test import CRandLCG, PyRandomMT

    lcg = CRandLCG(seed=42)
    mt = PyRandomMT(seed=42)
    all_results = {}

    print(f"  参数: N={N}, 序列长度={n_bits} bits")
    print()

    # LCG-LSB
    print("  [1/4] C标准库 rand()%N -> LSB")
    lcg.state = 42
    lcg_values = [lcg.rand_mod_n(N) for _ in range(n_bits)]
    lcg_bits_lsb = extract_bits_from_sequence(lcg_values, N, "lsb")
    suite = NISTTestSuite(lcg_bits_lsb, "LCG (LSB)")
    suite.run_all()
    all_results["LCG-LSB"] = suite

    # MT-LSB
    print("\n  [2/4] Mersenne Twister -> LSB")
    mt = PyRandomMT(seed=42)
    mt_values = [mt.rand_mod_n(N) for _ in range(n_bits)]
    mt_bits_lsb = extract_bits_from_sequence(mt_values, N, "lsb")
    suite = NISTTestSuite(mt_bits_lsb, "MT (LSB)")
    suite.run_all()
    all_results["MT-LSB"] = suite

    # LCG-Median
    print("\n  [3/4] C标准库 rand()%N -> Median")
    lcg.state = 42
    lcg_values = [lcg.rand_mod_n(N) for _ in range(n_bits)]
    lcg_bits_med = extract_bits_from_sequence(lcg_values, N, "median")
    suite = NISTTestSuite(lcg_bits_med, "LCG (Median)")
    suite.run_all()
    all_results["LCG-Median"] = suite

    # MT-Median
    print("\n  [4/4] Mersenne Twister -> Median")
    mt = PyRandomMT(seed=42)
    mt_values = [mt.rand_mod_n(N) for _ in range(n_bits)]
    mt_bits_med = extract_bits_from_sequence(mt_values, N, "median")
    suite = NISTTestSuite(mt_bits_med, "MT (Median)")
    suite.run_all()
    all_results["MT-Median"] = suite

    return all_results


def main():
    print("  NIST SP 800-22 随机性检测")
    print()

    t0 = time.time()
    results = run_nist_tests()
    elapsed = time.time() - t0

    print("\n" + "=" * 60)
    print("  检测结果汇总")
    print("=" * 60)
    print()

    for key, suite in results.items():
        print(f"  [{key}]")
        print(suite.summary_table())
        print()

    # 保存结果
    output_path = "D:/python/NIST_SP800-22_检测结果.txt"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("NIST SP 800-22 随机性检测结果报告\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"显著性水平: alpha = 0.01\n\n")
        for key, suite in results.items():
            f.write(f"[{key}]\n")
            f.write(suite.summary_table())
            f.write("\n\n")

    print(f"  结果已保存至: {output_path}")
    print(f"  总耗时: {elapsed:.1f} 秒")
    print()


if __name__ == "__main__":
    main()
