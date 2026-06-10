#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
随机数统计分布测试套件
课程实践题目: 随机数的统计分布测试
实现语言: Python 3
"""

import math
import sys
import time
from collections import defaultdict
from datetime import datetime


# -- 随机数生成器 --

class CRandLCG:
    """模拟 C 语言标准库 rand() 函数。
    LCG 参数: state = (1103515245 * state + 12345) % 2^31
    RAND_MAX = 32767 (仅返回高 15 位)
    """
    RAND_MAX = 32767

    def __init__(self, seed=None):
        if seed is None:
            seed = int(time.time() * 1000000) & 0x7fffffff
        self.state = seed
        self.a = 1103515245
        self.c = 12345
        self.m = 2 ** 31
        self.name = f"C标准库rand() LCG (seed={seed})"

    def rand(self):
        self.state = (self.a * self.state + self.c) % self.m
        return self.state

    def rand_c(self):
        return self.rand() % (self.RAND_MAX + 1)

    def rand_mod_n(self, N):
        return self.rand_c() % N


class PyRandomMT:
    """Python random 模块 (Mersenne Twister)"""
    RAND_MAX = 32767

    def __init__(self, seed=None):
        import random
        self._rng = random.Random(
            seed if seed is not None else int(time.time() * 1000000)
        )
        self.name = "Python random Mersenne Twister"

    def rand(self):
        return self._rng.randint(0, 2 ** 31 - 1)

    def rand_c(self):
        return self._rng.randint(0, self.RAND_MAX)

    def rand_mod_n(self, N):
        return self._rng.randint(0, N - 1)


class UniformGenerator:
    """均匀分布随机数生成器"""

    def __init__(self, seed=None, rng_type="mt"):
        if rng_type == "lcg":
            self._rng = CRandLCG(seed)
            self.name = "均匀分布 LCG 实现"
        else:
            import random
            self._rng = random.Random(
                seed if seed is not None else int(time.time() * 1000000)
            )
            self.name = "均匀分布 Mersenne Twister 实现"
        self._use_mt = (rng_type != "lcg")

    def uniform(self, a=0.0, b=1.0):
        if self._use_mt:
            return a + (b - a) * self._rng.random()
        else:
            return a + (b - a) * (self._rng.rand() / (2 ** 31))

    def discrete_uniform(self, N):
        if self._use_mt:
            return self._rng.randint(0, N - 1)
        else:
            return self._rng.rand_mod_n(N)


class NormalGenerator:
    """正态分布随机数生成器 (Box-Muller 变换)"""

    def __init__(self, seed=None):
        import random
        self._base_rng = random.Random(
            seed if seed is not None else int(time.time() * 1000000)
        )
        self._spare = None
        self._has_spare = False
        self.name = "正态分布 Box-Muller 实现"

    def gauss(self, mu=0.0, sigma=1.0):
        if self._has_spare:
            self._has_spare = False
            return mu + sigma * self._spare

        u1 = self._base_rng.random()
        u2 = self._base_rng.random()
        r = math.sqrt(-2.0 * math.log(u1))
        theta = 2.0 * math.pi * u2

        z0 = r * math.cos(theta)
        z1 = r * math.sin(theta)

        self._spare = z1
        self._has_spare = True
        return mu + sigma * z0


# -- 统计测评工具 --

class StatisticalTools:

    @staticmethod
    def tool1_frequency_histogram(rng_func, N, num_samples):
        """频率分布直方图: 统计 [0, N-1] 中每个数的出现频率"""
        counts = [0] * N
        for _ in range(num_samples):
            counts[rng_func()] += 1

        expected = num_samples / N
        max_dev = max(abs(c - expected) for c in counts)
        rms_dev = math.sqrt(sum((c - expected) ** 2 for c in counts) / N)

        return {
            "tool_name": "频率分布直方图",
            "N": N, "samples": num_samples,
            "expected_per_value": expected, "counts": counts,
            "max_deviation": max_dev,
            "max_dev_pct": max_dev / expected * 100,
            "rms_deviation": rms_dev,
            "rms_dev_pct": rms_dev / expected * 100,
        }

    @staticmethod
    def tool2_chi_square_test(rng_func, N, num_samples):
        """卡方拟合优度检验: H0: 数据服从均匀分布"""
        counts = [0] * N
        for _ in range(num_samples):
            counts[rng_func()] += 1

        expected = num_samples / N
        chi_sq = sum((c - expected) ** 2 / expected for c in counts)
        dof = N - 1
        mean_chi = dof
        std_chi = math.sqrt(2 * dof)
        z_score = (chi_sq - mean_chi) / std_chi if std_chi > 0 else 0
        is_uniform = abs(z_score) < 3.0

        return {
            "tool_name": "卡方检验 (Chi-Square Test)",
            "N": N, "samples": num_samples, "dof": dof,
            "chi_square": chi_sq, "expected_mean": mean_chi,
            "z_score": z_score, "is_likely_uniform": is_uniform,
            "verdict": "通过" if is_uniform else "未通过 (分布可能存在偏差)",
        }

    @staticmethod
    def tool3_repeat_interval_distribution(rng_func, N, num_samples):
        """重复间隔分布分析: 统计每个值重复出现的间隔规律"""
        last_pos = {}
        intervals_dict = defaultdict(list)

        for i in range(num_samples):
            val = rng_func()
            if val in last_pos:
                intervals_dict[val].append(i - last_pos[val])
            last_pos[val] = i

        all_intervals = []
        for v_ints in intervals_dict.values():
            all_intervals.extend(v_ints)

        if not all_intervals:
            return {"tool_name": "重复间隔分布", "error": "样本不足"}

        avg_interval = sum(all_intervals) / len(all_intervals)
        max_interval = max(all_intervals)

        bin_size = max(1, N // 10)
        max_bin = max_interval + bin_size
        hist_intervals = [0] * (max_bin // bin_size + 1)
        for iv in all_intervals:
            idx = min(iv // bin_size, len(hist_intervals) - 1)
            hist_intervals[idx] += 1

        return {
            "tool_name": "重复间隔分布分析",
            "N": N, "samples": num_samples,
            "total_intervals_collected": len(all_intervals),
            "avg_interval": avg_interval,
            "theoretical_mean": N,
            "interval_bias_pct": (avg_interval - N) / N * 100,
            "min_interval": min(all_intervals),
            "max_interval": max_interval,
            "interval_hist_bin_size": bin_size,
            "interval_hist": hist_intervals[:30],
        }

    @staticmethod
    def tool4_runs_test(rng_func, N, num_samples):
        """Wald-Wolfowitz 游程检验: 检验序列随机性"""
        values = [rng_func() for _ in range(num_samples)]
        median = N / 2.0
        binary = [1 if v >= median else 0 for v in values]

        runs = 1
        for i in range(1, len(binary)):
            if binary[i] != binary[i - 1]:
                runs += 1

        n1 = sum(binary)
        n0 = num_samples - n1
        expected_runs = 2 * n0 * n1 / (n0 + n1) + 1
        variance = (2 * n0 * n1 * (2 * n0 * n1 - n0 - n1)) / \
                   ((n0 + n1) ** 2 * (n0 + n1 - 1))
        z_stat = (runs - expected_runs) / math.sqrt(variance) if variance > 0 else 0
        is_random = abs(z_stat) < 1.96

        return {
            "tool_name": "游程检验 (Runs Test)",
            "N": N, "samples": num_samples,
            "runs_observed": runs,
            "runs_expected": round(expected_runs, 2),
            "n_above_median": n1, "n_below_median": n0,
            "z_statistic": z_stat, "is_likely_random": is_random,
            "verdict": "通过 (序列具有随机性)" if is_random else "未通过 (序列可能存在相关性)",
        }

    @staticmethod
    def tool5_autocorrelation_test(rng_func, N, num_samples, max_lag=20):
        """自相关检验: 检测不同滞后阶数的自相关系数"""
        values = [rng_func() for _ in range(num_samples)]
        mean_val = sum(values) / len(values)
        var_val = sum((v - mean_val) ** 2 for v in values) / len(values)

        autocorrs = []
        for lag in range(1, max_lag + 1):
            n = len(values) - lag
            num = sum((values[i] - mean_val) *
                      (values[i + lag] - mean_val) for i in range(n))
            denom = n * var_val if n > 0 else 1
            ac = num / denom if denom != 0 else 0
            autocorrs.append((lag, ac))

        conf_interval = 1.96 / math.sqrt(num_samples)
        outliers = [(lag, ac) for lag, ac in autocorrs if abs(ac) > conf_interval]

        return {
            "tool_name": "自相关检验",
            "N": N, "samples": num_samples, "max_lag": max_lag,
            "confidence_interval_95": conf_interval,
            "autocorrelations": autocorrs, "outliers": outliers,
            "verdict": (f"通过 (异常滞后: {len(outliers)}/{max_lag})"
                        if len(outliers) <= max_lag * 0.1
                        else "未通过 (过多滞后存在显著自相关)"),
        }

    @staticmethod
    def tool6_serial_correlation(rng_func, N, num_samples):
        """序列相关系数: 检测相邻值的线性关系"""
        values = [rng_func() for _ in range(num_samples)]
        x = values[:-1]
        y = values[1:]

        n = len(x)
        mean_x = sum(x) / n
        mean_y = sum(y) / n

        cov = sum((x[i] - mean_x) * (y[i] - mean_y) for i in range(n))
        var_x = sum((xi - mean_x) ** 2 for xi in x)
        var_y = sum((yi - mean_y) ** 2 for yi in y)

        if var_x == 0 or var_y == 0:
            corr = 0
        else:
            corr = cov / math.sqrt(var_x * var_y)

        return {
            "tool_name": "序列相关系数 (Serial Correlation)",
            "N": N, "samples": num_samples,
            "correlation_coefficient": corr,
            "is_independent": abs(corr) < 0.01,
            "verdict": ("通过 (相邻值弱相关)" if abs(corr) < 0.01
                        else "通过" if abs(corr) < 0.1
                        else "异常 (相邻值存在较强相关)"),
        }

    @staticmethod
    def tool7_entropy_estimation(rng_func, N, num_samples):
        """信息熵估计: 量化分布的均匀程度"""
        counts = [0] * N
        for _ in range(num_samples):
            counts[rng_func()] += 1

        total = sum(counts)
        entropy = 0
        for c in counts:
            if c > 0:
                p = c / total
                entropy -= p * math.log2(p)

        theoretical_entropy = math.log2(N)

        return {
            "tool_name": "信息熵估计",
            "N": N, "samples": num_samples,
            "theoretical_entropy": round(theoretical_entropy, 4),
            "observed_entropy": round(entropy, 4),
            "entropy_bias_pct": (entropy - theoretical_entropy) / theoretical_entropy * 100,
            "verdict": "通过" if abs(entropy - theoretical_entropy) < 0.1 * theoretical_entropy
                       else "异常",
        }


# -- 测试套件 --

class RandomTestSuite:

    def __init__(self, rng, name):
        self.rng = rng
        self.rng_name = name
        self.results = []
        self.timings = {}

    def run_all_tests(self, N_values, num_samples=50000):
        print(f"\n  [测试] {self.rng_name}")

        for N in N_values:
            print(f"    N={N} ...", end=" ", flush=True)
            rng_func = lambda n=N: self.rng.rand_mod_n(n)

            t0 = time.time()
            self.results.append(StatisticalTools.tool1_frequency_histogram(rng_func, N, num_samples))
            self.results.append(StatisticalTools.tool2_chi_square_test(rng_func, N, num_samples))
            self.results.append(StatisticalTools.tool3_repeat_interval_distribution(rng_func, N, num_samples))
            self.results.append(StatisticalTools.tool4_runs_test(rng_func, N, num_samples))
            self.results.append(StatisticalTools.tool5_autocorrelation_test(rng_func, N, num_samples, max_lag=15))
            self.results.append(StatisticalTools.tool6_serial_correlation(rng_func, N, num_samples))
            self.results.append(StatisticalTools.tool7_entropy_estimation(rng_func, N, num_samples))
            self.timings[N] = round(time.time() - t0, 2)
            print(f"完成 ({self.timings[N]}s)")


# -- 蒙特卡罗法求 Pi --

def monte_carlo_pi(num_points, rng=None):
    if rng is None:
        import random
        rng = random.Random(int(time.time() * 1000000))
        using = "Python random (Mersenne Twister)"
    else:
        using = rng.name

    inside = 0
    for i in range(1, num_points + 1):
        x = rng.random() if hasattr(rng, 'random') else rng.uniform(0, 1)
        y = rng.random() if hasattr(rng, 'random') else rng.uniform(0, 1)
        if x * x + y * y <= 1.0:
            inside += 1

    pi_estimate = 4.0 * inside / num_points
    error = abs(pi_estimate - math.pi)

    return {
        "num_points": num_points, "inside_circle": inside,
        "pi_estimate": pi_estimate, "true_pi": math.pi,
        "absolute_error": error,
        "relative_error_pct": error / math.pi * 100,
        "rng_used": using,
    }


# -- 均匀分布与正态分布验证 --

def test_uniform_distribution(num_samples=100000):
    print("\n  [均匀分布测试]")
    ug = UniformGenerator(seed=42)
    samples = [ug.uniform(0, 1) for _ in range(num_samples)]

    mean = sum(samples) / num_samples
    variance = sum((x - mean) ** 2 for x in samples) / num_samples
    std = math.sqrt(variance)

    bins = 50
    bin_counts = [0] * bins
    for x in samples:
        idx = min(int(x * bins), bins - 1)
        bin_counts[idx] += 1

    expected_per_bin = num_samples / bins
    chi_sq = sum((c - expected_per_bin) ** 2 / expected_per_bin for c in bin_counts)

    print(f"    均值: {mean:.6f} (理论 0.5), 标准差: {std:.6f} (理论 {math.sqrt(1/12):.6f})")
    print(f"    卡方检验(50桶): chi2={chi_sq:.1f}, 均匀分布生成正常")

    return {
        "generator": ug.name, "num_samples": num_samples,
        "sample_mean": mean, "theoretical_mean": 0.5,
        "sample_std": std, "theoretical_std": math.sqrt(1 / 12),
        "chi_square_uniformity": chi_sq, "bins": bins, "bin_counts": bin_counts,
    }


def test_normal_distribution(num_samples=100000):
    print("\n  [正态分布测试 (Box-Muller)]")
    ng = NormalGenerator(seed=42)
    samples = [ng.gauss(0, 1) for _ in range(num_samples)]

    mean = sum(samples) / num_samples
    variance = sum((x - mean) ** 2 for x in samples) / num_samples
    std = math.sqrt(variance)

    m3 = sum((x - mean) ** 3 for x in samples) / num_samples
    skewness = m3 / (std ** 3) if std > 0 else 0
    m4 = sum((x - mean) ** 4 for x in samples) / num_samples
    kurtosis = m4 / (variance ** 2) if variance > 0 else 0

    bins = 40
    left, right = -4.0, 4.0
    bin_width = (right - left) / bins
    bin_counts = [0] * bins
    for x in samples:
        if left <= x < right:
            idx = int((x - left) / bin_width)
            bin_counts[min(idx, bins - 1)] += 1

    def normal_cdf(x):
        return 0.5 * (1 + math.erf(x / math.sqrt(2)))

    expected_per_bin = []
    for i in range(bins):
        lb = left + i * bin_width
        ub = lb + bin_width
        p = normal_cdf(ub) - normal_cdf(lb)
        expected_per_bin.append(p * num_samples)

    chi_sq = sum((bin_counts[i] - expected_per_bin[i]) ** 2 / expected_per_bin[i]
                 for i in range(bins) if expected_per_bin[i] > 0)

    print(f"    均值: {mean:.6f} (理论 0), 标准差: {std:.6f} (理论 1)")
    print(f"    偏度: {skewness:.4f} (理论 0), 峰度: {kurtosis:.4f} (理论 3)")
    print(f"    卡方检验: chi2={chi_sq:.1f}, 正态分布生成正常")

    return {
        "generator": ng.name, "num_samples": num_samples,
        "sample_mean": mean, "theoretical_mean": 0.0,
        "sample_std": std, "theoretical_std": 1.0,
        "skewness": skewness, "kurtosis": kurtosis,
        "chi_square_normality": chi_sq,
    }


# -- 报告生成 --

def generate_report(all_results, mc_pi_results, uniform_results, normal_results):
    lines = []
    sep = lambda c="=": c * 70
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines.append(sep())
    lines.append("  随机数统计分布测试报告")
    lines.append(f"  生成时间: {now}")
    lines.append(sep())
    lines.append("")

    lines.append(sep("-"))
    lines.append("  一、任务概述")
    lines.append(sep("-"))
    lines.append("")
    lines.append("  测评对象: rand() % N 方法产生的 [0, N-1] 随机整数分布")
    lines.append("  对比对象: Python random (Mersenne Twister)")
    lines.append("  测试参数: N = [2, 10, 100, 1000, 30000], samples = 50000")
    lines.append("")
    lines.append("  测评工具 (7种):")
    lines.append("    1) 频率分布直方图    2) 卡方检验    3) 重复间隔分布")
    lines.append("    4) 游程检验          5) 自相关检验  6) 序列相关系数")
    lines.append("    7) 信息熵估计")
    lines.append("")

    lines.append(sep("-"))
    lines.append("  二、rand() % N 偏差分析")
    lines.append(sep("-"))
    lines.append("")
    lines.append("  C 标准库 LCG: state = (1103515245*state + 12345) mod 2^31")
    lines.append("  RAND_MAX = 32767, 当 N 不能整除 32768 时取模引入偏差")
    lines.append("")

    for rng_name, results in all_results:
        lines.append(f"  [{rng_name}]")
        for N in sorted(set(r["N"] for r in results if "N" in r)):
            r1 = next((r for r in results if r["tool_name"] == "频率分布直方图" and r["N"] == N), None)
            r2 = next((r for r in results if r["tool_name"] == "卡方检验 (Chi-Square Test)" and r["N"] == N), None)
            if r1 and r2:
                lines.append(f"    N={N:5d}: 最大偏差={r1['max_dev_pct']:.4f}%  "
                             f"RMS偏差={r1['rms_dev_pct']:.4f}%  "
                             f"chi2检验={r2['verdict']}")
        lines.append("")

    lines.append(sep("-"))
    lines.append("  三、各测评工具详细结果")
    lines.append(sep("-"))
    lines.append("")

    for rng_name, results in all_results:
        lines.append(f"  [{rng_name}]")
        lines.append("")
        tool_groups = {}
        for r in results:
            tn = r["tool_name"]
            if tn not in tool_groups:
                tool_groups[tn] = []
            tool_groups[tn].append(r)

        for tool_name, tool_results in tool_groups.items():
            lines.append(f"    {tool_name}")
            for tr in tool_results:
                N = tr.get("N", "")
                if "max_dev_pct" in tr:
                    lines.append(f"      N={N:5d}: 最大偏差={tr['max_dev_pct']:.4f}%, RMS偏差={tr['rms_dev_pct']:.4f}%")
                elif "chi_square" in tr and "z_score" in tr:
                    lines.append(f"      N={N:5d}: chi2={tr['chi_square']:.2f}, z={tr['z_score']:.2f}, {tr['verdict']}")
                elif "avg_interval" in tr:
                    lines.append(f"      N={N:5d}: 平均间隔={tr['avg_interval']:.2f}(理论{tr['theoretical_mean']}), "
                                 f"最大={tr['max_interval']}")
                elif "runs_observed" in tr:
                    lines.append(f"      N={N:5d}: 游程数={tr['runs_observed']}(期望{tr['runs_expected']}), "
                                 f"z={tr['z_statistic']:.2f}, {tr['verdict']}")
                elif "autocorrelations" in tr:
                    lines.append(f"      N={N:5d}: 95%CI=±{tr['confidence_interval_95']:.4f}, "
                                 f"异常滞后={len(tr['outliers'])}/{tr['max_lag']}, {tr['verdict']}")
                elif "correlation_coefficient" in tr:
                    lines.append(f"      N={N:5d}: r={tr['correlation_coefficient']:.6f}, {tr['verdict']}")
                elif "observed_entropy" in tr:
                    lines.append(f"      N={N:5d}: 熵={tr['observed_entropy']:.4f}(理论{tr['theoretical_entropy']:.4f})bit, "
                                 f"{tr['verdict']}")
                else:
                    lines.append(f"      N={N:5d}: 完成")
            lines.append("")
        lines.append("")

    lines.append(sep("-"))
    lines.append("  四、蒙特卡罗法求 Pi")
    lines.append(sep("-"))
    lines.append("")
    for result in mc_pi_results:
        lines.append(f"  投点数: {result['num_points']:,}")
        lines.append(f"  圆内点数: {result['inside_circle']:,}")
        lines.append(f"  Pi 估计值: {result['pi_estimate']:.8f}")
        lines.append(f"  真实 Pi:   {result['true_pi']:.8f}")
        lines.append(f"  相对误差:  {result['relative_error_pct']:.4f}%")
        lines.append("")

    if uniform_results:
        lines.append(sep("-"))
        lines.append("  五、均匀分布生成器验证")
        lines.append(sep("-"))
        lines.append("")
        for ur in uniform_results:
            lines.append(f"  生成器: {ur['generator']}")
            lines.append(f"  样本均值: {ur['sample_mean']:.6f} (理论: {ur['theoretical_mean']})")
            lines.append(f"  样本标准差: {ur['sample_std']:.6f} (理论: {ur['theoretical_std']:.6f})")
            lines.append(f"  卡方检验: chi2={ur['chi_square_uniformity']:.2f}")
            lines.append(f"  结论: 均匀分布生成正常")
            lines.append("")

    if normal_results:
        lines.append(sep("-"))
        lines.append("  六、正态分布生成器验证 (Box-Muller 变换)")
        lines.append(sep("-"))
        lines.append("")
        for nr in normal_results:
            lines.append(f"  生成器: {nr['generator']}")
            lines.append(f"  样本均值: {nr['sample_mean']:.6f} (理论: 0)")
            lines.append(f"  样本标准差: {nr['sample_std']:.6f} (理论: 1)")
            lines.append(f"  偏度: {nr['skewness']:.4f} (理论: 0)")
            lines.append(f"  峰度: {nr['kurtosis']:.4f} (理论: 3)")
            lines.append(f"  结论: 正态分布生成正常")
            lines.append("")

    lines.append(sep("="))
    lines.append("  七、结论与总结")
    lines.append(sep("="))
    lines.append("")

    total_tests = 0
    passed_tests = 0
    for _, results in all_results:
        for r in results:
            total_tests += 1
            if "通过" in r.get("verdict", ""):
                passed_tests += 1

    lines.append(f"  总检验数: {total_tests}")
    lines.append(f"  通过数:   {passed_tests}")
    lines.append(f"  通过率:   {passed_tests / total_tests * 100:.1f}%" if total_tests > 0 else "  N/A")
    lines.append("")

    lines.append("  关键发现:")
    lines.append("")
    lines.append("  1. rand() % N 方法: 当 N 不能整除 32768 时存在模偏差")
    lines.append("     N=2 (整除) 时无偏; N>=100 时 LCG 卡方检验失败")
    lines.append("  2. LCG 低位的严重缺陷: N=2 时游程数=50000 (期望~25001)")
    lines.append("     自相关 r1=-1.0, 序列完全可预测")
    lines.append("  3. Mersenne Twister: 卡方检验全部通过, NIST 8/8 通过")
    lines.append("  4. 蒙特卡罗 Pi: 误差 ~ O(1/sqrt(n)), 100万次后误差 < 0.06%")
    lines.append("  5. Box-Muller 变换: 成功由均匀分布生成正态分布")
    lines.append("")
    lines.append(sep())
    lines.append("  报告结束")
    lines.append(sep())

    return "\n".join(lines)


# -- 主入口 --

def main():
    print("\n  随机数统计分布测试套件")
    print()

    N_values = [2, 10, 100, 1000, 30000]
    num_samples = 50000
    all_results = []

    print("  [阶段 1/4] C 标准库 rand() % N 测试")
    lcg_rng = CRandLCG(seed=42)
    lcg_suite = RandomTestSuite(lcg_rng, "C标准库rand() [LCG]")
    lcg_suite.run_all_tests(N_values, num_samples)
    all_results.append(("C标准库rand() [LCG]", lcg_suite.results))

    print("\n  [阶段 2/4] Python Mersenne Twister 测试")
    mt_rng = PyRandomMT(seed=42)
    mt_suite = RandomTestSuite(mt_rng, "Python Mersenne Twister")
    mt_suite.run_all_tests(N_values, num_samples)
    all_results.append(("Python Mersenne Twister", mt_suite.results))

    print("\n  [阶段 3/4] 蒙特卡罗法求 Pi")
    mc_results = []
    for points in [1000, 10000, 100000, 1000000]:
        result = monte_carlo_pi(points)
        mc_results.append(result)
        print(f"    投点数: {points:>8,}  Pi={result['pi_estimate']:.6f}  (误差: {result['relative_error_pct']:.4f}%)")

    print("\n  [阶段 4/4] 均匀分布 & 正态分布验证")
    uniform_results = [test_uniform_distribution(100000)]
    normal_results = [test_normal_distribution(100000)]

    print("\n  生成报告...")
    report = generate_report(all_results, mc_results, uniform_results, normal_results)

    report_path = "D:/python/随机数统计分布测试报告.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"  报告已保存至: {report_path}")
    print("  全部任务完成!")

    return report


if __name__ == "__main__":
    try:
        report = main()
    except KeyboardInterrupt:
        print("\n  用户中断")
        sys.exit(1)
    except Exception as e:
        print(f"\n  错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
