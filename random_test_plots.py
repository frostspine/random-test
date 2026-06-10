#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
随机数统计分布测试 — 可视化图表生成

输出图表:
  1) 频率分布对比 (LCG vs MT)
  2) 卡方检验 z-score 对比
  3) 重复间隔分布
  4) 自相关图
  5) 蒙特卡罗法求 Pi 收敛图
  6) 均匀分布直方图
  7) 正态分布直方图
  8) 信息熵对比
  9) 综合仪表盘
"""

import math
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUTPUT_DIR = "D:/python/figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# -- 随机数生成器 (与 random_test.py 一致) --

class CRandLCG:
    RAND_MAX = 32767
    def __init__(self, seed=None):
        if seed is None:
            seed = int(time.time() * 1000000) & 0x7fffffff
        self.state = seed
        self.a = 1103515245
        self.c = 12345
        self.m = 2 ** 31
        self.name = "C标准库rand() LCG"
    def rand_c(self):
        self.state = (self.a * self.state + self.c) % self.m
        return self.state % (self.RAND_MAX + 1)
    def rand_mod_n(self, N):
        return self.rand_c() % N


class PyRandomMT:
    RAND_MAX = 32767
    def __init__(self, seed=None):
        import random
        self._rng = random.Random(seed if seed is not None else 42)
        self.name = "Python MT"
    def rand_mod_n(self, N):
        return self._rng.randint(0, N - 1)


def collect_data(rng, N, num_samples=50000):
    values = [rng.rand_mod_n(N) for _ in range(num_samples)]
    counts = [0] * N
    for v in values:
        counts[v] += 1
    last_pos = {}
    intervals = []
    for i, v in enumerate(values):
        if v in last_pos:
            intervals.append(i - last_pos[v])
        last_pos[v] = i
    return values, counts, intervals


def run_monte_carlo(max_points=1000000, steps=20):
    import random
    rng = random.Random(42)
    points_per_step = max_points // steps
    results = []
    inside = 0
    for step in range(1, steps + 1):
        n = points_per_step
        for _ in range(n):
            x, y = rng.random(), rng.random()
            if x * x + y * y <= 1.0:
                inside += 1
        total = step * points_per_step
        pi_est = 4.0 * inside / total
        results.append((total, pi_est))
    return results


# -- 绘图函数 --

def plot1_frequency_comparison():
    print("[1/9] 频率分布对比图")
    N_values = [10, 100, 1000, 30000]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    fig.suptitle("频率分布对比: C标准库 rand()%N  vs  Python Mersenne Twister",
                 fontsize=16, fontweight="bold")

    lcg = CRandLCG(seed=42)
    mt = PyRandomMT(seed=42)

    for idx, N in enumerate(N_values):
        lcg.state = 42
        lcg_counts = [0] * N
        for _ in range(50000):
            lcg_counts[lcg.rand_mod_n(N)] += 1
        lcg_freq = [c / 50000 * 100 for c in lcg_counts]

        mt = PyRandomMT(seed=42)
        mt_counts = [0] * N
        for _ in range(50000):
            mt_counts[mt.rand_mod_n(N)] += 1
        mt_freq = [c / 50000 * 100 for c in mt_counts]

        expected = 100.0 / N
        show = min(N, 50)
        x = range(show)

        ax = axes[0, idx]
        ax.bar(x, [lcg_freq[i] for i in range(show)],
               width=0.8, color="#E74C3C", alpha=0.7, label="LCG rand()%N")
        ax.axhline(expected, color="black", linestyle="--", linewidth=1.5, label=f"理论值 {expected:.2f}%")
        ax.set_title(f"N={N}", fontsize=12)
        ax.set_ylabel("频率 (%)")
        ax.legend(fontsize=8)
        ax.set_xlim(-0.5, show - 0.5)

        ax = axes[1, idx]
        ax.bar(x, [mt_freq[i] for i in range(show)],
               width=0.8, color="#3498DB", alpha=0.7, label="Python MT randint")
        ax.axhline(expected, color="black", linestyle="--", linewidth=1.5, label=f"理论值 {expected:.2f}%")
        ax.set_title(f"N={N}", fontsize=12)
        ax.set_ylabel("频率 (%)")
        ax.legend(fontsize=8)
        ax.set_xlim(-0.5, show - 0.5)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "01_频率分布对比.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  -> {path}")


def plot2_chi_square_comparison():
    print("[2/9] 卡方检验对比图")
    N_values = [2, 10, 100, 1000, 30000]
    lcg_zs, mt_zs = [], []

    for N in N_values:
        lcg = CRandLCG(seed=42)
        counts = [0] * N
        for _ in range(50000):
            counts[lcg.rand_mod_n(N)] += 1
        expected = 50000 / N
        chi = sum((c - expected) ** 2 / expected for c in counts)
        dof = N - 1
        lcg_zs.append((chi - dof) / math.sqrt(2 * dof))

        mt = PyRandomMT(seed=42)
        counts = [0] * N
        for _ in range(50000):
            counts[mt.rand_mod_n(N)] += 1
        chi = sum((c - expected) ** 2 / expected for c in counts)
        mt_zs.append((chi - dof) / math.sqrt(2 * dof))

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(N_values))
    width = 0.35

    bars1 = ax.bar(x - width/2, lcg_zs, width, label="C标准库 rand()%N",
                   color="#E74C3C", alpha=0.8)
    bars2 = ax.bar(x + width/2, mt_zs, width, label="Python Mersenne Twister",
                   color="#3498DB", alpha=0.8)

    ax.axhline(3.0, color="gray", linestyle="--", linewidth=1, alpha=0.7, label="z=+3")
    ax.axhline(-3.0, color="gray", linestyle="--", linewidth=1, alpha=0.7, label="z=-3")
    ax.axhline(0, color="black", linewidth=0.8)

    for bar, z in zip(bars1, lcg_zs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{z:.1f}", ha="center", fontsize=9, color="#E74C3C")
    for bar, z in zip(bars2, mt_zs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{z:.1f}", ha="center", fontsize=9, color="#3498DB")

    ax.set_xticks(x)
    ax.set_xticklabels([f"N={n}" for n in N_values], fontsize=12)
    ax.set_ylabel("卡方检验 z-score", fontsize=12)
    ax.set_title("卡方检验统计量对比\n(z-score 越接近 0，分布越均匀)", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "02_卡方检验对比.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  -> {path}")


def plot3_repeat_interval_histogram():
    print("[3/9] 重复间隔分布图")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("重复间隔分布 (N=100, samples=50000)", fontsize=14, fontweight="bold")

    N = 100
    for idx, (rng, label, color) in enumerate([
        (CRandLCG(seed=42), "C标准库 rand()%N", "#E74C3C"),
        (PyRandomMT(seed=42), "Python Mersenne Twister", "#3498DB")
    ]):
        last_pos = {}
        intervals = []
        for i in range(50000):
            v = rng.rand_mod_n(N)
            if v in last_pos:
                intervals.append(i - last_pos[v])
            last_pos[v] = i

        ax = axes[idx]
        ax.hist(intervals, bins=50, color=color, alpha=0.7, edgecolor="white", linewidth=0.5)
        ax.axvline(N, color="black", linestyle="--", linewidth=2, label=f"理论平均={N}")
        if intervals:
            avg = sum(intervals) / len(intervals)
            ax.axvline(avg, color="green", linestyle=":", linewidth=2, label=f"实测平均={avg:.1f}")
        ax.set_xlabel("重复间隔")
        ax.set_ylabel("频数")
        ax.set_title(label, fontsize=11)
        ax.legend(fontsize=9)
        ax.set_xlim(0, min(max(intervals) if intervals else 500, 500))

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "03_重复间隔分布.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  -> {path}")


def plot4_autocorrelation():
    print("[4/9] 自相关图")
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle("自相关检验对比", fontsize=14, fontweight="bold")

    max_lag = 30

    for row, (N, title_n) in enumerate([(2, "N=2"), (100, "N=100")]):
        for col, (rng, label, color) in enumerate([
            (CRandLCG(seed=42), "C标准库 rand()%N", "#E74C3C"),
            (PyRandomMT(seed=42), "Python Mersenne Twister", "#3498DB")
        ]):
            if isinstance(rng, CRandLCG):
                rng.state = 42
            else:
                rng._rng = __import__("random").Random(42)

            values = [rng.rand_mod_n(N) for _ in range(50000)]
            mean_v = sum(values) / len(values)
            var_v = sum((v - mean_v) ** 2 for v in values) / len(values)

            lags = list(range(1, max_lag + 1))
            acs = []
            for lag in lags:
                n = len(values) - lag
                num = sum((values[i] - mean_v) * (values[i + lag] - mean_v) for i in range(n))
                denom = n * var_v if n > 0 else 1
                acs.append(num / denom if denom != 0 else 0)

            ax = axes[row, col]
            ax.bar(lags, acs, width=0.6, color=color, alpha=0.7)
            ci = 1.96 / math.sqrt(50000)
            ax.axhline(ci, color="red", linestyle="--", linewidth=1, label=f"95% CI = +/-{ci:.4f}")
            ax.axhline(-ci, color="red", linestyle="--", linewidth=1)
            ax.axhline(0, color="black", linewidth=0.5)
            ax.set_xlabel("滞后阶数")
            ax.set_ylabel("自相关系数")
            ax.set_title(f"{label} ({title_n})", fontsize=10)
            ax.legend(fontsize=8)
            ax.set_xlim(0, max_lag + 1)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "04_自相关对比.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  -> {path}")


def plot5_monte_carlo_convergence():
    print("[5/9] 蒙特卡罗收敛图")
    data = run_monte_carlo(1000000, 50)

    n_points = [d[0] for d in data]
    pi_ests = [d[1] for d in data]
    errors = [abs(p - math.pi) for p in pi_ests]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle("蒙特卡罗法求 Pi — 收敛性与误差分析", fontsize=14, fontweight="bold")

    ax1.axhline(math.pi, color="green", linestyle="--", linewidth=2, label=f"真实 Pi = {math.pi:.8f}")
    ax1.plot(n_points, pi_ests, color="#2C3E50", linewidth=2, marker="o", markersize=3, label="Pi 估计值")
    ax1.fill_between(n_points,
                     [math.pi - 1.96 * math.pi / math.sqrt(n) for n in n_points],
                     [math.pi + 1.96 * math.pi / math.sqrt(n) for n in n_points],
                     alpha=0.15, color="green", label="95% 置信区间")
    ax1.set_xlabel("投点总数")
    ax1.set_ylabel("Pi 估计值")
    ax1.set_xscale("log")
    ax1.legend(fontsize=10)
    ax1.grid(alpha=0.3)
    ax1.set_ylim(3.05, 3.25)

    sqrt_n = [1 / math.sqrt(n) for n in n_points]
    ax2.scatter(sqrt_n, errors, color="#E74C3C", alpha=0.6, s=20)
    z = np.polyfit(sqrt_n, errors, 1)
    p = np.poly1d(z)
    ax2.plot(sqrt_n, p(sqrt_n), color="black", linestyle="--",
             label=f"线性拟合: error = {z[0]:.2f}/sqrt(n) + {z[1]:.4f}")
    ax2.set_xlabel("1/sqrt(投点数)")
    ax2.set_ylabel("|Pi - Pi_est|")
    ax2.set_title("误差 ~ O(1/sqrt(n))", fontsize=12)
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "05_蒙特卡罗求π.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  -> {path}")


def plot6_uniform_histogram():
    print("[6/9] 均匀分布直方图")
    import random
    rng = random.Random(42)
    samples = [rng.random() for _ in range(100000)]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.hist(samples, bins=50, density=True, color="#3498DB", alpha=0.7,
            edgecolor="white", linewidth=0.5, label="实测分布")
    ax.axhline(1.0, color="red", linestyle="--", linewidth=2, label="理论均匀分布")
    ax.set_xlabel("值", fontsize=12)
    ax.set_ylabel("概率密度", fontsize=12)
    ax.set_title("均匀分布 [0,1) 生成器验证 (100,000 样本)", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.set_xlim(0, 1)
    ax.grid(alpha=0.3, axis="y")

    mean = sum(samples) / len(samples)
    variance = sum((x - mean) ** 2 for x in samples) / len(samples)
    std = math.sqrt(variance)
    text = f"样本均值: {mean:.6f} (理论: 0.5)\n样本标准差: {std:.6f} (理论: {math.sqrt(1/12):.6f})"
    ax.text(0.98, 0.95, text, transform=ax.transAxes, fontsize=10,
            verticalalignment="top", horizontalalignment="right",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "06_均匀分布.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  -> {path}")


def plot7_normal_histogram():
    print("[7/9] 正态分布直方图")
    import random
    rng = random.Random(42)

    samples = []
    for _ in range(50000):
        u1, u2 = rng.random(), rng.random()
        z0 = math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)
        samples.append(z0)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.hist(samples, bins=60, density=True, color="#2ECC71", alpha=0.6,
            edgecolor="white", linewidth=0.5, label="实测分布 (Box-Muller)")

    x = np.linspace(-4, 4, 200)
    y = 1 / np.sqrt(2 * np.pi) * np.exp(-x ** 2 / 2)
    ax.plot(x, y, color="red", linewidth=2.5, label="理论 N(0,1) 分布")

    ax.set_xlabel("值", fontsize=12)
    ax.set_ylabel("概率密度", fontsize=12)
    ax.set_title("正态分布生成器验证: Box-Muller 变换 (50,000 样本)", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.set_xlim(-4, 4)
    ax.grid(alpha=0.3, axis="y")

    mean = sum(samples) / len(samples)
    variance = sum((x - mean) ** 2 for x in samples) / len(samples)
    std = math.sqrt(variance)
    m3 = sum((x - mean) ** 3 for x in samples) / len(samples)
    skewness = m3 / (std ** 3) if std > 0 else 0
    m4 = sum((x - mean) ** 4 for x in samples) / len(samples)
    kurtosis = m4 / (variance ** 2) if variance > 0 else 0

    text = (f"样本均值: {mean:.6f} (理论: 0)\n"
            f"样本标准差: {std:.6f} (理论: 1)\n"
            f"偏度: {skewness:.4f} (理论: 0)\n"
            f"峰度: {kurtosis:.4f} (理论: 3)")
    ax.text(0.98, 0.95, text, transform=ax.transAxes, fontsize=10,
            verticalalignment="top", horizontalalignment="right",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "07_正态分布.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  -> {path}")


def plot8_entropy_comparison():
    print("[8/9] 信息熵对比图")
    N_values = [2, 10, 100, 1000, 30000]
    lcg_entropies, mt_entropies, theoretical = [], [], []

    for N in N_values:
        theoretical.append(math.log2(N))

        lcg = CRandLCG(seed=42)
        counts = [0] * N
        for _ in range(50000):
            counts[lcg.rand_mod_n(N)] += 1
        entropy = 0
        for c in counts:
            if c > 0:
                entropy -= (c / 50000) * math.log2(c / 50000)
        lcg_entropies.append(entropy)

        mt = PyRandomMT(seed=42)
        counts = [0] * N
        for _ in range(50000):
            counts[mt.rand_mod_n(N)] += 1
        entropy = 0
        for c in counts:
            if c > 0:
                entropy -= (c / 50000) * math.log2(c / 50000)
        mt_entropies.append(entropy)

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(N_values))
    width = 0.25

    ax.bar(x - width, theoretical, width, color="#7F8C8D", alpha=0.5, label="理论最大熵")
    ax.bar(x, lcg_entropies, width, color="#E74C3C", alpha=0.8, label="C标准库 rand()%N")
    ax.bar(x + width, mt_entropies, width, color="#3498DB", alpha=0.8, label="Python Mersenne Twister")

    ax.set_xticks(x)
    ax.set_xticklabels([f"N={n}" for n in N_values], fontsize=12)
    ax.set_ylabel("信息熵 (bit)", fontsize=12)
    ax.set_title("信息熵对比: 理论最大值 vs 实际观测值", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)

    for i, (lcg_e, mt_e, th) in enumerate(zip(lcg_entropies, mt_entropies, theoretical)):
        ax.text(i - width/2, th + 0.5, f"LCG\n{lcg_e/th*100:.1f}%",
                ha="center", fontsize=8, color="#E74C3C")
        ax.text(i + width/2, th + 0.5, f"MT\n{mt_e/th*100:.1f}%",
                ha="center", fontsize=8, color="#3498DB")

    ax.set_ylim(0, max(theoretical) + 2)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "08_信息熵对比.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  -> {path}")


def plot9_lightweight_dashboard():
    print("[9/9] 综合仪表盘")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    fig.suptitle("随机数统计分布测试 — 关键指标汇总", fontsize=14, fontweight="bold")

    N_vals = [2, 10, 100, 1000, 30000]
    lcg_dev, mt_dev = [], []
    for N in N_vals:
        lcg = CRandLCG(seed=42)
        counts = [0] * N
        for _ in range(50000):
            counts[lcg.rand_mod_n(N)] += 1
        exp = 50000 / N
        lcg_dev.append(max(abs(c - exp) for c in counts) / exp * 100)

        mt = PyRandomMT(seed=42)
        counts = [0] * N
        for _ in range(50000):
            counts[mt.rand_mod_n(N)] += 1
        mt_dev.append(max(abs(c - exp) for c in counts) / exp * 100)

    ax = axes[0]
    x = np.arange(len(N_vals))
    w = 0.35
    ax.bar(x - w/2, lcg_dev, w, color="#E74C3C", alpha=0.8, label="LCG")
    ax.bar(x + w/2, mt_dev, w, color="#3498DB", alpha=0.8, label="MT")
    ax.set_xticks(x)
    ax.set_xticklabels([f"N={n}" for n in N_vals], fontsize=9)
    ax.set_ylabel("最大偏差 (%)", fontsize=10)
    ax.set_title("频率分布最大偏差", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    lcg_pass = mt_pass = lcg_total = mt_total = 0
    for N in N_vals:
        chi_exp = N - 1
        lcg = CRandLCG(seed=42)
        counts = [0] * N
        for _ in range(50000):
            counts[lcg.rand_mod_n(N)] += 1
        exp = 50000 / N
        chi = sum((c - exp) ** 2 / exp for c in counts)
        z = (chi - chi_exp) / math.sqrt(2 * chi_exp)
        lcg_total += 1
        if abs(z) < 3: lcg_pass += 1

        mt = PyRandomMT(seed=42)
        counts = [0] * N
        for _ in range(50000):
            counts[mt.rand_mod_n(N)] += 1
        chi = sum((c - exp) ** 2 / exp for c in counts)
        z = (chi - chi_exp) / math.sqrt(2 * chi_exp)
        mt_total += 1
        if abs(z) < 3: mt_pass += 1

    runs_lcg_pass = runs_mt_pass = runs_lcg_total = runs_mt_total = 0
    for N in N_vals:
        for rng_class, is_lcg in [(CRandLCG, True), (PyRandomMT, False)]:
            rng = rng_class(seed=42)
            vals = [rng.rand_mod_n(N) for _ in range(50000)]
            med = N / 2
            binary = [1 if v >= med else 0 for v in vals]
            runs = 1
            for i in range(1, len(binary)):
                if binary[i] != binary[i-1]:
                    runs += 1
            n1 = sum(binary); n0 = 50000 - n1
            exp_runs = 2*n0*n1/(n0+n1) + 1
            var_runs = (2*n0*n1*(2*n0*n1-n0-n1))/((n0+n1)**2*(n0+n1-1))
            z = (runs - exp_runs)/math.sqrt(var_runs) if var_runs > 0 else 0
            if is_lcg:
                runs_lcg_total += 1
                if abs(z) < 1.96: runs_lcg_pass += 1
            else:
                runs_mt_total += 1
                if abs(z) < 1.96: runs_mt_pass += 1

    labels = ["LCG\n卡方检验", "MT\n卡方检验", "LCG\n游程检验", "MT\n游程检验"]
    pass_rates = [lcg_pass/lcg_total*100, mt_pass/mt_total*100,
                  runs_lcg_pass/runs_lcg_total*100, runs_mt_pass/runs_mt_total*100]
    colors = ["#E74C3C", "#3498DB", "#E74C3C", "#3498DB"]
    bars = ax.bar(range(4), pass_rates, color=colors, alpha=0.8, width=0.5)
    for bar, rate in zip(bars, pass_rates):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"{rate:.0f}%", ha="center", fontsize=10, fontweight="bold")
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("通过率 (%)", fontsize=10)
    ax.set_title("统计检验通过率", fontsize=11)
    ax.set_ylim(0, 110)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[2]
    mc_data = [(1000, 3.168), (10000, 3.1792), (100000, 3.1342), (1000000, 3.1434)]
    sizes = [d[0] for d in mc_data]
    pi_vals = [d[1] for d in mc_data]
    errors = [abs(p - math.pi) / math.pi * 100 for p in pi_vals]
    ax.scatter(sizes, pi_vals, s=[50, 80, 120, 200], color="#2ECC71", alpha=0.8, zorder=5)
    ax.plot(sizes, pi_vals, color="#2ECC71", linestyle="--", alpha=0.5)
    ax.axhline(math.pi, color="red", linestyle="--", linewidth=1.5, label=f"真实 Pi={math.pi:.6f}")
    ax.set_xscale("log")
    ax.set_xlabel("投点数", fontsize=10)
    ax.set_ylabel("Pi 估计值", fontsize=10)
    ax.set_title("蒙特卡罗法求 Pi", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    for s, pv, e in zip(sizes, pi_vals, errors):
        ax.annotate(f"{pv:.4f}\n误差{e:.2f}%", (s, pv),
                    textcoords="offset points", xytext=(0, 12),
                    ha="center", fontsize=7)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "09_综合仪表盘.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  -> {path}")


# -- 主程序 --

def main():
    print("  随机数统计分布测试 — 可视化图表生成")
    print(f"  输出目录: {OUTPUT_DIR}")
    print()

    t0 = time.time()

    plot1_frequency_comparison()
    plot2_chi_square_comparison()
    plot3_repeat_interval_histogram()
    plot4_autocorrelation()
    plot5_monte_carlo_convergence()
    plot6_uniform_histogram()
    plot7_normal_histogram()
    plot8_entropy_comparison()
    plot9_lightweight_dashboard()

    elapsed = time.time() - t0
    print(f"\n  共 9 张图, 耗时 {elapsed:.1f} 秒")


if __name__ == "__main__":
    main()
