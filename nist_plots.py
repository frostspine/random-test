#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
NIST SP 800-22 检测结果可视化
"""

import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUTPUT_DIR = "D:/python/figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def plot_nist_summary():
    print("[10/11] NIST SP 800-22 检测结果图")

    tests = [
        "Frequency", "Block\nFrequency", "Runs", "Longest\nRun of 1s",
        "Approx.\nEntropy", "Cum.\nSums (F)", "Cum.\nSums (B)", "Serial"
    ]

    lcg_lsb_p = [1.000000, 0.000000, 0.000000, 1.000000, 1.000000, 1.000000, 1.000000, 1.000000]
    mt_lsb_p = [0.112408, 0.606864, 0.741000, 1.000000, 0.555556, 0.198890, 0.198890, 0.730185]
    lcg_lsb_p_plot = [1e-10 if p == 0 else p for p in lcg_lsb_p]

    lcg_med_p = [0.954608, 1.000000, 0.000001, 1.000000, 0.999939, 1.000000, 1.000000, 0.999995]
    mt_med_p = [0.694968, 0.979657, 0.568883, 1.000000, 0.129949, 0.706355, 0.706355, 0.212491]
    lcg_med_p_plot = [1e-10 if p < 1e-10 else p for p in lcg_med_p]

    alpha = 0.01
    alpha_log = -math.log10(alpha)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("NIST SP 800-22 随机性检测结果对比 (100,000 bits, alpha=0.01)",
                 fontsize=15, fontweight="bold")

    x = np.arange(len(tests))
    w = 0.35

    # 左图: LSB
    ax = axes[0]
    ax.bar(x - w/2, [-math.log10(max(p, 1e-15)) for p in lcg_lsb_p_plot],
           w, color="#E74C3C", alpha=0.8, label="LCG rand()%N (LSB)")
    ax.bar(x + w/2, [-math.log10(max(p, 1e-15)) for p in mt_lsb_p],
           w, color="#3498DB", alpha=0.8, label="Python MT (LSB)")
    ax.axhline(alpha_log, color="red", linestyle="--", linewidth=2,
               label=f"alpha=0.01 (-log10={alpha_log:.0f})", alpha=0.7)

    for i, (lcg_p, mt_p) in enumerate(zip(lcg_lsb_p_plot, mt_lsb_p)):
        lcg_pass = lcg_p >= alpha
        mt_pass = mt_p >= alpha
        ax.text(i - w/2, -math.log10(max(lcg_p, 1e-15)) + 0.3,
                "PASS" if lcg_pass else "FAIL", ha="center", fontsize=10,
                color="green" if lcg_pass else "red", fontweight="bold")
        ax.text(i + w/2, -math.log10(max(mt_p, 1e-15)) + 0.3,
                "PASS" if mt_pass else "FAIL", ha="center", fontsize=10,
                color="green" if mt_pass else "red", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(tests, fontsize=9)
    ax.set_ylabel("-log10(p-value)", fontsize=11)
    ax.set_title("LSB 位提取方式", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, 8)

    # 右图: Median
    ax = axes[1]
    ax.bar(x - w/2, [-math.log10(max(p, 1e-15)) for p in lcg_med_p_plot],
           w, color="#E74C3C", alpha=0.8, label="LCG rand()%N (Median)")
    ax.bar(x + w/2, [-math.log10(max(p, 1e-15)) for p in mt_med_p],
           w, color="#3498DB", alpha=0.8, label="Python MT (Median)")
    ax.axhline(alpha_log, color="red", linestyle="--", linewidth=2,
               label=f"alpha=0.01", alpha=0.7)

    for i, (lcg_p, mt_p) in enumerate(zip(lcg_med_p_plot, mt_med_p)):
        lcg_pass = lcg_p >= alpha
        mt_pass = mt_p >= alpha
        ax.text(i - w/2, -math.log10(max(lcg_p, 1e-15)) + 0.3,
                "PASS" if lcg_pass else "FAIL", ha="center", fontsize=10,
                color="green" if lcg_pass else "red", fontweight="bold")
        ax.text(i + w/2, -math.log10(max(mt_p, 1e-15)) + 0.3,
                "PASS" if mt_pass else "FAIL", ha="center", fontsize=10,
                color="green" if mt_pass else "red", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(tests, fontsize=9)
    ax.set_ylabel("-log10(p-value)", fontsize=11)
    ax.set_title("Median 位提取方式", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, 8)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "10_NIST_SP800-22_检测结果.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  -> {path}")


def plot_nist_pass_rate():
    print("[11/11] NIST 通过率对比图")

    fig, ax = plt.subplots(figsize=(8, 5.5))

    groups = ["LCG\n(LSB)", "LCG\n(Median)", "MT\n(LSB)", "MT\n(Median)"]
    rates = [6/8*100, 7/8*100, 8/8*100, 8/8*100]
    colors = ["#E74C3C", "#E67E22", "#3498DB", "#2ECC71"]

    bars = ax.bar(range(4), rates, color=colors, alpha=0.85, width=0.5, edgecolor="gray")
    for bar, rate in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"{rate:.0f}% ({'PASS' if rate == 100 else 'FAIL'})",
                ha="center", fontsize=12, fontweight="bold")

    ax.set_xticks(range(4))
    ax.set_xticklabels(groups, fontsize=11)
    ax.set_ylabel("通过率 (%)", fontsize=12)
    ax.set_title("NIST SP 800-22 检测通过率对比\n(8项检测, alpha=0.01)", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 120)
    ax.axhline(100, color="green", linestyle="--", linewidth=1, alpha=0.5, label="100% 全通过")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    ax.text(0.5, -0.15,
            "LCG低位(LSB)因周期性问题Block Frequency和Runs检测未通过\n"
            "Mersenne Twister 全部8项检测通过",
            transform=ax.transAxes, ha="center", fontsize=9,
            bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "11_NIST_通过率对比.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  -> {path}")


def main():
    import time
    print("  NIST 检测结果可视化")
    t0 = time.time()
    plot_nist_summary()
    plot_nist_pass_rate()
    print(f"\n  完成! 耗时 {time.time()-t0:.1f} 秒")


if __name__ == "__main__":
    main()
