# random-test

模拟 C 语言 `rand() % N` 并与 Mersenne Twister 对比，评估不同随机数生成器的统计分布质量。

## 功能

- 模拟 C 标准库 LCG 和 Python Mersenne Twister 两种随机数生成器
- 频率分布直方图、卡方拟合优度检验、重复间隔分布分析
- Wald-Wolfowitz 游程检验、自相关检验、序列相关系数、信息熵估计
- NIST SP 800-22 随机性检测（8 项）
- Box-Muller 正态分布生成与蒙特卡罗法求 π
- 统计图表可视化

## 依赖

```bash
pip install numpy scipy matplotlib
```

## 运行

```bash
python random_test.py         # 核心测试 & 报告生成
python nist_tests.py          # NIST SP 800-22 检测
python random_test_plots.py   # 统计图表生成
python nist_plots.py          # NIST 结果可视化
```
