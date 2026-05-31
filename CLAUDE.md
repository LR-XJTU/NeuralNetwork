# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概述

手写 C++ 全连接神经网络（MLP），用于一维函数拟合。文件名虽叫 CNN，实际没有卷积层。

## 编译与运行

编译器：MinGW64，路径 `D:/Dev-Cpp/MinGW64/bin/g++.exe`。

```bash
MINGW="D:/Dev-Cpp/MinGW64"
$MINGW/bin/g++.exe -std=c++11 -Wall -Wextra -O2 main.cpp cnn.cpp -o cnn.exe
./cnn.exe
```

编译必须通过 `-Wall -Wextra` 零警告。新增代码注意 `-Wsign-compare`（循环变量与 `.size()` 比较用 `size_t`）。

## 编码

所有 `.cpp` 和 `.h` 文件为 **UTF-8 编码**。`Dev-C++ 5.11` 编辑器不支持 UTF-8，中文在 Dev-C++ 中显示为乱码属正常——编辑用 VS Code 或 Cursor。

## 架构

三层抽象：

- **Neuron** — 单神经元，存权重 `w_in`（正向传播）、`w_out`（指针指向下游权重的地址，反向传播时取用）、偏置 b、激活值 x、delta 梯度。激活函数用函数指针 (f/df) 在构造时绑定
- **Layer** — 神经元数组，代理调用各神经元的 forward/backward/update
- **NeutralNetwork** — 建网络、连权重、训练循环、验证

关键设计点：
- 权重只在 `w_in` 存一份，`w_out` 存指针指向对应 `w_in` 元素，反向传播时通过指针取出
- 连接建立是双向的：正向 `in`/`w_in`，反向 `out`/`w_out`
- He 初始化（`sqrt(6/n_in)`），适配 LeakyReLU
- Min-max 归一化输入和输出，训练/验证时自动反归一化
- 每 epoch shuffle 训练数据，SGD 逐样本更新

## 文件说明

| 文件 | 作用 |
|------|------|
| `cnn.h` | 类定义、激活函数声明 |
| `cnn.cpp` | 全部实现 |
| `main.cpp` | 入口，创建网络 → 训练 → 验证 |
| `param.cfg` | 网络配置（层数、神经元数、学习率、epoch、激活函数、偏置初值），`#` 开头行为注释 |
| `Test.dat` | 训练数据，tab 分隔，每行 `x\ty` |
| `Validate.dat` | 训练后自动生成，每行 `x\t预测值` |
| [`CHANGELOG.md`](CHANGELOG.md) | 修改日志，每次改代码后必须同步更新 |

## 配置格式 (param.cfg)

```
<层数> <输入层神经元> <隐藏1神经元> ... <输出层神经元>
<学习率>
<误差限（归一化后，达到即早停）>
<激活函数: 0=Sigmoid, 1=ReLU, 2=LeakyReLU>
<偏置初值>
<Epoch数>
```

## 修改日志

**修改任何代码后必须更新 [`CHANGELOG.md`](CHANGELOG.md)**，区分是原始代码的问题还是本次修改引入的。

## 已知限制

- 所有层共用一个激活函数和偏置初值，无法逐层不同的配置
- 无 mini-batch，每个样本独立做一次权重更新
- 纯 MLP，无卷积、残差连接、BatchNorm
- 输入/输出维度固定为一维（单变量函数拟合场景）
- 超过 4~5 层会出现梯度消失（没有残差连接和 BatchNorm 支撑深层训练）
- 数据只做 min-max 归一化，不含周期特征编码；拟合周期函数时需要在数据生成阶段手动加入 sin/cos 特征
