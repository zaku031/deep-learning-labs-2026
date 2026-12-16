# 深度学习实验（2026 秋）· 四次实验完整实现与结果

内蒙古大学 电子信息工程学院 · 2026 年秋季深度学习课程实验

- 姓名：白宸岳
- 学号：0241121846
- 班级：电信产教
- 运行环境：Python 3.12.11 + PyTorch 2.15.0+cpu（CPU 训练，seed = 42）

> 仓库地址：https://github.com/zaku031/deep-learning-labs-2026
>
> AI 项目演示：https://zaku031.github.io/deep-learning-labs-2026/ ｜ 线上系统：https://app-f159dfhh1jwh.miaoda.online

## 仓库结构

```
.
├── code/                  # 四个实验的完整代码（TODO 已补全，保留编号注释）
│   ├── lab1.py            # 张量运算、手写梯度 vs autograd、学习率对比
│   ├── lab2.py            # 多元线性回归 / 逻辑回归（二分类）
│   ├── lab3.py            # 鸢尾花 MLP、MNIST CNN、CIFAR-10 CNN
│   ├── lab4.py            # RNN / LSTM 字符级文本生成
│   ├── lab_utils.py       # 公共工具（随机种子、绘图、指标落盘）
│   ├── check_environment.py
│   ├── corpus.txt         # 实验四语料
│   ├── requirements.txt
│   └── 运行方法.txt
├── results/               # 16 组正式运行的完整输出（不含模型权重）
│   ├── lab1/  l1_lr001  l1_lr01  l1_lr05
│   ├── lab2/  l2_reg_base l2_reg_lr l2_reg_batch
│   │          l2_bin_base l2_bin_lr l2_bin_batch
│   ├── lab3/  l3_iris16 l3_iris32 l3_mnist l3_cifar
│   └── lab4/  l4_rnn24 l4_lstm24 l4_lstm48
├── report/                # 四次实验合并报告（zip 内含 Word + PDF）
│   └── 电信产教_0241121846_白宸岳_实验.zip
└── docs/                  # AI 项目演示页面（GitHub Pages 入口）
    └── index.html         # 社区应急响应平台 AI 项目演示（单页，含三端完整闭环）
```

每个结果目录包含 `config.json`、`history.csv`、`metrics.json` 以及训练曲线、拟合图 / 混淆矩阵、文本生成样例。

## 实验与关键结果

### 实验一：PyTorch 基础与梯度下降

同一 MSE 目标下，手写解析梯度与 `autograd` 两条路径的参数完全一致。

| 学习率 | 手写 w / b | autograd w / b | MSE | 两条曲线最大差 |
| --- | --- | --- | --- | --- |
| 0.01 | 1.4693 / 1.7387 | 1.4693 / 1.7387 | 0.8603 | 4.77e-07 |
| 0.1 | 2.9887 / 2.0046 | 2.9887 / 2.0046 | 0.0096 | 4.77e-07 |
| 0.5 | 2.9915 / 2.0046 | 2.9915 / 2.0046 | 0.0096 | 4.77e-07 |

lr=0.01 在 100 轮内仍处于欠拟合；lr=0.1 与 0.5 都已收敛，说明本任务的学习率在 0.1 以上不再是瓶颈。

### 实验二：线性回归与逻辑回归

| 配置 | 回归测试 MSE | 分类测试准确率 |
| --- | --- | --- |
| 基线 | 0.03755 | 91.00% |
| lr = 0.1 | 0.03831 | 92.50% |
| batch = 128 | 0.06684 | 84.50% |

批大小增大到 128 后两次任务都明显变差：在固定 30 轮预算下，更新次数减少带来的影响大于梯度噪声减少带来的收益。

### 实验三：全连接网络与卷积网络

| 模型 / 数据集 | 参数量 | 测试损失 | 测试准确率 |
| --- | --- | --- | --- |
| 鸢尾花 MLP（hidden=16） | 131 | 0.34029 | 90.00% |
| 鸢尾花 MLP（hidden=32） | 259 | 0.29289 | 90.00% |
| MNIST CNN | — | 0.18870 | 94.98% |
| CIFAR-10 CNN | — | 1.44777 | 47.99% |

CIFAR-10 的主要错误集中在猫↔狗（309 例）、飞机↔船（176 例）、鹿↔鸟（154 例）；MNIST 中 7→9（55 例）、2→8（26 例）、3→2（23 例）最多。

### 实验四：RNN / LSTM 字符级文本生成

| 模型 / 配置 | 测试损失 | 字符准确率 | 困惑度 |
| --- | --- | --- | --- |
| RNN · seq_len=24 | 0.31368 | 89.55% | 1.3685 |
| LSTM · seq_len=24 | 0.44044 | 89.82% | 1.5534 |
| LSTM · seq_len=48 | 1.20734 | 85.49% | 3.3446 |

在三组配置里 RNN-24 的损失与困惑度最低；seq_len 从 24 增到 48 后每个 epoch 的可用训练窗口减半，10 轮内未收敛，生成文本出现明显重复与乱码。

## 复现方式

```bash
python -m pip install -r code/requirements.txt
python code/check_environment.py

# 实验一：三种学习率
python code/lab1.py --lr 0.01 --out outputs/l1_lr001
python code/lab1.py --lr 0.1  --out outputs/l1_lr01
python code/lab1.py --lr 0.5  --out outputs/l1_lr05

# 实验二：回归 + 分类，各三组配置
python code/lab2.py --task regression --out outputs/l2_reg_base
python code/lab2.py --task binary --lr 0.1 --out outputs/l2_bin_lr

# 实验三
python code/lab3.py --dataset iris --hidden 16 --out outputs/l3_iris16
python code/lab3.py --dataset mnist --download --out outputs/l3_mnist
python code/lab3.py --dataset cifar10 --download --out outputs/l3_cifar

# 实验四
python code/lab4.py --model rnn  --seq-len 24 --out outputs/l4_rnn24
python code/lab4.py --model lstm --seq-len 24 --out outputs/l4_lstm24
python code/lab4.py --model lstm --seq-len 48 --out outputs/l4_lstm48
```

`--smoke` 只用于检查链路是否跑通（极小数据、1 轮），不能作为正式结果。

## 报告

四次实验合并为一份完整报告，章节编号为实验 01～04，封面含学院、专业、班级、姓名、学号、实验编号、运行环境与仓库链接，正文收录四次实验的全部结果图（40 幅）与指标表（14 张），图题、表题按章节编号；
报告以 `report/电信产教_0241121846_白宸岳_实验.zip` 的形式存放，内含 Word 与 PDF 两个文件。

全文 34 页，含封面、五章正文与附录。

| 章节 | 页码 | 图数 | 主要指标 |
| --- | --- | --- | --- |
| 实验 01 PyTorch 基础与梯度下降比较 | 2–6 | 7 | 手写梯度与 autograd 参数一致，MSE≈0.0096 |
| 实验 02 多元线性回归与逻辑回归 | 7–15 | 13 | 回归 MSE 0.0376，分类准确率 92.5% |
| 实验 03 全连接网络与卷积网络分类 | 16–23 | 13 | MNIST 94.98%，CIFAR-10 47.99% |
| 实验 04 RNN 与 LSTM 字符级文本生成 | 24–31 | 7 | RNN-24 困惑度 1.368，LSTM-48 升至 3.345 |
| 五 综合讨论 | 32–33 | — | 损失对齐、训练预算、指标结构三条线索 |
| 附录 A 与参考文献 | 34 | — | 环境版本、目录对照、复现方式 |

## AI 项目演示

- 演示页面：<https://zaku031.github.io/deep-learning-labs-2026/>
- 线上系统：<https://app-f159dfhh1jwh.miaoda.online>，登录页点击体验账号可直接进入：`admin_demo`、`resident_demo`、`volunteer_demo`（密码 demo123456）。
- 业务链路：居民一键上报 → AI 语义理解与自动定级 → 管理员智能调度派单 → 志愿者就近响应 → 居民确认归档，另有每日聚集扫描与主动预警。
- 演示页为单文件 HTML（无外部依赖，离线可看）：先讲清社区应急的三类痛点，再说明大模型如何嵌进业务闭环，最后以居民端、管理端、志愿者端三个身份走完一次真实工单的完整流程。

## 说明

- 结果目录未包含 `best.pt` 等模型权重，也未提交数据集与虚拟环境，符合提交规范。
- 由于本机（Windows）的应用程序控制策略拦截了未签名的 `torch_python.dll`，全部训练在 Linux CPU 环境完成，依赖版本与课程 `requirements.txt` 保持一致。