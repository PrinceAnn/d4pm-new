# D4PM

`D4PM` 是一个面向 EEG 去伪迹任务的双分支扩散模型项目。它的核心思想不是只训练一个“从带噪 EEG 直接恢复干净 EEG”的网络，而是同时学习：

- 干净 EEG 的分布先验
- 伪迹 / artifact 的分布先验

然后在推理阶段通过联合后验采样，把这两个先验和观测到的带噪 EEG 一起融合，得到更稳定、更高保真的去噪结果。

这份 README 重点面向刚入门这个项目的读者，尽量把“项目怎么组织”“数据如何准备”“模型如何训练”“推理如何运行”“论文方法在代码里对应哪里”说清楚。

## 1. 项目概览

### 1.1 这个项目解决什么问题

EEG 信号中常见的 EOG、EMG、ECG 等伪迹会严重影响后续分析。传统方法在以下场景下效果往往受限：

- 单通道 EEG
- 伪迹和 EEG 强相关
- 多类型伪迹混合存在

这个项目实现的 `D4PM` 采用双分支条件扩散模型：

- 一个分支学习 `clean EEG` 的先验
- 一个分支学习 `artifact` 的先验
- 推理时使用联合后验采样（joint posterior sampling）协同恢复干净 EEG

### 1.2 核心脚本说明

- `train_d4pm.py`：训练 EEG 分支，目标是预测干净 EEG 的扩散噪声
- `train_d4pm_artifacts.py`：训练 artifact 分支，目标是预测伪迹信号的扩散噪声
- `test_joint.py`：同时加载两个分支，执行联合采样推理并评估结果
- `lightning_d4pm.py`：PyTorch Lightning 训练封装，负责数据模块、训练循环、日志和 checkpoint
- `DDPM_joint.py`：扩散过程、训练损失、单分支采样和联合后验采样的核心实现
- `denoising_model_eegdnet_class.py`：EEG 分支网络结构
- `denoising_model_eegdnet_class_noise.py`：artifact 分支网络结构
- `Data_Preparation/data_for_eegdnet.py`：数据混合、SNR 构造、train/val/test 划分

### 1.3 目录输出说明

训练完成后，输出通常位于：

- `check_points/EEG_d4pm/`：EEG 分支权重、日志、TensorBoard、CSV 日志
- `check_points/Artifacts_d4pm/`：artifact 分支权重、日志、TensorBoard、CSV 日志

其中常见文件包括：

- `model.pth`：最佳验证集模型导出的 DDPM 权重
- `final.pth`：训练结束时保存的最终 DDPM 权重
- `last.ckpt`：Lightning checkpoint
- `best-*.ckpt`：验证集最优 checkpoint
- `csv_logs/`：训练指标 CSV
- `tb_logs/`：TensorBoard 日志

## 2. 方法总览：从论文到代码

### 2.1 用一句话理解 D4PM

可以把它理解为：

> 用两个条件扩散模型分别建模 `clean EEG` 和 `artifact`，再在推理时通过观测一致性约束，把两者联合起来重建干净 EEG。

### 2.2 观测模型

在代码里，联合推理的基本假设可以写成：

$$
y \approx x + \gamma h
$$

其中：

- $y$：观测到的带伪迹 EEG
- $x$：目标干净 EEG
- $h$：artifact / noise 成分
- $\gamma$：artifact 的缩放系数

这对应 `DDPM_joint.py` 里的 `joint_denoising()`。

### 2.3 为什么是双分支

常规单分支方法只学 `y -> x` 的恢复映射。D4PM 额外显式建模 artifact 分支，有两个好处：

- 干净 EEG 和伪迹的先验可以分别学习，表达能力更强
- 推理时可以利用 “clean + artifact = observed” 的约束，减少不合理的恢复结果

### 2.4 代码里与论文算法图的对应关系

你看到的论文算法图，基本对应 `DDPM_joint.py` 中的 `joint_denoising()`：

- 初始化 `x_t` 和 `h_t` 为高斯噪声
- 每一步分别预测 EEG 分支噪声 `eps_x` 和 artifact 分支噪声 `eps_h`
- 反推得到当前时刻的 `x0_pred` 和 `h0_pred`
- 计算残差 `residual = y_observed - (x0_pred + gamma * h0_pred)`
- 用 `lambda_dc` 和 `eta` 对两个分支做 data consistency 修正
- 再按扩散后验公式更新到下一步 `t-1`

## 3. 数据准备与样本构造

### 3.1 数据文件要求

程序会自动在以下目录查找数据：

- `./data/`
- `./data/EEGdenoiseNet/data/`

至少需要：

- `EEG_all_epochs.npy`
- `EOG_all_epochs.npy`
- `EMG_all_epochs.npy`

如果你启用 ECG，还需要：

- `ECG_all_epochs.npy`

### 3.2 当前代码支持的 artifact 类型

`Data_Preparation/data_for_eegdnet.py` 里固定支持：

- `EOG`
- `EMG`
- `ECG`

通过命令行参数指定，例如：

```bash
--artifact_types EOG,EMG
```

### 3.3 数据是如何混合出来的

在 `prepare_data()` 中，训练样本不是直接读取好的 noisy-clean 配对，而是动态构造：

1. 读取 clean EEG 和某类 artifact
2. 随机打乱两者顺序
3. 按 `train_per` 划分 train / val / test
4. 通过 `combin_num` 做多次重排增强
5. 为每个样本随机采样 SNR
6. 按 SNR 缩放 artifact 并与 clean EEG 相加，得到带伪迹信号

### 3.4 一个样本里到底有哪些量

对每个样本，代码最终会构造出：

- `X`：带伪迹 EEG，也就是模型条件输入
- `y`：对应的干净 EEG，作为 EEG 分支监督目标
- `y_noise`：对应的 artifact，作为 artifact 分支监督目标
- `label`：artifact 类型标签

在训练阶段，这几个量的含义非常重要：

- EEG 分支学的是 `X -> y`
- artifact 分支学的是 `X -> y_noise`

但更准确地说，它们都不是直接回归目标，而是在扩散框架中学习“目标的噪声”。

### 3.5 测试集如何组织

测试集不是随机单一 SNR，而是固定在 11 个档位上评估：

$$
[-5, -4, \dots, 4, 5] \text{ dB}
$$

这样 `test_joint.py` 可以分别统计不同 artifact 类型、不同 SNR 下的去噪指标。

## 4. 模型结构说明

### 4.1 网络输入是什么

两个分支的网络结构几乎一致，前向输入都是：

- 当前扩散状态 `x_t`
- 条件输入 `cond`，也就是观测到的带伪迹 EEG
- 扩散噪声强度 `noise_scale`
- artifact 类别 `class_prompt`

对应代码在：

- `denoising_model_eegdnet_class.py`
- `denoising_model_eegdnet_class_noise.py`

### 4.2 网络结构怎么理解

从实现上看，它是一个双流条件网络：

- `stream_x`：处理当前被加噪后的目标信号状态
- `stream_cond`：处理条件输入，也就是观测信号

每个流内部包含：

- 若干 `Conv1d`
- 若干 `EncoderLayer`

其中 `EncoderLayer` 使用多头自注意力 + 前馈层，所以这个项目确实不是纯 CNN，而是带有 Transformer 风格时序建模能力。

### 4.3 时间步和类别是如何注入的

代码里用了两类条件嵌入：

- `PositionalEncoding`：编码 diffusion timestep / noise level
- `ClassEmbedding`：编码 artifact 类型标签

之后通过 `FiLM` 模块注入到特征中，起到条件调制作用。

### 4.4 模型输出是什么

模型输出不是直接的 clean EEG，也不是直接的 artifact，而是扩散模型中对应时间步的噪声预测：

$$
\hat{\epsilon}_\theta
$$

然后 DDPM 根据这个噪声估计去恢复对应的 $x_0$。

## 5. 训练流程详解

### 5.1 训练入口

两个训练入口分别是：

- `train_d4pm.py`：训练 EEG 分支
- `train_d4pm_artifacts.py`：训练 artifact 分支

两者最终都调用：

- `lightning_d4pm.py` 中的 `run_lightning_training()`

### 5.2 数据模块是怎么组织 batch 的

`D4PMDataModule.setup()` 里会调用 `prepare_data()`，然后根据分支类型选择监督目标：

- 如果 `branch == "eeg"`，训练目标是 `y_train`
- 如果 `branch == "artifacts"`，训练目标是 `y_train_noise`

最后构造的数据集是：

```python
TensorDataset(target, noisy_input, label)
```

也就是：

- 第一个张量：该分支真正要学习的目标信号
- 第二个张量：观测到的带伪迹 EEG
- 第三个张量：artifact 类别标签

### 5.3 扩散训练在代码里是怎么做的

训练真正发生在 `DDPM_joint.py` 的 `p_losses()`：

1. 随机采样一个时间步 `t`
2. 从目标信号 `x_start` 出发加高斯噪声，得到 `x_noisy`
3. 用网络预测当前加入的噪声
4. 用预测噪声和真实噪声计算损失

损失函数目前是：

```python
nn.L1Loss(reduction='sum')
```

### 5.4 训练时模型到底在学什么

这是初学者最容易混淆的一点。

#### EEG 分支

EEG 分支并不是直接学：

$$
X \rightarrow y
$$

而是在条件扩散框架下学：

$$
\epsilon \sim q(x_t | y)
$$

也就是：给定带噪 EEG `X` 作为条件，学习如何对 `clean EEG` 的扩散状态去噪。

#### Artifact 分支

artifact 分支同理，只不过目标换成了 artifact 本体：

$$
\epsilon \sim q(h_t | h)
$$

因此，这两个分支分别学到了：

- 干净 EEG 的先验
- artifact 的先验

### 5.5 Lightning 训练器配置

`lightning_d4pm.py` 里当前使用：

- 优化器：`Adam`
- 学习率调度：`StepLR(step_size=1500, gamma=0.1)`
- 记录器：`CSVLogger`、`TensorBoardLogger`
- 检查点：`ModelCheckpoint(monitor='val_loss', mode='min')`

### 5.6 配置文件说明

当前常用配置文件：

- `config/base.yaml`：完整训练配置
- `config/mini.yaml`：快速 smoke test
- `config/quick.yaml`：较短的试运行配置
- `config/infer_smoke.yaml`：可用于快速推理测试

例如 `config/base.yaml` 当前默认：

- `epochs: 4000`
- `batch_size: 1024`
- `lr: 1e-3`
- `num_steps: 500`

这意味着完整训练会比较耗时，初次上手建议先用 `mini.yaml` 或 `quick.yaml`。

## 6. 推理流程详解

### 6.1 推理入口

推理脚本为：

- `test_joint.py`

它会：

1. 读取配置
2. 准备测试集
3. 加载 EEG 分支和 artifact 分支权重
4. 将 artifact 分支挂到 EEG 分支的 `model_h`
5. 调用 `joint_denoising()` 进行联合采样
6. 计算并保存评估指标

### 6.2 为什么推理时要两个模型一起加载

因为联合采样中同时需要：

- EEG 分支给出 clean EEG 方向的先验
- artifact 分支给出 artifact 方向的先验

只加载一个模型，就无法完成论文中的联合后验更新。

### 6.3 `joint_denoising()` 的核心步骤

在 `DDPM_joint.py` 中，联合采样流程可以概括为：

1. 初始化 `x_t` 和 `h_t` 为随机高斯噪声
2. 对每个时间步 `t = T, T-1, ..., 1`
3. EEG 分支预测 `eps_x`
4. artifact 分支预测 `eps_h`
5. 分别反推 `x0_pred` 和 `h0_pred`
6. 用观测模型计算残差
7. 用数据一致性项修正两个分支的估计
8. 基于 DDPM 后验公式更新到下一步
9. 循环结束后返回最终 `x0_pred`

### 6.4 数据一致性项是干什么的

代码里的关键步骤：

```python
residual = y_observed - (x0_pred + gamma * h0_pred)
x0_pred = x0_pred + lambda_dc * residual * eta
h0_pred = h0_pred + lambda_dc * residual * (1 - eta) / gamma
```

可以把它理解为：

- 如果当前 clean 和 artifact 的估计加起来和真实观测不匹配
- 就利用这个残差去修正两个分支
- `lambda_dc` 决定修正强度
- `eta` 决定残差更多分给 clean 分支还是 artifact 分支

### 6.5 推理输出指标

`test_joint.py` 会对每个 artifact 类型和每个 SNR 档位计算：

- `avg_RRMSE_temporal`
- `avg_RRMSE_spectral`
- `avg_CC`
- `avg_snr`
- `avg_p_value`

最终结果保存到：

- `denoising_results_joint.csv`

## 7. 快速上手

### 7.1 安装依赖

如果你已有可用的 Python 环境，可以先安装这些常用依赖：

```bash
pip install torch lightning numpy scipy scikit-learn pandas pyyaml
```

如果你已经有现成环境，也可以先检查 Python：

```bash
python -V
```

### 7.2 推荐的新手上手顺序

第一次接触这个项目，建议按下面顺序理解：

1. 先看 `Data_Preparation/data_for_eegdnet.py`
2. 再看 `lightning_d4pm.py`
3. 然后看 `DDPM_joint.py`
4. 最后再看 `test_joint.py`

这条路径可以帮助你先理解“数据是什么”，再理解“训练做了什么”，最后理解“联合推理为什么成立”。

### 7.3 最小可运行流程

如果你只想快速确认流程跑通，建议先只用 `EOG,EMG`，并用 `mini.yaml`。

#### 步骤 1：训练 artifact 分支

```bash
python train_d4pm_artifacts.py \
  --config mini.yaml \
  --device cpu \
  --n_type d4pm \
  --artifact_types EOG,EMG \
  --combin_num 1 \
  --train_per 0.8 \
  --seed 666 \
  --num_workers 0 \
  --max_samples_per_artifact 600 \
  --log_every_n_steps 1
```

#### 步骤 2：训练 EEG 分支

```bash
python train_d4pm.py \
  --config mini.yaml \
  --device cpu \
  --n_type d4pm \
  --artifact_types EOG,EMG \
  --combin_num 1 \
  --train_per 0.8 \
  --seed 666 \
  --num_workers 0 \
  --max_samples_per_artifact 600 \
  --log_every_n_steps 1
```

#### 步骤 3：联合推理

```bash
python test_joint.py \
  --config mini.yaml \
  --device cpu \
  --n_type d4pm \
  --artifact_types EOG,EMG \
  --combin_num 1 \
  --train_per 0.8 \
  --seed 666 \
  --max_samples_per_artifact 120 \
  --max_snr_levels 1 \
  --max_samples_per_group 2 \
  --lambda_dc 0.5 \
  --gamma 1.0 \
  --eta 0.3 \
  --output_csv denoising_results_joint_quick.csv \
  --log_file logs/inference_quick.log \
  --log_level INFO
```

## 8. 完整训练与推理命令

### 8.1 训练 artifact 分支

```bash
python train_d4pm_artifacts.py \
  --config base.yaml \
  --device cuda:0 \
  --n_type d4pm \
  --artifact_types EOG,EMG \
  --combin_num 11 \
  --train_per 0.8 \
  --seed 666 \
  --num_workers 0 \
  --log_every_n_steps 10
```

### 8.2 训练 EEG 分支

```bash
python train_d4pm.py \
  --config base.yaml \
  --device cuda:0 \
  --n_type d4pm \
  --artifact_types EOG,EMG \
  --combin_num 11 \
  --train_per 0.8 \
  --seed 666 \
  --num_workers 0 \
  --log_every_n_steps 10
```

### 8.3 联合推理

```bash
python test_joint.py \
  --config base.yaml \
  --device cuda:0 \
  --n_type d4pm \
  --artifact_types EOG,EMG \
  --combin_num 11 \
  --train_per 0.8 \
  --seed 666 \
  --lambda_dc 0.5 \
  --gamma 1.0 \
  --eta 0.3 \
  --max_samples_per_group 50 \
  --max_snr_levels 11 \
  --output_csv denoising_results_joint.csv \
  --log_file logs/inference.log \
  --log_level INFO
```

## 9. 关键参数说明

### 9.1 训练相关参数

- `--config`：配置文件名，位于 `config/` 下
- `--device`：如 `cpu`、`cuda:0`
- `--artifact_types`：artifact 类型列表，如 `EOG,EMG`
- `--combin_num`：样本重排增强次数
- `--train_per`：训练集比例
- `--seed`：随机种子
- `--num_workers`：Dataloader worker 数
- `--max_samples_per_artifact`：调试时限制每类 artifact 的样本数

### 9.2 联合推理相关参数

- `--lambda_dc`：数据一致性约束强度
- `--gamma`：artifact 缩放因子
- `--eta`：残差在 clean / artifact 分支之间的分配比例
- `--max_samples_per_group`：每个 artifact-SNR 组合最多评估多少样本
- `--max_snr_levels`：最多使用多少个 SNR 档位

## 10. 与论文方法的对应理解

### 10.1 训练阶段学到了什么

训练结束后，你可以把两个模型理解成：

- EEG 分支：学到了“什么样的信号像干净 EEG”
- artifact 分支：学到了“什么样的信号像 EOG / EMG / ECG 伪迹”

### 10.2 推理阶段在做什么

推理阶段不是“一步预测”，而是一个迭代采样过程：

- 从纯噪声出发
- 逐步得到 clean EEG 和 artifact 的更合理估计
- 每一步都强制它们加起来尽量贴近真实观测信号

这也是扩散模型相比直接回归模型更稳定的一大原因。

## 11. 复现实验时的注意事项

- 训练和推理时尽量保持一致的 `--seed`
- 训练和推理时保持一致的 `--artifact_types`
- 训练和推理时使用一致的扩散配置 `--config`
- 推理前必须先训练两个分支
- 若 `model.pth` 不存在，代码会自动回退到 `final.pth`

当前标签映射按 `artifact_types` 的顺序确定。例如：

- `--artifact_types EOG,EMG`
  - `0 -> EOG`
  - `1 -> EMG`

## 12. 常见问题

### 12.1 找不到数据文件

如果报错类似：

```text
FileNotFoundError: ... EEG_all_epochs.npy
```

请确认数据位于以下任一目录：

- `./data/`
- `./data/EEGdenoiseNet/data/`

### 12.2 缺少 `ECG_all_epochs.npy`

如果你没有 ECG 数据，请不要把 ECG 写进 `--artifact_types`，例如使用：

```bash
--artifact_types EOG,EMG
```

### 12.3 找不到 `model.pth`

请确认两个分支都训练完成。推理脚本会优先加载：

- `model.pth`

如果不存在，会自动回退到：

- `final.pth`

### 12.4 GPU 不可用

如果 CUDA 不可用，请直接用：

```bash
--device cpu
```

### 12.5 多进程 DataLoader 报错

如果运行环境受限，建议：

```bash
--num_workers 0
```

## 13. 建议继续阅读的代码文件

如果你已经读完这份 README，下一步建议按下面顺序深入：

1. `Data_Preparation/data_for_eegdnet.py`
2. `lightning_d4pm.py`
3. `DDPM_joint.py`
4. `test_joint.py`

如果你要精读论文与实现的映射，重点关注：

- `DDPM.p_losses()`：训练损失
- `DDPM.predict_start_from_noise()`：从噪声恢复 `x_0`
- `DDPM.q_posterior()`：反向扩散后验
- `DDPM.joint_denoising()`：双分支联合推理
