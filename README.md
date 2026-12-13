# 阶段 1 · 50 Hz 腕式 PPG 抗运动伪影

项目 X202610359286。此目录包含可直接上传的 Colab 笔记本、同源 Python 实现，以及可独立运行的标准库资源核算脚本。

## 在 Colab 运行

上传 `stage1_nrf52832_denoise_colab.ipynb`，选择 **运行时 → 更改运行时类型 → T4 GPU → 全部运行**。六个单元已内嵌完整实现，只上传笔记本即可。第二格从 PhysioNet 读取 BIDMC 1.0.0 全部 53 份 WFDB 原始记录。缺少记录时会报告错误。第二格中的 `EPOCHS` 默认为 15，`BATCH` 默认为 96。

第四格打印五组消融表。第五格显示 Test Sample #0 的压力、振动、波形和中心拼接结果。第六格下载 ZIP，包含四个文件。

| 文件 | 内容 |
|---|---|
| `v2_cascade_nano_unet_50hz.pth` | 四通道级联 FP32 权重、训练幅值单位、输入顺序、选定轮次与 smoke 标志 |
| `ablation_report.json` | 数据来源、分组、随机种子、选定轮次、五组逐项平均指标及 HR 有效率 |
| `test_sample_0.png` | 相同噪声实例的模型对比、单窗预测与中心拼接对比 |
| `ppg_bandpass_50hz.h` | CMSIS-DSP DF2T 的四节浮点 SOS，含反馈系数符号转换 |

## 本地命令

在本目录运行。核算脚本只需 Python 3。训练脚本需要 NumPy、SciPy、PyTorch、Matplotlib 和 WFDB，完整数据准备建议安装 Numba。

```bash
python ram_and_ops_budget.py
python -m pip install numpy scipy torch matplotlib wfdb neurokit2 numba
python stage1_nrf52832_denoise.py --smoke-test
python stage1_nrf52832_denoise.py --epochs 15 --batch-size 96 --seed 2026
```

`--data-dir PATH` 指向本地含 `bidmc01.hea/.dat` 至 `bidmc53.hea/.dat` 的目录，省略时在线读取。`--output-dir PATH` 指定输出目录，默认在脚本旁的 `stage1_results/`；`--smoke-test` 用合成脉搏、每个编号一窗、一个 epoch，默认输出到 `stage1_smoke/`。导入模块不会触发下载或训练。

## 实验与信号约定

- 125→50 Hz 采用因果抗混叠 FIR 和 2/5 抽取，FIR 延迟为 0.20 秒，标签与输入共享延迟。腕表 100→50 Hz 使用连续两点均值，再按两点抽取可为后续 25 Hz 支路提供数据。
- 带通采用 SciPy 的 `butter(N=4, [0.5,8], btype="bandpass")`。四阶低通原型经带通变换后产生四个 SOS，即八阶数字带通。SOS 沿时间正向运行。MCU 给每路分配八个 float32 状态，按头文件的节序调用 `arm_biquad_cascade_df2T_init_f32`。详情见 [CMSIS-DSP DF2T](https://arm-software.github.io/CMSIS-DSP/main/group__BiquadCascadeDF2T.html)。
- Ch0 为商业光学 AFE 或 MXene/n-Si 光电通道，Ch1 为 KX122 模长低通或 MXene/PDMS 压阻，Ch2 为动态加速度或 PVDF 振动。BIDMC 提供 PLETH，压力和振动参考来自同步仿真。目标为同一条源 PLETH 的因果带通波形。数据说明见 [PhysioNet BIDMC 1.0.0](https://physionet.org/content/bidmc/1.0.0/)。
- 每个样本从连续有效记录取出 **512 点真实前史 + 384 点上下文**，步长 128。先在整段合成压力幅值调制、漂移、带扫频和谐波的突发运动及传感器独立噪声，再过滤、适配、丢弃预热段。每个测试索引使用 `RandomState(idx + 10000)`。训练噪声和 10% 的单参考失效按样本生成并缓存，三个网络跨轮次看到同一训练语料。相邻数据集样本为独立噪声实例，中心拼接只在同一实例内部进行。
- NLMS 在共同的 0.5–8 Hz 频带计算误差和双路联合功率；16 抽头，步长 0.015，泄漏 0.999。权重对未额外带通的参考估计伪影，光学残差通过输出带通。这样单次输出带通与目标同相位。调用 `y, state = nlms_dual_causal(x, a, b, state, return_state=True)` 可流式延续历史和滤波器状态。新受试者重新初始化。
- 仅使用 01–40 号拟合公共幅值单位，并在 01–40 号初训，用 41–44 号独立受试者的最低验证损失选择轮次。随后以同一初始化在 01–44 号全量重训至所选轮次。测试只使用 45–53 号。每个时间窗长 256 点（5.12 秒），训练损失默认只取中心 128 点；`morphology_hybrid_loss(..., center=False)` 可计算全窗对照。
- 四通道级联接收 `[光学, NLMS输出, 压力, 振动]`，网络学习对 NLMS 波形的残差修正。单、三通道模型学习对光学波形的修正。评估从两个相邻帧各保留 `[64:192]`，拼出同一条 256 点计分波形。等长离线输出对连续记录的两端复制端点。实时使用时可设置 `has_context=True` 只提交具有真实上下文的结果。每 2.56 秒产出 128 点，中心块最后一个样本需要 1.28 秒后视，块首约需 3.82 秒。中心裁切可降低窗边误差，具体改善程度见第五格的对照图。
- HR 取参考 PLETH 与输出各自的峰间期估计。表中 HR MAE 使用五组都能估计的同一组窗口，附有效数与共同数；JSON 另存每组所有有效窗的 MAE。其他指标使用全部可计分窗，SNR Gain 对比同窗 Raw 的均方误差，Raw 为 0 dB。历史 11.79/12.41 BPM 来自不同采样率、噪声和评估协议。

## nRF52832 资源

| 模型 | 可训练参数 | FP32 折叠系数 B | INT8 权重及 int32 偏置 B | 激活峰值 B | MAC/窗 |
|---|---:|---:|---:|---:|---:|
| 旧 3 通道，512 点，FP32 激活 | 27,046 | 106,264 | 28,225 | 180,224 | 3,654,144 |
| 新 1 通道，256 点，INT8 激活 | 10,910 | 42,296 | 11,585 | 10,496 | 704,512 |
| 新 3 通道，256 点，INT8 激活 | 10,944 | 42,432 | 11,619 | 11,008 | 713,216 |
| 新 4 通道，256 点，INT8 激活 | 10,961 | 42,500 | 11,636 | **11,264** | 717,568 |

旧模型三个 FP32 跳连合计 73,728 B（72 KiB），已超过整片 64 KiB RAM。新模型用近邻上采样和加法跳连，低采样率先做逐点投影以节省 MAC。核算按 batch=1、含输入输出、16 字节对齐、first-fit 缓冲复用、BN 折叠、原位加法，并假设反射填充由索引读取。INT8 激活峰值是这套调度的静态结果。实际 TFLM/CMSIS 后端的工作区、量化表、IIR/NLMS 状态、采集环缓冲、栈、OLED 和 SoftDevice 均需在固件中单独核对。模型指标使用 FP32 推理；INT8 量化精度及板上峰值尚待测量。

按 64 MHz 和假设的 2 cycles/MAC，四通道卷积约 22.42 ms/窗；每 2 秒推理一次约占 1.12%，连续 128 点步长对应 2.56 秒。此估算不包含搬运、激活函数、池化、加法、反射寻址与中断开销。

## 验证记录

逐层核算、数学自检、Notebook 与轻量运行的本机输出见同目录 `verification.txt`。

