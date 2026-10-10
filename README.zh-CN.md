# Crazy Style Conversion

[English](README.md) · [使用指南](docs/USAGE.zh-CN.md) ·
[数据格式](docs/DATA.zh-CN.md) · [论文](https://arxiv.org/abs/2604.05526) ·
[音频演示](https://csscbaib.netlify.app/)

本项目提供可控歌唱风格转换代码，对应论文 **Controllable Singing Style Conversion
with Boundary-Aware Information Bottleneck**，涉及 SVCC2025 的 S4 系统。

模型使用语义特征、音素、MIDI、F0、有声/无声标记、歌手 ID 和帧级技巧矩阵，
通过 VITS 风格转换网络和 NSF-HiFiGAN 解码器生成单声道 24 kHz 歌声。

| 歌唱技巧 | 参数名称 |
| --- | --- |
| 混声 | `mix` |
| 假声 | `falsetto` |
| 气声 | `breathy` |
| 咽音 | `pharyngeal` |
| 滑音 | `glissando` |
| 颤音 | `vibrato` |

## 安装

使用 Python 3.10–3.12。按 [PyTorch 官方说明](https://pytorch.org/get-started/locally/)
安装适合设备的版本，并安装 [FFmpeg](https://ffmpeg.org/) 后加入 PATH。
训练和 Whisper 特征提取推荐使用 NVIDIA CUDA。

```bash
python -m venv .venv
# Windows PowerShell：.\.venv\Scripts\Activate.ps1
# Linux/macOS：source .venv/bin/activate
python -m pip install -r requirements.txt
```

以下命令均从项目根目录执行。数据集和预训练转换权重需要另行准备。

## 准备数据

每位歌手使用一个子目录，每个 WAV 配一个同名 JSON。
不同歌手的 WAV 文件名也必须保持唯一。

```text
dataset_raw/
  singer_a/
    song_a_001.wav
    song_a_001.json
  singer_b/
    song_b_001.wav
    song_b_001.json
```

标注结构见[数据格式说明](docs/DATA.zh-CN.md)与[示例 JSON](examples/annotation.json)。

```bash
python resample.py --in_dir dataset_raw --out_dir2 dataset --sr2 24000
python preprocess_wsp_f0_muti.py --in_dir dataset --model medium
python preprocess_f0_muti.py --in_dir dataset -c configs/config.json
python preprocess_flist_config.py --source_dir dataset
```

这些命令依次生成单声道 24 kHz 音频、Whisper 特征、F0 数组、训练/验证/测试列表
及歌手映射。Whisper 首次运行时会下载模型。
默认 `medium` 输出 1024 维特征，与配置中的 `model.ssl_dim` 一致。
划分脚本默认验证、测试各保留两条音频，可用 `--val-count`、`--test-count` 调整。
单歌手的平铺目录需要增加 `--speaker-id 0`。

## 训练

```bash
python train.py -c configs/config.json -m experiment
```

权重、训练配置和 TensorBoard 日志保存在 `logs/experiment/`。
根据显存调整 `train.batch_size`，该值为每张 GPU 的批大小。
训练脚本自动使用可用的 CUDA GPU。

```bash
# 从下一轮继续训练
python train.py -c configs/config.json -m experiment --resume
```

配置参数和权重要求见[使用指南](docs/USAGE.zh-CN.md)。

## 推理

为每条输入准备以下文件：

```text
raw/
  example.wav
  example.json
  example.wav.wsp.pt
  example.wav.f0.npy
```

WAV 必须为单声道 24 kHz；JSON 需要包含已对齐的音素、MIDI 和技巧标注。
推理命令不会从任意音频自动生成对齐标注。
提取输入特征时，将预处理命令的 `--in_dir` 改为 `raw`。

使用权重及其配套配置，将示例中的 `G_1000.pth` 替换为实际权重名。
目标歌手 ID 应取自该权重训练时使用的映射。

```bash
python inference_main.py -m logs/experiment/G_1000.pth -c logs/experiment/config.json -n example.wav --speaker-id 0 -tech vibrato breathy
```

每种指定技巧生成一个 WAV，默认保存到 `results/`。
一次生成全部六种技巧：

```bash
python infer_batch.py -m logs/experiment/G_1000.pth -c logs/experiment/config.json --speaker-id 0
```

`-tech original` 保留标注中的技巧变化；`-t 2` 同时将 F0 和 MIDI 升两个半音；
`-d cpu` 使用 CPU 推理；`-od path/to/output` 指定输出目录。

## 项目结构

```text
configs/                 模型与训练配置
modules/                 网络层和可选 F0 预测器
vdecoder/                NSF-HiFiGAN 解码器
filelists/               数据划分与歌手映射
examples/                标注示例
scripts/                 项目和权重检查工具
tests/                   合成样本测试
docs/                    使用指南与数据格式说明
train.py                 训练入口
inference_main.py        技巧控制推理入口
infer_batch.py           六种技巧批量推理
preprocess_*.py          特征提取与数据划分
resample.py              音频重采样
```

## 检查

```bash
python scripts/check_repo.py
python -m unittest discover -s tests -v
```

## 引用与许可证

论文引用格式见[英文 README](README.md#citation)和 `CITATION.cff`。
许可证见 [LICENSE](LICENSE)，第三方组件见[版权声明](THIRD_PARTY_NOTICES.md)。
