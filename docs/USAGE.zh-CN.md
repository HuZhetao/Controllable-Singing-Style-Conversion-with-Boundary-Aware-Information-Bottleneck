# 使用指南

[English](USAGE.md) · [项目说明](../README.zh-CN.md) · [数据格式](DATA.zh-CN.md)

## 配置参数

从 `configs/config.json` 开始配置。路径相对于运行命令的工作目录，
因此请从项目根目录执行命令。

| 参数 | 用途 |
| --- | --- |
| `train.batch_size` | 每张 GPU 的批大小 |
| `train.learning_rate` | AdamW 学习率 |
| `train.epochs` | 最大训练轮数 |
| `train.max_speclen` | 每条训练样本的最大帧数，超长样本随机裁剪 |
| `train.segment_size` | 每次训练合成的音频采样点数，须能被 `data.hop_length` 整除 |
| `train.eval_interval` | 按优化器步数计算的验证间隔，零表示关闭 |
| `train.num_workers` | 数据加载进程数 |
| `train.keep_ckpts` | 保留的 G/D 权重对数量，零表示不自动清理 |
| `data.training_files`、`data.validation_files` | 每行一个 WAV 路径的列表 |
| `data.speaker_map` | WAV 文件名到歌手 ID 的 JSON 映射 |
| `data.feature_suffix` | 特征文件后缀，默认 `.wsp.pt` |
| `data.pooling` | `annotation`、`phoneme` 或 `none` |
| `model.ssl_dim` | 语义特征维数，Whisper medium 为 1024 |
| `model.n_speakers` | 歌手嵌入表大小，所有歌手 ID 必须在范围内 |
| `model.train_content_scale` | 训练时的语义分支缩放 |
| `model.infer_content_scale` | 推理时的语义分支缩放 |

解码器各层上采样倍数的乘积必须等于 `data.hop_length`。
默认音频配置为 24 kHz、256 点帧移和 80 个 mel 通道。

## 数据划分

在 JSON、F0 和语义特征文件准备完成后执行：

```bash
python preprocess_flist_config.py --source_dir dataset --seed 1234 --val-count 2 --test-count 2
```

脚本生成 `filelists/train.txt`、`val.txt`、`test.txt` 和 `speaker_map.json`。
每位歌手使用一个直接子目录。平铺数据目录需要 `--speaker-id`，
或者提供已有的歌手映射：

```bash
python preprocess_flist_config.py --source_dir dataset --existing-speaker-map path/to/speaker_map.json
```

使用 `--output-dir` 改变保存位置时，同步修改配置中的训练列表、验证列表和映射路径。
评测时按相应官方划分或歌曲划分建立列表；随机按片段划分可能让同一歌曲进入不同集合。

## 训练与权重保存

```bash
python train.py -c configs/config.json -m experiment
python train.py -c configs/config.json -m experiment --resume
```

开始新实验时使用新的运行名称。每轮结束保存 `G_<step>.pth` 和 `D_<step>.pth`。
续训需要配对的权重及模型、优化器、学习率调度器和全局步数状态，
从下一轮开始。保持模型结构、歌手映射和训练配置一致。

`--max-steps N` 限制总优化器步数；在一轮中途停止后，续训仍从下一轮开始。
`--device cpu` 可用于小规模运行检查，正式训练推荐使用 CUDA。

## 推理参数

```bash
python inference_main.py -m path/to/G_checkpoint.pth -c path/to/config.json --input-dir raw --speaker-id 0 -tech vibrato
```

| 参数 | 用途 |
| --- | --- |
| `-m`、`--model_path` | 转换模型权重 |
| `-c`、`--config_path` | 与权重匹配的配置 |
| `--input-dir` | 准备好的输入目录，默认 `raw` |
| `-n`、`--clean_names` | 目录中的输入文件名，省略时处理全部 WAV |
| `--speaker-id` | 目标歌手 ID，省略时按输入文件名查询配置中的映射 |
| `-tech`、`--tech` | 一种或多种技巧名称，或 `original` |
| `-t`、`--trans` | 同时将 F0 和 MIDI 移调指定半音数 |
| `-d`、`--device` | 如 `cuda`、`cuda:0`、`cpu`，默认自动选择 |
| `-ns`、`--noice_scale` | 采样噪声尺度，默认 0.4 |
| `-a`、`--auto_predict_f0` | 开启学习式 F0 预测，可能改变旋律 |
| `-od`、`--output_dir` | 输出目录，默认 `results` |

指定技巧名称会在整段输入上激活对应通道，并生成一个输出文件。
`original` 使用输入标注的帧级技巧矩阵。
技巧名称控制模型条件，不会额外启用独立的规则式颤音或滑音音高处理。
输出采样率为 24 kHz。

## 使用模型权重

检查权重中的张量维度：

```bash
python scripts/inspect_checkpoint.py path/to/G_checkpoint.pth
```

`model.ssl_dim` 应与 `pre.weight.shape[1]` 一致，
`model.n_speakers` 应与 `emb_g.weight.shape[0]` 一致。
其它模型参数和音素词表也需要匹配。

使用与训练时相同的编码器和特征类型；不同编码器即使输出维度相同，
也不能直接互换。歌手 ID 必须与权重训练时的映射一致。

## 常见问题

| 错误 | 检查方法 |
| --- | --- |
| 缺少标注或特征 | 每个 WAV 配齐 `.json`、`.wav.f0.npy` 和配置指定的特征文件 |
| 特征维数不匹配 | 检查编码器输出、`model.ssl_dim` 和权重输入维度 |
| 找不到歌手 ID | 指定 `--speaker-id` 或提供完整的文件名映射 |
| 权重参数名或形状不匹配 | 使用训练该权重时的模型结构和词表 |
| 采样率不符 | 先转换为单声道 24 kHz，再提取特征 |
| 数据不足以划分 | 保留非空训练集，适当减少验证、测试数量 |
| CUDA 不可用 | 安装匹配的 PyTorch CUDA 版本，或推理时选择 CPU |
| 找不到 FFmpeg | 安装 FFmpeg 并加入 PATH |

执行 `python <入口文件>.py --help` 可查看对应命令的全部参数。
