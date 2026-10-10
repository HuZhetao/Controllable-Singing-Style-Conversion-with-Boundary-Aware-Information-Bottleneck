# 数据格式

[English](DATA.md) · [项目说明](../README.zh-CN.md) · [使用指南](USAGE.zh-CN.md)

## 每条音频需要的文件

| 文件 | 内容 |
| --- | --- |
| `song.wav` | 单声道 24 kHz 音频，重采样脚本保存为 PCM 16-bit WAV |
| `song.json` | 已对齐标注记录的列表 |
| `song.wav.f0.npy` | 一维 F0 数组，单位 Hz，零表示无声帧 |
| `song.wav.wsp.pt` | Whisper medium 特征，保存为 CPU 张量，形状为 `[1, 1024, T]` |

通过 `data.feature_suffix` 指定特征文件后缀，`model.ssl_dim` 指定特征通道数。
项目提供 Whisper 特征提取脚本；使用权重时，编码器和特征类型应与训练时一致。
歌手映射以 WAV 文件名为键，因此所有歌手目录中的 WAV 文件名都必须唯一。

帧率为 `sampling_rate / hop_length`，默认是 `24000 / 256` 帧每秒。
语义特征通过最近邻插值扩展到 F0 帧网格，并与频谱裁剪到共同长度。
F0 数组须为有限、非负数值。

## JSON 标注

参考[标注示例](../examples/annotation.json)。JSON 顶层是记录列表，
每条记录包含音符、音素及其在音频中的绝对时间。

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `note` | 整数列表 | MIDI 值，范围 `[0, 127]`，未标注帧使用零 |
| `note_start`、`note_end` | 数值列表 | 音符开始、结束时间，单位秒 |
| `ph` | 字符串列表 | 音素，词表外的值使用 `<UNK>` |
| `ph_start`、`ph_end` | 数值列表 | 音素开始、结束时间，单位秒 |
| 技巧名称 | 数值列表 | 技巧强度，范围 `[0, 1]`，缺省通道为零 |
| `<技巧名称>_start`、`<技巧名称>_end` | 可选数值列表 | 技巧的开始、结束时间，单位秒 |

音符、音素及有时间戳的技巧，其值列表与对应时间列表的长度须一致。
技巧未提供时间戳时，使用列表中的第一个值覆盖该记录的整个音素跨度；
要表达记录内部的技巧变化，请提供技巧时间戳。

时间须为有限、非负数值，并按时间顺序排列，区间应位于音频时长内。
帧区间包含开始位置、不包含结束位置。未标注的标签帧保持零或 PAD，
重叠区间以后写入的记录为准。

技巧通道固定按以下顺序排列：

```text
mix, falsetto, breathy, pharyngeal, glissando, vibrato
```

`phoneme_tokenizer.json` 包含 263 个词条。修改音素词表时，需要匹配的
音素嵌入表，并重新训练模型。

## 语义特征池化

`data.pooling` 可选择：

| 值 | 行为 |
| --- | --- |
| `annotation` | 在每条记录的第一个音素开始到最后一个音素结束之间取均值 |
| `phoneme` | 在各音素区间内分别取均值 |
| `none` | 使用扩展后的语义特征，不进行池化 |

未标注区间保留扩展后的特征；取整后为空的区间跳过池化。

## 歌手映射与数据划分

`filelists/speaker_map.json` 将包含 `.wav` 的完整文件名映射到歌手 ID：

```json
{"unique_song_001.wav": 0, "unique_song_002.wav": 1}
```

每位歌手使用一个直接子目录，划分脚本按父目录名称排序分配 ID。
不同的嵌套父目录会被视为不同歌手。平铺目录需要 `--speaker-id` 或已有映射。
使用权重中的歌手 ID 时，传入 `--existing-speaker-map path/to/speaker_map.json`。
ID 必须位于 `[0, model.n_speakers)`，默认嵌入表支持 30 位歌手。

使用 `--output-dir` 改变划分文件保存目录时，也要修改配置中的
`data.training_files`、`data.validation_files` 和 `data.speaker_map`。
路径相对于工作目录，请从项目根目录执行命令。

随机按片段划分可能让同一歌曲进入多个集合。评测时使用相应官方划分，
或确保训练、验证和测试集合之间没有重复歌曲。
