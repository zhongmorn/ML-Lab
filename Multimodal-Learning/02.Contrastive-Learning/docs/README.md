# 跨模态对比学习 | 听数字选图片
中文 | [English](README.en.md)

<br>

## 1. 目录

```text
02.Contrastive-Learning
├── main.py             # 运行实验和保存结果
├── requirements.txt    # Python 依赖
├── run
│   ├── configs.json    # 训练参数
│   ├── data.py         # 频谱转换和正负样本配对
│   ├── model.py        # 语音、图像编码器和对比损失
│   └── train.py        # 抽取候选图和评估二选一
├── tools
│   └── plot.py         # 验证曲线和距离分布
└── output              # 实验结果
```

<br>

## 2. 要学什么

听到有人读出「three」，面前有手写的 3 和 0。怎样让模型选出 3？关键是把声音和图片变成可以直接比较的两组数字，让读音和字形相符的那一对更近。

| 输入 | 怎样处理 | 输出 |
| --- | --- | --- |
| 一段英文数字录音 | 转成频谱图，交给语音编码器 | 32 维向量 |
| 两张手写数字图 | 共用同一个图像编码器 | 每张图一个 32 维向量 |
| 语音向量与两个图像向量 | 分别计算距离 | 选择较近的图片 |

录音来自 [Free Spoken Digit Dataset v1.0.10](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/v1.0.10)（[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)），图片来自 MNIST。两份数据独立采集。[draw_pairs](../run/data.py#L63) 按数字配出一个同类正例和一个异类负例，数字标签不送进网络。

<br>

## 3. 原理与代码

### 3.1 声音怎么变成图

[spectrogram](../run/data.py#L16) 读取每秒 8,000 个采样点的单声道录音，按最大绝对值归一化。每次取 256 个点，每次向前移动 80 个点，也就是用 32 毫秒的窗口每隔 10 毫秒分析一次频率。

```python
spectrum = torch.stft(signal, n_fft=256, hop_length=80, window=torch.hann_window(256),
                      return_complex=True)
energy = spectrum.abs().log1p()
```

$s_{f,t}$ 是 `spectrum` 在频率 $f$、时间 $t$ 上的复数结果。取幅值并压缩较大的数，再缩放成 $32\times32$ 的图。

$$
A_{f,t}=\log(1+\lvert s_{f,t}\rvert).
$$

<br>

### 3.2 怎样比较声音和图片

[DigitMatcher.forward](../run/model.py#L22) 用两个卷积网络分别处理声音和图片。它们各有一套参数，通过同一个损失一起训练。两张候选图共用图像网络，代码先沿批次维拼接，算完再拆成两组。

```python
sound = F.normalize(self.audio_encoder(audio), dim=1)
images = torch.cat((positive, negative), dim=0)
pos, neg = F.normalize(self.image_encoder(images), dim=1).chunk(2)
d_pos = (sound - pos).norm(dim=1)
d_neg = (sound - neg).norm(dim=1)
```

`F.normalize` 把向量长度缩放到 1。$a$ 对应 `sound`，$v_+$、$v_-$ 对应 `pos`、`neg`。两条欧氏距离越小，模型认为越匹配。

$$
d_+=\lVert a-v_+\rVert_2,\qquad d_-=\lVert a-v_-\rVert_2.
$$

<br>

### 3.3 为什么负例不需要一直推远

[contrastive_loss](../run/model.py#L31) 对一组候选图计算下式，再对整批取平均。$m$ 对应 `margin`，设为 1。

$$
L=\frac{1}{2}\left[d_+^2+\max(0,m-d_-)^2\right].
$$

```python
return 0.5 * (d_pos.square() + F.relu(margin - d_neg).square()).mean()
```

正例距离越大，第一项惩罚越大。负例距离达到 1 后，第二项归零。[训练循环](../run/train.py#L19) 先清掉上一批的梯度，再将这次损失的梯度传回两个编码器，最后用 Adam 更新参数。

```python
loss = contrastive_loss(d_pos, d_neg, config["margin"])
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

预测时只需比较两张图的距离。代码里的 `positive` 和 `negative` 方便[评估](../run/train.py#L8)时判分。调换两张图片的顺序，两个距离也跟着对调，较近的仍然是同一张图。

测试录音 `3_yweweler_0.wav` 对手写 3 的距离为 0.2781，对 0 的距离为 0.9011。模型选对了 3，但负例仍在间隔内。代入公式，单个样例的损失为 $0.5(0.2781^2+0.0989^2)\approx0.0436$。

<br>

## 4. 实验结果

[数据划分](../run/data.py#L29) 按说话人隔离。四人共 2,000 段用于训练，`theo` 的 500 段用于验证，`yweweler` 的 500 段用于测试。MNIST 训练集前 5,000 张用作验证候选池，其余 55,000 张用于训练，测试候选来自官方测试集。训练每轮重抽候选，验证和测试配对固定。

[配置](../run/configs.json) 使用 CPU、种子 42、Adam、学习率 $0.001$、批量 128、24 轮。只有 $d_+<d_-$ 才算答对。

| 同一组测试录音 | 正例平均距离 | 负例平均距离 | 二选一准确率 |
| --- | ---: | ---: | ---: |
| 训练前 | 1.3347 | 1.3362 | 251/500（50.20%） |
| 训练后 | 0.4302 | 0.7966 | 429/500（85.80%） |

| 左图为验证准确率，右图为测试录音与两类图片的距离分布 |
| :---: |
| ![语音与手写图的匹配结果](../output/training.png) |

正例距离下降得更多。两组距离仍有重叠，测试中有 71 次没选对。这项成绩只衡量一名新说话人的二选一任务。[逐轮结果和各数字的配对样例](../output/results.json)

<br>

## 5. 运行实验

从仓库根目录运行。首次运行把语音和手写数字下载到用户主目录下的 `.cache/ml-lab`。

```bash
cd Multimodal-Learning/02.Contrastive-Learning
python -m pip install -r requirements.txt
python main.py
```

使用已有的 Conda 环境 `RL` 时，进入实验目录后直接运行 `conda run -n RL python main.py`。
