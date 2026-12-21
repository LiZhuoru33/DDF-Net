<h1 align="center">Dual-Domain Graph–Pixel Fusion Network<br>for Iris Segmentation</h1>

<p align="center">
  Zhuoru Li · Xiaowei Bai · Yingxi Li · Hao He · Liang Xie · Erwei Yin<br>
  <strong>IEEE Transactions on Information Forensics and Security</strong> · 2026 年 · 第 21 卷 · 9305–9319 页
</p>

<p align="center">
  <a href="https://ieeexplore.ieee.org/abstract/document/11713035"><strong>在 IEEE Xplore 阅读论文</strong></a> &nbsp;·&nbsp;
  <a href="#网络结构">网络结构</a> &nbsp;·&nbsp;
  <a href="#分割性能">分割性能</a> &nbsp;·&nbsp;
  <a href="#数据集申请">数据集申请</a> &nbsp;·&nbsp;
  <a href="#单图推理">单图推理</a> &nbsp;·&nbsp;
  <a href="#运行测试">运行测试</a> &nbsp;·&nbsp;
  <a href="#使用许可">使用许可</a> &nbsp;·&nbsp;
  <a href="README.md">English</a>
</p>

**DDF-Net** 用于反光、遮挡和光照不均条件下的虹膜分割。当虹膜与瞳孔或眼睑的局部边界难以辨认时，网络将像素纹理与眼部其他可见区域的结构信息结合起来，判断虹膜的范围。

[发表于 IEEE TIFS 的论文](https://ieeexplore.ieee.org/abstract/document/11713035)提出两项核心设计。

- **边界感知的自适应稀疏图构建（SGC）** 根据超像素区域的边缘信息分配固定数量的节点，优先在边缘显著的区域采样。每个节点对应一个具体像素，即使超像素跨越虹膜边界，也能保留区域内部的细节。
- **选择性双域融合（SDF）** 根据当前分割预测，在不确定区域和边界附近选择有用的图节点。网络先借助这些节点细化局部特征，再利用整幅图的结构信息校准像素特征，使预测区域更连贯。

## 网络结构

[![DDF-Net 的像素编码、稀疏图构建、图编码、两次双域融合及掩码解码过程](assets/architecture.png)](assets/architecture.png)

*论文图 2。上方是像素编码路径，中间是图编码和节点选择路径。两条路径在解码前进行两次融合。*

1. **像素编码器** 提取多尺度图像特征。**图编码器** 用三层带边权的 GraphSAGE 聚合节点灰度及归一化坐标，再对所有节点的特征取均值，得到全局图特征。
2. **局部双域融合（LDF）** 在每个融合阶段从粗分割概率图计算预测不确定性 **U** 和边界强度 **B**。选择器将两者（**U+B**）与图节点特征、图像上下文结合，对节点进行排序。像素特征通过交叉注意力从排名靠前的节点获取局部结构信息。
3. **全局一致性对齐（GCA）** 根据全局图特征对各通道进行缩放和平移。解码器结合跳跃连接，输出背景和虹膜两类像素的预测分数。

## 分割性能

### 论文中的方法对比

[论文表 VI](https://ieeexplore.ieee.org/abstract/document/11713035)中，DDF-Net 在三个数据集上的 mIoU 均排名第一。与各数据集上 mIoU 排名第二的 IrisParseNet 相比，分别提高了 **1.01、0.77 和 0.93 个百分点**。

| 数据集 | DDF-Net mIoU ↑ | IrisParseNet mIoU ↑ | DDF-Net F1 ↑ | DDF-Net E1 ↓ | DDF-Net 召回率 ↑ |
|:--|--:|--:|--:|--:|--:|
| CASIA.v4-Distance | **90.99 ± 0.14** | 89.98 ± 0.04 | 95.28 ± 0.08 | 0.37 ± 0.01 | 95.32 ± 0.08 |
| UBIRIS.v2 | **87.27 ± 0.06** | 86.50 ± 0.19 | 93.20 ± 0.03 | 0.80 ± 0.00 | 94.26 ± 0.24 |
| MICHE-I | **87.83 ± 0.14** | 86.90 ± 0.16 | 93.52 ± 0.08 | 0.62 ± 0.01 | 95.03 ± 0.15 |

表中数值为三次独立训练的均值 ± 标准差，单位为 %。E1 表示像素错误率，越低越好。

<details>
<summary>展开查看表 VI 中全部九种方法的 mIoU</summary>

| 方法 | CASIA.v4-Distance | UBIRIS.v2 | MICHE-I |
|:--|--:|--:|--:|
| RTV-L | 78.45 | 76.97 | 67.24 |
| MFCN | 81.11 | 77.57 | 77.41 |
| U-Net | 88.24 | 84.47 | 85.45 |
| TransUNet | 85.00 | 83.57 | 85.38 |
| SFNet | 89.90 | 85.40 | 86.77 |
| ISeGraph | 87.85 | 83.36 | 82.74 |
| BiTrans | 88.84 | 85.70 | 85.86 |
| IrisParseNet | 89.98 | 86.50 | 86.90 |
| **DDF-Net** | **90.99** | **87.27** | **87.83** |

学习方法报告三次训练的平均 mIoU（%）。RTV-L 无需训练，仅评估一次。

</details>

### 主要方法的分割可视化对比

[![论文图 7，八种方法在三个数据集共九张眼部图像上的虹膜分割对比](assets/segmentation-comparison.png)](assets/segmentation-comparison.png)

*论文图 7。从左到右依次为 CASIA.v4-Distance、UBIRIS.v2 和 MICHE-I。蓝色表示正确分割的虹膜像素，红色表示误检，绿色表示漏检。*

第一行是输入图像，其余各行依次为 MFCN、U-Net、IrisParseNet、TransUNet、SFNet、ISeGraph、BiTrans 和 **DDF-Net（Ours）**。局部放大图展示了预测区域越过瞳孔边界或遗漏虹膜外缘的情况。在这些反光和睫毛遮挡的样例中，DDF-Net 保留了更完整的虹膜轮廓。

### 极端条件下的分割可视化

对每个测试集，作者选取了 DDF-Net 在三个种子下**单图 IoU 平均值最低**的样本。首行展示输入图及真实掩码，下面三行依次展示 BiTrans、ISeGraph 和 DDF-Net 的误差叠加图与预测掩码。

[![论文图 8，睫毛与眼妆、强反光和低照度下三种方法的预测与真实掩码对比](assets/challenging-cases.png)](assets/challenging-cases.png)

*论文图 8。蓝色表示正确分割的虹膜像素，红色表示误检，绿色表示漏检。*

从左到右，**MICHE-I** 的睫毛与眼妆干扰了边界判断，**CASIA.v4-Distance** 的强反光遮住了大面积虹膜纹理，**UBIRIS.v2** 的弱光使虹膜与周围组织难以区分。在这些样本上，DDF-Net 仍有局部漏检和边界偏移。

## 数据集申请

三个数据集的原始图像由各自的提供方授权。下表列出论文第 IV-A 节使用的样本数，训练数量包含从中划出的验证集。

| 数据集 | 代码标识 | 训练 / 测试 | 原始图像的申请方式 |
|:--|:--:|--:|:--|
| [CASIA.v4-Distance](https://nlpr-sir.github.io/dataset/casia-irisv4/) | `Dis` | 296 / 99 | 在 CASIA-IrisV4 页面选择 **Download CASIA-Iris-Distance**。获取与授权问题请联系[孙振安博士](mailto:znsun@nlpr.ia.ac.cn)。 |
| [UBIRIS.v2](https://iris.di.ubi.pt/ubiris2.html) | `Ub` | 473 / 428 | 由所在机构的项目负责人手工填写并签署[申请表](https://iris.di.ubi.pt/ubiris2AppForm.pdf)，将扫描件发给 [Hugo Proença](mailto:hugomcp@di.ubi.pt)。 |
| [MICHE-I](https://www.iris.unisa.it/handle/11386/4653108) | `Mi` | 680 / 191 | 请向[萨勒诺大学 BIPLab](mailto:biplab@unisa.it) 咨询 MICHE-I 的授权流程及现行使用协议。 |

**分割标注**来自 Wang 等人发布的 [IrisParseNet 数据页](https://github.com/xiamenwcy/IrisParseNet#data)。请在 *Ground truth* 下选择相应标注。对于 UBIRIS.v2 和 MICHE-I，先取得原图授权，再将授权确认信息发给 [Caiyong Wang](mailto:wangcaiyong@bucea.edu.cn) 申请标注文件的解压密码。

### SGC 图文件与训练代码

输入单张图片或成对的图像和掩码时，[test.py](test.py) 在内存中完成 SGC 构图。脚本先用 SLIC 划分超像素，再采样 930 个像素节点，连接空间近邻并按距离分配边权。构图只使用图像及采样序号，评测时才用真实掩码计算指标。

如需作者预先生成的 SGC 图文件或训练代码，请[发邮件申请使用许可](#使用许可)。每套预处理测试数据包含一个 DGL 图文件和一个配套的元数据文件，后者保存图像及掩码。

## 代码结构

```text
DDF-Net/
├── model.py
├── test.py
├── checkpoint/
│   ├── Dis/seed_2025.pth
│   ├── Ub/seed_2025.pth
│   └── Mi/seed_2025.pth
├── assets/
├── README.md
└── README.zh-CN.md
```

[model.py](model.py) 定义 DDF-Net 主网络。[test.py](test.py) 负责构图、单图预测和批量评测。[checkpoint](checkpoint/) 中每个数据集提供一份随机种子为 2025 的权重。脚本从所选权重中自动读取分割阈值。

## 环境配置

```bash
git clone https://github.com/LiZhuoru33/DDF-Net.git
cd DDF-Net
```

使用 Python 3.10，先根据运行平台安装相互匹配的 [PyTorch 2.1.0](https://pytorch.org/get-started/previous-versions/) 和 [DGL 2.2.1](https://github.com/dmlc/dgl/releases/tag/v2.2.1)。我们测试时使用了两者的 CUDA 12.1 版本。在仓库根目录执行以下命令安装其余依赖并查看脚本参数。

```bash
python -m pip install numpy==1.25.0 scipy==1.11.1 pandas==2.0.3 networkx==3.1 torchdata==0.7.0
python -m pip install scikit-image==0.19.3 opencv-python-headless==4.10.0.84 Pillow==10.4.0 imageio==2.36.0
python test.py --help
```

## 单图推理

将 `eye.jpg` 换成裁剪好的单眼图像。根据图像来源选择权重，`Dis` 对应 CASIA 灰度模型，`Ub` 对应 UBIRIS.v2，`Mi` 对应 MICHE-I。单图推理无需真实掩码，也无需提前构图。

```bash
python test.py --dataset Dis --input eye.jpg --output mask.png
```

输出的 PNG 掩码与原图尺寸相同，白色为虹膜，黑色为背景。脚本默认优先使用第一块可用的 CUDA 设备。若需在 CPU 上推理，在命令末尾加上 `--device cpu`。

## 运行测试

只需为待评测的数据集准备测试样本。每个数据集可选以下任一输入格式。若两种格式同时存在，脚本优先读取预先生成的图文件。

**方式一 · 原图与掩码**

将图像和二值掩码分别放入 `image/` 和 `mask/`，文件名去掉扩展名后必须一一对应。掩码中的非零像素表示虹膜。

```text
data/
├── Dis/
│   ├── image/eye01.jpg
│   └── mask/eye01.png
├── Ub/
│   ├── image/eye02.jpg
│   └── mask/eye02.png
└── Mi/
    ├── image/eye03.jpg
    └── mask/eye03.png
```

批量评测按图像文件名排序，从 0 开始编号，用该序号采样图节点。若要在单图推理时使用相同的采样序号，可在推理命令后添加 `--index N`，默认值为 `0`。

**方式二 · 作者提供的 SGC 图文件**

[获得使用许可](#使用许可)后，将每组图文件和配套的元数据文件放在同一目录。请只加载来源可信的 `.pkl` 文件。

```text
data/
├── Dis/
│   ├── iris_dis_graphs_test.dgl
│   └── iris_dis_graphs_test_meta.pkl
├── Ub/
│   ├── iris_ub_graphs_test.dgl
│   └── iris_ub_graphs_test_meta.pkl
└── Mi/
    ├── iris_mi_graphs_test.dgl
    └── iris_mi_graphs_test_meta.pkl
```

### 测试命令

单独评测时，选择对应数据集的命令。

```bash
python test.py --dataset Dis --data-root data
python test.py --dataset Ub --data-root data
python test.py --dataset Mi --data-root data
```

一次评测三个数据集并保存 CSV，每个数据集占一行。

```bash
python test.py --data-root data --csv scores.csv
```

也可以用 `--checkpoint` 代替 `--dataset`，直接指定权重路径。

```bash
python test.py --checkpoint checkpoint/Mi/seed_2025.pth --data-root data
```

终端以百分比显示 IoU、F1、E1、召回率、精确率和准确率。CSV 以小数保存这些指标，并记录随机种子、阈值、图像数量及像素计数（TP、FP、FN、TN）。

## 论文引用

```bibtex
@article{li2026ddfnet,
  title   = {Dual-Domain Graph–Pixel Fusion Network for Iris Segmentation},
  author  = {Li, Zhuoru and Bai, Xiaowei and Li, Yingxi and He, Hao and Xie, Liang and Yin, Erwei},
  journal = {IEEE Transactions on Information Forensics and Security},
  year    = {2026},
  volume  = {21},
  pages   = {9305--9319},
  doi     = {10.1109/TIFS.2026.3737637}
}
```

## 使用许可

**使用作者预先生成的 SGC 数据集图文件或训练代码前，请向 [zhuoru_li@sjtu.edu.cn](mailto:zhuoru_li@sjtu.edu.cn) 发送邮件申请，获得许可后方可使用。**

请在邮件中说明姓名、所在单位、使用目的及所需资源（SGC 图文件、训练代码或两者）。如需图文件，请注明已获授权的数据集，并遵守原数据集提供方的许可条款。申请获批后，作者将通过邮件提供网盘下载链接。
