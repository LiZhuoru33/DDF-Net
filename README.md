<h1 align="center">Dual-Domain Graph–Pixel Fusion Network<br>for Iris Segmentation</h1>

<p align="center">
  Zhuoru Li · Xiaowei Bai · Yingxi Li · Hao He · Liang Xie · Erwei Yin<br>
  <strong>IEEE Transactions on Information Forensics and Security</strong> · Vol. 21 · 2026 · pp. 9305–9319
</p>

<p align="center">
  <a href="https://ieeexplore.ieee.org/abstract/document/11713035"><strong>Read the paper on IEEE Xplore</strong></a> &nbsp;·&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;·&nbsp;
  <a href="#segmentation-results">Results</a> &nbsp;·&nbsp;
  <a href="#dataset-access">Datasets</a> &nbsp;·&nbsp;
  <a href="#single-image-prediction">Predict</a> &nbsp;·&nbsp;
  <a href="#evaluation">Evaluation</a> &nbsp;·&nbsp;
  <a href="#permission-to-use">Permission</a> &nbsp;·&nbsp;
  <a href="README.zh-CN.md">中文</a>
</p>

**DDF-Net** segments the iris in eye images affected by reflections, occlusion and uneven lighting. When the pupil or eyelid is difficult to distinguish from the iris, the model combines local texture with structural cues from other visible parts of the eye.

Our [IEEE TIFS paper](https://ieeexplore.ieee.org/abstract/document/11713035) introduces two components.

- **Boundary-aware adaptive sparse graph construction (SGC)** uses superpixels to distribute a fixed number of nodes across the image. Regions with stronger edges receive more samples. Each node represents an individual pixel, preserving detail where a superpixel crosses the iris boundary.
- **Selective dual-domain fusion (SDF)** uses the current prediction to select graph nodes near uncertain regions and boundaries. It refines local features with these nodes, then uses a descriptor of the whole graph to keep the predicted iris region coherent.

## Architecture

[![DDF-Net architecture showing the pixel encoder, sparse graph construction, graph encoder, two fusion stages and mask decoder](assets/architecture.png)](assets/architecture.png)

*Figure 2 from the paper. The upper path encodes the image. The graph path encodes sampled pixels. The two paths interact twice before the decoder predicts the mask.*

1. The **pixel encoder** extracts features at multiple scales. The **graph encoder** applies three edge-weighted GraphSAGE layers to pixel intensities and normalized coordinates. Mean pooling produces a global graph descriptor.
2. At each fusion stage, **Local Dual-Domain Fusion (LDF)** derives uncertainty **U** and boundary strength **B** from a coarse probability map. The selector combines both signals (**U+B**) with image context and node features to rank the nodes. Pixel queries attend to the top-ranked nodes.
3. **Global Consistency Alignment (GCA)** uses the graph descriptor to scale and shift the refined feature channels. The decoder combines these features with encoder skip connections to predict background and iris logits.

## Segmentation results

### Comparison in the paper

DDF-Net achieved the highest mIoU on all three benchmarks in [Table VI](https://ieeexplore.ieee.org/abstract/document/11713035). Its margin over IrisParseNet, the next-highest mIoU on each dataset, was **1.01**, **0.77** and **0.93** percentage points, respectively.

| Dataset | DDF-Net mIoU ↑ | IrisParseNet mIoU ↑ | DDF-Net F1 ↑ | DDF-Net E1 ↓ | DDF-Net recall ↑ |
|:--|--:|--:|--:|--:|--:|
| CASIA.v4-Distance | **90.99 ± 0.14** | 89.98 ± 0.04 | 95.28 ± 0.08 | 0.37 ± 0.01 | 95.32 ± 0.08 |
| UBIRIS.v2 | **87.27 ± 0.06** | 86.50 ± 0.19 | 93.20 ± 0.03 | 0.80 ± 0.00 | 94.26 ± 0.24 |
| MICHE-I | **87.83 ± 0.14** | 86.90 ± 0.16 | 93.52 ± 0.08 | 0.62 ± 0.01 | 95.03 ± 0.15 |

Values are percentages, reported as mean ± standard deviation across three seeds. E1 is the pixel error rate. Lower is better for E1.

<details>
<summary>Compare mIoU across all nine methods in Table VI</summary>

| Method | CASIA.v4-Distance | UBIRIS.v2 | MICHE-I |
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

The table shows mean mIoU (%) for learned methods. RTV-L was evaluated once.

</details>

### Visual comparison

[![Figure 7 comparing iris boundaries predicted by eight methods on nine images from CASIA.v4-Distance, UBIRIS.v2 and MICHE-I](assets/segmentation-comparison.png)](assets/segmentation-comparison.png)

*Figure 7. The three groups show CASIA.v4-Distance, UBIRIS.v2 and MICHE-I from left to right. Blue marks correctly segmented iris pixels, red marks false positives and green marks missed iris pixels.*

The first row shows the inputs. The remaining rows compare MFCN, U-Net, IrisParseNet, TransUNet, SFNet, ISeGraph, BiTrans and **DDF-Net (Ours)**. The enlarged insets show where predictions cross the pupil boundary or miss the outer iris edge. In these examples, DDF-Net traces more of the iris contour under reflections and eyelash occlusion.

### Challenging cases

For each dataset, the authors selected the test image with the **lowest mean image-level IoU** for DDF-Net across three seeds. The top row pairs each input with its ground truth. The next three rows pair error overlays with predicted masks.

[![Figure 8 comparing BiTrans, ISeGraph and DDF-Net on eye makeup and eyelashes, strong reflections and low illumination](assets/challenging-cases.png)](assets/challenging-cases.png)

*Figure 8 from the paper. Blue indicates correctly segmented iris pixels, red indicates false positives and green indicates missed iris pixels.*

From left to right, **MICHE-I** shows boundary errors near eyelashes and makeup, **CASIA.v4-Distance** shows a strong reflection hiding much of the iris, and **UBIRIS.v2** shows a dark iris with little contrast against its surroundings. DDF-Net still misses parts of the iris in these cases.

## Dataset access

The three image providers grant access separately. The counts below follow the splits in Section IV-A of the paper. Training counts include the validation subset.

| Dataset | ID | Train / test | How to obtain the images |
|:--|:--:|--:|:--|
| [CASIA.v4-Distance](https://nlpr-sir.github.io/dataset/casia-irisv4/) | `Dis` | 296 / 99 | Select **Download CASIA-Iris-Distance** on the CASIA-IrisV4 page. Contact [Dr. Zhenan Sun](mailto:znsun@nlpr.ia.ac.cn) for access or permission questions. |
| [UBIRIS.v2](https://iris.di.ubi.pt/ubiris2.html) | `Ub` | 473 / 428 | The principal investigator should complete and sign the [application form](https://iris.di.ubi.pt/ubiris2AppForm.pdf) by hand, then email a scan to [Hugo Proença](mailto:hugomcp@di.ubi.pt). |
| [MICHE-I](https://www.iris.unisa.it/handle/11386/4653108) | `Mi` | 680 / 191 | For the current MICHE-I access procedure and agreement, email [BIPLab, University of Salerno](mailto:biplab@unisa.it). |

**Segmentation masks.** The paper uses the annotations released by Wang et al. for [IrisParseNet](https://github.com/xiamenwcy/IrisParseNet#data). Follow the *Ground truth* links there. For UBIRIS.v2 and MICHE-I, obtain the image provider’s permission first, then contact [Caiyong Wang](mailto:wangcaiyong@bucea.edu.cn) with confirmation of that permission to request the annotation password.

### SGC graphs and training code

For a single image or a folder of labeled images, [test.py](test.py) builds the graph in memory. It uses SLIC superpixels, samples 930 pixel nodes and connects spatial neighbors with distance-weighted edges. Only the image and its sampling index determine the graph. Evaluation uses the mask to score the prediction.

The authors’ precomputed SGC files and training code are available [by email after approval](#permission-to-use). Precomputed test data consist of a DGL graph file and a matching metadata file containing the images and masks.

## Repository layout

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

[model.py](model.py) defines DDF-Net. [test.py](test.py) handles graph construction, single-image prediction and evaluation. Each dataset has one [checkpoint](checkpoint/) trained with seed 2025. The script reads the decision threshold from the selected checkpoint.

## Setup

```bash
git clone https://github.com/LiZhuoru33/DDF-Net.git
cd DDF-Net
```

Use Python 3.10. Install matching builds of [PyTorch 2.1.0](https://pytorch.org/get-started/previous-versions/) and [DGL 2.2.1](https://github.com/dmlc/dgl/releases/tag/v2.2.1) for your platform. We tested the CUDA 12.1 builds of both packages. Install the remaining dependencies and check the command-line options from the repository root.

```bash
python -m pip install numpy==1.25.0 scipy==1.11.1 pandas==2.0.3 networkx==3.1 torchdata==0.7.0
python -m pip install scikit-image==0.19.3 opencv-python-headless==4.10.0.84 Pillow==10.4.0 imageio==2.36.0
python test.py --help
```

## Single-image prediction

Replace `eye.jpg` with a cropped eye image. Choose `Dis` for the CASIA grayscale model, `Ub` for UBIRIS.v2 or `Mi` for MICHE-I. You can run this example without a ground-truth mask or a precomputed graph.

```bash
python test.py --dataset Dis --input eye.jpg --output mask.png
```

The output is a PNG at the original image size, with white iris pixels and a black background. The script uses the first CUDA device when available. Append `--device cpu` to run on the CPU.

## Evaluation

Prepare the test split for each dataset you want to evaluate. Choose one of the two input formats below. If both are present, the script loads the precomputed graphs first.

**Option A · Images and masks**

Pair each image with a binary mask using the same filename stem. Nonzero mask pixels denote the iris.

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

The script sorts the images by filename and uses each zero-based index for node sampling. To use the same sampling index for a single image, add `--index N` to the prediction command. The default is `0`.

**Option B · Precomputed SGC files**

After [obtaining permission](#permission-to-use), place each graph file beside its matching metadata file. Load only trusted `.pkl` files.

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

### Run the tests

Run the command for one dataset.

```bash
python test.py --dataset Dis --data-root data
python test.py --dataset Ub --data-root data
python test.py --dataset Mi --data-root data
```

To evaluate all three datasets in one run and save one row per dataset, use the following command.

```bash
python test.py --data-root data --csv scores.csv
```

To select a specific checkpoint, use `--checkpoint` in place of `--dataset`.

```bash
python test.py --checkpoint checkpoint/Mi/seed_2025.pth --data-root data
```

The terminal reports IoU, F1, E1, recall, precision and accuracy as percentages. The CSV stores these metrics as fractions, along with the seed, threshold, image count and pixel counts (TP, FP, FN, TN).

## Citation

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

## Permission to use

**Please email [zhuoru_li@sjtu.edu.cn](mailto:zhuoru_li@sjtu.edu.cn) and obtain permission before using the authors’ precomputed SGC graph files or training code.**

Include your name, affiliation, intended use and the resources you need (SGC files, training code or both). For graph files, specify the datasets you are authorized to use. Each dataset provider’s terms still apply. Once your request is approved, the authors will send the download link by email.
