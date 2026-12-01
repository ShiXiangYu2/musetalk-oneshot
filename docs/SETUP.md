# 手动搭建（开发用）

一键包已经把下面这些全做完了，这份文档只给想自己装环境的人。

## 1. 基础环境

- Python 3.11（3.12 也可以，3.13 上部分依赖没有 wheel）
- CUDA 12.x 驱动（不需要装完整 CUDA Toolkit，驱动够新即可）
- ffmpeg 在 PATH 里

## 2. 代码与依赖

```bash
git clone https://github.com/TMElyralab/MuseTalk.git
cd MuseTalk

# 用本仓库的 scripts/inference.py 和 musetalk/utils/blending.py 覆盖同名文件
cp <this-repo>/scripts/inference.py  scripts/inference.py
cp <this-repo>/musetalk/utils/blending.py  musetalk/utils/blending.py

pip install -r requirements.txt
pip install torch==2.6.0 torchvision --index-url https://download.pytorch.org/whl/cu124
```

Windows 上 `mmpose` / `mmcv` 装不上是正常的——本仓库的人脸检测已经换成 OpenCV Haar 级联，不依赖它们。

## 3. 模型

三个必须的，放到 `models/` 下：

| 目录 | 来源 | 体积 |
|---|---|---|
| `models/musetalkV15/unet.pth` + `musetalk.json` | [TMElyralab/MuseTalk](https://huggingface.co/TMElyralab/MuseTalk) 的 `musetalkV15/` | 3.4GB |
| `models/sd-vae/` | [stabilityai/sd-vae-ft-mse](https://huggingface.co/stabilityai/sd-vae-ft-mse) | 320MB |
| `models/whisper/` | [openai/whisper-tiny](https://huggingface.co/openai/whisper-tiny) | 145MB |
| `models/face-parse-bisent/` | MuseTalk 官方 `download_weights.sh` 里带的 | 96MB |

官方脚本会一并下载：

```bash
bash download_weights.sh
```

国内网络下 huggingface 用镜像：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

注意 `sd-vae` 目录里放的是 `diffusion_pytorch_model.bin` 而不是 `.safetensors`，加载时会打一行 warning，不影响。

## 4. 预处理：人脸框必须在加载 CUDA 之前算完

这是 Windows 上最容易踩的坑：**先加载 CUDA，再调 `cv2.detectMultiScale`，会直接 access violation 崩掉**，且不抛异常、不给堆栈。

所以 `tools/make.py` 把流程拆成两步：

1. 独立的 CPU 进程做 Haar 检测，把 bbox 写成 pkl；
2. 再启动推理进程，用 `--use_saved_coord` 读 pkl。

pkl 的格式是 `[(x1, y1, x2, y2)]`，放在 `result_dir/../<视频名>.pkl`。

如果一定要单进程跑，就先检测、再 import torch。

## 5. 另一个坑：中文路径

OpenCV 在 Windows 上打不开含中文的路径，涉及：

- `cv2.CascadeClassifier(xml)` —— FileStorage 读不了；
- `cv2.imread(帧.png)` —— 读出来是 None，然后崩在 `'NoneType' has no attribute 'shape'`。

所以 `tools/make.py` 把所有中间文件写到 `C:\ProgramData\DHVideoTool\work\`，这个路径保证是纯 ASCII；cascade 也复制一份过去再加载。

自己写脚本时注意别把工作目录放在中文文件夹下。

## 6. 运行

```bash
python -m scripts.inference \
  --inference_config configs/inference/quick.yaml \
  --result_dir ./out \
  --version v15 \
  --unet_fp32 --stage_offload \
  --use_saved_coord --batch_size 8 \
  --fps 25 \
  --unet_config ./models/musetalkV15/musetalk.json \
  --unet_model_path ./models/musetalkV15/unet.pth
```

`configs/inference/quick.yaml` 是 4 秒快测配置，改路径即可。

## 7. 量化评估

改完参数想知道有没有变好，别靠眼睛：

```bash
python tools/eval_regions.py 原素材.mp4 改前.mp4 改后.mp4
```

输出上脸 / 上唇 / 下唇 / 下巴四个区域的 Laplacian 方差和保持率。每一段视频旁边要放同名的 `.pkl`（人脸框），否则会用默认区域。

**看指标也要看图**：Laplacian 高可能只是过锐。务必导出一帧放大 8-11 倍确认没有白边和颗粒。
