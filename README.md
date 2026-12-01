# MuseTalk OneShot · 数字人口播一键出片

给一段真人出镜的视频 + 一段配音，自动把嘴型改成和配音对齐，其余（脸、表情、动作、背景）全部保留原片。

> **只要出片、不想折腾环境** → 直接下 [一键包 v1.0.0](https://github.com/ShiXiangYu2/musetalk-oneshot/releases/latest)（7.7GB 分卷，解压即用，见[方式一](#方式一一键包给不装环境的人)）。

面向**不懂技术的使用者**：双击两个 bat 文件就能出片。也面向**想把这条链路调明白的人**：下面记录了每一个参数是为什么这么定的。

基于 [MuseTalk v1.5](https://github.com/TMElyralab/MuseTalk)，针对 6GB 显存消费级显卡（GTX 1660 SUPER 实测）做了完整重写与优化。

---

## 效果

4 秒样片，嘴部区域 Laplacian 方差（越高越锐），对未改动原素材的保持率：

| 区域 | 原素材 | 上游默认 | 本仓库 |
|---|---|---|---|
| 上脸（不重绘） | 357 | 238（67%） | **358（100%）** |
| 上唇 | 263 | 214（81%） | **238（90%）** |
| 下唇 | 354 | 366（104%） | **364（103%）** |
| 下巴尖 | 73 | 77（105%） | **77（106%）** |

上唇 90% 而不是 100%，是刻意的：继续堆锐化能把数字做到 101%，但多出来的部分是过锐产生的噪点和白边，肉眼看着更假。这里选择了干净。

未重绘的上脸能做到 100%（上游只有 67%），是因为编码参数从 crf 18 改成了 crf 10 + veryslow。

---

## 硬件要求

| 项目 | 要求 |
|---|---|
| 显卡 | NVIDIA，显存 ≥ 6GB（GTX 1660 SUPER / RTX 2060 / 3060 / 4060 均可） |
| 系统 | Windows 10/11 64 位 |
| 硬盘 | 12GB（含模型与运行时），C 盘另需 5GB 临时空间 |
| 速度 | 6GB 卡约 0.4-0.5 秒/帧，1 分钟视频约 10-13 分钟 |

AMD 显卡、Intel 核显、macOS 跑不了。

---

## 用法

### 方式一：一键包（给不装环境的人）

```
数字人口播工具\
├── 1-检查我的电脑.bat      自检：显卡、模型、文件完整性
├── 2-开始生成视频.bat      主入口
├── 素材放置\               把视频和音频丢这里
├── 输出视频\               成片在这里
├── runtime\python\         便携 Python 3.11 + 全部依赖（5.3GB）
├── MuseTalk-main\          引擎 + 模型（3.8GB）
└── tools\                  一键脚本 + ffmpeg
```

三步：自检 → 丢素材 → 双击生成。

**下载**：[Releases · v1.0.0](https://github.com/ShiXiangYu2/musetalk-oneshot/releases/latest) —— 5 个 `digital-human-tool.7z.00X` 是同一个包切成的 5 段，全部下完放同一文件夹，解压 `.001` 那一个（Win 自带解压不支持分卷，装 7-Zip）。解压后 12GB。

本仓库源码不含模型和运行时（见下方 `SETUP.md`）。

### 方式二：命令行调用（自动化 / Agent）

`make.py` 传了 `--video` 就进入非交互模式，全程不弹提问：

```bash
runtime\python\python.exe tools\make.py ^
  --video "D:\素材\我.mp4" ^
  --audio "D:\素材\配音.mp3" ^
  --out   "D:\输出\口播.mp4"
```

成功时 stdout 末行是 `RESULT_MP4=<路径>`，失败是 `RESULT_ERROR=<原因>` 且退出码 1。
`--out` 也可以给一个目录，自动命名成 `口播_时间戳.mp4`。

### 方式三：装成 WorkBuddy skill

`skills/digital-human-narration/` 是给 WorkBuddy 用的技能包，放到 `~/.workbuddy/skills/` 下即可。
装完直接说「把这段配音做成我的口播视频」，它会自己定位工具包、校验素材、出片。

### 方式四：手动跑引擎（开发用）

```bash
git clone <this-repo>
# 按 docs/SETUP.md 装依赖、下模型
python -m scripts.inference \
  --inference_config configs/inference/quick.yaml \
  --result_dir ./out \
  --version v15 \
  --unet_fp32 --stage_offload \
  --use_saved_coord --batch_size 8 \
  --unet_config ./models/musetalkV15/musetalk.json \
  --unet_model_path ./models/musetalkV15/unet.pth
```

---

## 相对上游改了什么

七处改动，每一处都对应一个看得见的问题。详细推导见 [`docs/OPTIMIZATION.md`](docs/OPTIMIZATION.md)。

### 1. Turing 显卡改 fp32，反而更快

GTX 16 系没有 Tensor Core，fp16 不加速，而且 SD-VAE 在 fp16 下 encode/decode 会溢出成 NaN，表现为嘴上一块黑或一块白。改 fp32：0.79 秒/帧、零 NaN，比 fp16 还快。

### 2. `--stage_offload`：三段独占显存

编码 → 推理 → 解码 三段各自把另一个模型挪回 CPU。UNet 和 VAE 同时驻留会触发 WDDM 显存换页，GPU 占用 99% 却 45 分钟跑不完一版；分开后 23 秒。

### 3. 裁剪框必须保持正方形

上游的 `extra_margin` 只向下扩，bbox 变成非正方形，嘴唇纵向被压 3.7%。改成保持正方形整体下移。

### 4. mask 收紧 + 羽化半径 41px → 11px

上游 mask 从鼻子下方一直盖到脖子，一张 60px 高的嘴重绘了 200px 的下半脸，下巴和腮帮全部丢纹理，塑料感就是这么来的。现在只覆盖嘴唇（可调），羽化从 41×41 降到 11×11——41px 的羽化等于整张嘴有一半在和原片混合。

### 5. 音画延迟 208ms

MuseTalk 用居中的 Whisper 窗口驱动嘴型，实测嘴比声音早 5 帧（24fps ≈ 208ms），肉眼明确可见"声还没到嘴先动"。管线里用 `tpad` 补一段克隆帧把画面推后。

### 6. VAE 重建残差回贴（本仓库核心）

这里的思路不是"从原片取高频加回去"——那样会把原片的闭嘴唇线和 H.264 块噪声一起搬过来，产生重影和颗粒。

而是让**原片也过一遍同一个 VAE**，取 `R = 原片 − VAE(原片)`。这个残差恰好等于 VAE 的 8 倍空间压缩所丢失的那部分信息，**不含任何低频（没有嘴型、没有唇线）**，所以可以按接近全强度加回生成结果，让新嘴拥有和原片完全一致的纹理频谱。

再加两步兜底：

- 残差按 `|生成 − 原片|` 加权，差异大的区域（张嘴处）权重降低，因为那里的残差属于另一个形状；
- 对这部分区域改用**纹理能量迁移**：不改结构，只把生成结果的高频带局部能量缩放到原片的水平。

残差只按帧索引缓存 384 次（素材正放 + 倒放循环），298 秒的成片不重复计算。

### 7. 编码从 crf 18 改 crf 10 + veryslow

上脸从头到尾没有被重绘过，做出来却只有原片 79% 的锐度——软在编码上，不在模型上。改完 96%。

---

## 关于"原片质感"的上限

必须说清楚：所有音频驱动口型模型都是"重绘嘴部再贴回"，本质是生成。

- 嘴巴闭上时，原片有像素，可以做到接近无损；
- 嘴巴张开时，牙齿和口腔内部原片里根本不存在，只能靠模型生成——这部分永远不可能有原片质感。

所以这类方案的天花板不在分辨率。实测你的素材人脸框是 270×270，MuseTalk 重绘区是 256×256，两者基本 1:1，**换 512 分辨率的模型（如 LatentSync）不会解决这个问题**，只是把 270 放大到 512 重绘再缩回来，多一次重采样。

真正有效的方向是减少"重绘"，而不是提高"重绘分辨率"。

---

## 目录

```
scripts/inference.py        推理主流程（含全部融合优化）
musetalk/utils/blending.py  mask 构建（收紧 + 羽化）
tools/make.py               一键出片主控（素材转码、人脸定位、调引擎）
tools/check.py              环境自检
tools/eval_regions.py       分区清晰度评估（量化对比任意两版）
docs/OPTIMIZATION.md        每处改动的推导与实测数据
docs/SETUP.md               手动搭建环境
windows/                    两个 bat + 小白说明书
skills/digital-human-narration/SKILL.md   WorkBuddy 技能包
```

---

## 可调参数

全部通过环境变量，改完立即生效：

| 变量 | 默认 | 作用 |
|---|---|---|
| `MT_LIP_DELAY_MS` | 208 | 音画补偿，嘴快了就调大 |
| `MT_TOP_BOX` | 0.58 | mask 上边界（占脸框比例），调大 = 重绘区更小 |
| `MT_MASK_BLUR` | 0.025 | 羽化半径比例，接缝明显就调大 |
| `MT_VAE_RES` | 1.0 | 残差强度，设 0 = 退回纯中频方案 |
| `MT_VAE_TOL` | 45 | 残差权重容忍度，调大 = 嘴唇内部也吃残差 |
| `MT_VAE_DENOISE` | 0.8 | 残差低通，调大 = 更干净但更软 |
| `MT_TEX_GAIN` | 1.0 | 纹理能量迁移强度 |
| `MT_CRF` / `MT_PRESET` | 10 / veryslow | 编码质量 |

想回到上游原版观感：`MT_VAE_RES=0 MT_TEX_GAIN=0 MT_DETAIL=0 MT_SHARPEN=0`。

---

## 参考与声明

- 引擎来自 [TMElyralab/MuseTalk](https://github.com/TMElyralab/MuseTalk)，按其 LICENSE 使用。
- 本仓库只包含管线层面的改动和 Windows 一键封装，不含模型权重。
- 人脸检测改用 OpenCV Haar 级联：上游依赖 mmpose + face_alignment，在 Windows + Python 3.11 下装不上。
