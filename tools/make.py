# -*- coding: utf-8 -*-
"""数字人口播一键出片 —— 小白版主流程。

做四件事：
  1. 把「素材放置」里唯一的视频 + 音频转成引擎要求的格式（25fps / 16k 单声道）
  2. 预计算人脸框（必须在加载 CUDA 之前单独跑完，否则 OpenCV 会崩）
  3. 调用 MuseTalk 推理
  4. 把成片拷到「输出视频」

所有失败路径都给中文原因 + 怎么办，不丢堆栈给用户。
"""
import os
import sys
import glob
import time
import pickle
import shutil
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = os.path.join(ROOT, "MuseTalk-main")
PY = os.path.join(ROOT, "runtime", "python", "python.exe")
FFMPEG = os.path.join(ROOT, "tools", "ffmpeg.exe")
SRC_DIR = os.path.join(ROOT, "素材放置")
OUT_DIR = os.path.join(ROOT, "输出视频")

VIDEO_EXT = (".mp4", ".mov", ".mkv", ".avi", ".m4v")
AUDIO_EXT = (".wav", ".mp3", ".m4a", ".aac", ".flac")

# 实测 6GB 显卡上 0.45 秒/帧（含融合），留一点余量
SEC_PER_FRAME = 0.5

# ---- 非交互模式 ----------------------------------------------------------
# 双击 bat 时走原来的问答流程；被 WorkBuddy / 命令行调用时用参数传入，
# 全程不问任何问题，否则自动化会被 input() 卡死。
_ARGV = sys.argv[1:]


def _opt(name):
    for i, a in enumerate(_ARGV):
        if a == name and i + 1 < len(_ARGV):
            return _ARGV[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return None


ARG_VIDEO = _opt("--video")
ARG_AUDIO = _opt("--audio")
ARG_OUT = _opt("--out")
BATCH = ("--batch" in _ARGV) or bool(ARG_VIDEO) or bool(ARG_AUDIO)


def say(msg=""):
    print(msg, flush=True)


def die(msg, hint=None):
    say()
    say("=" * 60)
    say("[出错了] " + msg)
    if hint:
        say()
        say(hint)
    say("=" * 60)
    say()
    if BATCH:
        say("RESULT_ERROR=" + msg.replace("\n", " "))
    if not BATCH:
        try:
            input("按回车键关闭...")
        except Exception:
            pass
    sys.exit(1)


def run(cmd, **kw):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **kw)


def find_media():
    vids, auds = [], []
    for pat in ("*",):
        for f in glob.glob(os.path.join(SRC_DIR, pat)):
            if os.path.isdir(f):
                continue
            ext = os.path.splitext(f)[1].lower()
            if ext in VIDEO_EXT:
                vids.append(f)
            elif ext in AUDIO_EXT:
                auds.append(f)
    return vids, auds


def pick(cands, kind):
    if len(cands) == 1:
        return cands[0]
    if not cands:
        return None
    say(f"发现 {len(cands)} 个{kind}文件：")
    for i, c in enumerate(cands, 1):
        say(f"  {i}. {os.path.basename(c)}")
    while True:
        s = input(f"请输入要用的{kind}编号（1-{len(cands)}）：").strip()
        if s.isdigit() and 1 <= int(s) <= len(cands):
            return cands[int(s) - 1]


def probe(path):
    """返回 (宽, 高, 时长秒)。只用 ffmpeg 自身解析，不依赖 ffprobe。"""
    import re
    r = run([FFMPEG, "-hide_banner", "-i", path])
    txt = r.stdout.decode("utf-8", "ignore")
    w = h = 0
    m = re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", txt)
    if m:
        w, h = int(m.group(1)), int(m.group(2))
    dur = 0.0
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.?\d*)", txt)
    if m:
        dur = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    return w, h, dur


def _ascii_stage(src):
    """OpenCV's FileStorage cannot open a path containing non-ASCII characters,
    and this package usually sits under a Chinese folder name. Stage the XML in
    a guaranteed-ASCII location and load it from there."""
    try:
        src.encode("ascii")
        return src
    except UnicodeEncodeError:
        pass
    cands = [
        os.path.join(os.environ.get("ProgramData", r"C:\ProgramData"), "DHVideoTool"),
        os.path.join(os.environ.get("SystemDrive", "C:") + "\\", "DHVideoTool"),
    ]
    for d in cands:
        try:
            os.makedirs(d, exist_ok=True)
            dst = os.path.join(d, "haarcascade_frontalface_default.xml")
            if (not os.path.exists(dst)
                    or os.path.getsize(dst) != os.path.getsize(src)):
                shutil.copy2(src, dst)
            return dst
        except Exception:
            continue
    return src


def load_cascade():
    import cv2
    cands = [os.path.join(ROOT, "tools", "haarcascade_frontalface_default.xml")]
    try:
        cands.append(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
    except Exception:
        pass
    for c in cands:
        if os.path.exists(c):
            clf = cv2.CascadeClassifier(_ascii_stage(c))
            if not clf.empty():
                return clf
    die("找不到人脸检测文件（haarcascade_frontalface_default.xml）",
        "请确认 tools\\ 目录完整，重新解压整个压缩包。")


def detect_bbox(video_path):
    """取第一帧，返回正方形人脸框。必须在不加载 torch/CUDA 的情况下调用。"""
    import cv2
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        die("视频读不出来", "确认视频没有损坏，用播放器能正常打开。")

    cascade = load_cascade()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h_img, w_img = gray.shape[:2]
    faces = []
    for scale in (1.05, 1.1, 1.2, 1.3):
        faces = cascade.detectMultiScale(gray, scale, 5, minSize=(60, 60))
        if len(faces):
            break
    if not len(faces):
        die("视频里没有检测到正脸",
            "要求：画面里只有一个人、正对镜头、脸部完整没被遮挡、光线别太暗。\n"
            "手机自拍或录屏口播都可以，侧脸/低头/戴大墨镜不行。")

    x, y, w, h = max([tuple(map(int, f)) for f in faces], key=lambda t: t[2] * t[3])
    size = int(max(w, h) * 2.0)
    cx = x + w / 2.0
    cy = y + h * 0.75
    x1, y1 = int(cx - size / 2), int(cy - size / 2)
    x2, y2 = x1 + size, y1 + size
    if x1 < 0:
        x2 -= x1
        x1 = 0
    if y1 < 0:
        y2 -= y1
        y1 = 0
    if x2 > w_img:
        x1 -= (x2 - w_img)
        x2 = w_img
    if y2 > h_img:
        y1 -= (y2 - h_img)
        y2 = h_img
    return (int(x1), int(y1), int(x2), int(y2))


def work_root():
    """引擎全程用 cv2.imread/imwrite 读写中间帧，而 OpenCV 在 Windows 上
    打不开含中文的路径。这个包一般放在「数字人口播工具」这种中文文件夹里，
    所以把所有中间文件放到一个保证纯英文的目录。"""
    for base in (os.path.join(os.environ.get("ProgramData", r"C:\ProgramData"), "DHVideoTool"),
                 os.path.join(os.environ.get("SystemDrive", "C:") + "\\", "DHVideoTool")):
        try:
            d = os.path.join(base, "work")
            os.makedirs(d, exist_ok=True)
            probe_f = os.path.join(d, ".write_test")
            with open(probe_f, "w") as f:
                f.write("1")
            os.remove(probe_f)
            return d
        except Exception:
            continue
    return os.path.join(ENGINE, "work")


def main():
    say("=" * 60)
    say("           数字人口播 · 一键生成")
    say("=" * 60)
    say()

    for p, name in ((PY, "运行环境 runtime\\python"), (ENGINE, "引擎 MuseTalk-main"),
                    (FFMPEG, "tools\\ffmpeg.exe")):
        if not os.path.exists(p):
            die(f"缺少{name}",
                "压缩包没解压完整，或者你在压缩包里直接双击了。\n"
                "请先把这个文件夹完整解压到硬盘（比如 D 盘），再从解压后的文件夹里双击。")

    if not os.path.isdir(SRC_DIR):
        os.makedirs(SRC_DIR, exist_ok=True)
    if not os.path.isdir(OUT_DIR):
        os.makedirs(OUT_DIR, exist_ok=True)

    if ARG_VIDEO:
        video = os.path.abspath(ARG_VIDEO)
        if not os.path.exists(video):
            die("找不到指定的视频文件：" + ARG_VIDEO,
                "确认路径写对了，或者把视频拖进「素材放置」文件夹后双击 bat。")
        if not ARG_AUDIO:
            die("没有指定配音文件", "同时用 --audio 指定配音（wav/mp3/m4a）。")
        audio = os.path.abspath(ARG_AUDIO)
        if not os.path.exists(audio):
            die("找不到指定的配音文件：" + ARG_AUDIO, "确认路径写对了。")
    else:
        vids, auds = find_media()
        if not vids:
            die("「素材放置」文件夹里没有视频",
                f"把真人出镜的视频（mp4/mov）放进：\n{SRC_DIR}\n"
                "音视频都放好后再双击本程序。")
        if not auds:
            die("「素材放置」文件夹里没有配音",
                f"把配音音频（wav/mp3/m4a）放进：\n{SRC_DIR}\n"
                "可以是录音，也可以是 AI 合成的配音。")
        video = pick(vids, "视频")
        audio = pick(auds, "配音")
    say()
    say(f"视频：{os.path.basename(video)}")
    say(f"配音：{os.path.basename(audio)}")

    w, h, dur = probe(video)
    if dur <= 0:
        die("读不出视频时长", "换一个 mp4（H.264 编码）再试。")
    say(f"画面：{w}x{h}，{dur:.1f} 秒")

    job = os.path.join(work_root(), "job_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(job, exist_ok=True)
    # 顺手清掉一天前的中间文件，避免 C 盘越用越满
    try:
        now = time.time()
        for old in glob.glob(os.path.join(os.path.dirname(job), "job_*")):
            if old != job and now - os.path.getmtime(old) > 86400:
                shutil.rmtree(old, ignore_errors=True)
    except Exception:
        pass
    av = os.path.join(job, "avatar.mp4")
    vo = os.path.join(job, "voice.wav")

    say()
    say("[1/3] 正在处理素材（统一帧率和音频格式）...")
    r = run([FFMPEG, "-y", "-v", "error", "-i", video,
             "-vf", "fps=25,scale='if(gt(iw,1280),1280,iw)':-2",
             "-an", "-c:v", "libx264", "-crf", "16", "-preset", "medium",
             "-pix_fmt", "yuv420p", av])
    if not os.path.exists(av) or os.path.getsize(av) < 1000:
        die("视频转换失败", r.stdout.decode("utf-8", "ignore")[-800:])

    r = run([FFMPEG, "-y", "-v", "error", "-i", audio,
             "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", vo])
    if not os.path.exists(vo) or os.path.getsize(vo) < 1000:
        die("音频转换失败", r.stdout.decode("utf-8", "ignore")[-800:])

    say("[2/3] 正在定位人脸...")
    bbox = detect_bbox(av)
    pkl = os.path.join(job, os.path.splitext(os.path.basename(av))[0] + ".pkl")
    with open(pkl, "wb") as f:
        pickle.dump([bbox], f)
    say(f"      人脸框：{bbox}")

    out_root = os.path.join(job, "out")
    os.makedirs(out_root, exist_ok=True)
    yml = os.path.join(job, "job.yaml")
    with open(yml, "w", encoding="utf-8") as f:
        f.write("task_0:\n")
        f.write(' video_path: "%s"\n' % av.replace("\\", "/"))
        f.write(' audio_path: "%s"\n' % vo.replace("\\", "/"))

    frames = int(round(dur * 25))
    est = frames * SEC_PER_FRAME / 60.0
    say()
    say("[3/3] 开始生成口型，共 %d 帧，预计 %.0f 分钟。" % (frames, max(1, est)))
    say("      生成期间不要关闭这个黑窗口，可以最小化。")
    say("      下面出现进度条是正常的，走到 100% 就快好了。")
    say()

    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    cmd = [PY, "-m", "scripts.inference",
           "--inference_config", yml,
           "--result_dir", out_root,
           "--version", "v15",
           "--unet_fp32", "--stage_offload",
           "--use_saved_coord", "--batch_size", "8",
           "--fps", "25",
           "--unet_config", "./models/musetalkV15/musetalk.json",
           "--unet_model_path", "./models/musetalkV15/unet.pth"]
    t0 = time.time()
    r = subprocess.run(cmd, cwd=ENGINE, env=env)

    made = glob.glob(os.path.join(out_root, "**", "*.mp4"), recursive=True)
    made = [m for m in made if "temp_" not in os.path.basename(m)]
    if not made:
        # 引擎收尾时会删中间帧，个别环境下删文件被拦会让退出码非 0，
        # 所以先看产物在不在，再决定是不是真失败。
        if r.returncode != 0:
            die("生成过程中断了", "常见原因：显卡显存不足（需要 6GB 以上 NVIDIA 显卡）、\n"
                 "或者同时开了游戏/剪辑软件占用了显卡。关掉其他程序再试。")
        die("没有生成出视频文件", "把整个过程截图发给技术同学看一下。")

    stamp = time.strftime("%Y%m%d_%H%M%S")
    if ARG_OUT:
        final = ARG_OUT
        if final.lower().endswith(".mp4"):
            os.makedirs(os.path.dirname(os.path.abspath(final)), exist_ok=True)
        else:
            os.makedirs(final, exist_ok=True)
            final = os.path.join(final, "口播_%s.mp4" % stamp)
    else:
        final = os.path.join(OUT_DIR, "口播_%s.mp4" % stamp)
    shutil.copy2(made[0], final)
    shutil.rmtree(job, ignore_errors=True)

    say()
    say("=" * 60)
    say("  完成！用时 %.1f 分钟" % ((time.time() - t0) / 60.0))
    say("  成片在：%s" % final)
    say("=" * 60)
    say()
    say("RESULT_MP4=" + final)
    if not BATCH:
        try:
            if os.name == "nt":
                os.startfile(OUT_DIR)
        except Exception:
            pass
        input("按回车键关闭...")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        say("\n已取消。")
