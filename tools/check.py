# -*- coding: utf-8 -*-
"""一键自检：这台电脑能不能跑数字人。"""
import os
import sys
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(ROOT, "runtime", "python", "python.exe")
ENGINE = os.path.join(ROOT, "MuseTalk-main")
FFMPEG = os.path.join(ROOT, "tools", "ffmpeg.exe")
UNET = os.path.join(ENGINE, "models", "musetalkV15", "unet.pth")

MIN_VRAM_MB = 5000


def line():
    print("-" * 58)


def main():
    print("=" * 58)
    print("           数字人口播 · 电脑检查")
    print("=" * 58)
    ok = True

    line()
    print("1) 文件是否完整")
    for p, name in ((PY, "运行环境"), (ENGINE, "引擎目录"), (FFMPEG, "视频工具"),
                    (UNET, "模型文件")):
        good = os.path.exists(p)
        print("   %s %s" % ("[通过]" if good else "[缺失]", name))
        ok = ok and good
    if not ok:
        print()
        print("   >> 压缩包没解压完整，或者你是在压缩包里直接双击的。")
        print("      请把整个文件夹解压到硬盘后再运行。")
        input("\n按回车键关闭...")
        return

    line()
    print("2) 显卡")
    gpu_ok = False
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=20)
        txt = r.stdout.decode("utf-8", "ignore").strip()
        if r.returncode == 0 and txt:
            for ln in txt.split("\n"):
                if not ln.strip():
                    continue
                name, _, mem = ln.partition(",")
                mb = 0
                try:
                    mb = int(mem.strip().split()[0])
                except Exception:
                    pass
                print("   显卡：%s，显存 %d MB" % (name.strip(), mb))
                if mb >= MIN_VRAM_MB:
                    print("   [通过] 显存够用")
                    gpu_ok = True
                else:
                    print("   [不足] 需要 6GB 以上显存，这台只有 %d MB" % mb)
                    print("          会跑到一半报错，建议换一台带独立显卡的电脑。")
        else:
            print("   [失败] 没有找到 NVIDIA 显卡驱动")
    except Exception:
        print("   [失败] 没有找到 NVIDIA 显卡")

    if not gpu_ok:
        print()
        print("   >> 这个工具必须用 NVIDIA 独立显卡（GTX 1660 6G 以上）运行，")
        print("      AMD 显卡、Intel 核显、Mac 都跑不了。")
        ok = False

    line()
    print("3) 运行环境能否加载模型")
    if gpu_ok:
        try:
            r = subprocess.run(
                [PY, "-c",
                 "import torch;print(torch.__version__);print(torch.cuda.is_available());"
                 "print(torch.cuda.get_device_name(0))"],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
            out = r.stdout.decode("utf-8", "ignore").strip().split("\n")
            if r.returncode == 0 and len(out) >= 3:
                print("   深度学习框架：%s" % out[0].strip())
                if out[1].strip() == "True":
                    print("   [通过] 显卡可用：%s" % out[2].strip())
                else:
                    print("   [失败] 框架认不到显卡，重装显卡驱动再试")
                    ok = False
            else:
                print("   [失败]")
                print("   " + " ".join(out)[-400:])
                ok = False
        except Exception as e:
            print("   [失败] %s" % e)
            ok = False
    else:
        print("   跳过（显卡不满足）")

    line()
    print("4) 硬盘剩余空间")
    try:
        import shutil as sh
        free = sh.disk_usage(ROOT).free / (1024 ** 3)
        print("   当前盘剩余 %.1f GB" % free)
        if free < 5:
            print("   [警告] 建议留 10GB 以上，生成中间文件要占空间")
        else:
            print("   [通过]")
    except Exception:
        pass

    line()
    if ok:
        print("结论：这台电脑可以跑。")
        print()
        print("下一步：把视频和配音放进「素材放置」文件夹，")
        print("然后双击「开始生成视频.bat」。")
    else:
        print("结论：这台电脑暂时跑不了，看上面标 [失败]/[不足] 的那几行。")
    print()
    input("按回车键关闭...")


if __name__ == "__main__":
    main()
