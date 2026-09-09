"""
模型权重下载脚本

直接执行 python download.py，交互式选择要下载的模型。

下载内容:
  - 3个修复网络权重 → checkpoints/ (必须)
  - MiDaS 深度估计权重 → MiDaS/ (必须)
  - Depth Anything V2 权重 → checkpoints/ (可选)
  - BoostingMonocularDepth 项目 (可选 git clone)

[2026-09 修正] 原先的下载源经实测已失效/不可达，现调整如下：
  1. VT 官方源 filebox.ece.vt.edu 在国内网络连接超时(已被墙)。
     核心权重改从 HuggingFace Space "Jacks2003/3D_Photo_Inpainting" 获取——
     该 Space 内置的 color/depth/edge-model.pth、model.pt、latest_net_G.pth
     与 VT 官方权重逐字节一致(已比对字节数)。VT 源仅保留作海外兜底。
  2. Depth Anything V2 官方权重文件名是 depth_anything_v2_vits/vitb/vitl.pth
     (不是 *_small.pth / *_base.pth)，ModelScope 上 damo/iic 均已 404，
     改用 huggingface.co / hf-mirror.com。
  3. 国内默认走 hf-mirror.com(实测可达)；海外环境可选手动直连。
  4. GitHub 镜像 ghproxy 已失效，换为 ghfast.top / gh-proxy.com(实测可用)。
  5. 按已知字节数做完整性校验，避免截断文件被误判为"已存在"。
"""

import os
import sys
import urllib.request
import ssl
import subprocess


def _console_chars():
    """Windows 控制台默认 GBK 编码无法输出 █/░ 等 Unicode 块字符,
    会令进度条抛 UnicodeEncodeError 中断下载。优先把 stdout 切成
    UTF-8; 若流不支持则退回 ASCII 进度条字符。"""
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        return "█", "░"   # █ ░
    except Exception:
        return "#", "-"


BAR_FILL, BAR_EMPTY = _console_chars()

# ============================================================
# 下载源配置
# ============================================================

HF = "https://huggingface.co"              # 海外直连
HF_MIRROR = "https://hf-mirror.com"         # 国内镜像(实测可达)
# 3DPhoto 项目镜像 Space: 内置与官方逐字节一致的模型权重
SPACE = "Jacks2003/3D_Photo_Inpainting"

# VT 官方源(大陆常连接超时, 仅作兜底)
VT_BASE = "https://filebox.ece.vt.edu/~jbhuang/project/3DPhoto/model/"

GITHUB_MIRRORS = [
    "https://ghfast.top/",        # 实测可用 (2026-09)
    "https://gh-proxy.com/",      # 实测可用 (2026-09)
]
BOOST_REPO_PATH = "compphoto/BoostingMonocularDepth"

# 修复网络权重: (本地文件名, 目标路径, 描述)
CORE_DOWNLOADS = [
    ("color-model.pth", "checkpoints/color-model.pth", "Inpaint_Color_Net"),
    ("depth-model.pth", "checkpoints/depth-model.pth", "Inpaint_Depth_Net"),
    ("edge-model.pth",  "checkpoints/edge-model.pth",  "Inpaint_Edge_Net"),
]

# Depth Anything V2 (官方文件名深度_anything_v2_*.pth)
DA_V2_MODELS = {
    "1": {"repo": "Depth-Anything-V2-Small", "file": "depth_anything_v2_vits.pth",
          "dest": "checkpoints/depth_anything_v2_vits.pth", "size": "~95MB",
          "desc": "Depth Anything V2 Small (vits, 默认)"},
    "2": {"repo": "Depth-Anything-V2-Base",  "file": "depth_anything_v2_vitb.pth",
          "dest": "checkpoints/depth_anything_v2_vitb.pth", "size": "~370MB",
          "desc": "Depth Anything V2 Base (vitb)"},
    "3": {"repo": "Depth-Anything-V2-Large", "file": "depth_anything_v2_vitl.pth",
          "dest": "checkpoints/depth_anything_v2_vitl.pth", "size": "~1.3GB",
          "desc": "Depth Anything V2 Large (vitl)"},
}

# 期望字节数(来自 Space 清单 / 实测 content-range)——
# 用于跳过已完整下载的文件、以及下载后校验是否截断。
EXPECTED_SIZES = {
    "checkpoints/color-model.pth": 206331633,
    "checkpoints/depth-model.pth": 206272258,
    "checkpoints/edge-model.pth": 45974122,
    "MiDaS/model.pt": 149751722,
    "checkpoints/depth_anything_v2_vits.pth": 99218434,
    "checkpoints/depth_anything_v2_vitb.pth": 389961218,
    "checkpoints/depth_anything_v2_vitl.pth": 1341395338,
    "BoostingMonocularDepth/pix2pix/checkpoints/mergemodel/latest_net_G.pth": 318268048,
}


# ============================================================
# URL 构造
# ============================================================

def _mirror_hosts(use_mirror):
    """按偏好返回 (url, 标签) 列表: 国内镜像 vs 海外直连"""
    return ([(HF_MIRROR, "hf-mirror.com"), (HF, "huggingface.co")] if use_mirror
            else [(HF, "huggingface.co"), (HF_MIRROR, "hf-mirror.com")])


def space_urls(rel_path, use_mirror):
    """HuggingFace Space 内文件的候选源列表
    rel_path 例: "checkpoints/color-model.pth" / "MiDaS/model.pt" / "latest_net_G.pth"
    """
    return [(f"{host}/spaces/{SPACE}/resolve/main/{rel_path}", tag)
            for host, tag in _mirror_hosts(use_mirror)]


def hf_repo_urls(repo, file, use_mirror):
    """HF 模型仓库内文件的候选源列表 (Depth Anything V2)"""
    rel = f"depth-anything/{repo}/resolve/main/{file}"
    return [(f"{host}/{rel}", tag) for host, tag in _mirror_hosts(use_mirror)]


def vt_url(file):
    """VT 官方源(兜底用, 大陆常超时)"""
    return [(VT_BASE + file, "VT官方(filebox)")]


# ============================================================
# 下载函数
# ============================================================

def _is_complete(dest):
    """文件已存在且字节数与已知期望一致(或未登记期望)"""
    if not os.path.exists(dest):
        return False
    exp = EXPECTED_SIZES.get(dest)
    return exp is None or os.path.getsize(dest) == exp


def download_file(url, dest, desc):
    """下载单个文件(单次尝试)，带进度条"""
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    print(f"  [下载] {desc}")
    print(f"         文件: {os.path.basename(dest)}")

    try:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE

        def progress_hook(block_num, block_size, total_size):
            downloaded = block_num * block_size
            if total_size > 0:
                pct = min(100, downloaded * 100 // total_size)
                bar_len = 30
                filled = bar_len * pct // 100
                bar = BAR_FILL * filled + BAR_EMPTY * (bar_len - filled)
                sys.stdout.write(f"\r         [{bar}] {pct:3d}%  "
                                 f"{downloaded/1048576:.1f}/{total_size/1048576:.1f} MB ")
                sys.stdout.flush()

        opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx))
        opener.addheaders = [("User-Agent", "Mozilla/5.0")]
        urllib.request.install_opener(opener)
        urllib.request.urlretrieve(url, dest, reporthook=progress_hook)
        print()
        return True
    except Exception as e:
        print(f"\n  [失败] {e}")
        return False


def download_with_fallback(urls, dest, desc):
    """依次尝试多个下载源，直到得到完整(字节数符合期望)的文件

    urls: list of (url, 标签)
    """
    if _is_complete(dest):
        print(f"  [跳过] {desc} 已存在 (大小校验通过)")
        return True

    for url, tag in urls:
        print(f"         尝试源: {tag}")
        if download_file(url, dest, f"{desc} [{tag}]"):
            exp = EXPECTED_SIZES.get(dest)
            size = os.path.getsize(dest)
            if exp is None:
                return True
            if size == exp:
                print(f"         校验通过 ({size} 字节)")
                return True
            # 大小不符 = 截断/错误内容，删掉换下一源
            print(f"  [失败] 大小不符 {size}/{exp}, 换下一源")
            try:
                os.remove(dest)
            except OSError:
                pass
        else:
            print("         该源失败, 换下一源...")
    print(f"  [失败] {desc} : 所有下载源均失败")
    return False


def run_git_clone(repo_url, target_dir):
    """git clone 仓库"""
    if os.path.exists(target_dir):
        print(f"  [跳过] 仓库已存在: {target_dir}")
        return True
    print(f"  [克隆] BoostingMonocularDepth")
    try:
        subprocess.run(["git", "clone", "--depth", "1", repo_url, target_dir],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        return True
    except subprocess.CalledProcessError:
        print("         浅克隆失败，尝试完整克隆...")
        try:
            subprocess.run(["git", "clone", repo_url, target_dir],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
            return True
        except subprocess.CalledProcessError:
            print(f"  [失败] git clone 出错")
            return False
    except FileNotFoundError:
        print(f"  [失败] 未找到 git，请安装: https://git-scm.com/download/win")
        return False


# ============================================================
# 下载步骤 (被 main 调用)
# ============================================================

def step_core_models(use_mirror):
    """下载核心修复网络 + MiDaS"""
    print("\n" + "=" * 60)
    print("下载: 核心修复网络 (3 files) + MiDaS (1 file)")
    print("=" * 60)

    ok = 0
    for filename, dest, desc in CORE_DOWNLOADS:
        # 首选镜像 Space, VT 官方作最后兜底
        urls = space_urls(f"checkpoints/{filename}", use_mirror) + vt_url(filename)
        if download_with_fallback(urls, dest, desc):
            ok += 1

    # MiDaS
    midas_dest = "MiDaS/model.pt"
    midas_ok = False
    urls = space_urls("MiDaS/model.pt", use_mirror) + vt_url("model.pt")
    if download_with_fallback(urls, midas_dest, "MiDaS 深度估计"):
        midas_ok = True

    return ok + (1 if midas_ok else 0), len(CORE_DOWNLOADS) + 1


def step_depth_anything(use_mirror):
    """下载 Depth Anything V2"""
    print("\n可选的 Depth Anything V2 规格:")
    for key in ["1", "2", "3"]:
        m = DA_V2_MODELS[key]
        exists = " [已下载]" if _is_complete(m["dest"]) else ""
        print(f"  [{key}] {m['desc']} ({m['size']}){exists}")
    print(f"  [0] 跳过")

    while True:
        choice = input("请选择 (0-3, 默认 1=Small): ").strip() or "1"
        if choice == "0":
            print("  已跳过 Depth Anything V2")
            return
        if choice in DA_V2_MODELS:
            break
        print("  请输入 0-3")

    info = DA_V2_MODELS[choice]
    if _is_complete(info["dest"]):
        print(f"  [跳过] {info['desc']} 已存在")
        return

    print(f"\n{'='*60}")
    print(f"下载: {info['desc']} ({info['size']})")
    print(f"{'='*60}")

    urls = hf_repo_urls(info["repo"], info["file"], use_mirror)
    download_with_fallback(urls, info["dest"], info["desc"])


def step_boost(use_mirror):
    """下载 BoostingMonocularDepth"""
    print(f"\n{'='*60}")
    print("下载: BoostingMonocularDepth (git clone + 权重)")
    print(f"{'='*60}")

    # clone (镜像优先; GitHub 直连大陆常不通)
    for mi in range(len(GITHUB_MIRRORS) + 1):
        if mi < len(GITHUB_MIRRORS) and use_mirror:
            url = GITHUB_MIRRORS[mi] + f"https://github.com/{BOOST_REPO_PATH}.git"
        else:
            url = f"https://github.com/{BOOST_REPO_PATH}.git"
        if run_git_clone(url, "BoostingMonocularDepth"):
            break
        if mi < len(GITHUB_MIRRORS):
            print("         切换镜像...")
        else:
            print("\n[提示] 克隆失败，跳过 BoostingMonocularDepth "
                  "(GitHub 镜像可能失效，可手动 git clone 后重跑)")
            return

    # merge net 权重 (来自 Space / VT)
    # 注意: 用正斜杠拼路径(而非 os.path.join), 使目标与 EXPECTED_SIZES 的键一致
    merge_dir = "BoostingMonocularDepth/pix2pix/checkpoints/mergemodel"
    os.makedirs(merge_dir, exist_ok=True)
    download_with_fallback(
        space_urls("latest_net_G.pth", use_mirror) + vt_url("latest_net_G.pth"),
        merge_dir + "/latest_net_G.pth",
        "BoostMonoDepth merge net")

    # MiDaS v2 for Boost
    midas_dir = "BoostingMonocularDepth/midas"
    os.makedirs(midas_dir, exist_ok=True)
    download_with_fallback(
        space_urls("MiDaS/model.pt", use_mirror) + vt_url("model.pt"),
        midas_dir + "/model.pt",
        "MiDaS v2 (Boost用)")


# ============================================================
# 主菜单
# ============================================================

def main():
    ssl._create_default_https_context = ssl._create_unverified_context
    project_root = os.path.dirname(os.path.abspath(__file__))
    os.chdir(project_root)

    print("=" * 60)
    print("  3D Photo Inpainting — 模型权重下载")
    print("=" * 60)
    print(f"  工作目录: {project_root}")
    print()

    # ── 下载源选择 ──
    print("下载源选择:")
    print("  [1] 国内镜像 (hf-mirror.com, 推荐)")
    print("  [2] 海外直连 (huggingface.co)")
    while True:
        c = input("请选择 (1/2, 默认 1): ").strip() or "1"
        if c in ("1", "2"):
            break
    use_mirror = (c == "1")
    print(f"  → {'国内镜像优先' if use_mirror else '海外直连优先'}")
    print("    (未成功的源会自动回退到另一镜像/官方源)")
    print()

    # ── 模型选择 ──
    print("要下载的模型:")
    print("  [1] 核心修复网络 + MiDaS  (必须, ~650MB)")
    print("  [2] Depth Anything V2      (可选, 更好的深度估计)")
    print("  [3] BoostingMonocularDepth (可选, 深度增强)")
    print("  [4] 全部")
    while True:
        c = input("请选择 (1-4, 默认 4): ").strip() or "4"
        if c in ("1", "2", "3", "4"):
            break

    if c in ("1", "4"):
        core_ok, core_total = step_core_models(use_mirror)
        print(f"\n  → 核心权重: {core_ok}/{core_total} 就绪")
        if core_ok < core_total:
            print("  [警告] 缺少核心权重，程序无法运行，请重试")

    if c in ("2", "4"):
        step_depth_anything(use_mirror)

    if c in ("3", "4"):
        step_boost(use_mirror)

    # ── 完成 ──
    print()
    print("=" * 60)
    print("  下载完成!")
    print("=" * 60)
    print("""
已就绪的模型 (路径来自 argument.yml):
  checkpoints/
  ├── edge-model.pth
  ├── depth-model.pth
  ├── color-model.pth
  ├── depth_anything_v2_vits.pth   # [可选] encoder: vits
  └── depth_anything_v2_vitb.pth   # [可选] encoder: vitb (默认)
  MiDaS/
  └── model.pt

运行: python main.py

使用 Depth Anything V2 (如已下载):
  argument.yml → use_depth_anything: True
  python main.py
""")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n已取消")
        sys.exit(0)
