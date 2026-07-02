"""
模型权重下载脚本

直接执行 python download.py，交互式选择要下载的模型。

下载内容:
  - 3个修复网络权重 → checkpoints/ (必须)
  - MiDaS 深度估计权重 → MiDaS/ (必须)
  - Depth Anything V2 权重 → checkpoints/ (可选)
  - BoostingMonocularDepth 项目 (可选 git clone)
"""

import os
import sys
import urllib.request
import ssl
import subprocess

# ============================================================
# 下载源配置
# ============================================================

GITHUB_MIRRORS = [
    "https://ghfast.top/",
    "https://mirror.ghproxy.com/",
]

VT_BASE = "https://filebox.ece.vt.edu/~jbhuang/project/3DPhoto/model/"
GITHUB_RELEASE_MIDAS = "https://github.com/intel-isl/MiDaS/releases/download/v2/model-f46da743.pt"
BOOST_REPO_PATH = "compphoto/BoostingMonocularDepth"

# 核心修复网络 (必须)
CORE_DOWNLOADS = [
    ("color-model.pth", "checkpoints/color-model.pth", "Inpaint_Color_Net"),
    ("depth-model.pth", "checkpoints/depth-model.pth", "Inpaint_Depth_Net"),
    ("edge-model.pth",  "checkpoints/edge-model.pth",  "Inpaint_Edge_Net"),
]

# MiDaS 模型源
MIDAS_URLS = [
    GITHUB_RELEASE_MIDAS,
    VT_BASE + "model.pt",
]

# Depth Anything V2 — ModelScope (魔搭社区，国内最可靠)
DA_V2_MODELS = {
    "1": {"repo": "Depth-Anything-V2-Small", "file": "depth_anything_v2_small.pth",
          "dest": "checkpoints/depth_anything_v2_vits.pth", "size": "~10MB",
          "desc": "Depth Anything V2 Small"},
    "2": {"repo": "Depth-Anything-V2-Base",  "file": "depth_anything_v2_base.pth",
          "dest": "checkpoints/depth_anything_v2_vitb.pth", "size": "~50MB",
          "desc": "Depth Anything V2 Base"},
    "3": {"repo": "Depth-Anything-V2-Large", "file": "depth_anything_v2_large.pth",
          "dest": "checkpoints/depth_anything_v2_vitl.pth", "size": "~330MB",
          "desc": "Depth Anything V2 Large"},
}

# ModelScope 原始文件直链（国内阿里云 CDN，稳定可靠）
# 格式: modelscope.cn/models/{org}/{repo}/resolve/master/{file}
MODELSCOPE_BASE = "https://modelscope.cn/models/damo"

# 备用源（按优先级）
def _da_v2_urls(repo, file):
    """生成 Depth Anything V2 的多源下载 URL"""
    path = f"{repo}/resolve/master/{file}"
    return [
        # 1. ModelScope 直链（国内阿里云，最快最稳）
        f"{MODELSCOPE_BASE}/{path}",
        # 2. HuggingFace 直连（海外）
        f"https://huggingface.co/depth-anything/{path}",
        # 3. hf-mirror.com
        f"https://hf-mirror.com/depth-anything/{path}",
    ]

# ============================================================
# 下载函数
# ============================================================

def download_file(url, dest, desc):
    """下载单个文件，带进度条"""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest):
        print(f"  [跳过] {desc} 已存在")
        return True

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
                bar = "█" * filled + "░" * (bar_len - filled)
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
        if download_file(VT_BASE + filename, dest, desc):
            ok += 1

    # MiDaS
    midas_dest = "MiDaS/model.pt"
    midas_ok = False
    for idx, url in enumerate(MIDAS_URLS):
        is_github = "github.com" in url
        if is_github and use_mirror:
            for mi, mirror in enumerate(GITHUB_MIRRORS):
                if download_file(mirror + url, midas_dest, "MiDaS 深度估计"):
                    midas_ok = True
                    break
                if mi < len(GITHUB_MIRRORS) - 1:
                    print("         切换镜像...")
            if midas_ok:
                break
            if download_file(url, midas_dest, "MiDaS 深度估计"):
                midas_ok = True
                break
        else:
            if download_file(url, midas_dest, "MiDaS 深度估计"):
                midas_ok = True
                break
        if idx < len(MIDAS_URLS) - 1:
            print("         切换下载源...")

    return ok + (1 if midas_ok else 0), len(CORE_DOWNLOADS) + 1


def step_depth_anything(use_mirror):
    """下载 Depth Anything V2"""
    print("\n可选的 Depth Anything V2 规格:")
    for key in ["1", "2", "3"]:
        m = DA_V2_MODELS[key]
        exists = " [已下载]" if os.path.exists(m["dest"]) else ""
        print(f"  [{key}] {m['desc']} ({m['size']}){exists}")
    print(f"  [0] 跳过")

    while True:
        choice = input("请选择 (0-3, 默认 3): ").strip() or "3"
        if choice == "0":
            print("  已跳过 Depth Anything V2")
            return
        if choice in DA_V2_MODELS:
            break
        print("  请输入 0-3")

    info = DA_V2_MODELS[choice]
    if os.path.exists(info["dest"]):
        print(f"  [跳过] {info['desc']} 已存在")
        return

    print(f"\n{'='*60}")
    print(f"下载: {info['desc']} ({info['size']})")
    print(f"{'='*60}")

    urls = _da_v2_urls(info["repo"], info["file"])
    labels = ["ModelScope(魔搭)", "HuggingFace直连", "hf-mirror.com"]

    # 逐个尝试下载源，直到成功
    for i, url in enumerate(urls):
        if i == 0 or use_mirror:
            print(f"         尝试: {labels[i]}")
            if download_file(url, info["dest"], info["desc"]):
                return
        if not use_mirror and i == 0:
            break


def step_boost(use_mirror):
    """下载 BoostingMonocularDepth"""
    print(f"\n{'='*60}")
    print("下载: BoostingMonocularDepth (git clone + 权重)")
    print(f"{'='*60}")

    # clone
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
            print("\n[提示] 克隆失败，跳过 BoostingMonocularDepth")
            return

    # merge net weights
    merge_dir = "BoostingMonocularDepth/pix2pix/checkpoints/mergemodel"
    os.makedirs(merge_dir, exist_ok=True)
    download_file(VT_BASE + "latest_net_G.pth",
                  os.path.join(merge_dir, "latest_net_G.pth"),
                  "BoostMonoDepth merge net")

    # MiDaS v2 for Boost
    midas_dir = "BoostingMonocularDepth/midas"
    os.makedirs(midas_dir, exist_ok=True)
    for mi in range(len(GITHUB_MIRRORS) + 1):
        if mi < len(GITHUB_MIRRORS) and use_mirror:
            url = GITHUB_MIRRORS[mi] + GITHUB_RELEASE_MIDAS
        else:
            url = GITHUB_RELEASE_MIDAS
        if download_file(url, os.path.join(midas_dir, "model.pt"),
                         "MiDaS v2 (Boost用)"):
            break
        if mi < len(GITHUB_MIRRORS):
            print("         切换镜像...")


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

    # ── 镜像选择 ──
    print("下载源选择:")
    print("  [1] 国内镜像 (ghfast.top / hf-mirror.com)")
    print("  [2] 原始地址直连")
    while True:
        c = input("请选择 (1/2, 默认 1): ").strip() or "1"
        if c in ("1", "2"):
            break
    use_mirror = (c == "1")
    print(f"  → {'国内镜像优先' if use_mirror else '原始地址直连'}")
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
已就绪的模型:
  checkpoints/
  ├── edge-model.pth
  ├── depth-model.pth
  └── color-model.pth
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
