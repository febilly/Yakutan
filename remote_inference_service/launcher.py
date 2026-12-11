#!/usr/bin/env python3
"""Unified launcher and health diagnosis for Yakutan Remote Inference Server on Windows.

Hy-MT3 defaults to in-process inference, with an optional llama-server backend.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from winutils import REQUIRED_MODULES, check_dependencies, check_port_in_use, get_local_ips

# Ensure utf-8 output on Windows console
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Color support for Windows console
os.system("")  # Enable ANSI escape sequences on Windows
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
CYAN = "\033[96m"
BOLD = "\033[1m"
RESET = "\033[0m"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
MODELS_ROOT = PROJECT_ROOT / "local_asr_models"
SERVER_PY = PROJECT_ROOT / "remote_inference_service" / "server_windows.py"


def check_models(models_dir: Path) -> dict[str, dict[str, Any]]:
    from remote_inference_service.server import _model_status

    status = _model_status(models_dir)
    labels = {"qwen3-asr": "Qwen3-ASR", "hymt3-1.8b": "Hy-MT3 1.8B"}
    result = {labels[key]: row for key, row in status.items()}
    return result


def install_missing_dependencies() -> bool:
    req_file = PROJECT_ROOT / "requirements-local-inference.txt"
    print(f"\n{CYAN}正在调用 pip 安装本地推理必要依赖...{RESET}")
    cmd = [sys.executable, "-m", "pip", "install", "-r", str(req_file)]
    code = subprocess.call(cmd)
    return code == 0


def print_banner():
    print(f"""
{CYAN}================================================================{RESET}
{BOLD}        Yakutan 远程推理服务端 一键启动器 (Windows)           {RESET}
{CYAN}================================================================{RESET}
项目路径: {PROJECT_ROOT}
Python:   {sys.executable} (v{sys.version.split()[0]})
""")


def _port_conflict_hosts(host: str) -> tuple[str, ...]:
    """端口冲突探测地址：回环 + （绑定非回环时）默认路由网卡地址。"""
    hosts = ["127.0.0.1"]
    if host not in ("127.0.0.1", "localhost", "::1", "0.0.0.0", "::", ""):
        hosts.append(host)
    else:
        for ip in get_local_ips():
            if ip != "127.0.0.1":
                hosts.append(ip)
                break
    return tuple(dict.fromkeys(hosts))


def run():
    parser = argparse.ArgumentParser(description="Yakutan 远程推理服务一键启动")
    parser.add_argument("--host", default="0.0.0.0", help="监听地址 (默认 0.0.0.0 允许局域网访问；仅本机使用请传 127.0.0.1)")
    parser.add_argument("--port", type=int, default=18775, help="WebSocket 端口 (默认 18775)")
    parser.add_argument("--auto-install", action="store_true", help="缺失依赖时自动安装")
    parser.add_argument("--check-only", action="store_true", help="仅执行环境诊断并退出")
    parser.add_argument("--llama-url", default=os.getenv("YAKUTAN_HYMT3_LLAMA_URL", ""))
    parser.add_argument("--auth-token", default=os.getenv("YAKUTAN_REMOTE_AUTH_TOKEN", ""))
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--microbatch", action="store_true")
    args = parser.parse_args()

    print_banner()

    # 1. 检查端口占用
    if check_port_in_use(args.port, _port_conflict_hosts(args.host)):
        print(f"{RED}[错误] 端口 {args.port} 已被占用！{RESET}")
        print(f"请检查是否已经有一个 Yakutan 服务端实例正在运行（关闭其启动窗口即可结束该实例）。")
        print(f"若端口仍被残留进程占用，可在任务管理器中结束对应的 python.exe 后重试。")
        sys.exit(1)

    # 2. 检查 Python 依赖
    print(f"{BOLD}[1/4] 检查运行依赖...{RESET}")
    installed, missing = check_dependencies()
    if missing:
        print(f"{YELLOW}[提示] 检测到缺少以下本地推理依赖库:{RESET}")
        for m in missing:
            print(f"  - {RED}[MISSING]{RESET} {m}")
        if not args.check_only:
            if args.auto_install:
                ok = install_missing_dependencies()
                if not ok:
                    print(f"{RED}[错误] 依赖安装失败，请手动执行 pip install -r requirements-local-inference.txt{RESET}")
                    sys.exit(1)
            else:
                try:
                    choice = input(f"\n是否现在自动调用 pip 安装补齐缺失依赖？[Y/n]: ").strip().lower()
                except (EOFError, KeyboardInterrupt):
                    choice = "n"
                if choice in ("", "y", "yes"):
                    ok = install_missing_dependencies()
                    if not ok:
                        print(f"{RED}[错误] 依赖安装失败，请检查网络或 pip 配置后重试。{RESET}")
                        sys.exit(1)
                else:
                    print(f"{YELLOW}[跳过安装] 缺失依赖可能导致语音识别模型加载失败。{RESET}")
    else:
        print(f"  {GREEN}[OK]{RESET} 所有核心依赖库均已就绪 ({len(installed)}/{len(REQUIRED_MODULES)})")

    # 3. 检查模型资产
    print(f"\n{BOLD}[2/4] 检查模型资产 (local_asr_models)...{RESET}")
    model_statuses = check_models(MODELS_ROOT)
    for model_name, info in model_statuses.items():
        if info["ready"]:
            print(f"  - {GREEN}✓ 就绪{RESET}: {model_name}")
        else:
            print(f"  - {RED}✕ 缺失{RESET}: {model_name} (缺少文件: {', '.join(info['missing'])})")

    if not model_statuses["Qwen3-ASR"]["ready"]:
        print(f"{YELLOW}请在 Yakutan 下载 Qwen3-ASR，或将模型与运行时拷贝至 {MODELS_ROOT}{RESET}")
    if not model_statuses["Hy-MT3 1.8B"]["ready"]:
        print(f"{YELLOW}请在 Yakutan 下载 Hy-MT3，或通过 --llama-url 指定 Hy-MT3 llama-server。{RESET}")

    if args.check_only:
        print(f"\n{GREEN}诊断完成。{RESET}")
        return

    # 4. 提示客户端连接地址
    print(f"\n{BOLD}[3/4] 网络地址配置{RESET}")
    print(f"服务端监听地址: {args.host}:{args.port}")
    print(f"{CYAN}供其他客户端填写的远程连接地址:{RESET}")
    for ip in get_local_ips():
        print(f"   ► {BOLD}{GREEN}ws://{ip}:{args.port}{RESET}")
    print(f"{YELLOW}[防火墙提醒] 若其他电脑无法连入，请运行「允许局域网访问(防火墙放行).bat」放行 TCP {args.port}。{RESET}")
    if args.auth_token:
        print("服务端已启用令牌鉴权。请在客户端地址后加 /s/<token>。")
    else:
        print(f"{YELLOW}服务端未配置令牌，仅供可信局域网使用。{RESET}")

    # 5. 进程管理与启动
    subprocesses: list[subprocess.Popen] = []

    def _terminate_subprocesses() -> None:
        for p in subprocesses:
            try:
                if p.poll() is None:
                    p.terminate()
            except Exception:
                pass
        time.sleep(0.5)
        for p in subprocesses:
            try:
                if p.poll() is None:
                    p.kill()
            except Exception:
                pass

    def cleanup_processes(*_):
        print(f"\n{YELLOW}正在安全停止服务端与子进程...{RESET}")
        _terminate_subprocesses()
        print(f"{GREEN}所有服务已停止。{RESET}")
        sys.exit(0)

    signal.signal(signal.SIGINT, cleanup_processes)
    signal.signal(signal.SIGTERM, cleanup_processes)

    # 6. 启动主服务 server_windows.py（轮询等待：任何退出路径都会回收子进程并透传退出码）
    print(f"\n{BOLD}[4/4] 启动 WebSocket 主推理服务...{RESET}")
    server_cmd = [
        sys.executable,
        str(SERVER_PY),
        "--host", args.host,
        "--port", str(args.port),
        "--runtime-root", str(PROJECT_ROOT),
        "--models-root", str(MODELS_ROOT),
        "--llama-url", args.llama_url,
    ]

    print(f"{GREEN}================================================================{RESET}")
    print(f"{BOLD}正在启动服务端，等待模型预热和端口就绪。按 Ctrl+C 停止。{RESET}")
    print(f"{GREEN}================================================================{RESET}\n")

    if args.no_warmup:
        server_cmd.append("--no-warmup")
    if args.microbatch:
        server_cmd.append("--microbatch")
    child_env = {**os.environ, "YAKUTAN_REMOTE_AUTH_TOKEN": args.auth_token}
    main_proc = subprocess.Popen(server_cmd, env=child_env)
    subprocesses.append(main_proc)

    exit_code = 0
    try:
        while True:
            polled = main_proc.poll()
            if polled is not None:
                exit_code = polled
                break
            time.sleep(0.5)
    except SystemExit:
        raise  # 来自 SIGINT 处理器：子进程已在处理器中回收
    except BaseException:
        pass
    finally:
        _terminate_subprocesses()

    if exit_code == 0:
        print(f"{GREEN}服务端已退出。{RESET}")
    else:
        print(f"{RED}[错误] 服务端异常退出 (exit code {exit_code})，请查看上方日志。{RESET}")
    sys.exit(exit_code or 0)


if __name__ == "__main__":
    run()
