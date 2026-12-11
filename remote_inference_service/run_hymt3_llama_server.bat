@echo off
chcp 65001 >nul
title Yakutan Hy-MT3 llama-server (Windows fallback backend)

setlocal enabledelayedexpansion

cd /d "%~dp0.."
set "PROJECT_ROOT=%CD%"
set "PORT=18776"

echo =======================================================
echo          Yakutan Hy-MT3 llama-server 启动脚本
echo =======================================================
echo.
echo 使用外部翻译时，将 --llama-url http://127.0.0.1:18776/completion 传给 start_server.bat。
set "HYMT3_MODEL=%PROJECT_ROOT%\local_asr_models\hymt3-1.8b\Hy-MT3-1.8B-StreamRevise-Q4_K_M.gguf"
if not exist "%HYMT3_MODEL%" (
    echo [错误] 未找到 "%HYMT3_MODEL%"
    pause
    exit /b 1
)

:: 寻找 llama-server.exe
set "LLAMA_SERVER="
if exist "%PROJECT_ROOT%\llama-server.exe" (
    set "LLAMA_SERVER=%PROJECT_ROOT%\llama-server.exe"
) else if exist "%PROJECT_ROOT%\local_asr_models\llama-server.exe" (
    set "LLAMA_SERVER=%PROJECT_ROOT%\local_asr_models\llama-server.exe"
) else (
    for %%P in (llama-server.exe) do set "LLAMA_SERVER=%%~$PATH:P"
)

if "%LLAMA_SERVER%"=="" (
    echo [提示] 当前路径及系统 PATH 中未找到 llama-server.exe。
    echo.
    echo 使用外部回退后端需要 llama.cpp 的 llama-server:
    echo 1. 从 llama.cpp 官方 GitHub Releases (https://github.com/ggerganov/llama.cpp/releases)
    echo    下载 Windows 版二进制包（如 llama-bXXXX-bin-win-vulkan-x64.zip 或 cuda 版）。
    echo 2. 将其中的 llama-server.exe 解压到当前项目根目录下。
    echo 3. 重新运行本脚本即可。
    echo.
    pause
    exit /b 1
)

echo 使用 llama-server: %LLAMA_SERVER%
echo 模型文件: %HYMT3_MODEL%
echo 监听端口: %PORT% (仅 127.0.0.1，无需防火墙放行)
echo.

"%LLAMA_SERVER%" -m "%HYMT3_MODEL%" --port %PORT% --host 127.0.0.1 -c 2048 -ngl 99 --flash-attn on --override-kv tokenizer.ggml.eos_token_id=int:120020

if errorlevel 1 (
    echo.
    echo [llama-server 已退出]
    pause
)
