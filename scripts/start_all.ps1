# 一键启动 AIBOX 全链路：模型服务(VLM/ASR) + 业务入口.
# 用法（项目根目录）：
#   .\scripts\start_all.ps1              # 起服务 + 进入交互 REPL（文字指令）
#   .\scripts\start_all.ps1 -Voice       # 起服务 + REPL（之后输入 voice 对麦克风说话）
#   .\scripts\start_all.ps1 -Verify      # 起服务 + 跑语音全链路验证（无需人工说话）
#   .\scripts\start_all.ps1 -Command "把红色方块放到盒子上"   # 起服务 + 单指令
#   .\scripts\start_all.ps1 -Simulate    # 跳过模型服务，纯模拟 REPL（零硬件/零模型）
# 服务是幂等的：已在监听的端口直接复用，不会重复拉起。

## 普通终端下：  powershell -ExecutionPolicy Bypass -File scripts\start_all.ps1 -Verify


param(
    [switch]$Voice,
    [switch]$Verify,
    [switch]$Simulate,
    [string]$Command
)

$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$env:PYTHONUTF8 = "1"
New-Item -ItemType Directory -Force logs | Out-Null

# 模式横幅：与下方分支优先级一致。-Verify 跑完验证即退出，绝不会进 REPL；
# 如果你看到了 REPL 提示，说明模式参数没传进来（如 F5 直接运行/右键运行/参数丢失）。
$mode = if ($Simulate) { "纯模拟 REPL（零模型零硬件）" }
        elseif ($Verify) { "全链路验收（跑完自动退出，不进 REPL）" }
        elseif ($Command) { "单指令：$Command" }
        elseif ($Voice) { "交互 REPL + 语音（进 REPL 后输入 voice）" }
        else { "交互 REPL（未指定模式参数；一键验收请加 -Verify）" }
Write-Host "[模式] $mode" -ForegroundColor Cyan

function Wait-Healthy([string]$url, [string]$name, [int]$seconds) {
    $deadline = (Get-Date).AddSeconds($seconds)
    while ((Get-Date) -lt $deadline) {
        try { Invoke-RestMethod $url -TimeoutSec 3 | Out-Null; return $true } catch { Start-Sleep -Seconds 4 }
    }
    Write-Host "[超时] $name 在 ${seconds}s 内未就绪，日志见 logs/ 下对应文件" -ForegroundColor Red
    return $false
}

function Start-IfFree([int]$port, [string]$name, [string]$exe, [string]$argList, [string]$log) {
    $busy = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
    if ($busy) {
        Write-Host ("[{0}] 端口 {1} 已在监听，复用现有服务" -f $name, $port) -ForegroundColor DarkGray
        return $true
    }
    Write-Host ("[启动] {0} (端口 {1}) ..." -f $name, $port)
    Start-Process -FilePath $exe -ArgumentList $argList -WindowStyle Hidden `
        -RedirectStandardOutput $log -RedirectStandardError "$log.err"
    return $true
}

if ($Simulate) {
    # 纯模拟：不需要任何模型服务
    if ($Command) { uv run aibox-demo run --simulate --command $Command; exit $LASTEXITCODE }
    uv run aibox-demo run --simulate; exit $LASTEXITCODE
}

# 1) 模型服务（幂等）
Start-IfFree 8000 "VLM 服务(Qwen3-VL, GPU)" "$root\.venv-vlm\Scripts\python.exe" `
    "scripts/serve_qwen_vl.py --model models/qwen3vl-2b --port 8000" "$root\logs\vlm_service.log" | Out-Null
Start-IfFree 8001 "ASR 服务(Fun-ASR, CPU)" "$root\.venv-asr\Scripts\python.exe" `
    "scripts/serve_fun_asr.py --model models/fun-asr-nano-2512 --port 8001" "$root\logs\asr_service.log" | Out-Null

# 2) 健康等待（服务已在跑时探针会立即通过）
if (-not (Wait-Healthy "http://127.0.0.1:8000/health" "VLM 服务" 240)) { exit 1 }
if (-not (Wait-Healthy "http://127.0.0.1:8001/health" "ASR 服务" 240)) { exit 1 }
Write-Host "[就绪] VLM(:8000) + ASR(:8001)" -ForegroundColor Green

# 3) 业务入口（服务已就绪 → 显式指定真实后端：
#    VLM=openai(:8000) ASR=funasr(:8001) 检测=mock（RF-DETR 微调前 COCO 权重不认识色块））
# 注意必须是数组：PS 5.1 会把带空格的字符串变量折叠成单个参数传给 argparse
$realArgs = @("--vlm", "openai", "--asr", "funasr", "--detector", "mock")
if ($Verify) {
    uv run python scripts/verify_asr_e2e.py --asr funasr --audio tests/fixtures/asr_command_zh.wav
    exit $LASTEXITCODE
}
if ($Command) {
    uv run aibox-demo run @realArgs --command $Command
    exit $LASTEXITCODE
}
if ($Voice) {
    Write-Host "进入 REPL 后输入 voice，然后对麦克风说指令（回车确认 / r 重说）" -ForegroundColor Yellow
    uv run aibox-demo run @realArgs
    exit $LASTEXITCODE
}
uv run aibox-demo run @realArgs
