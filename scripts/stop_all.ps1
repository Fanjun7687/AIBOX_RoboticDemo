# 一键停止所有 AIBOX 本地服务（VLM :8000 / ASR :8001）.
# 用法：.\scripts\stop_all.ps1
$ports = @(8000, 8001)
foreach ($port in $ports) {
    $conn = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
    foreach ($c in $conn) {
        $p = Get-Process -Id $c.OwningProcess -ErrorAction SilentlyContinue
        if ($p) {
            Stop-Process -Id $p.Id -Force
            Write-Host ("[停止] 端口 {0} -> {1} (PID {2})" -f $port, $p.ProcessName, $p.Id)
        }
    }
    if (-not $conn) { Write-Host ("[跳过] 端口 {0} 无监听服务" -f $port) -ForegroundColor DarkGray }
}
