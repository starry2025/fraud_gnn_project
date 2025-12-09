# run_train.ps1 - robust launcher
# Usage:
#   powershell -ExecutionPolicy Bypass -File .\run_train.ps1

# ---------------- Config (edit as needed) ----------------
$PythonCmd   = "python"            # or "C:\path\to\venv\Scripts\python.exe"
$TrainScript = "train_cpu.py"      # relative to script directory or absolute
$Device      = "cpu"
$Epochs      = 42
$BatchSize   = 2
$NumWorkers  = 4
$LogInterval = 50
$NoGradLog   = $true
$ResumePath  = ""
$SaveDirRel  = "experiments\exp_cpu"
# -------------------------------------------------------

try {
    $scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
    if ([System.IO.Path]::IsPathRooted($SaveDirRel)) {
        $saveDir = $SaveDirRel
    } else {
        $saveDir = Join-Path $scriptDir $SaveDirRel
    }
    if (-not (Test-Path $saveDir)) { New-Item -ItemType Directory -Path $saveDir | Out-Null }

    $pidFile = Join-Path $saveDir "train.pid"

    # 检查已有 pid（避免重复启动）
    if (Test-Path $pidFile) {
        try {
            $existing = Get-Content $pidFile | Select-Object -First 1
            if ($existing -match '^\d+$') {
                $proc = Get-Process -Id ([int]$existing) -ErrorAction SilentlyContinue
                if ($proc) {
                    Write-Error ("A training process is already running (PID={0}, Name={1}). Aborting." -f $proc.Id, $proc.ProcessName)
                    exit 1
                } else {
                    Remove-Item $pidFile -ErrorAction SilentlyContinue
                }
            } else {
                Remove-Item $pidFile -ErrorAction SilentlyContinue
            }
        } catch {
            Remove-Item $pidFile -ErrorAction SilentlyContinue
        }
    }

    # 唯一日志名
    $ts = Get-Date -Format "yyyyMMdd_HHmmss_fff"
    $shortGuid = ([guid]::NewGuid().ToString()).Substring(0,8)
    $outFile = Join-Path $saveDir ("train_{0}_{1}.out" -f $ts, $shortGuid)
    $errFile = Join-Path $saveDir ("train_{0}_{1}.err" -f $ts, $shortGuid)
    $metaFile = Join-Path $saveDir ("start_{0}_{1}.info" -f $ts, $shortGuid)

    # 写 meta（不要写到 outFile，避免句柄冲突）
    $meta = @(
        ("start_time: {0}" -f (Get-Date -Format o)),
        ("script_dir: {0}" -f $scriptDir),
        ("save_dir: {0}" -f $saveDir),
        ("out_file: {0}" -f $outFile),
        ("err_file: {0}" -f $errFile),
        ("device: {0}" -f $Device),
        ("epochs: {0}" -f $Epochs),
        ("batch_size: {0}" -f $BatchSize),
        ("num_workers: {0}" -f $NumWorkers),
        ("log_interval: {0}" -f $LogInterval),
        ("no_grad_log: {0}" -f $NoGradLog),
        ("resume: {0}" -f $ResumePath)
    )
    $meta | Out-File -FilePath $metaFile -Encoding utf8

    # 构造参数
    $argList = @(
        "--device", $Device,
        "--epochs", $Epochs.ToString(),
        "--batch-size", $BatchSize.ToString(),
        "--num-workers", $NumWorkers.ToString(),
        "--log-interval", $LogInterval.ToString()
    )
    if ($NoGradLog) { $argList += "--no-grad-log" }
    if ($ResumePath -ne "") { $argList += "--resume"; $argList += $ResumePath }

    # 检查 python
    if (-not (Get-Command $PythonCmd -ErrorAction SilentlyContinue)) {
        Write-Error ("Python command not found: {0}" -f $PythonCmd)
        exit 2
    }

    # 启动训练（不要预先创建 outFile）
    $process = Start-Process -FilePath $PythonCmd -ArgumentList ( @("-u", $TrainScript) + $argList ) `
        -NoNewWindow -RedirectStandardOutput $outFile -RedirectStandardError $errFile -PassThru

    # 写入子进程 PID（使用不会冲突的变量名）
    $trainPid = $process.Id
    $trainPid | Out-File -FilePath $pidFile -Encoding ascii
    Add-Content -Path $metaFile -Value ("launched_pid: {0}" -f $trainPid)

    Write-Output ("Launched training (PID={0}). Logs: {1}, {2}" -f $trainPid, $outFile, $errFile)
    Write-Output ("Meta info: {0}" -f $metaFile)
    Write-Output ("To follow logs: Get-Content '{0}' -Wait -Tail 50" -f $outFile)

    # 后台监控：子进程退出后追加结束信息并删除 pid 文件
    Start-Job -ArgumentList $trainPid, $outFile, $pidFile -ScriptBlock {
        param($pId, $outP, $pidP)
        try { Wait-Process -Id $pId -ErrorAction SilentlyContinue } catch {}
        $end = Get-Date
        $msg = ("----- training ended at {0} (pid={1}) -----" -f $end, $pId)
        try { Add-Content -Path $outP -Value $msg } catch {}
        if (Test-Path $pidP) { Remove-Item $pidP -ErrorAction SilentlyContinue }
    } | Out-Null

} catch {
    Write-Error ("Script error: {0}" -f $_.ToString())
    exit 1
}python -u train_cpu.py --device cpu --epochs 50 --batch-size 4 --log-interval 10 --grad-clip 1.0 --no-grad-log