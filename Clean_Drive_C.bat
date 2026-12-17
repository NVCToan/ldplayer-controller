@echo off
chcp 65001 >nul
title Don Rac O C Nhanh (LDPlayer 14 + Cache Windows)
powershell -NoProfile -ExecutionPolicy Bypass -Command "$parts = (Get-Content -Raw -Encoding UTF8 -LiteralPath '%~f0') -split '(?m)^#__PS_START__\r?$', 2; Invoke-Expression $parts[1]"
echo.
pause
exit /b
#__PS_START__
$ErrorActionPreference = 'SilentlyContinue'

Write-Host '========================================================================' -ForegroundColor DarkCyan
Write-Host '  DON RAC O C TU DONG - LDPlayer 14 / Temp / pip / NVIDIA / Recycle Bin' -ForegroundColor Cyan
Write-Host '  (An toan 100%: KHONG xoa file .vdi, CSV tai khoan, anh mau hay du lieu)' -ForegroundColor Gray
Write-Host '========================================================================' -ForegroundColor DarkCyan
Write-Host ''

function Get-CFreeGB { [math]::Round((Get-PSDrive C).Free / 1GB, 2) }
function Get-CFreePct {
    $d = Get-PSDrive C
    [math]::Round(($d.Free / ($d.Used + $d.Free)) * 100, 1)
}

$beforeGB = Get-CFreeGB
$beforePct = Get-CFreePct
Write-Host "[TRUOC KHI DON] O C trong: $beforeGB GB ($beforePct%)" -ForegroundColor Yellow
Write-Host ''

Write-Host '[1/6] Don file backup thua cua LDPlayer (*.original.bak) & log...' -ForegroundColor Cyan
$ldRoots = @('C:\LDPlayer\LDPlayer14', 'C:\LDPlayer\LDPlayer9', 'C:\XuanZhi\LDPlayer9', 'C:\XuanZhi\LDPlayer14')
foreach ($ldRoot in $ldRoots) {
    $vmsDir = Join-Path $ldRoot 'vms'
    if (Test-Path $vmsDir) {
        Get-ChildItem $vmsDir -Directory | ForEach-Object {
            $vdi = Join-Path $_.FullName 'data.vdi'
            if ((Test-Path $vdi) -and ((Get-Item $vdi).Length -gt 100MB)) {
                Get-ChildItem $_.FullName -File -Filter '*.original.bak' | ForEach-Object {
                    $sz = [math]::Round($_.Length / 1GB, 2)
                    Write-Host "   - Xoa: $($_.FullName) ($sz GB)" -ForegroundColor DarkYellow
                    Remove-Item $_.FullName -Force
                }
            }
            $vmLog = Join-Path $_.FullName 'Logs'
            if (Test-Path $vmLog) {
                Get-ChildItem $vmLog -File | Remove-Item -Force
            }
        }
    }
    $ldLog = Join-Path $ldRoot 'log'
    if (Test-Path $ldLog) {
        Get-ChildItem $ldLog -Force | Remove-Item -Recurse -Force
    }
}

Write-Host '[2/6] Don thu muc tam %TEMP% (_MEI*, tmp*, leidian*) & CrashDumps...' -ForegroundColor Cyan
Get-ChildItem $env:TEMP -Force | Remove-Item -Recurse -Force
$crashDir = Join-Path $env:LOCALAPPDATA 'CrashDumps'
if (Test-Path $crashDir) { Get-ChildItem $crashDir -Force | Remove-Item -Recurse -Force }
if (Test-Path 'C:\Windows\Temp') { Get-ChildItem 'C:\Windows\Temp' -Force | Remove-Item -Recurse -Force }

Write-Host '[3/6] Don Python pip cache...' -ForegroundColor Cyan
$pipCache = Join-Path $env:LOCALAPPDATA 'pip\cache'
if (Test-Path $pipCache) { Get-ChildItem $pipCache -Force | Remove-Item -Recurse -Force }

Write-Host '[4/6] Don NVIDIA OTA installer cache & Shader Cache (DXCache/GLCache)...' -ForegroundColor Cyan
$nvDirs = @(
    'C:\ProgramData\NVIDIA Corporation\NVIDIA App\UpdateFramework\ota-artifacts',
    (Join-Path $env:LOCALAPPDATA 'NVIDIA\DXCache'),
    (Join-Path $env:LOCALAPPDATA 'NVIDIA\GLCache')
)
foreach ($d in $nvDirs) {
    if (Test-Path $d) { Get-ChildItem $d -Force | Remove-Item -Recurse -Force }
}

Write-Host '[5/6] Don Thung rac (Recycle Bin) o C...' -ForegroundColor Cyan
Clear-RecycleBin -DriveLetter C -Force

Write-Host '[6/6] Kiem tra lai dung luong o C...' -ForegroundColor Cyan
$afterGB = Get-CFreeGB
$afterPct = Get-CFreePct
$freedGB = [math]::Round([math]::Max(0, $afterGB - $beforeGB), 2)
Write-Host ''
Write-Host "[SAU KHI DON] O C trong: $afterGB GB ($afterPct%)  |  Giai phong: +$freedGB GB" -ForegroundColor Green
Write-Host 'Hoan tat! Ban co the dong cua so nay.' -ForegroundColor Gray
