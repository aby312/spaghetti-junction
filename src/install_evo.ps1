# Puts the converted track into EVO through ACECM and checks it: powershell -File src/install_evo.ps1 [-From <folder holding the track folder>]
# The owner's yes first; EVO closed, no other install running. Installing again replaces the older one.
param([string]$From = 'C:\Data\spaghetti-nz\built', [string]$Id = 'spaghetti_nz')
if (Get-Process AssettoCorsaEVO,acs,ACECM -ErrorAction SilentlyContinue) { 'a game or the installer is running: nothing done'; exit 1 }
if (-not (Test-Path "$From\$Id\ui\track_decl.json")) { "$Id is not complete in ${From}: nothing done"; exit 1 }
$py = 'C:\py\shared\Scripts\python.exe'; $chk = Join-Path $PSScriptRoot 'install_check.py'; & $py $chk before $Id; if ($LASTEXITCODE) { exit 1 }
$a = 'D:\Data\scenic-drive-nz\acecm'; $env:ACECM_ROOT = "$a\root"; $env:ACECM_INSTALL_DIR = $a; $env:ACECM_SHORTCUT_DIR = "$a\shortcuts"; $u = 'http://127.0.0.1:8092'; $bad = 0
$p = Start-Process "$a\ACECM.exe" -WorkingDirectory $a -PassThru -WindowStyle Hidden
foreach ($i in 1..40) { Start-Sleep 1; try { $null = Invoke-RestMethod "$u/api/version" -TimeoutSec 2; break } catch {} }
$ops = @(if (Test-Path "$env:USERPROFILE\Saved Games\ACE\mods\content\tracks\$Id") { 'track_uninstall' }) + 'track_install'
foreach ($op in $ops) { $b = @{ id = $Id }; if ($op -eq 'track_install') { $b.dir = "$From\$Id" }
    try { $o = Invoke-RestMethod "$u/api/convert/$op" -Method Post -ContentType 'application/json' -Body ($b | ConvertTo-Json) -TimeoutSec 1800; "$Id $op ok=$($o.ok)"; if (-not $o.ok) { $bad = 1; break } } catch { "$Id $op FAILED: $_ $($_.ErrorDetails.Message)"; $bad = 1; break } }
Stop-Process -Id $p.Id -Force -Confirm:$false; Start-Sleep 1
& $py $chk after $From $Id; if ($LASTEXITCODE) { $bad = 1 }; exit $bad
