param($List,$OutDir,$Par=4)
$base='C:\gw01run'; Set-Location $base
$java='C:\Program Files\Eclipse Adoptium\jdk-21.0.11.10-hotspot\bin\java.exe'
$cp=Join-Path $base 'tmp\icl-rel76r'
New-Item -ItemType Directory -Force $OutDir | Out-Null
$run=@()
foreach($l in (Get-Content $List)){
  if(-not $l.Trim()){continue}
  while(($run | ? { -not $_.HasExited }).Count -ge $Par){ Start-Sleep 20 }
  $t=$l.Trim().Split(' ')
  $a=@('-Xmx1g','-Dhcmt.cost=true','-Dhcmt.repdiag=true','-cp',"`"$cp`"",'fr.rcrn.icl.HcmtRun') + $t[1..($t.Length-1)]
  $p=Start-Process -FilePath $java -ArgumentList $a -RedirectStandardOutput "$OutDir\$($t[0]).log" -RedirectStandardError "$OutDir\$($t[0]).err" -PassThru -WindowStyle Hidden
  try { $p.PriorityClass='BelowNormal' } catch {}; $run+=$p
}
$run | % { $_.WaitForExit() }
'done' | Out-File "$OutDir\DONE.txt"
