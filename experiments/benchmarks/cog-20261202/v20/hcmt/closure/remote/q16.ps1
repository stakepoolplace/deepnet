param($List,$OutDir,$Par=4,$Cls='icl-rel79r',$Main='fr.rcrn.icl.HcmtRun')
$base='C:\gw01run'; Set-Location $base
$java='C:\Program Files\Eclipse Adoptium\jdk-21.0.11.10-hotspot\bin\java.exe'
$cp=Join-Path $base "tmp\$Cls"
New-Item -ItemType Directory -Force $OutDir | Out-Null
$run=@()
foreach($l in (Get-Content $List)){
  if(-not $l.Trim()){continue}
  while(($run | ? { -not $_.HasExited }).Count -ge $Par){ Start-Sleep 20 }
  $t=$l.Trim().Split(' ')
  $props=@(); if($t[1] -ne '-'){ $props=$t[1].Split(',') }
  $a=@('-Xmx1g') + $props + @('-cp',"`"$cp`"",$Main) + $t[2..($t.Length-1)]
  $p=Start-Process -FilePath $java -ArgumentList $a -RedirectStandardOutput "$OutDir\$($t[0]).log" -RedirectStandardError "$OutDir\$($t[0]).err" -PassThru -WindowStyle Hidden
  try { $p.PriorityClass='BelowNormal' } catch {}; $run+=$p
}
$run | % { $_.WaitForExit() }
'done' | Out-File "$OutDir\DONE.txt"
