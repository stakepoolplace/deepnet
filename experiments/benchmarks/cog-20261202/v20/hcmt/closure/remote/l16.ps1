param($List,$OutDir,$Par=4,$Cls="icl-rel79r",$Main="fr.rcrn.icl.HcmtRun")
Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine="powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File C:\gw01run\q16.ps1 -List $List -OutDir $OutDir -Par $Par -Cls $Cls -Main $Main"} | Select-Object ProcessId,ReturnValue
