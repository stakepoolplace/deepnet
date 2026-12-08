param($List,$OutDir,$Par=4)
Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine="powershell -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File C:\gw01run\q15.ps1 -List $List -OutDir $OutDir -Par $Par"} | Select-Object ProcessId,ReturnValue
