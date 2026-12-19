<#
.SYNOPSIS
  Install the latest Microsoft Visual C++ 2015-2022 x64 runtime (needs 14.40+ for llama.cpp and PyTorch).
  Windows asks for admin rights once. Then restart the AI server: scripts\k13ctl restart openvino
#>
. "$PSScriptRoot\_lib.ps1"
Update-VCRuntime -Force
