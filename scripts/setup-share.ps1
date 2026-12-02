<#
.SYNOPSIS
  Create the "dropit" backup folder and share it on your network (SMB), for the Windows K13 install.

.DESCRIPTION
  Shares DROPIT_DIR from .env (default C:\dropit) as \\<this PC>\dropit. Only -User may connect (full access),
  and Windows Firewall allows SMB (TCP 445) only from your LAN. Asks for admin rights (UAC) once.
  Sign in from other machines with your Windows account (or a Microsoft account's email + password).

.PARAMETER Path    Folder to share (default: DROPIT_DIR from .env, else C:\dropit).
.PARAMETER User    The account allowed to connect (default: you).
.PARAMETER Subnet  Network allowed to connect, e.g. 192.168.4.0/24 (default: auto-detected LAN).
.PARAMETER Remove  Remove the share and its firewall rule (the folder and its files are kept).
#>
[CmdletBinding()]
param([string]$Path = '', [string]$User = '', [string]$Subnet = '', [switch]$Remove)
. "$PSScriptRoot\_lib.ps1"

if (-not $Path) { $Path = Get-EnvValue 'DROPIT_DIR' 'C:\dropit' }
if (-not $User) { $User = [Security.Principal.WindowsIdentity]::GetCurrent().Name }
if ($Path.StartsWith('\\')) { Stop-WithError "DROPIT_DIR is a network path ($Path): it is already shared by that machine. Use -Path for a local folder." }

if (-not (Test-IsAdmin)) {
    Write-Log 'Asking for admin rights to create the share...'
    $a = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$PSCommandPath`"", '-Path', "`"$Path`"", '-User', "`"$User`"")
    if ($Subnet) { $a += @('-Subnet', $Subnet) }
    if ($Remove) { $a += '-Remove' }
    $p = Start-Process powershell.exe -Verb RunAs -Wait -PassThru -ArgumentList $a
    exit $p.ExitCode
}

$RuleName = 'K13 dropit share (SMB from LAN)'
if ($Remove) {
    Remove-SmbShare -Name 'dropit' -Force -ErrorAction SilentlyContinue
    Remove-NetFirewallRule -DisplayName $RuleName -ErrorAction SilentlyContinue
    Write-Ok "Share removed. The folder $Path and its files were not touched."
    exit 0
}

if (-not $Subnet) {
    $cfg = Get-NetIPConfiguration | Where-Object { $_.IPv4DefaultGateway -and $_.NetAdapter.Status -eq 'Up' } | Select-Object -First 1
    if ($cfg) {
        $ip = $cfg.IPv4Address | Select-Object -First 1
        $bits = [int]$ip.PrefixLength
        $addr = [Net.IPAddress]::Parse($ip.IPAddress).GetAddressBytes(); [Array]::Reverse($addr)
        $mask = if ($bits -eq 0) { 0 } else { [uint32]([math]::Pow(2, 32) - [math]::Pow(2, 32 - $bits)) }
        $net = [BitConverter]::ToUInt32($addr, 0) -band $mask
        $nb = [BitConverter]::GetBytes([uint32]$net); [Array]::Reverse($nb)
        $Subnet = "$([Net.IPAddress]::new($nb))/$bits"
    }
}
if ($Subnet -notmatch '^\d+\.\d+\.\d+\.\d+/\d+$') { Stop-WithError 'Could not detect your network. Pass it yourself, for example: -Subnet 192.168.4.0/24' }
Write-Log "Sharing $Path with '$User' on network $Subnet"

# Folder: only you, SYSTEM and Administrators (the Windows version of chmod 770)
New-Item -ItemType Directory -Force -Path $Path | Out-Null
& icacls.exe $Path /inheritance:r /grant:r "$($User):(OI)(CI)F" 'SYSTEM:(OI)(CI)F' '*S-1-5-32-544:(OI)(CI)F' | Out-Null

# Share (SMB2+ only is the Windows default; SMB1 stays off)
if (Get-SmbShare -Name 'dropit' -ErrorAction SilentlyContinue) { Remove-SmbShare -Name 'dropit' -Force }
New-SmbShare -Name 'dropit' -Path $Path -FullAccess $User -FolderEnumerationMode AccessBased -Description 'K13 backups' | Out-Null

# Firewall: SMB from the LAN only
Remove-NetFirewallRule -DisplayName $RuleName -ErrorAction SilentlyContinue
New-NetFirewallRule -DisplayName $RuleName -Direction Inbound -Protocol TCP -LocalPort 445 -RemoteAddress $Subnet `
    -Profile Private, Domain -Action Allow | Out-Null
$net = Get-NetConnectionProfile | Where-Object { $_.IPv4Connectivity -ne 'Disconnected' } | Select-Object -First 1
if ($net -and $net.NetworkCategory -eq 'Public') {
    Write-Warn "Your network '$($net.Name)' is set to Public, so the share is blocked. Settings > Network > Properties > Private network."
}
$lan = (Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.PrefixOrigin -in 'Dhcp', 'Manual' } | Select-Object -First 1).IPAddress
Write-Ok "Share ready: \\$env:COMPUTERNAME\dropit  (or \\$lan\dropit; smb://$lan/dropit on a Mac)"
Write-Host "    Sign in as '$User'. Backups land in $Path (DROPIT_DIR in .env)."
