<#
.SYNOPSIS
    Configures least-privilege Windows Defender Firewall inbound UDP rules for Harmony Sovereign.

.DESCRIPTION
    Creates or updates an idempotent inbound UDP firewall rule scoped to harmony.exe,
    ports 7777-7785 (QUIC mesh + LAN discovery), LocalSubnet remote addresses, and
    Private/Domain network profiles (never opening 0.0.0.0/0 on Public hotspots).

.PARAMETER ProgramPath
    Path to harmony.exe. Defaults to .\harmony.exe alongside this script.

.PARAMETER PortRange
    UDP port or range to allow inbound (default: "7777-7785").

.PARAMETER RuleName
    Display name of the Windows Firewall rule.

.PARAMETER IncludePublicLocalSubnet
    Also apply the LocalSubnet-scoped rule to the Public network profile.

.EXAMPLE
    .\configure-windows-firewall.ps1 -WhatIf
    .\configure-windows-firewall.ps1 -ProgramPath C:\harmony\harmony.exe
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [string]$ProgramPath = (Join-Path $PSScriptRoot "harmony.exe"),
    [string]$PortRange = "7777-7785",
    [string]$RuleName = "Harmony Sovereign QUIC Mesh (UDP)",
    [switch]$IncludePublicLocalSubnet
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if ($PortRange -notmatch '^\d{1,5}(-\d{1,5})?$') {
    throw "Invalid -PortRange '$PortRange'. Expected a port (e.g. '7777') or range (e.g. '7777-7785')."
}

$resolvedProgram = if (Test-Path -LiteralPath $ProgramPath) {
    (Resolve-Path -LiteralPath $ProgramPath).Path
} elseif ($WhatIfPreference) {
    $ProgramPath
} else {
    throw "harmony.exe not found at '$ProgramPath'. Pass -ProgramPath <path-to-harmony.exe>."
}

$profiles = @("Private", "Domain")
if ($IncludePublicLocalSubnet) {
    $profiles += "Public"
}

$existing = Get-NetFirewallRule -DisplayName $RuleName -ErrorAction SilentlyContinue
if ($existing) {
    if ($PSCmdlet.ShouldProcess($RuleName, "Remove existing Windows Firewall rule before recreating")) {
        $existing | Remove-NetFirewallRule
    }
}

$description = "Allow inbound Harmony Sovereign QUIC/UDP traffic on LocalSubnet for $resolvedProgram."
if ($PSCmdlet.ShouldProcess("$resolvedProgram (UDP $PortRange, RemoteAddress=LocalSubnet, Profile=$($profiles -join ','))", "New-NetFirewallRule '$RuleName'")) {
    New-NetFirewallRule `
        -DisplayName $RuleName `
        -Description $description `
        -Direction Inbound `
        -Action Allow `
        -Enabled True `
        -Protocol UDP `
        -LocalPort $PortRange `
        -Program $resolvedProgram `
        -RemoteAddress LocalSubnet `
        -Profile $profiles | Out-Null

    Write-Host "Configured Windows Firewall rule '$RuleName' for $resolvedProgram (UDP $PortRange, LocalSubnet, Profiles: $($profiles -join ', '))."
}
