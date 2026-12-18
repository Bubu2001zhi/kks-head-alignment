param(
    [string]$MateEngineDataDir = (Join-Path (Split-Path $PSScriptRoot -Parent) 'MateEngine\MateEngineX_Data'),
    [string]$MonoCecilPath = '',
    [switch]$SkipBuild
)

$ErrorActionPreference = 'Stop'

if (-not (Test-Path $MateEngineDataDir)) {
    throw "MateEngineX_Data directory not found: $MateEngineDataDir. Pass -MateEngineDataDir <path\to\MateEngineX_Data>."
}

$managedDir = Join-Path $MateEngineDataDir 'Managed'
$csproj     = Join-Path $PSScriptRoot 'HaGemiMateBridge.csproj'
$prebuilt   = Join-Path $PSScriptRoot 'prebuilt\HaGemiMateBridge.dll'
$builtDll   = Join-Path $PSScriptRoot 'bin\Release\net472\HaGemiMateBridge.dll'

if (-not $SkipBuild) {
    dotnet build $csproj -c Release "/p:MateManagedDir=$managedDir"
    if ($LASTEXITCODE -ne 0) { throw "dotnet build failed ($LASTEXITCODE)" }
    $srcDll = $builtDll
} elseif (Test-Path $prebuilt) {
    $srcDll = $prebuilt
} else {
    throw "Prebuilt DLL not found at $prebuilt; omit -SkipBuild to compile from source."
}

Get-Process -Name 'MateEngineX','Ha-Gemi','Ha-Gemi-Dynamic' -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Milliseconds 300

foreach ($rel in @('ScriptingAssemblies.json', 'RuntimeInitializeOnLoads.json', 'Managed\Assembly-CSharp.dll')) {
    $orig = Join-Path $MateEngineDataDir $rel
    $bak  = "$orig.bak_orig"
    if ((Test-Path $orig) -and (-not (Test-Path $bak))) {
        Copy-Item $orig $bak -Force
    }
}

$dstDll = Join-Path $managedDir 'HaGemiMateBridge.dll'
Copy-Item $srcDll $dstDll -Force

$saOrig = Join-Path $MateEngineDataDir 'ScriptingAssemblies.json.bak_orig'
$saDst  = Join-Path $MateEngineDataDir 'ScriptingAssemblies.json'
$saObj  = Get-Content $saOrig -Raw -Encoding UTF8 | ConvertFrom-Json
$names  = [System.Collections.Generic.List[string]]::new([string[]]$saObj.names)
$types  = [System.Collections.Generic.List[int]]::new([int[]]$saObj.types)
if (-not $names.Contains('HaGemiMateBridge.dll')) { $names.Add('HaGemiMateBridge.dll'); $types.Add(16) }
$saOut = [ordered]@{ names = $names.ToArray(); types = $types.ToArray() } | ConvertTo-Json -Compress
[System.IO.File]::WriteAllText($saDst, $saOut, [System.Text.UTF8Encoding]::new($false))

$riOrig = Join-Path $MateEngineDataDir 'RuntimeInitializeOnLoads.json.bak_orig'
$riDst  = Join-Path $MateEngineDataDir 'RuntimeInitializeOnLoads.json'
$riObj  = Get-Content $riOrig -Raw -Encoding UTF8 | ConvertFrom-Json
$rootList = [System.Collections.Generic.List[object]]::new()
foreach ($item in $riObj.root) { if ($item.assemblyName -ne 'HaGemiMateBridge') { $rootList.Add($item) } }
$rootList.Add([ordered]@{ assemblyName='HaGemiMateBridge'; nameSpace='HaGemiBridge'; className='BridgeBootstrap'; methodName='InitBeforeSplashScreen'; loadTypes=3; isUnityClass=$false })
$rootList.Add([ordered]@{ assemblyName='HaGemiMateBridge'; nameSpace='HaGemiBridge'; className='BridgeBootstrap'; methodName='InitAfterSceneLoad'; loadTypes=0; isUnityClass=$false })
$riOut = [ordered]@{ root = $rootList.ToArray() } | ConvertTo-Json -Depth 5 -Compress
[System.IO.File]::WriteAllText($riDst, $riOut, [System.Text.UTF8Encoding]::new($false))

if (-not $MonoCecilPath -or -not (Test-Path $MonoCecilPath)) {
    $candidates = @(
        (Join-Path $PSScriptRoot 'Mono.Cecil.dll'),
        (Join-Path $managedDir 'Mono.Cecil.dll')
    )
    $MonoCecilPath = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
}
if (-not $MonoCecilPath) {
    throw "Mono.Cecil.dll not found. Pass -MonoCecilPath <path\to\Mono.Cecil.dll> (e.g. from Unity Editor or NuGet)."
}

Add-Type -Path $MonoCecilPath
$resolver = New-Object Mono.Cecil.DefaultAssemblyResolver
$resolver.AddSearchDirectory($managedDir)
$rp = New-Object Mono.Cecil.ReaderParameters
$rp.AssemblyResolver = $resolver
$asm = [Mono.Cecil.AssemblyDefinition]::ReadAssembly((Join-Path $managedDir 'Assembly-CSharp.dll.bak_orig'), $rp)
$bridgeAsm = [Mono.Cecil.AssemblyDefinition]::ReadAssembly($dstDll, $rp)
$mod = $asm.MainModule
$bt = $bridgeAsm.MainModule.Types | Where-Object { $_.FullName -eq 'HaGemiBridge.BridgeBootstrap' }
$mOnEarly  = $mod.ImportReference(($bt.Methods | Where-Object { $_.Name -eq 'OnEarlySceneAwake' } | Select-Object -First 1))
$mCbStart  = $mod.ImportReference(($bt.Methods | Where-Object { $_.Name -eq 'TryHandleChatBotStart' } | Select-Object -First 1))
$mCbSubmit = $mod.ImportReference(($bt.Methods | Where-Object { $_.Name -eq 'TryHandleChatBotSubmit' } | Select-Object -First 1))

function Inject-Guard($tn, $mn, $ref, [int]$argc) {
    $m = ($mod.Types | Where-Object { $_.FullName -eq $tn }).Methods | Where-Object { $_.Name -eq $mn } | Select-Object -First 1
    $il = $m.Body.GetILProcessor(); $first = $m.Body.Instructions[0]
    if ($argc -ge 1) { $il.InsertBefore($first, $il.Create([Mono.Cecil.Cil.OpCodes]::Ldarg_0)) }
    if ($argc -ge 2) { $il.InsertBefore($first, $il.Create([Mono.Cecil.Cil.OpCodes]::Ldarg_1)) }
    $il.InsertBefore($first, $il.Create([Mono.Cecil.Cil.OpCodes]::Call, $ref))
    $il.InsertBefore($first, $il.Create([Mono.Cecil.Cil.OpCodes]::Brfalse, $first))
    $il.InsertBefore($first, $il.Create([Mono.Cecil.Cil.OpCodes]::Ret))
}

Inject-Guard 'SystemTray' 'Awake' $mOnEarly 0
Inject-Guard 'Utils.TrayIcon' 'Init' $mOnEarly 0
Inject-Guard 'LLMUnitySamples.ChatBot' 'Start' $mCbStart 1
Inject-Guard 'LLMUnitySamples.ChatBot' 'onInputFieldSubmit' $mCbSubmit 2

$tmp = Join-Path $managedDir 'Assembly-CSharp.dll.tmp_patch'
$asm.Write($tmp); $asm.Dispose(); $bridgeAsm.Dispose()
Move-Item $tmp (Join-Path $managedDir 'Assembly-CSharp.dll') -Force
Write-Output 'Deploy & Patch OK!'
