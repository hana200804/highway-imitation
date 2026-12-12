param(
    [Parameter(Mandatory)][string]$Video,
    [Parameter(Mandatory)][string]$Out
)

$ErrorActionPreference = 'Stop'
$videoPath = (Resolve-Path -LiteralPath $Video).Path
$captions = [IO.Path]::ChangeExtension($videoPath, '.en.srt')
$outPath = [IO.Path]::GetFullPath($Out)
if (Test-Path -LiteralPath $outPath) {
    throw "Choose a new output path: $outPath"
}

Add-Type -AssemblyName System.Speech
$voice = [System.Speech.Synthesis.SpeechSynthesizer]::new()
$voice.SelectVoice('Microsoft Zira Desktop')
$workName = 'narration-' + [guid]::NewGuid().ToString('N')
$work = New-Item -ItemType Directory -Path (Split-Path -Parent $outPath) -Name $workName
$inputs = @()
$filters = @()
$mix = @()
$pattern = '(?m)^(?<start>\d{2}:\d{2}:\d{2}),000 --> (?<end>\d{2}:\d{2}:\d{2}),000\r?\n(?<text>[^\r\n]+)'
$cues = [regex]::Matches([IO.File]::ReadAllText($captions), $pattern)
if ($cues.Count -eq 0) {
    throw "Caption file has no narration cues: $captions"
}

try {
    for ($index = 0; $index -lt $cues.Count; $index++) {
        $cue = $cues[$index]
        $start = [TimeSpan]::Parse($cue.Groups['start'].Value).TotalSeconds
        $end = [TimeSpan]::Parse($cue.Groups['end'].Value).TotalSeconds
        $wave = Join-Path $work.FullName "cue-$index.wav"
        $voice.Rate = 1
        do {
            $voice.SetOutputToWaveFile($wave)
            $voice.Speak($cue.Groups['text'].Value)
            $voice.SetOutputToNull()
            $seconds = & ffprobe -v error -show_entries format=duration -of default=nw=1:nk=1 $wave
            if ($LASTEXITCODE -ne 0) { throw "Unable to measure $wave" }
            $duration = [double]::Parse($seconds, [Globalization.CultureInfo]::InvariantCulture)
            if ($duration -le ($end - $start - 0.15)) { break }
            $voice.Rate += 1
            if ($voice.Rate -gt 5) { throw "Narration is too long for cue $($index + 1)" }
        } while ($true)
        $inputs += '-i', $wave
        $track = $index + 1
        $offset = [int]($start * 1000 + 100)
        $filters += "[${track}:a]adelay=${offset}:all=1[voice$track]"
        $mix += "[voice$track]"
    }

    $filters += (($mix -join '') + "amix=inputs=$($cues.Count):normalize=0,apad[audio]")
    $encode = @('-filter_complex', ($filters -join ';'), '-map', '0:v:0', '-map', '[audio]',
                '-c:v', 'copy', '-c:a', 'aac', '-ar', '48000', '-b:a', '128k',
                '-shortest', '-movflags', '+faststart', $outPath)
    & ffmpeg -hide_banner -loglevel error -n -i $videoPath @inputs @encode
    if ($LASTEXITCODE -ne 0) { throw 'FFmpeg could not mux the narration' }
    Copy-Item -LiteralPath $captions -Destination ([IO.Path]::ChangeExtension($outPath, '.en.srt'))
}
finally {
    $voice.Dispose()
}
