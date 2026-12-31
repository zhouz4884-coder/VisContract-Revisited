# Offline OCR on a single image, received and returned only through anonymous pipes.
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null=[Windows.Storage.Streams.InMemoryRandomAccessStream,Windows.Storage.Streams,ContentType=WindowsRuntime]
$null=[Windows.Storage.Streams.DataWriter,Windows.Storage.Streams,ContentType=WindowsRuntime]
$null=[Windows.Graphics.Imaging.BitmapDecoder,Windows.Graphics.Imaging,ContentType=WindowsRuntime]
$null=[Windows.Graphics.Imaging.SoftwareBitmap,Windows.Graphics.Imaging,ContentType=WindowsRuntime]
$null=[Windows.Media.Ocr.OcrEngine,Windows.Foundation,ContentType=WindowsRuntime]
$null=[Windows.Media.Ocr.OcrResult,Windows.Foundation,ContentType=WindowsRuntime]
$generic=([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {$_.Name -eq "AsTask" -and $_.IsGenericMethod -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'})[0]
function Receive-Operation($op,$t) {
    return $generic.MakeGenericMethod($t).Invoke($null,@($op)).GetAwaiter().GetResult()
}
$lang=[Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages | Sort-Object -Property @{Expression={-not $_.LanguageTag.StartsWith("en")}} | Select-Object -First 1
$ocr=[Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang)
if ($null -eq $ocr){throw 'no local OCR'}
while ($s=[Console]::ReadLine()) {
    $stream=[Windows.Storage.Streams.InMemoryRandomAccessStream]::new()
    $writer=[Windows.Storage.Streams.DataWriter]::new($stream)
    $writer.WriteBytes([Convert]::FromBase64String($s))
    $null=Receive-Operation ($writer.StoreAsync()) ([UInt32])
    $null=$writer.DetachStream()
    $writer.Dispose()
    $stream.Seek(0)
    $im=Receive-Operation ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $bm=Receive-Operation ($im.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
    $page=Receive-Operation ($ocr.RecognizeAsync($bm)) ([Windows.Media.Ocr.OcrResult])
    $rows=[System.Collections.ArrayList]::new()
    foreach($line in $page.Lines) {
        foreach($word in $line.Words){
            $r=$word.BoundingRect
            $null=$rows.Add(@($word.Text,[int]$r.X,[int]$r.Y,[int]$r.Width,[int]$r.Height))
        }
    }
    $res=ConvertTo-Json -InputObject @{words=$rows; engine=$lang.LanguageTag} -Compress -Depth 4
    [Console]::WriteLine([Convert]::ToBase64String([System.Text.Encoding]::UTF8.GetBytes($res)))
    $bm.Dispose()
    $stream.Dispose()
}
