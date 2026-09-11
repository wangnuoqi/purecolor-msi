param(
    [string]$InitialSourceDir = 'D:\png',
    [double]$PreviewGamma = (1.0 / 2.2)
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
[System.Windows.Forms.Application]::EnableVisualStyles()

$supportedExtensions = @('.png')
$script:sourceDir = $null
$script:statePath = $null
$script:images = @()
$script:index = 0
$script:currentImage = $null
$script:recordsBySource = @{}
$script:categoryPaths = @{}

function Show-SourceSelectionDialog {
    $dialog = New-Object System.Windows.Forms.Form
    $dialog.Text = 'Select Image Folder'
    $dialog.Width = 760
    $dialog.Height = 180
    $dialog.StartPosition = 'CenterScreen'
    $dialog.FormBorderStyle = 'FixedDialog'
    $dialog.MaximizeBox = $false
    $dialog.MinimizeBox = $false

    $pathLabel = New-Object System.Windows.Forms.Label
    $pathLabel.Left = 16
    $pathLabel.Top = 20
    $pathLabel.Width = 120
    $pathLabel.Height = 24
    $pathLabel.Text = 'Folder path:'

    $pathTextBox = New-Object System.Windows.Forms.TextBox
    $pathTextBox.Left = 16
    $pathTextBox.Top = 48
    $pathTextBox.Width = 610
    $pathTextBox.Text = $InitialSourceDir

    $browseButton = New-Object System.Windows.Forms.Button
    $browseButton.Left = 636
    $browseButton.Top = 46
    $browseButton.Width = 90
    $browseButton.Height = 28
    $browseButton.Text = 'Browse'

    $infoLabel = New-Object System.Windows.Forms.Label
    $infoLabel.Left = 16
    $infoLabel.Top = 82
    $infoLabel.Width = 710
    $infoLabel.Height = 24
    $infoLabel.Text = 'Viewer shows normalized PNG preview with gamma. Keys: 1/2/3 classify, 4 previous, 5 next.'

    $startButton = New-Object System.Windows.Forms.Button
    $startButton.Left = 540
    $startButton.Top = 110
    $startButton.Width = 90
    $startButton.Height = 30
    $startButton.Text = 'Start'

    $cancelButton = New-Object System.Windows.Forms.Button
    $cancelButton.Left = 636
    $cancelButton.Top = 110
    $cancelButton.Width = 90
    $cancelButton.Height = 30
    $cancelButton.Text = 'Cancel'

    $folderBrowser = New-Object System.Windows.Forms.FolderBrowserDialog
    $folderBrowser.ShowNewFolderButton = $false
    if (Test-Path -LiteralPath $InitialSourceDir -PathType Container) {
        $folderBrowser.SelectedPath = $InitialSourceDir
    }

    $browseButton.Add_Click({
        if ($folderBrowser.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
            $pathTextBox.Text = $folderBrowser.SelectedPath
        }
    })

    $startAction = {
        $selectedPath = $pathTextBox.Text.Trim()
        if ([string]::IsNullOrWhiteSpace($selectedPath)) {
            [System.Windows.Forms.MessageBox]::Show(
                'Please enter a folder path.',
                'Select Image Folder',
                [System.Windows.Forms.MessageBoxButtons]::OK,
                [System.Windows.Forms.MessageBoxIcon]::Warning
            ) | Out-Null
            return
        }

        if (-not (Test-Path -LiteralPath $selectedPath -PathType Container)) {
            [System.Windows.Forms.MessageBox]::Show(
                "Folder not found:`r`n$selectedPath",
                'Select Image Folder',
                [System.Windows.Forms.MessageBoxButtons]::OK,
                [System.Windows.Forms.MessageBoxIcon]::Warning
            ) | Out-Null
            return
        }

        $dialog.Tag = $selectedPath
        $dialog.DialogResult = [System.Windows.Forms.DialogResult]::OK
        $dialog.Close()
    }

    $startButton.Add_Click($startAction)
    $cancelButton.Add_Click({
        $dialog.DialogResult = [System.Windows.Forms.DialogResult]::Cancel
        $dialog.Close()
    })
    $pathTextBox.Add_KeyDown({
        param($sender, $eventArgs)
        if ($eventArgs.KeyCode -eq [System.Windows.Forms.Keys]::Enter) {
            & $startAction
            $eventArgs.Handled = $true
            $eventArgs.SuppressKeyPress = $true
        }
    })

    $dialog.Controls.Add($pathLabel)
    $dialog.Controls.Add($pathTextBox)
    $dialog.Controls.Add($browseButton)
    $dialog.Controls.Add($infoLabel)
    $dialog.Controls.Add($startButton)
    $dialog.Controls.Add($cancelButton)
    $dialog.AcceptButton = $startButton
    $dialog.CancelButton = $cancelButton

    $result = $dialog.ShowDialog()
    if ($result -ne [System.Windows.Forms.DialogResult]::OK) {
        return $null
    }

    return [string]$dialog.Tag
}

function Get-UniqueDestinationPath {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Folder,

        [Parameter(Mandatory = $true)]
        [string]$FileName
    )

    $baseName = [System.IO.Path]::GetFileNameWithoutExtension($FileName)
    $extension = [System.IO.Path]::GetExtension($FileName)
    $candidate = Join-Path -Path $Folder -ChildPath $FileName

    if (-not (Test-Path -LiteralPath $candidate)) {
        return $candidate
    }

    $suffix = 1
    while ($true) {
        $candidate = Join-Path -Path $Folder -ChildPath ("{0}_{1}{2}" -f $baseName, $suffix, $extension)
        if (-not (Test-Path -LiteralPath $candidate)) {
            return $candidate
        }
        $suffix++
    }
}

function Get-ImageCopy {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Path
    )

    $bytes = [System.IO.File]::ReadAllBytes($Path)
    $stream = New-Object System.IO.MemoryStream(, $bytes)

    try {
        $image = [System.Drawing.Image]::FromStream($stream, $false, $false)
        try {
            return [System.Drawing.Bitmap]::new($image)
        }
        finally {
            $image.Dispose()
        }
    }
    finally {
        $stream.Dispose()
    }
}

function Convert-ToPreviewBitmap {
    param(
        [Parameter(Mandatory = $true)]
        [System.Drawing.Bitmap]$Bitmap,

        [Parameter(Mandatory = $true)]
        [double]$Gamma
    )

    $safeGamma = [Math]::Max($Gamma, 0.01)
    $width = $Bitmap.Width
    $height = $Bitmap.Height
    $preview = New-Object System.Drawing.Bitmap($width, $height, [System.Drawing.Imaging.PixelFormat]::Format24bppRgb)

    $minValue = 255
    $maxValue = 0

    for ($y = 0; $y -lt $height; $y++) {
        for ($x = 0; $x -lt $width; $x++) {
            $pixel = $Bitmap.GetPixel($x, $y)
            foreach ($value in @($pixel.R, $pixel.G, $pixel.B)) {
                if ($value -lt $minValue) {
                    $minValue = $value
                }
                if ($value -gt $maxValue) {
                    $maxValue = $value
                }
            }
        }
    }

    $range = $maxValue - $minValue
    if ($range -le 0) {
        $range = 1
    }

    for ($y = 0; $y -lt $height; $y++) {
        for ($x = 0; $x -lt $width; $x++) {
            $pixel = $Bitmap.GetPixel($x, $y)
            $r = [Math]::Pow(($pixel.R - $minValue) / $range, $safeGamma) * 255.0
            $g = [Math]::Pow(($pixel.G - $minValue) / $range, $safeGamma) * 255.0
            $b = [Math]::Pow(($pixel.B - $minValue) / $range, $safeGamma) * 255.0

            $preview.SetPixel(
                $x,
                $y,
                [System.Drawing.Color]::FromArgb(
                    [Math]::Min(255, [Math]::Max(0, [int][Math]::Round($r))),
                    [Math]::Min(255, [Math]::Max(0, [int][Math]::Round($g))),
                    [Math]::Min(255, [Math]::Max(0, [int][Math]::Round($b)))
                )
            )
        }
    }

    return $preview
}

function Initialize-Session {
    param(
        [Parameter(Mandatory = $true)]
        [string]$SourceDir
    )

    $script:sourceDir = $SourceDir
    $script:statePath = Join-Path -Path $SourceDir -ChildPath 'classification_state_gui_new.json'
    $script:categoryPaths = @{
        purecolor = Join-Path -Path $SourceDir -ChildPath 'purecolor_new'
        mixcolor = Join-Path -Path $SourceDir -ChildPath 'mixcolor_new'
        uncertain = Join-Path -Path $SourceDir -ChildPath 'uncertain_new'
    }

    foreach ($path in $script:categoryPaths.Values) {
        if (-not (Test-Path -LiteralPath $path)) {
            New-Item -ItemType Directory -Path $path | Out-Null
        }
    }

    $script:images = Get-ChildItem -LiteralPath $SourceDir -File |
        Where-Object { $supportedExtensions -contains $_.Extension.ToLowerInvariant() } |
        Sort-Object Name

    if ($script:images.Count -eq 0) {
        throw "No PNG images were found in $SourceDir"
    }

    $script:index = 0
    $script:recordsBySource = @{}
    Load-State

    if ($script:index -ge $script:images.Count) {
        $script:index = $script:images.Count - 1
    }
    if ($script:index -lt 0) {
        $script:index = 0
    }
}

function Save-State {
    if ([string]::IsNullOrWhiteSpace($script:statePath)) {
        return
    }

    $orderedRecords = foreach ($image in $script:images) {
        if ($script:recordsBySource.ContainsKey($image.FullName)) {
            $script:recordsBySource[$image.FullName]
        }
    }

    $state = [pscustomobject]@{
        Version = 1
        SourceDir = $script:sourceDir
        CurrentIndex = $script:index
        UpdatedAt = (Get-Date).ToString('s')
        Records = @($orderedRecords)
    }

    $state | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $script:statePath -Encoding UTF8
}

function Load-State {
    if (-not (Test-Path -LiteralPath $script:statePath -PathType Leaf)) {
        return
    }

    try {
        $rawState = Get-Content -LiteralPath $script:statePath -Raw
        if ([string]::IsNullOrWhiteSpace($rawState)) {
            return
        }

        $state = $rawState | ConvertFrom-Json
        foreach ($record in @($state.Records)) {
            if ([string]::IsNullOrWhiteSpace($record.SourcePath)) {
                continue
            }

            $script:recordsBySource[[string]$record.SourcePath] = [pscustomobject]@{
                SourcePath = [string]$record.SourcePath
                SourceName = [string]$record.SourceName
                Category = [string]$record.Category
                ClassifiedPath = [string]$record.ClassifiedPath
            }
        }

        if ($null -ne $state.CurrentIndex) {
            $script:index = [int]$state.CurrentIndex
        }
    }
    catch {
        [System.Windows.Forms.MessageBox]::Show(
            "Failed to load saved progress:`r`n$($script:statePath)`r`n`r`n$($_.Exception.Message)`r`n`r`nThe script will continue from the first image.",
            'Image Classifier',
            [System.Windows.Forms.MessageBoxButtons]::OK,
            [System.Windows.Forms.MessageBoxIcon]::Warning
        ) | Out-Null

        $script:index = 0
        $script:recordsBySource = @{}
    }
}

function Get-DisplayImage {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Path
    )

    $sourceBitmap = Get-ImageCopy -Path $Path
    try {
        return Convert-ToPreviewBitmap -Bitmap $sourceBitmap -Gamma $PreviewGamma
    }
    finally {
        $sourceBitmap.Dispose()
    }
}

function Release-CurrentImage {
    if ($script:currentImage -ne $null) {
        $pictureBox.Image = $null
        $script:currentImage.Dispose()
        $script:currentImage = $null
    }
}

function Get-ProgressText {
    return "Classified $($script:recordsBySource.Count) / $($script:images.Count)"
}

function Refresh-CurrentImage {
    if (($script:index -lt 0) -or ($script:index -ge $script:images.Count)) {
        return
    }

    $currentFile = $script:images[$script:index]

    try {
        Release-CurrentImage
        $script:currentImage = Get-DisplayImage -Path $currentFile.FullName
        $pictureBox.Image = $script:currentImage

        $modeText = ' | Unclassified'
        if ($script:recordsBySource.ContainsKey($currentFile.FullName)) {
            $record = $script:recordsBySource[$currentFile.FullName]
            $modeText = " | Classified: $($record.Category)"
        }

        $statusLabel.Text = "[$($script:index + 1)/$($script:images.Count)] $($currentFile.Name)$modeText"
        $hintLabel.Text = "$(Get-ProgressText) | Folder: $($script:sourceDir) | Display: PNG after norm + gamma ($PreviewGamma) | 1/2/3 classify 4 previous 5 next Esc exit"
        $form.Text = "Image Classifier - $($currentFile.Name)"
    }
    catch {
        [System.Windows.Forms.MessageBox]::Show(
            "Failed to open image:`r`n$($currentFile.FullName)`r`n`r`n$($_.Exception.Message)",
            'Image Classifier',
            [System.Windows.Forms.MessageBoxButtons]::OK,
            [System.Windows.Forms.MessageBoxIcon]::Warning
        ) | Out-Null
    }
}

function Set-ClassificationRecord {
    param(
        [Parameter(Mandatory = $true)]
        [System.IO.FileInfo]$CurrentFile,

        [Parameter(Mandatory = $true)]
        [ValidateSet('purecolor', 'mixcolor', 'uncertain')]
        [string]$Category
    )

    $sourcePath = $CurrentFile.FullName
    $destinationFolder = $script:categoryPaths[$Category]

    if ($script:recordsBySource.ContainsKey($sourcePath)) {
        $record = $script:recordsBySource[$sourcePath]

        if (($record.ClassifiedPath -ne $null) -and (Test-Path -LiteralPath $record.ClassifiedPath -PathType Leaf)) {
            if ([System.IO.Path]::GetDirectoryName($record.ClassifiedPath) -ieq $destinationFolder) {
                $record.Category = $Category
                return
            }

            $newPath = Get-UniqueDestinationPath -Folder $destinationFolder -FileName ([System.IO.Path]::GetFileName($record.ClassifiedPath))
            Move-Item -LiteralPath $record.ClassifiedPath -Destination $newPath
            $record.ClassifiedPath = $newPath
            $record.Category = $Category
            return
        }

        $newPath = Get-UniqueDestinationPath -Folder $destinationFolder -FileName $CurrentFile.Name
        Copy-Item -LiteralPath $CurrentFile.FullName -Destination $newPath
        $record.ClassifiedPath = $newPath
        $record.Category = $Category
        return
    }

    $newPath = Get-UniqueDestinationPath -Folder $destinationFolder -FileName $CurrentFile.Name
    Copy-Item -LiteralPath $CurrentFile.FullName -Destination $newPath

    $script:recordsBySource[$sourcePath] = [pscustomobject]@{
        SourcePath = $CurrentFile.FullName
        SourceName = $CurrentFile.Name
        Category = $Category
        ClassifiedPath = $newPath
    }
}

function Classify-CurrentImage {
    param(
        [Parameter(Mandatory = $true)]
        [ValidateSet('purecolor', 'mixcolor', 'uncertain')]
        [string]$Category
    )

    if (($script:index -lt 0) -or ($script:index -ge $script:images.Count)) {
        return
    }

    $currentFile = $script:images[$script:index]

    try {
        Set-ClassificationRecord -CurrentFile $currentFile -Category $Category
        if ($script:index -lt ($script:images.Count - 1)) {
            $script:index++
        }

        Save-State
        Refresh-CurrentImage
    }
    catch {
        [System.Windows.Forms.MessageBox]::Show(
            "Failed to classify file:`r`n$($currentFile.FullName)`r`n`r`n$($_.Exception.Message)",
            'Image Classifier',
            [System.Windows.Forms.MessageBoxButtons]::OK,
            [System.Windows.Forms.MessageBoxIcon]::Error
        ) | Out-Null
    }
}

function Go-ToPreviousImage {
    if ($script:index -le 0) {
        return
    }

    $script:index--
    Save-State
    Refresh-CurrentImage
}

function Go-ToNextImage {
    if ($script:index -ge ($script:images.Count - 1)) {
        return
    }

    $script:index++
    Save-State
    Refresh-CurrentImage
}

$selectedSourceDir = Show-SourceSelectionDialog
if ([string]::IsNullOrWhiteSpace($selectedSourceDir)) {
    exit 0
}

try {
    Initialize-Session -SourceDir $selectedSourceDir
}
catch {
    [System.Windows.Forms.MessageBox]::Show(
        $_.Exception.Message,
        'Image Classifier',
        [System.Windows.Forms.MessageBoxButtons]::OK,
        [System.Windows.Forms.MessageBoxIcon]::Error
    ) | Out-Null
    exit 1
}

$form = New-Object System.Windows.Forms.Form
$form.Text = 'Image Classifier'
$form.Width = 1400
$form.Height = 1000
$form.StartPosition = 'CenterScreen'
$form.KeyPreview = $true
$form.WindowState = 'Maximized'

$statusLabel = New-Object System.Windows.Forms.Label
$statusLabel.Dock = 'Top'
$statusLabel.Height = 36
$statusLabel.TextAlign = 'MiddleLeft'
$statusLabel.Padding = New-Object System.Windows.Forms.Padding(12, 0, 12, 0)
$statusLabel.Font = New-Object System.Drawing.Font('Segoe UI', 11, [System.Drawing.FontStyle]::Bold)

$hintLabel = New-Object System.Windows.Forms.Label
$hintLabel.Dock = 'Bottom'
$hintLabel.Height = 36
$hintLabel.TextAlign = 'MiddleLeft'
$hintLabel.Padding = New-Object System.Windows.Forms.Padding(12, 0, 12, 0)
$hintLabel.Font = New-Object System.Drawing.Font('Segoe UI', 10)

$pictureBox = New-Object System.Windows.Forms.PictureBox
$pictureBox.Dock = 'Fill'
$pictureBox.BackColor = [System.Drawing.Color]::Black
$pictureBox.SizeMode = [System.Windows.Forms.PictureBoxSizeMode]::Zoom

$form.Controls.Add($pictureBox)
$form.Controls.Add($hintLabel)
$form.Controls.Add($statusLabel)

$form.Add_KeyDown({
    param($sender, $eventArgs)

    switch ($eventArgs.KeyCode) {
        'D1' {
            Classify-CurrentImage -Category 'purecolor'
        }
        'NumPad1' {
            Classify-CurrentImage -Category 'purecolor'
        }
        'D2' {
            Classify-CurrentImage -Category 'mixcolor'
        }
        'NumPad2' {
            Classify-CurrentImage -Category 'mixcolor'
        }
        'D3' {
            Classify-CurrentImage -Category 'uncertain'
        }
        'NumPad3' {
            Classify-CurrentImage -Category 'uncertain'
        }
        'D4' {
            Go-ToPreviousImage
        }
        'NumPad4' {
            Go-ToPreviousImage
        }
        'D5' {
            Go-ToNextImage
        }
        'NumPad5' {
            Go-ToNextImage
        }
        'Escape' {
            $sender.Close()
        }
        default {
            return
        }
    }

    $eventArgs.Handled = $true
    $eventArgs.SuppressKeyPress = $true
})

$form.Add_Shown({
    Refresh-CurrentImage
})

$form.Add_FormClosed({
    Save-State
    Release-CurrentImage
})

[void]$form.ShowDialog()
