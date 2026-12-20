# Let tables and figures float in the Word manuscript as they do in LaTeX.
#
#     powershell -File paper/word_floats.ps1 -Path <docx>        (run by make_docx.py when Word is installed)
#
# Word keeps a table or figure where it stands in the text, so one that does not fit at the bottom of a page
# leaves the rest of that page empty. For each such gap, the text that follows the float (a body paragraph,
# with any headings before it) is moved in front of the float, so that it fills the gap and the float follows
# it, the way LaTeX sets a float at the top of the next page. Text is moved, never changed; nothing is moved
# into a gap it cannot reach. Prints the number of moves and the page count.
param([Parameter(Mandatory = $true)][string]$Path, [int]$MinGap = 40)

$wdActiveEndPageNumber = 3
$wdVerticalPositionRelativeToPage = 6

function Test-Float($p) {
    $t = $p.Range.Text
    return ($t -match '^(Table|Figure) \d+\.') -or ($p.Range.InlineShapes.Count -gt 0)
}

function Test-Heading($p) {
    $name = $p.Range.Style.NameLocal
    return $name -match '^(Heading|Überschrift)'
}

function Get-BlockStart($p) {
    # the first paragraph of the float block that ends at or contains $p: [caption, table] or [image, caption]
    $t = $p.Range.Text
    if ($t -match '^Figure \d+\.') {
        $prev = $p.Previous()
        if ($prev -ne $null -and $prev.Range.InlineShapes.Count -gt 0) { return $prev }
    }
    return $p
}

$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($Path)
    $bottom = $doc.PageSetup.PageHeight - $doc.PageSetup.BottomMargin
    $moves = 0
    for ($iter = 0; $iter -lt 60; $iter++) {
        $doc.Repaginate()
        $moved = $false
        $paras = $doc.Paragraphs
        $n = $paras.Count
        for ($i = 2; $i -le $n -and -not $moved; $i++) {
            $p = $paras.Item($i)
            if ($p.Range.Information(12)) { continue }                      # inside a table
            if (-not (Test-Float $p)) { continue }
            $start = Get-BlockStart $p
            if ($start.Range.Start -ne $p.Range.Start) { continue }          # handled at the block's first paragraph
            $before = $start.Previous()
            if ($before -eq $null) { continue }
            $page = $start.Range.Information($wdActiveEndPageNumber)
            $prevPage = $before.Range.Information($wdActiveEndPageNumber)
            if ($page -eq $prevPage) { continue }
            $last = $before.Range.Characters.Last
            $gap = $bottom - $last.Information($wdVerticalPositionRelativeToPage) - 18
            if ($gap -lt $MinGap) { continue }
            # the end of the float block: past the caption and table, or the image and its caption
            $end = $start.Range.End
            if ($start.Range.InlineShapes.Count -gt 0) { $end = $start.Next().Range.End }
            else {
                $q = $start.Next()
                while ($q -ne $null -and $q.Range.Information(12)) { $end = $q.Range.End; $q = $q.Next() }
            }
            # the text to move: headings, then one body paragraph
            $q = $doc.Range($end, $end).Paragraphs.Item(1)
            if ($q.Range.Start -lt $end) { $q = $q.Next() }
            $from = $q
            while ($q -ne $null -and (Test-Heading $q)) { $q = $q.Next() }
            if ($q -eq $null -or $q.Range.Information(12) -or (Test-Float $q) -or $q.Range.Text.Trim().Length -lt 2) { continue }
            $src = $doc.Range($from.Range.Start, $q.Range.End)
            $at = $doc.Range($start.Range.Start, $start.Range.Start)
            $at.FormattedText = $src.FormattedText
            $len = $src.End - $src.Start
            $doc.Range($src.Start, $src.End).Delete() | Out-Null
            $moves++
            $moved = $true
        }
        if (-not $moved) { break }
    }
    $doc.Repaginate()
    $pages = $doc.ComputeStatistics(2)
    $doc.Save()
    $doc.Close()
    Write-Output "moved $moves passages; $pages pages"
} finally {
    $word.Quit()
    [System.Runtime.Interopservices.Marshal]::ReleaseComObject($word) | Out-Null
}
