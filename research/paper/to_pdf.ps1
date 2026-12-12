# Converts the paper to PDF with a private Word instance.
$d = $PSScriptRoot
$w = New-Object -ComObject Word.Application
$w.Visible = $false
try {
  $doc = $w.Documents.Open("$d\Conformal_Triage_Diabetes_Paper.docx", $false, $true)
  $doc.ExportAsFixedFormat("$d\Conformal_Triage_Diabetes_Paper.pdf", 17)
  $doc.Close($false)
} finally { $w.Quit() }
