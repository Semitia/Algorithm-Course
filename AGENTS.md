环境 conda activate DeepLearning
写作避免硬凑“不是...而是...”这种明显AI味的风格习惯。

## Windows UTF-8 Safety

This repo may contain Chinese/CJK text. On Windows, always preserve UTF-8.

* Prefer Python for reading/writing non-ASCII files.
* Avoid PowerShell `Get-Content`, `Set-Content`, `Out-File`, and `>` redirection for CJK text unless encoding is explicit.
* When editing files, use UTF-8 without BOM.

Python-safe pattern:

```python
from pathlib import Path

p = Path("path/to/file")
s = p.read_text(encoding="utf-8")
p.write_text(s, encoding="utf-8", newline="\n")
```

If PowerShell is necessary, set UTF-8 first:

```powershell
$utf8 = [System.Text.UTF8Encoding]::new($false)
[Console]::InputEncoding = $utf8
[Console]::OutputEncoding = $utf8
$OutputEncoding = $utf8
chcp 65001 > $null
```
