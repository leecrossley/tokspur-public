"""Generate the Japanese review filter from Unicode 17 Unihan.zip and Python's JIS codecs."""

import hashlib
import sys
import zipfile
from pathlib import Path

source = Path(sys.argv[1])
if (
    hashlib.sha256(source.read_bytes()).hexdigest()
    != "f7a48b2b545acfaa77b2d607ae28747404ce02baefee16396c5d2d7a8ef34b5e"
):
    raise ValueError("expected https://www.unicode.org/Public/17.0.0/ucd/Unihan.zip")
with zipfile.ZipFile(source) as archive:
    rows = archive.read("Unihan_Variants.txt").decode().splitlines()
simple = {
    chr(int(code[2:], 16))
    for line in rows
    if "\tkSimplifiedVariant\t" in line
    for code in line.split("\t")[2].split()
}

# Only the two-byte EUC-JP plane corresponds to JIS X 0208.
# Rarer JIS X 0213 variants are exempt when present in the user's inputs.
for row in range(0xA1, 0xFF):
    for col in range(0xA1, 0xFF):
        simple.difference_update(bytes([row, col]).decode("euc_jp", "ignore"))
dst = (
    Path(__file__).resolve().parents[1]
    / "rust/crates/tokspur-cli/src/review/simplified.txt"
)
dst.write_text("".join(sorted(simple)) + "\n", encoding="utf8")
