"""Pull tables out of the ADNIMERGE / ADNIMERGE2 R package (no R needed).

    pip install pyreadr pandas

List the tables in the package:
    python scripts/extract_adnimerge.py download/ADNIMERGE2.tar.gz

Export chosen tables (names as listed) into one zip of CSV files:
    python scripts/extract_adnimerge.py download/ADNIMERGE2.tar.gz ADSL ADQS
    python scripts/extract_adnimerge.py download/ADNIMERGE2.tar.gz UCSFFSX7 --out adni_tables_2.zip

The package may be the .tar.gz or its already-unpacked folder. The zip is
written next to it, as adni_tables.zip unless --out names another file. The tables hold ADNI participant data,
so keep them under your ADNI data use agreement and never commit them.
"""

import re
import sys
import tarfile
import tempfile
import warnings
import zipfile
from pathlib import Path

import pyreadr

DATA_FILE = re.compile(r"(^|[/\\])data[/\\]([^/\\]+)\.(rda|rdata)$", re.IGNORECASE)


def data_files(package: Path, workdir: Path) -> dict:
    """Map table name -> local .rda path, unpacking the tarball if needed."""
    if package.is_dir():
        paths = [p for p in package.rglob("*") if DATA_FILE.search(str(p))]
    else:
        with tarfile.open(package) as tar:
            members = [m for m in tar.getmembers() if DATA_FILE.search(m.name)]
            if not members:
                sys.exit("No .rda/.rdata tables in the package. Data files seen:\n  "
                         + "\n  ".join(m.name for m in tar.getmembers() if "/data/" in m.name)[:3000])
            options = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
            tar.extractall(workdir, members=members, **options)
            paths = [workdir / m.name for m in members]
    return {DATA_FILE.search(str(p)).group(2): p for p in sorted(paths)}


def main(package: str, wanted: list, out_name: str = "adni_tables.zip") -> None:
    package_path = Path(package)
    with tempfile.TemporaryDirectory() as tmp:
        files = data_files(package_path, Path(tmp))
        if not wanted:
            print(f"{len(files)} tables in the package (name, compressed size):")
            for name, path in files.items():
                print(f"  {name:30s} {path.stat().st_size / 1e6:8.2f} MB")
            print("\nCopy this list into the chat.")
            return

        lookup = {name.lower(): name for name in files}
        missing = [w for w in wanted if w.lower() not in lookup]
        if missing:
            sys.exit(f"Not in the package: {', '.join(missing)}. Run without table names to list them.")

        out = package_path.parent / out_name
        skipped = []
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
            for w in wanted:
                try:
                    with warnings.catch_warnings():
                        # Blank dates in the R files trigger a harmless NaN-to-date cast warning.
                        warnings.simplefilter("ignore", RuntimeWarning)
                        frames = pyreadr.read_r(str(files[lookup[w.lower()]]))
                except pyreadr.custom_errors.LibrdataError as error:
                    skipped.append(w)
                    print(f"  {w}: skipped, could not be read ({error})")
                    continue
                for name, table in frames.items():
                    archive.writestr(f"{name}.csv", table.to_csv(index=False))
                    print(f"  {name}: {len(table)} rows x {table.shape[1]} columns")
        if skipped:
            print(f"Skipped {len(skipped)} unreadable table(s): {', '.join(skipped)}")
    print(f"Saved {out} ({out.stat().st_size / 1e6:.1f} MB). Upload this file.")


if __name__ == "__main__":
    args = sys.argv[1:]
    out_name = "adni_tables.zip"
    if "--out" in args:
        i = args.index("--out")
        out_name = args[i + 1]
        del args[i:i + 2]
    if not args:
        sys.exit(__doc__)
    main(args[0], args[1:], out_name)
