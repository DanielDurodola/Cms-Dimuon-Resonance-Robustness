import argparse, zipfile
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument("archive",type=Path);a=p.parse_args()
root=Path(__file__).resolve().parents[1]
with zipfile.ZipFile(a.archive) as z:
    for name in z.namelist():
        parts=Path(name).parts
        if len(parts)!=2 or not name.endswith(".parquet"): continue
        folder={"cms_reduced_data":"raw","cms_dimuon_pairs":"processed"}.get(parts[0])
        if folder is None: continue
        dest=root/"data"/folder/Path(name).name
        dest.parent.mkdir(parents=True,exist_ok=True)
        with z.open(name) as src, dest.open("wb") as out:
            import shutil
            shutil.copyfileobj(src,out)
print("Restored experimental parquet files")
