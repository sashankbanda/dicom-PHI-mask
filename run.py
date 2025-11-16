from pathlib import Path
from phi_masker.pipeline import process_dicom
import pydicom
import argparse

INPUT_DIR = Path("input_dicoms")
OUTPUT_DIR = Path("output_dicoms")
PREVIEW_DIR = Path("output_previews")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-preview", action="store_true", help="Save JPG preview of masked results")
    args = parser.parse_args()

    INPUT_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)
    if args.save_preview:
        PREVIEW_DIR.mkdir(exist_ok=True)

    files = sorted(INPUT_DIR.glob("*.dcm"))
    if not files:
        print("No DICOM files found in input_dicoms/. Drop files and run again.")
        return

    print(f"Found {len(files)} DICOM file(s). Processing...\n")

    for i, f in enumerate(files, 1):
        print(f"[{i}/{len(files)}] Processing {f.name}...")
        ds, meta = process_dicom(str(f))

        if ds is None:
            print(f"  Skipped: {meta.get('message')}")
            continue

        out_path = OUTPUT_DIR / f.name
        ds.save_as(out_path)
        print(f"  Saved output: {out_path}")

        if args.save_preview and meta.get("preview_bytes"):
            preview_path = PREVIEW_DIR / f"{f.stem}.jpg"
            with open(preview_path, "wb") as fp:
                fp.write(meta["preview_bytes"])
            print(f"  Saved preview: {preview_path}")

        print(f"  Status: {meta.get('message', 'Success')}\n")

    print("Done.")

if __name__ == "__main__":
    main()
