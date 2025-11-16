from pathlib import Path
import argparse
from phi_masker.pipeline import process_dicom
import pydicom
import sys

INPUT_DIR = Path("input_dicoms")
OUTPUT_DIR = Path("output_dicoms")
PREVIEW_DIR = Path("output_previews")


def main():
    parser = argparse.ArgumentParser(description="DICOM PHI masking tool")
    parser.add_argument("--save-preview", action="store_true",
                        help="Save JPG preview of masked results")
    parser.add_argument("--no-paddle", action="store_true",
                        help="Disable PaddleOCR (use Tesseract only)")
    parser.add_argument("--no-tesseract", action="store_true",
                        help="Disable Tesseract (use Paddle only)")
    args = parser.parse_args()

    # Create directories
    INPUT_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)
    if args.save_preview:
        PREVIEW_DIR.mkdir(exist_ok=True)

    # Collect DICOM files
    files = sorted(INPUT_DIR.glob("*.dcm"))
    if not files:
        print("No .dcm files found in input_dicoms/. Add files and run again.")
        return

    print(f"Found {len(files)} DICOM file(s). Starting...\n")

    # Loop through all files
    for idx, f in enumerate(files, 1):
        print(f"[{idx}/{len(files)}] {f.name}")

        ds, meta = process_dicom(
            str(f),
            preview=args.save_preview,
            use_paddle=not args.no_paddle,
            use_tesseract=not args.no_tesseract,
        )

        msg = meta.get("message")

        if ds is None:
            print(f"  -> SKIPPED: {msg}\n")
            continue

        # Save DICOM output
        out_path = OUTPUT_DIR / f.name
        try:
            ds.save_as(out_path)
            print(f"  -> Saved masked DICOM: {out_path}")
        except Exception as e:
            print(f"  -> ERROR writing DICOM: {e}")
            continue

        # Save preview if requested
        if args.save_preview:
            preview_bytes = meta.get("preview_bytes")
            if preview_bytes:
                p = PREVIEW_DIR / f"{f.stem}.jpg"
                try:
                    p.write_bytes(preview_bytes)
                    print(f"  -> Preview: {p}")
                except Exception as e:
                    print(f"  -> ERROR writing preview: {e}")

        print(f"  -> Status: {msg}\n")

    print("Done.")


if __name__ == "__main__":
    main()
