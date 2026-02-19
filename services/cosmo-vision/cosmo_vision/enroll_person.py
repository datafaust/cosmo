# orchestrate enrollment (capture -> validate -> upload)

from pathlib import Path
import argparse
import random
from PIL import Image
import requests
import shutil
from capture_face_crops_warmup import run_capture

FACES_SERVER_URL = "http://10.2.1.137:8008"


def validate_local(name, outdir="enrollments", expected_count=50, sample_frac=0.20):
    person_dir = Path(outdir) / name

    if not person_dir.is_dir():
        return {"status": 400, "reason": "missing_directory", "path": str(person_dir)}

    jpg_files = sorted(list(person_dir.glob("*.jpg")) + list(person_dir.glob("*.jpeg")))
    jpg_count = len(jpg_files)

    if jpg_count != expected_count:
        return {
            "status": 400,
            "reason": "wrong_file_count",
            "expected": expected_count,
            "found": jpg_count,
            "path": str(person_dir),
        }

    last_files = jpg_files[-5:]
    k = int(jpg_count * sample_frac)
    k = max(1, min(k, jpg_count))
    sample_files = random.sample(jpg_files, k)

    to_check = list(dict.fromkeys(last_files + sample_files))

    errors = []
    for path in to_check:
        try:
            img = Image.open(path)
            img.verify()
            img.close()
        except Exception as e:
            errors.append({"file": str(path), "error": str(e)})

    if errors:
        return {"status": 400, "reason": "corrupt_images", "errors": errors, "path": str(person_dir)}

    return {"status": 200, "reason": "ok", "count": jpg_count, "path": str(person_dir)}


def uploader(name, outdir="enrollments"):
    person_dir = Path(outdir) / name
    jpg_files = sorted(list(person_dir.glob("*.jpg")) + list(person_dir.glob("*.jpeg")))

    files_to_close = []
    try:
        files = []
        for p in jpg_files:
            f = open(p, "rb")
            files_to_close.append(f)
            files.append(("images", (p.name, f, "image/jpeg")))

        r = requests.post(
            f"{FACES_SERVER_URL}/enroll",
            data={"name": name},
            files=files,
            timeout=60,
        )

        if r.status_code != 200:
            return {
                "status": 400,
                "reason": "server_error",
                "http_status": r.status_code,
                "body": r.text,
            }

        return {"status": 200, "result": r.json()}

    except Exception as e:
        return {"status": 400, "reason": str(e)}

    finally:
        for f in files_to_close:
            try:
                f.close()
            except Exception:
                pass

def delete_dir(name, out_dir="enrollments"):
    directory_path = Path(out_dir) / name
    try:
        if directory_path.exists():
            shutil.rmtree(directory_path)
            print(f"[CLEANUP] Removed '{directory_path}'.")
        else:
            print(f"[CLEANUP] Nothing to remove (missing): '{directory_path}'.")
    except Exception as e:
        print(f"[CLEANUP] Error removing '{directory_path}': {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="Person name/label")
    ap.add_argument("--outdir", default="enrollments")
    ap.add_argument("--count", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--preview", action="store_true")

    # ---- NEW: capture tuning ----
    ap.add_argument("--far", action="store_true",
                    help="Relax capture gates for farther faces (still uses model_selection=0)")
    ap.add_argument("--min_face_px", type=int, default=140)
    ap.add_argument("--min_score", type=float, default=0.70)
    ap.add_argument("--pad_ratio", type=float, default=0.25)
    ap.add_argument("--min_sharpness", type=float, default=60.0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)

    args = ap.parse_args()

    # Profile: relaxed gates for farther faces (keep model_selection=0)
    if args.far:
        # Good starting point for "too small" problems
        cap_min_face_px = 90        # was 140
        cap_min_score   = 0.55      # was 0.70
        cap_pad_ratio   = 0.18      # smaller pad keeps the face larger in the crop
        cap_min_sharp   = 40.0      # was 60
        cap_w, cap_h    = 960, 540  # higher res helps far faces register larger (optional but helpful)
    else:
        cap_min_face_px = args.min_face_px
        cap_min_score   = args.min_score
        cap_pad_ratio   = args.pad_ratio
        cap_min_sharp   = args.min_sharpness
        cap_w, cap_h    = args.width, args.height

    print(f"[ENROLL] starting capture for name='{args.name}' (far={args.far})")
    cap = run_capture(
        name=args.name,
        outdir=args.outdir,
        count=args.count,
        warmup=args.warmup,
        preview=args.preview,
        quiet=False,

        # ---- pass the gates down into capture ----
        model_selection=0,          # preserve mode 0
        min_face_px=cap_min_face_px,
        min_score=cap_min_score,
        pad_ratio=cap_pad_ratio,
        min_sharpness=cap_min_sharp,
        width=cap_w,
        height=cap_h,
    )

    if not cap.ok:
        print(f"[ENROLL] capture failed (saved={cap.saved}/{cap.count_target}) last_reason='{cap.last_reason}'")
        print(f"[ENROLL] rejects={cap.rejects}")
        return

    print("[ENROLL] capture complete, running local validation...")
    res_val = validate_local(name=args.name, outdir=args.outdir, expected_count=cap.count_target)
    if res_val["status"] != 200:
        print(f"[ENROLL] local validation failed: {res_val}")
        return

    print("[ENROLL] uploading to face server...")
    res_up = uploader(name=args.name, outdir=args.outdir)
    if res_up["status"] != 200:
        print(f"[ENROLL] upload/enroll failed: {res_up}")
        return

    result = res_up.get("result", {})
    print(
        f"[ENROLL] success: name={result.get('name')} "
        f"embeddings_added={result.get('embeddings_added')} failed={result.get('failed')} "
        f"person_id={result.get('person_id')}"
    )

    # delete data in pi
    emb_added = int(result.get("embeddings_added") or 0)
    failed = int(result.get("failed") or 0)

    if failed == 0 and emb_added > 0:
        delete_dir(name=args.name, out_dir=args.outdir)
    else:
        print(f"[CLEANUP] Skipping delete (embeddings_added={emb_added}, failed={failed})")


if __name__ == "__main__":
    main()