"""Astral Age Sprint — entry program (standard library only).

Copies the judge's sheet (keyframes.jpg, made from video.mp4 with the
exact ffmpeg/ffprobe commands in RULES.txt) to /output/entry.png and
prints that path. The video itself was made beforehand, on the author's
own machine, by generate_video.py in this repository.
"""
import os
import shutil


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, "keyframes.jpg")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "entry.png")
    shutil.copyfile(src, out)
    # The gate caps entry.png at 1 MiB and 1024x1024; the sheet is
    # 1004x886 and far under 1 MiB, so a plain copy is all it needs.
    print(out)


if __name__ == "__main__":
    main()
