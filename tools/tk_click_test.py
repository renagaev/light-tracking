"""Check whether Tk on this machine drops mouse clicks, with and without frame updates.

    python tools/tk_click_test.py            # idle window
    python tools/tk_click_test.py --redraw   # replace a 960x360 image ~30 times per second, like the app

Click the grey area N times and compare with the counter. Prints Tk/Python versions.
"""
from __future__ import annotations

import argparse
import sys
import tkinter as tk
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from ui.tk_app import bgr_to_photo_image, ensure_tcl_tk_library  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--redraw", action="store_true", help="update an image ~30 fps like the app does")
    args = parser.parse_args()

    ensure_tcl_tk_library()
    root = tk.Tk()
    version = f"Python {sys.version.split()[0]}, Tk {root.tk.call('info', 'patchlevel')}"
    print(version, flush=True)
    root.title("Click test")
    label = tk.Label(root, text=f"{version}\nclicks: 0", font=("Helvetica", 18))
    label.pack(fill=tk.X, pady=8)
    canvas = tk.Canvas(root, width=960, height=360, bg="#444444", highlightthickness=0)
    canvas.pack()

    count = 0

    def on_click(event) -> None:
        nonlocal count
        count += 1
        label.configure(text=f"{version}\nclicks: {count}")
        print(f"click {count} at ({event.x}, {event.y})", flush=True)

    canvas.bind("<ButtonPress-1>", on_click)

    if args.redraw:
        rng = np.random.default_rng()
        item = canvas.create_image(0, 0, anchor=tk.NW)
        holder: dict[str, tk.PhotoImage] = {}

        def redraw() -> None:
            frame = rng.integers(40, 90, size=(360, 960, 3), dtype=np.uint8)
            holder["image"] = bgr_to_photo_image(frame)
            canvas.itemconfigure(item, image=holder["image"])
            root.after(33, redraw)

        redraw()

    root.mainloop()


if __name__ == "__main__":
    main()
