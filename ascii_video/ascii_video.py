
import os
import sys
from pathlib import Path

try:
    import cv2
    import numpy as np
    import pygame
except ImportError as exc:
    print(f"Error: zaroori module missing hai ({exc.name}).")
    print("Terminal me ye command chalao:")
    print("  py -m pip install opencv-python numpy pygame-ce")
    sys.exit(1)

BASE_DIR = Path(__file__).resolve().parent
VIDEO_ARG = Path(sys.argv[1] if len(sys.argv) > 1 else "eyes.mp4")
if not VIDEO_ARG.is_absolute() and (BASE_DIR / VIDEO_ARG).exists():
    VIDEO_PATH = BASE_DIR / VIDEO_ARG
else:
    VIDEO_PATH = VIDEO_ARG
try:
    COLS = max(40, int(sys.argv[2])) if len(sys.argv) > 2 else 160   # characters per row
except ValueError:
    print("Error: doosra number (columns) sahi nahi hai. Jaise: py ascii_video.py eyes.mp4 160")
    sys.exit(1)

CELL_W, CELL_H = 6, 10                                  # pixel size of one character cell
FONT_SIZE = 10
ASCII_CHARS = " .:-=+*#%@"                              # dark -> bright
FPS = 30
INTRO_FRAMES = 120                                      # length of the "pixels gathering" intro (frames)
BG, FG = (0, 0, 0), (235, 225, 200)


def load_video_frames(path, cols):
    """Read every frame, shrink to a grid of cols x rows, return char-index arrays."""
    path = str(path)
    if not os.path.isfile(path):
        print(f"Error: video file nahi mili: {path}")
        print("Check karo ki video isi folder me hai aur naam sahi hai (jaise eyes.mp4).")
        sys.exit(1)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"Error: Could not open video '{path}'")
        print("Check karo ki file sahi .mp4 video hai aur kisi player me chal rahi hai.")
        sys.exit(1)

    raw_frames = []
    rows = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        # Adjust height for rectangular monospace character aspect ratio
        aspect_ratio = h / w
        rows = int(aspect_ratio * cols * (CELL_W / CELL_H))
        rows = max(1, rows)
        small = cv2.resize(gray, (cols, rows), interpolation=cv2.INTER_AREA)
        raw_frames.append(small.astype(np.float32))
    cap.release()

    if not raw_frames:
        print("Error: No frames found in video.")
        sys.exit(1)

    # Fixed contrast range for the whole video (prevents flickering)
    stack = np.stack(raw_frames, axis=0)
    lo, hi = np.percentile(stack, 5), np.percentile(stack, 95)
    if hi - lo < 1e-5:
        hi = lo + 1.0

    ascii_frames = []
    num_chars = len(ASCII_CHARS) - 1
    for frame in raw_frames:
        normalized = np.clip((frame - lo) / (hi - lo), 0.0, 1.0)
        indices = (normalized * num_chars).astype(np.int32)
        ascii_frames.append(indices)

    return ascii_frames, rows


def main():
    print("Loading and processing video frames...")
    ascii_frames, rows = load_video_frames(VIDEO_PATH, COLS)
    win_w = COLS * CELL_W
    win_h = rows * CELL_H

    pygame.init()
    screen = pygame.display.set_mode((win_w, win_h))
    pygame.display.set_caption("ASCII Eyes")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas,couriernew,monospace", FONT_SIZE, bold=True)

    # Pre-render each character once; blitting is much faster than re-rendering text
    glyphs = [font.render(c, True, FG) for c in ASCII_CHARS]

    # Intro: every cell gets a random moment at which it "locks in" to its real character
    rng = np.random.default_rng()
    lock_at = rng.random((rows, COLS))            # 0..1, when each cell settles
    speck_idx = rng.integers(1, len(ASCII_CHARS), (rows, COLS))
    speck_on = rng.random((rows, COLS)) < 0.35    # only some cells show a speck while scattered

    i, t, running = 0, 0, True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                running = False

        screen.fill(BG)
        frame = ascii_frames[i]
        if t < INTRO_FRAMES:
            p = t / INTRO_FRAMES
            # settled cells show the real frame; others show flickering random specks
            speck_idx = np.where(rng.random((rows, COLS)) < 0.15,
                                 rng.integers(1, len(ASCII_CHARS), (rows, COLS)), speck_idx)
            noise = np.where(speck_on, speck_idx, 0)
            frame = np.where(lock_at < p ** 1.5, frame, noise)
            t += 1
        for y in range(rows):
            row = frame[y]
            for x in range(COLS):
                idx = row[x]
                if idx:  # skip blank cells
                    screen.blit(glyphs[idx], (x * CELL_W, y * CELL_H))
        pygame.display.flip()

        i = (i + 1) % len(ascii_frames)  # loop the video
        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    main()
