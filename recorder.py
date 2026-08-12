"""Write NES frames to a sharp, high-quality H.264 mp4 through ffmpeg."""
import shutil
import subprocess
import sys

NES_W, NES_H = 256, 240
CRF = "12"  # visually lossless; pixel art compresses well anyway


class Recorder:
    def __init__(self, out_path, scale, fps, size=(NES_W, NES_H)):
        """size is the (w, h) of the frames you write; they are scaled up by scale."""
        w, h = size
        if shutil.which("ffmpeg") is None:
            sys.exit("Recording needs ffmpeg (brew install ffmpeg).")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
            "-vf", f"scale={w * scale}:{h * scale}:flags=neighbor",
            "-c:v", "libx264", "-crf", CRF, "-preset", "slow", "-pix_fmt", "yuv420p", str(out_path),
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame_rgb):
        self.proc.stdin.write(frame_rgb.tobytes())

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            print("ffmpeg failed while saving the recording.", file=sys.stderr)
