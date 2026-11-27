#!/usr/bin/env python3
"""MNEMOS — Live ViZDoom Demonstration (visible window, frozen policy, no combat)."""
from __future__ import annotations

import argparse, hashlib, signal, sys, time
from pathlib import Path

import numpy as np
import pygame
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from doom_env import make_env
from submission.model import DoomPolicyNetwork
from submission.preprocessing import preprocess_observation
from submission.config import AgentConfig
from training.checkpoint import load_checkpoint, verify_checkpoint

DEFAULT_CKPT = ROOT / "training" / "experiments" / "extended_vizdoom" / "checkpoints" / "step_0032896.pt"
DEFAULT_MAP = ROOT / "maps" / "two_rooms.wad"
DEFAULT_MAP_NAME = "MAP01"
DEFAULT_TICKS = 2100
SCALE = 4
WINDOW_W, WINDOW_H = 160 * SCALE, 120 * SCALE
HUD_H = 120
COMBAT_IDX = (6, 8)


class LiveDemo:
    def __init__(self, ckpt, wad, map_name, ticks, device, seed, stochastic):
        self.ckpt, self.wad, self.map_name = ckpt, wad, map_name
        self.ticks, self.device = ticks, torch.device(device)
        self.seed, self.stochastic = seed, stochastic
        self.stop_requested = False
        verify_checkpoint(ckpt)
        self.cfg = AgentConfig()
        self.model = DoomPolicyNetwork(self.cfg).to(self.device)
        load_checkpoint(ckpt, self.model, device=self.device, verify=True)
        self.model.eval()
        self.sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
        print(f"[demo] checkpoint: {ckpt.name}  SHA-256: {self.sha[:16]}…")
        print(f"[demo] params: {self.model.parameter_count():,}  device: {self.device}")
        self.env = make_env(str(wad), map_name, episode_ticks=ticks, render_buffers=True)
        self.obs, _ = self.env.reset(seed=seed)
        self.hidden = None
        self.steps = 0
        self.exit_reached = self.dead = self.timeout = False
        self.t0 = time.perf_counter()
        self.last_act = np.zeros(9, dtype=np.int8)
        pygame.init()
        pygame.display.set_caption("MNEMOS Live Demo — ViZDoom (frozen GRU, non-combat)")
        self.screen = pygame.display.set_mode((WINDOW_W, WINDOW_H + HUD_H))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 20)
        self.font_bold = pygame.font.Font(None, 22)
        self.ftimes, self.fps = [], 0.0
        self._orig_sigint = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, lambda *_: setattr(self, "stop_requested", True))
    def _mask_combat(self, a):
        a = a.copy()
        for i in COMBAT_IDX:
            a[i] = 0
        return a

    def _act(self):
        x = preprocess_observation(self.obs, self.cfg, self.device)
        with torch.no_grad():
            logits, _, self.hidden = self.model(x, self.hidden)
        if self.stochastic:
            a = torch.bernoulli(torch.sigmoid(logits)).cpu().numpy().astype(np.int8)
        else:
            a = (logits > 0.0).cpu().numpy().astype(np.int8)
        return self._mask_combat(a)

    def _draw(self):
        t0 = time.perf_counter()
        rgb = pygame.surfarray.make_surface(np.transpose(self.obs["rgb"], (1, 0, 2)))
        self.screen.blit(pygame.transform.scale(rgb, (WINDOW_W, WINDOW_H)), (0, 0))
        hy = WINDOW_H
        pygame.draw.rect(self.screen, (20, 20, 30), (0, hy, WINDOW_W, HUD_H))
        pygame.draw.line(self.screen, (100, 100, 120), (0, hy), (WINDOW_W, hy), 2)
        priv = self.env.privileged_state()
        el = time.perf_counter() - self.t0
        m, s = int(el // 60), el % 60
        keys = int(np.sum(priv["keys"]))
        tics = int(priv["tic"])
        status = "EXIT REACHED!" if self.exit_reached else ("DEAD" if self.dead else ("TIMEOUT" if self.timeout else "RUNNING"))
        scol = (60, 220, 60) if self.exit_reached else ((220, 60, 60) if (self.dead or self.timeout) else (220, 220, 60))
        lines = [
            ("MNEMOS Live Demo", (220, 220, 220), True),
            (f"Map: {self.wad.name}:{self.map_name}  |  Ckpt: {self.ckpt.name}  |  Dev: {'CUDA' if self.device.type == 'cuda' else 'CPU'}", (180, 180, 180), False),
            (f"Elapsed: {m:02d}:{s:05.2f}  |  Tics: {tics} ({tics/35:.1f}s)  |  Steps: {self.steps}", (160, 220, 160), False),
            (f"FPS: {self.fps:5.1f}  |  Health: {int(priv['health'])}  |  Keys: {keys}  |  Combat: DISABLED", (220, 220, 120), False),
            (f"Status: {status}", scol, True),
            ("ESC or close window to stop", (120, 120, 120), False),
        ]
        y = hy + 8
        for text, col, bold in lines:
            f = self.font_bold if bold else self.font
            self.screen.blit(f.render(text, True, col), (8, y))
            y += f.get_linesize() + 2
        astr = " ".join(f"{b}{v}" for b, v in enumerate(self.last_act) if v) or "—"
        self.screen.blit(self.font.render(f"Action: {astr}", True, (120, 200, 220)), (8, WINDOW_H + HUD_H - 22))
        pygame.display.flip()
        dt = time.perf_counter() - t0
        self.ftimes.append(dt)
        if len(self.ftimes) > 60:
            self.ftimes.pop(0)
        self.fps = 1.0 / (sum(self.ftimes) / len(self.ftimes)) if self.ftimes else 0.0

    def _events(self):
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                self.stop_requested = True

    def run(self):
        print("[demo] starting — ESC or close window to stop")
        try:
            while not self.stop_requested:
                self._events()
                if self.stop_requested:
                    break
                self.last_act = self._act()
                self.obs, _, term, trunc, _ = self.env.step(self.last_act)
                self.steps += 1
                priv = self.env.privileged_state()
                self.exit_reached = bool(priv.get("exit_reached", False))
                self.dead = bool(priv.get("dead", False))
                self.timeout = bool(priv.get("timeout", False))
                self._draw()
                if term or trunc or self.stop_requested:
                    out = "EXIT" if self.exit_reached else ("DEAD" if self.dead else ("TIMEOUT" if self.timeout else "STOPPED"))
                    print(f"[demo] {out} steps={self.steps} tics={priv['tic']} elapsed={time.perf_counter()-self.t0:.1f}s")
                    break
                self.clock.tick(35)
        finally:
            self.env.close()
            pygame.quit()
            signal.signal(signal.SIGINT, self._orig_sigint)
            print("[demo] ended.")


def main():
    p = argparse.ArgumentParser(description="MNEMOS live ViZDoom demo (visible window, frozen policy)")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    p.add_argument("--map", type=Path, default=DEFAULT_MAP)
    p.add_argument("--map-name", default=DEFAULT_MAP_NAME)
    p.add_argument("--ticks", type=int, default=DEFAULT_TICKS)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stochastic", action="store_true")
    a = p.parse_args()
    if not a.checkpoint.is_file():
        print(f"[demo] ERROR: checkpoint not found: {a.checkpoint}", file=sys.stderr); return 2
    if not a.map.is_file():
        print(f"[demo] ERROR: map not found: {a.map}", file=sys.stderr); return 2
    LiveDemo(a.checkpoint, a.map, a.map_name, a.ticks, a.device, a.seed, a.stochastic).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())