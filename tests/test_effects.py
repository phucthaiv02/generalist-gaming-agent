"""The control-effect learner on synthetic screens: a moving object, a scrolling camera, a click that changes
the screen where it lands, a dead key in a game that moves by itself, and a screen change."""
import numpy as np

from gga_harness.commands import parse_program
from gga_harness.effects import EffectLearner

W, H = 160, 100
rng = np.random.default_rng(0)
TEXTURE = (rng.random((H, 3 * W)) * 200).astype(np.float32)


def frame(bg=None, boxes=(), hud=True):
    f = np.full((H, W), 30.0, np.float32) if bg is None else bg.copy()
    for (x, y, w, h, v) in boxes:
        f[y:y + h, x:x + w] = v
    if hud:
        f[0:8, 0:40] = 250.0
    return np.repeat(f[:, :, None], 3, axis=2)


def run(L, frames_before, cmd, frames_after, t0=0.0):
    t = t0
    for f in frames_before:
        L.observe(f, t)
        t += 0.2
    L.on_input(t, cmd, parse_program(cmd))
    for f in frames_after:
        t += 0.2
        L.observe(f, t)
    return t


def test_object_moves_with_a_key():
    L = EffectLearner()
    idle = [frame(boxes=[(80, 50, 8, 8, 200)])] * 8
    after = [frame(boxes=[(80 - 4 * i, 50, 8, 8, 200)]) for i in range(1, 7)]
    run(L, idle, "tap ArrowLeft", after)
    e = L.summary()["still"]["key:ArrowLeft"]
    assert e["effect"] == "object" and e["dx"] < 0 and abs(e["dy"]) < 5


def test_camera_scrolls_and_hud_stays():
    L = EffectLearner()
    still = [frame(bg=TEXTURE[:, :W])] * 8
    after = [frame(bg=TEXTURE[:, 6 * i:6 * i + W]) for i in range(1, 7)]
    run(L, still, "hold ArrowRight 800", after)
    e = L.summary()["still"]["key:ArrowRight"]
    assert e["effect"] == "camera", L.log[-1]


def test_click_changes_the_screen_where_it_lands():
    L = EffectLearner()
    idle = [frame()] * 8
    after = [frame(boxes=[(100, 60, 6, 6, 220)])] * 6     # (100,60) in a 160x100 view = (625, 600) on 0-999
    run(L, idle, "click 640 620", after)
    e = L.summary()["still"]["click"]
    assert e["effect"] == "at_click", L.log[-1]


def test_dead_key_in_a_game_that_moves_by_itself():
    L = EffectLearner()
    t = 0.0
    for i in range(20):                                   # a ball bouncing on its own, no input
        L.observe(frame(boxes=[(10 + 5 * (i % 20), 70, 6, 6, 180)]), t)
        t += 0.2
    L.on_input(t, "tap x", parse_program("tap x"))
    for i in range(20, 26):
        t += 0.2
        L.observe(frame(boxes=[(10 + 5 * (i % 20), 70, 6, 6, 180)]), t)
    e = L.summary()["live"]["key:x"]
    assert e["effect"] in ("none", "local"), L.log[-1]
    assert e["effect"] != "object"


def test_screen_change():
    L = EffectLearner()
    idle = [frame()] * 8
    after = [frame(bg=TEXTURE[:, :W] + 40)] * 6
    run(L, idle, "tap Space", after)
    assert L.summary()["still"]["key:Space"]["effect"] == "screen"
    assert "Space: changes the whole screen" in L.describe()


def test_small_scroll_under_a_fixed_marker_is_the_camera():
    """No sprite moves on screen: a short key press scrolls the world under a marker that stays put."""
    L = EffectLearner()
    marker = (76, 46, 8, 8, 255)
    still = [frame(bg=TEXTURE[:, 40:40 + W], boxes=[marker])] * 8
    after = [frame(bg=TEXTURE[:, 40 + 3:43 + W], boxes=[marker])] * 6
    run(L, still, "tap ArrowRight", after)
    e = L.summary()["still"]["key:ArrowRight"]
    assert e["effect"] == "camera" and e["dx"] < 0, L.log[-1]


def test_drift_is_not_the_key():
    """A menu where an asteroid drifts left on its own: pressing a key that does nothing must not be read as
    'moves an object' (Kaggle run 13: every key 'moved' the drifting asteroid by the same amount)."""
    L = EffectLearner()
    t = 0.0
    for i in range(12):
        L.observe(frame(boxes=[(140 - 3 * i, 40, 10, 10, 200)]), t)
        t += 0.2
    L.on_input(t, "tap ArrowUp", parse_program("tap ArrowUp"))
    for i in range(12, 18):
        t += 0.2
        L.observe(frame(boxes=[(140 - 3 * i, 40, 10, 10, 200)]), t)
    e = L.summary()["live"]["key:ArrowUp"]
    assert e["effect"] == "none", L.log[-1]


def test_click_near_unrelated_motion_is_not_at_click():
    """Things fall past the click point on their own: the click is not credited with that change."""
    L = EffectLearner()
    t = 0.0
    for i in range(12):
        L.observe(frame(boxes=[(98, 4 * i, 8, 8, 210)]), t)
        t += 0.2
    L.on_input(t, "click 640 620", parse_program("click 640 620"))
    for i in range(12, 18):
        t += 0.2
        L.observe(frame(boxes=[(98, 4 * i, 8, 8, 210)]), t)
    e = L.summary()["live"]["click"]
    assert e["effect"] != "at_click", L.log[-1]


def test_motion_text_says_which_way_things_move():
    """Off Line's lesson: the coach must be told that the orange squares fall DOWN (it dodged vertically)."""
    from gga_harness.perception import Tracker
    tr = Tracker()
    for i in range(8):
        v = np.full((100, 160, 3), (222, 184, 135), np.int16)        # sand background
        for x0 in (40, 70, 100):
            y0 = 5 + 4 * i
            v[y0:y0 + 6, x0:x0 + 6] = (255, 140, 0)                  # orange squares falling
        v[80:88, 76:84] = (30, 144, 255)                              # the blue player, still
        tr.update(v, 0.2 * i)
    txt = tr.motion_text((0.0, 0.0))
    line = [l for l in txt.splitlines() if "rgb(255,140,0)" in l]
    assert line and "down" in line[0] and "all the same way" in line[0], txt
    assert "camera/scene: still" in txt


def test_camera_velocity_from_a_scrolling_scene():
    L = EffectLearner()
    t = 0.0
    for i in range(8):
        L.observe(frame(bg=TEXTURE[:, 4 * i:4 * i + W]), t)          # the scene slides left 4 px per step
        t += 0.2
    vx, vy = L.camera_v
    assert vx < -40 and abs(vy) < 20, L.camera_v
