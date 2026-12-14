"""Match-boundary regressions through the live pixel adapter, session and archive."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from coach_session import Session
from coach_ui import Sidebar
from coach_vision import CoachReads
from decision_draft_rounds import DraftRounds
from live_coach import CoachFeed
from live_match_memory import LiveMatchArchive
from live_pipeline import Vision
from live_vision import stream
from match_learner import MatchMemory
from match_tracker import MatchTracker


TEAM = ("阎魔", "封阳君", "帝释天", "神无月", "不知火", "千姬")
FOES = ("彼岸花", "白藏主", "鬼切", "千姬", "鬼吞", "鬼灯")
SCENES = ("other", "draft", "battle", "battle", "other", "lobby", "other")


def picture(scene, count=None, preview=0):
    """Synthetic rarity strips picked up by the real mirrored-card-row reader."""
    frame = np.zeros((480, 852, 3), dtype=np.uint8)
    frame[0, 0] = (scene, preview, 0)
    if count is not None:
        cols = [70 + 50 * i for i in range(5)]
        for x in cols + [852 - x for x in reversed(cols)][:count]:
            frame[33:40, x-14:x+14] = (170, 30, 175)
    return frame


class LiveResetCases(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory()))
        self.memory = MatchMemory(self.tmp / "match_memory.sqlite")
        self.archive = LiveMatchArchive(self.memory, source="synthetic-reset")
        self.addCleanup(self.archive.close)
        advisor = SimpleNamespace(fallback=True, name=lambda t: t, recommend=lambda d, cancelled: ())
        self.session = Session(advisor, simulate=Mock())
        self.addCleanup(self.session.close)
        self.feed = CoachFeed(self.session, self.archive)

        # Stub independent model outputs. The row reader, tracker, rounds,
        # state machine, session, worker and archive all keep their real behavior.
        self.enterContext(patch("match_tracker.IconIndex"))
        self.enterContext(patch("match_tracker.keypoints", return_value=None))
        self.enterContext(patch("live_pipeline.legacy_scene", side_effect=lambda f, _: SCENES[f[0,0,0]]))
        self.enterContext(patch("live_pipeline.rail_sample", return_value=(None, [])))
        self.enterContext(patch("live_pipeline.track_bands", return_value={"ally": [], "enemy": []}))
        self.enterContext(patch("live_pipeline.orb_counter", return_value=0))
        self.enterContext(patch("live_pipeline.exit_dialog", side_effect=lambda f: f[0,0,0] == 4))
        self.enterContext(patch("coach_skills.SkillMenu.prepare"))
        self.enterContext(patch("decision_draft_portraits.DraftPortraits.observe"))
        v = self.vision = Vision.__new__(Vision)
        v.catalog = SimpleNamespace(units={n: {"role":"shikigami"} for n in (*TEAM, *FOES)})
        v.tracker = MatchTracker(catalog=v.catalog)
        v.tracker._opening = Mock()
        v.tracker._seat_updates = Mock()
        v.draft = DraftRounds(v.catalog, None)
        v.draft.read_frame = lambda f: {
            "ally": {"name": TEAM[f[0,0,1]]}, "enemy": {"name": FOES[f[0,0,1]]}}
        v.coach = CoachReads()
        v.cleared_screen = None
        v.viewport = SimpleNamespace(frame=lambda f, _: f, rect=(0, 0, 852, 480))
        v.hz = 4
        v.rec = v.ocr = v.reads = v.icons = v.art = None
        v.notices = []
        v.templates = dict.fromkeys(("draft", "detail", "gear", "battle_chat", "battle_orbs"))
        v.hud = SimpleNamespace(frames={}, flush=lambda: None)
        def hud(n, image, *_):
            v.hud.frames[n] = {"frame": n, "countdown": 15 if image[0,0,0] == 3 else None}
        v.hud.sample = hud
        v._bind_match(v.tracker.match_id)
        self.first = v.mid
        self.now = 0.

    def show(self, scene, count=None, preview=0, *, at=None):
        self.now = self.now + .25 if at is None else at
        row = self.vision.step(picture(scene, count, preview), self.now)
        self.feed.receive(dict(row, reset_generation=self.feed.generation()))
        return row

    def draft(self, n):
        for count in range(n + 1):
            for _ in range(3):
                self.show(1, count, count)
        self.assertEqual(tuple(self.session.view()["draft"].ally[:n]), TEAM[:n])

    def no_archive(self):
        self.archive.close()
        self.assertEqual(self.memory.rows(), [])
        self.assertFalse(self.memory.path.exists())

    def test_loading_after_fifth_pick_keeps_cards_across_four_second_gap(self):
        self.draft(5)
        last = self.now
        self.show(0, at=last + 4.25)
        row = self.show(3, at=last + 4.75)
        self.assertEqual(row["match_id"], self.first)
        self.assertEqual(self.session.view()["stage"], "battle")
        self.assertEqual(row["picks"]["ally"], dict(enumerate(TEAM[:5], 1)))

    def test_complete_draft_does_not_survive_lobby_or_indefinite_loading(self):
        from live_match_state import MatchPresence
        for scene, stamp in (("lobby", 2.), ("other", 13.25)):
            status = MatchPresence()
            status.observe(1., "draft", count=5)
            self.assertEqual(status.observe(stamp, scene), "draft_exit")

    def test_third_pick_exit_clears_all_layers_and_next_first_pick_locks(self):
        self.draft(3)
        last = self.now
        self.session.edit("ally", 5, "不知火")
        self.show(0, at=last + .25)
        self.show(0, at=last + 4.)
        self.assertEqual(self.session.view()["stage"], "draft")
        row = self.show(0, at=last + 4.01)
        self.assertEqual((row["match_reset"], row["match_id"]), ("draft_exit", self.first + 1))
        self.assertEqual(self.session.view()["stage"], "waiting")
        self.assertFalse(any(self.session.view()["draft"].ally))
        self.assertIsNone(self.vision.draft.last_count)
        self.assertFalse(self.vision.draft.history)
        self.assertFalse(self.vision.tracker.snapshot()["locked_picks"]["enemy"])
        self.assertIsNone(self.archive.current)
        for _ in range(4):
            self.show(0)
        for count in (0, 0, 1, 1):
            self.show(1, count, 5)
        self.assertEqual(self.vision.mid, self.first + 1)
        self.assertEqual(self.session.view()["draft"].ally, (TEAM[5], None, None, None, None))
        self.no_archive()

    def test_fifth_pick_loading_then_battle_keeps_roster_and_archives_valid_result(self):
        self.draft(5)
        last = self.now
        for elapsed in (.25, 1.25, 2.75):
            self.show(0, at=last + elapsed)
            self.assertEqual(self.session.view()["stage"], "draft")
        self.show(3, at=last + 3.)
        self.assertEqual(self.session.view()["stage"], "battle")
        self.assertEqual(self.vision.mid, self.first)
        self.assertEqual(self.session.view()["draft"].ally, TEAM[:5])
        last = self.now
        self.show(0, at=last + 2.5)
        self.assertEqual(self.session.view()["stage"], "battle")
        self.show(0, at=last + 2.51)
        self.assertEqual((self.vision.mid, self.session.view()["stage"]), (self.first+1, "waiting"))
        # Settlement often becomes legible after the exit timer has already fired.
        self.vision.ocr = Mock()
        with patch("coach_vision.settlement_read", return_value="loss"):
            self.show(0, at=last + 3.25)
            self.show(0, at=last + 4.)
        self.archive.close()
        game, = self.memory.rows()
        self.assertEqual((tuple(game["picks"]["enemy"]), game["result"]), (FOES[:5], "loss"))

    def test_row_rollback_requires_three_uninterrupted_low_reads(self):
        self.draft(3)
        for count in (0, 1, None, 1, 0, 3):
            self.show(0, count, 5)
            self.assertEqual(self.vision.mid, self.first)
        for count in (0, 0, 1, 1):
            self.show(0, count, 5)
        self.assertEqual(self.vision.mid, self.first + 1)
        self.assertEqual(self.vision.draft.last_count, 1)
        self.assertEqual(self.vision.tracker.locked_picks["ally"], {1:TEAM[5]})
        self.assertEqual(self.session.view()["draft"].enemy, (FOES[5], None, None, None, None))
        self.no_archive()

    def test_card_geometry_rolls_match_without_catalog_or_ocr(self):
        self.vision.tracker = self.vision.draft = self.vision.catalog = None
        self.vision._bind_match(self.first)
        for count in (2, 2, 2, 0, 0):
            self.show(0, count)
        self.session.edit("ally", 1, "阎魔")
        self.show(0, 1)
        self.assertEqual(self.vision.mid, self.first + 1)
        self.assertFalse(any(self.session.view()["draft"].ally))
        self.no_archive()

    def test_current_ban_evidence_restarts_draft_timeout(self):
        self.draft(2)
        last = self.now
        with patch.object(self.vision.coach, "scan_ban", return_value=True):
            self.show(0, at=last + 3.75)
        self.show(0, at=last + 7.75)
        self.assertEqual(self.session.view()["stage"], "draft")
        self.show(0, at=last + 8.)
        self.assertEqual(self.session.view()["stage"], "waiting")
        self.no_archive()

    def test_frozen_town_expires_but_frozen_card_row_is_still_draft(self):
        self.draft(3)
        self.now += 6
        self.feed.receive(self.vision.capture_gap(self.now, black=False))
        self.assertEqual(self.session.view()["stage"], "draft")
        self.show(0)
        self.now += 4
        row = self.vision.capture_gap(self.now, black=False)
        self.feed.receive(row)
        self.assertEqual(row["match_reset"], "draft_exit")
        self.assertEqual(self.session.view()["stage"], "waiting")
        self.no_archive()

    def test_black_gpu_capture_during_loading_preserves_fifth_pick(self):
        self.draft(5)
        self.now += 2.75
        self.feed.receive(self.vision.capture_gap(self.now, black=True))
        self.assertEqual(self.session.view()["stage"], "draft")
        self.show(3)
        self.assertEqual((self.vision.mid, self.session.view()["stage"]), (self.first, "battle"))
        self.assertEqual(self.session.view()["draft"].ally, TEAM[:5])

    def test_manual_reset_reopens_only_on_new_low_row_and_retains_first_preview(self):
        self.draft(3)
        self.feed.reset()
        self.vision.reset_match(manual=True)
        for _ in range(4):
            self.show(1, 3, 3)
            self.assertEqual(self.session.view()["stage"], "waiting")
        for count in (0, 0, 1, 1):
            self.show(1, count, 5)
        self.assertEqual(self.session.view()["draft"].ally, (TEAM[5], None, None, None, None))
        self.assertEqual(self.vision.mid, self.first + 1)
        self.no_archive()

    def test_manual_clear_at_first_pick_then_black_transition_accepts_next_draft(self):
        self.draft(1)
        self.feed.reset()
        self.vision.reset_match(manual=True)
        self.show(1, 1)
        self.now += 4.25
        self.vision.capture_gap(self.now, black=True)
        for count in (0, 0, 1, 1):
            self.show(1, count, 5)
        self.assertEqual(self.session.view()["draft"].ally, (TEAM[5], None, None, None, None))
        self.no_archive()

    def test_running_recommendation_is_cancelled_by_reset(self):
        entered, release = Event(), Event()
        cancelled_after_reset = []
        def slow(draft, cancelled):
            entered.set()
            release.wait(3.)
            cancelled_after_reset.append(cancelled())
            raise RuntimeError("stale result")
        self.session.advisor.recommend = slow
        try:
            self.show(1, 0)
            self.assertTrue(entered.wait(2.))
            self.feed.reset()
        finally:
            release.set()
            self.session.close()
        self.assertEqual(cancelled_after_reset, [True])
        view = self.session.view()
        self.assertEqual((view["stage"], view["cards"], view["error"]), ("waiting", [], None))
        self.no_archive()

    def test_unconfirmed_battle_frame_cannot_archive_partial_draft(self):
        self.draft(3)
        self.assertFalse(self.show(2)["battle_confirmed"])
        self.show(5)
        self.assertEqual(self.vision.mid, self.first + 1)
        self.assertFalse(self.archive.manual_result("loss"))
        self.no_archive()

    def test_exit_dialog_cancel_and_confirm_are_distinct(self):
        self.draft(3)
        self.show(3)
        self.show(4)
        self.show(3)
        self.assertEqual(self.vision.mid, self.first)
        self.show(4)
        self.show(0)
        self.assertEqual((self.session.view()["stage"], self.vision.mid), ("waiting", self.first + 1))
        self.assertTrue(self.archive.manual_result("loss"))
        self.archive.close()
        self.assertEqual([g["result"] for g in self.memory.rows()], ["loss"])

    def test_reset_drops_inflight_frame_and_held_draft_in_real_capture_loop(self):
        self.draft(3)
        # Reset inside the first read, after the capture thread has tagged it.
        samples = [picture(1, 3, 3) for _ in range(4)]
        old_id = self.vision.mid
        def read(_):
            if len(samples) == 4:
                self.feed.reset()
            return samples.pop(0) if samples else None
        video_path = self.tmp / "stream.mp4"
        video_path.touch()
        args = SimpleNamespace(simulate_video=video_path, start=self.now+.25, viewport=None,
                               coach=True, hz=5, duration=None)
        stages = []
        def deliver(row):
            self.feed.receive(row)
            stages.append(self.session.view()["stage"])
        with patch("live_pipeline.Vision", return_value=self.vision), patch("live_vision.Video") as video:
            video.return_value.read.side_effect = read
            stream(args, deliver, Event(), reset_generation=self.feed.generation)
        self.assertEqual(stages, ["waiting"] * 5)
        self.assertEqual(self.vision.tracker.match_id, old_id + 1)
        self.assertEqual(self.vision.tracker.locked_picks, {"ally":{}, "enemy":{}})
        self.assertFalse(self.session.view()["cards"])
        self.assertFalse(self.archive.manual_result("win"))
        self.no_archive()

    def test_sidebar_reset_button_and_wrapping_at_default_width(self):
        import tkinter as tk
        import tkinter.font as tkfont
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            if "display" in str(exc).lower():
                self.skipTest("Tk display unavailable")
            raise
        self.addCleanup(root.destroy)
        root.withdraw()
        root.attributes("-alpha", 0.)
        self.draft(3)
        args = SimpleNamespace(no_dock=True, simulate_video=True, mode="auto")
        ui = Sidebar(root, self.session, args, reset_match=self.feed.reset)
        view = self.session.view()
        view["cards"] = [dict(label="鬼王酒吞童子［火灵］", score=.853, tag="应对敌方快攻，保留后两手的控制与生存空间") for _ in range(3)]
        root.deiconify()
        ui.render(view)
        root.update()
        self.assertEqual(root.winfo_width(), 352)
        self.assertIn("第 4 手", ui.next.cget("text"))
        for label in ui.suggestions:
            width = label.winfo_width()
            self.assertGreater(width, 150)
            self.assertLessEqual(label.winfo_rootx() + width, root.winfo_rootx() + 352)
            self.assertLessEqual(label.winfo_pixels(label.cget("wraplength")), width - 14)
            self.assertGreaterEqual(label.winfo_height(), 2 * tkfont.Font(font=label.cget("font")).metrics("linespace"))
            self.assertIn("生存空间", label.cget("text"))
        ui.reset_button.invoke()
        self.assertEqual((ui.stage, self.feed.generation()), ("waiting", 1))
        self.no_archive()


if __name__ == "__main__":
    unittest.main()
