"""Exercise the user's font menu on the real Tk widgets, including the battle canvas."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from coach_ui import FONT_PERCENTS, Sidebar
from draft_advisor import Draft
from strategy_local import document, save_json, save_recordings


class SidebarFontCases(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder=Path(temp.name)
        self.settings=self.folder/"private/local_settings.json"
        self.errors=[]

    def window(self,dpi=None,system_font=None):
        import tkinter as tk
        from tkinter import font
        try:
            root=tk.Tk()
        except tk.TclError as exc:
            if "display" in str(exc).lower():
                self.skipTest(str(exc))
            raise
        self.addCleanup(root.destroy)
        root.withdraw()
        if dpi:
            self.addCleanup(root.tk.call,"tk","scaling",root.tk.call("tk","scaling"))
            root.tk.call("tk","scaling",dpi/72)
        if system_font:
            for name in ("TkDefaultFont","TkTextFont","TkMenuFont"):
                font.nametofont(name,root=root).configure(size=system_font)
        root.attributes("-alpha",0.)
        root.report_callback_exception=lambda kind,error,tb:self.errors.append(error)
        session=Mock()
        session.advisor.name.side_effect=lambda value:value
        archive=Mock()
        archive.status.return_value=("记录本局胜负",True)
        args=SimpleNamespace(mode="auto",no_dock=True,simulate_video=False)
        with patch("coach_ui.Desktop"):
            ui=Sidebar(root,session,args,reset_match=Mock(),archive=archive,settings_root=self.folder)
        ui.desktop=None
        root.deiconify()
        root.update()
        return root,ui

    def test_font_menu_live_battle_and_private_settings_survive_restart(self):
        from tkinter import font
        recording=self.folder/"videos"
        recording.mkdir()
        save_json(self.settings,{"other_setting":17})
        save_recordings(self.folder,recording)
        root,ui=self.window()
        choice=dict(skill="焚天",path="1",target_key=None,score=.62,samples=80)
        view=dict(stage="battle",revision=4,match=1,slots={},side="ally",actor="鬼王酒吞童子",
                  camera="ally_near",mark=dict(target="enemy-6",name="天剑韧心鬼切"),result=dict(choices=[choice],rollouts=80))
        ui.render(view)
        root.update()
        def caption_size():
            canvas=ui.arena
            item=next(i for i in canvas.find_all() if canvas.type(i)=="text" and
                      canvas.itemcget(i,"text").startswith("焚天"))
            return font.Font(root=root,font=canvas.itemcget(item,"font")).actual("size")
        default=font.nametofont("TkDefaultFont",root=root)
        original=(default.metrics("linespace"),ui.heading_font.metrics("linespace"),caption_size())
        for percent in (150,100,200):
            ui.font_menu.invoke(FONT_PERCENTS.index(percent))
            root.update()
            now=(default.metrics("linespace"),ui.heading_font.metrics("linespace"),caption_size())
            if percent==100:
                self.assertEqual(now,original)
            else:
                self.assertTrue(all(new>old for new,old in zip(now,original)))
        self.assertIs(ui.view,view)
        self.assertEqual(ui.last_revision,4)
        target=next(i for i in ui.arena.find_all() if ui.arena.type(i)=="text" and
                    ui.arena.itemcget(i,"text")=="天剑韧心鬼切")
        left,_,right,_=ui.arena.bbox(target)
        self.assertGreaterEqual(left,0)
        self.assertLessEqual(right,ui.arena.winfo_width())
        save_recordings(self.folder,recording)
        self.assertEqual(document(self.settings),dict(other_setting=17,recording_directory=str(recording),
                                                      sidebar_font_percent=200))
        _,reopened=self.window()
        self.assertEqual(reopened.font_choice.get(),200)
        self.assertEqual(reopened.heading_font.actual("size"),ui.heading_font.actual("size"))
        self.assertFalse(self.errors)

    def test_large_draft_wraps_and_remains_reachable_at_docked_widths(self):
        save_json(self.settings,{"sidebar_font_percent":"invalid"})
        root,ui=self.window(dpi=168,system_font=16)
        self.assertEqual(ui.font_percent,100)
        ui.font_menu.invoke(FONT_PERCENTS.index(200))
        cards=[dict(label="鬼王酒吞童子［火灵］",score=.68,samples=80,tag="保留两手控制与生存空间")]*3
        ui.render(dict(stage="draft",match=1,revision=1,draft=Draft(),cards=cards,public=False))
        for width,height in ((245,605),(352,605),(590,1720)):
            root.geometry(f"{width}x{height}")
            root.update()
            for control in ui.controls:
                self.assertGreater(control.winfo_width(),1)
                self.assertLessEqual(control.winfo_x()+control.winfo_width(),ui.toolbar.winfo_width())
                self.assertLessEqual(control.winfo_y()+control.winfo_height(),ui.toolbar.winfo_height())
            self.assertTrue(ui.viewport.winfo_ismapped(),root.winfo_geometry())
            self.assertTrue(all(button.winfo_ismapped() for button in ui.verdicts))
            label=ui.suggestions[-1]
            self.assertLessEqual(label.winfo_pixels(label.cget("wraplength")),label.winfo_width()-14)
            self.assertIn("生存空间",label.cget("text"))
            if width==245:
                self.assertTrue(ui.scroll.winfo_ismapped())
            ui.viewport.yview_moveto(1)
            root.update()
            self.assertLessEqual(label.winfo_rooty()+label.winfo_height(),
                                 ui.viewport.winfo_rooty()+ui.viewport.winfo_height()+1)
        self.assertFalse(self.errors)

    def test_monitor_round_trip_keeps_user_zoom_and_the_current_recommendation(self):
        from tkinter import font
        save_json(self.settings,{"sidebar_font_percent":150})
        root,ui=self.window()
        choice=dict(skill="焚天",path="1",target_key="enemy-2",score=.65,samples=75)
        view=dict(stage="battle",revision=9,match=1,slots={},side="ally",actor="鬼王酒吞童子",
                  camera="ally_near",mark={},result=dict(choices=[choice],rollouts=150))
        ui.render(view)
        root.update()
        sizes=[]
        for dpi in (168,96,168):
            ui.fonts.get_dpi=Mock(return_value=dpi)
            root.event_generate("<Configure>")
            root.update()
            caption=next(item for item in ui.arena.find_all() if ui.arena.type(item)=="text"
                         and ui.arena.itemcget(item,"text").startswith("焚天"))
            caption_font=font.Font(root=root,font=ui.arena.itemcget(caption,"font"))
            sizes.append((font.nametofont("TkDefaultFont",root=root).metrics("linespace"),
                          ui.heading_font.metrics("linespace"),caption_font.metrics("linespace")))
            self.assertEqual(ui.last_revision,9)
            self.assertEqual(ui.font_choice.get(),150)
        self.assertEqual(sizes[0],sizes[2])
        self.assertTrue(all(large>small for large,small in zip(sizes[0],sizes[1])))
        self.assertEqual(document(self.settings),{"sidebar_font_percent":150})
        self.assertFalse(self.errors)


if __name__=="__main__":
    unittest.main()
