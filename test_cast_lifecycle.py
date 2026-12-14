import unittest
from cast_lifecycle import observed_lifecycle, rigid_bar_shift

def hud(n,panel=False,timer=None,**extra):
    return {"frame":n,"panel":panel,"countdown":timer,**extra}

def result(rows,side="ally",manual=10,reads=()):
    return observed_lifecycle(rows,[],reads,side,manual,30,5)

class LifecycleTest(unittest.TestCase):
    def test_exact_cast_and_wait(self):
        rows=[hud(8,True,17),hud(9,True,17),hud(10),hud(11)]
        self.assertEqual(result(rows)["release_frame"],10)
        self.assertIsNone(result(rows[:2])["release_frame"])
        self.assertEqual(result([hud(8,True),hud(9,True),hud(10),hud(11)])["release_frame"],10)

    def test_player_panel_on_red_rail_records_input_without_promoting_ordinary_manual_action(self):
        rows=[hud(8,True),hud(9,True),hud(10),hud(11)]
        self.assertEqual(result(rows,"enemy")["control_mode"],"manual_side_unverified")
        self.assertIsNone(result(rows,"enemy",None)["release_frame"])
        rows[0]["controlled_enemy"]=True
        self.assertEqual(result(rows,"enemy")["control_mode"],"controlled_enemy")

    def test_panel_proof_key_survives_basic_skill_search(self):
        from types import SimpleNamespace
        from replay_attention import interpret
        turns=[{"match_id":1,"start_frame":0,"end_frame":20,"colours":{"gold":3},"names":{"甲":3},
                "manual_frame":10,"unseen_intervals":[]}]
        base={"fps":30,"sample_step":3,"turns":turns,"matches_opening":{},"soul_names":0,"soul_icons":0,
              "samples":[{"frame":f,"match_id":1,"seats":[],"rail":[],"orbs":None} for f in (3,6,10,13)],
              "hud_frames":[hud(8,True),hud(9,True),hud(10),hud(11)],"scans":[],"reads":[]}
        event={"time_s":10/30,"match":{"match_id":1,"roster":{"ally":["甲"]}},"actor_before":{"unit":"甲","side":"ally"},
               "state":{"before":{"time_s":.2}},"actor":"甲","decision_evidence":{"selected_slot":3},"target":None}
        report={"events":[event],"matches":[]}
        _,proofs=interpret(base,report,SimpleNamespace(units={},skills={},soul_names=set()))
        self.assertEqual(set(proofs),{0})
        self.assertEqual(proofs[0]["clock"]["phase"],"cast")

    def test_special_interfaces(self):
        self.assertEqual(result([hud(9,exit_dialog=True),hud(10)])["phase"],"exit_dialog")
        rows=[hud(8,toggle="自动",auto_cards=["妖术","普攻"]),hud(9),hud(10,True,20)]
        self.assertEqual(result(rows)["phase"],"auto_to_manual")

    def test_enemy_starts_at_first_observed_impact(self):
        reads=[{"frames":[8],"kind":"number","localized_to_bar":True},{"frames":[10],"kind":"skill","side":"enemy","status":"high-confidence"}]
        life=result([hud(1),hud(10)],"enemy",None,reads)
        self.assertEqual((life["release_frame"],life["impact_frame"]),(8,8))
        self.assertIsNone(result([hud(1)],"enemy",None)["release_frame"])

    def test_quick_input_wait_and_postturn_damage(self):
        for rows in ([hud(8,True),hud(9,True),hud(10,False,14),hud(11)],
                     [hud(8),hud(9,True),hud(10),hud(11)]):
            self.assertIsNone(result(rows)["release_frame"])
        waiting=[hud(n) for n in range(0,401,5)]
        passive=[{"kind":"number","frames":[12],"localized_to_bar":True},
                 {"kind":"skill","frames":[15],"side":"enemy","status":"high-confidence","active_title":False}]
        self.assertIsNone(result(waiting,"enemy",None,passive)["release_frame"])
        title={"kind":"skill","frames":[390],"side":"enemy","status":"high-confidence"}
        life=result(waiting,"enemy",None,passive+[title])
        self.assertEqual(life["release_frame"],390)
        self.assertEqual(life["stages"][1],{"stage":"waiting","start":0,"end":390})

    def test_repeated_proposals_cannot_split_visible_holder(self):
        from attention_clock import reconcile_clock
        holder={"start_frame":0,"end_frame":300,"last_frame":299,"match_id":1,"names":{},
                "colours":{"gold":3},"unseen_intervals":[]}
        panels=[{"time_s":t,"match":{"match_id":1},"decision_evidence":{"button_geometry":[1]}} for t in (1,4,8)]
        rows=[hud(118,True),hud(119,True),hud(120),hud(121)]
        turns=reconcile_clock([holder],panels,30,[(0,300)],rows)
        self.assertEqual([(t["start_frame"],t["end_frame"],t["manual_frame"]) for t in turns],[(0,300,120)])

    def test_all_bars_pan(self):
        old={"ally":[(30,90,36),(140,105,24)],"enemy":[(80,20,36),(170,30,28)]}
        new={k:[(x+18,y-7,w) for x,y,w in v] for k,v in old.items()}
        self.assertEqual(rigid_bar_shift(old,new)["delta_xy"],[18.,-7.])
        self.assertIsNone(rigid_bar_shift(old,old))
