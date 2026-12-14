"""Local battle regressions for incomplete rails, shielded teams and review."""
import base64
import unittest
from random import Random
from types import SimpleNamespace

import cv2 as cv
import numpy as np

from action_evaluator import _TurnPolicy, _play, _policy, gust_risk, legal_actions, sample_battle
from coach_capsules import shield_strip
from coach_casts import LiveCasts
from coach_gust import read_queue
from coach_skills import SkillMenu
from coach_state import BattleAdvisor, observed_slots, vital
from coach_ui import review_context, review_no_target, review_skills
from decision_evidence import BUTTON_X
from decision_public_icons import _views
from draft_advisor import Draft
from live_pipeline import LiveTurns, active_banner
from match_actions import shown_command, compare_command
from policy_weights import DEFAULT_WEIGHTS
from test_live_coach import advisor


def situation():
    a=advisor()
    d=Draft(("鬼王酒吞童子","禅心云外镜","御怨般若","龙珏","神无月"),
            ("鬼王酒吞童子","神无月","石长姬","禅心云外镜","阎魔"),commander="源赖光")
    row=dict(turn=11,match_id=12,side="ally",timestamp=13.,actor="御怨般若",actor_slot="ally-5",
             rail=[dict(side="enemy",unit="石长姬",y=.11),dict(side="enemy",unit="神乐",y=.6),
                   dict(side="ally",unit="御怨般若",y=.7)],rail_front=("enemy","神乐"),
             orbs={"ally":6,"enemy":5},hannya_ready=True)
    slots=observed_slots(row,d,a)
    for k,s in slots.items():
        s.update(life="alive",hp=1.,shield=.5 if k.startswith("enemy") else 0.,registered=True,identity=True)
    row["slots"]=list(slots.values())
    return BattleAdvisor(a),row,d,slots,"ally-5",{}


class TurnEvidence(unittest.TestCase):
    def test_catalog_review_is_independent_of_live_subset(self):
        item=dict(actor="御怨般若",recommended=dict(skill="予愿必还",skills=["恨返","予愿必还"]))
        self.assertEqual(review_skills(item),("恨返","积重难返","予愿必还"))
        self.assertTrue(review_no_target("御怨般若","积重难返"))
        self.assertFalse(review_no_target("御怨般若","予愿必还"))
        self.assertFalse(review_no_target("龙珏","飞龙行道"))
        self.assertNotIn("织梦曲",review_skills(dict(item,actor="神无月")))

    def test_dark_or_missing_art_does_not_prove_a_full_mark(self):
        im=np.zeros((480,852,3),np.uint8)
        grid=np.random.default_rng(31).integers(20,240,(32,32),dtype=np.uint8)
        ref=dict(owner="御怨般若",name="积重难返",luma_grid_b64=base64.b64encode(grid))
        menu=SkillMenu()
        check=lambda:menu.lit_button(im,"御怨般若","积重难返",2)
        self.assertFalse(check())
        menu.art=SimpleNamespace(rows=[ref],references=np.array([_views(grid)]))
        x=BUTTON_X[2]
        im[433:464,x-15:x+16]=cv.resize(grid,(52,52))[11:42,11:42,None]
        self.assertTrue(check())
        im//=3
        self.assertFalse(check())

    def test_lit_seal_opening_and_existing_field(self):
        ai,row,d,seats,actor,evidence=situation()
        def options():
            b,_,_=ai.snapshot(row,d,seats,actor,evidence)
            return b,legal_actions(b)
        b,opts=options()
        best=_policy(b,opts,DEFAULT_WEIGHTS)
        self.assertEqual((best.skill_name,best.target_key),("积重难返",None))
        _play(b,best)
        self.assertTrue(b._field.flag("enemy-5","seals_passive"))
        row["disabled_buttons"]=(2,)
        self.assertNotIn("积重难返",{o.skill_name for o in options()[1]})
        row.update(hannya_ready=False,disabled_buttons=())
        self.assertNotIn("积重难返",{o.skill_name for o in options()[1]})
        seats[actor]["hannya_masks"]=6
        b,opts=options()
        self.assertTrue(b._field.flag("enemy-5","seals_soul"))
        self.assertNotIn("积重难返",{o.skill_name for o in opts})

    def test_next_kagura_swap_and_cooldown(self):
        ai,row,d,seats,actor,evidence=situation()
        b,_,_=ai.snapshot(row,d,seats,actor,evidence)
        self.assertEqual(seats["enemy-4"]["unit"],"神乐")
        self.assertEqual(gust_risk(b),("enemy-4","enemy-5"))
        self.assertEqual(b.next_actor,actor)
        _play(b,next(o for o in legal_actions(b) if o.skill_name=="积重难返"))
        reply=_policy(b,legal_actions(b),DEFAULT_WEIGHTS)
        self.assertEqual((b.next_actor,reply.skill_name,reply.target_key),("enemy-4","通灵·疾风","enemy-5"))
        _play(b,reply)
        self.assertEqual(b.next_actor,"enemy-5")
        row["gust_cooldown"]=("enemy",)
        b,_,_=ai.snapshot(row,d,seats,actor,evidence)
        self.assertIsNone(gust_risk(b))
        row["gust_cooldown"]=()
        seats["enemy-5"]["life"]="dead"
        b,_,_=ai.snapshot(row,d,seats,actor,evidence)
        self.assertNotEqual(gust_risk(b),("enemy-4","enemy-5"))

    def test_unread_nearer_disk_and_conflicting_master(self):
        p=dict(y_norm=.45,unit="神乐",colour="red")
        unknown=dict(y_norm=.53,colour="red")
        seat=dict(slot="enemy-4")
        rail,first=read_queue(None,[p,unknown],None,[seat])
        self.assertEqual(first,("enemy",None))
        self.assertEqual(seat["unit"],"神乐")
        seat.update(unit="晴明")
        self.assertFalse(read_queue(None,[p],None,[seat])[0])
        self.assertEqual(seat["unit"],"晴明")

    def test_loadout_sampling_conserves_stone_lives_and_health_fraction(self):
        ai,row,d,seats,actor,evidence=situation()
        k="enemy-5"
        seats[k]["hp"]=.68
        b,bank,_=ai.snapshot(row,d,seats,actor,evidence)
        for seed in range(3):
            w=sample_battle(b,bank,Random(seed),seed=seed)
            kit=w._classic.by_key[k]
            self.assertAlmostEqual(w.max_hp_of(k)*4,kit.initial_max)
            self.assertAlmostEqual(w.hp_of(k)/w.max_hp_of(k),.68)
            self.assertAlmostEqual(w.shield_of(k)/w.max_hp_of(k),.5)
            kit.rescue(k)
            self.assertEqual(kit.flowers,3)
            self.assertAlmostEqual(w.hp_of(k),w.max_hp_of(k))

    def test_secondary_strip_and_mirror_estimate_priorities(self):
        im=np.zeros((480,852,3),np.uint8)
        im[119:122,200:251]=200
        self.assertIsNone(shield_strip(im,200,120))
        im[125:127,202:234]=(172,204,168)
        self.assertEqual(shield_strip(im,200,120),.5)
        ai,row,d,seats,actor,evidence=situation()
        casts=LiveCasts()
        k="enemy-5"
        s=seats[k]
        s.update(shield=None)
        event=dict(turn=9,confirmed=True,actor="禅心云外镜",skill="万法皆空",side="enemy")
        casts.track_effects(row,seats,[event])
        self.assertEqual(vital(s,"shield"),(.5,"估算"))
        b,_,_=ai.snapshot(row,d,seats,actor,evidence)
        layer=b._field.shields[k][0]
        self.assertEqual((layer.name,layer.clock_owner,layer.turns),("神镜庇佑","enemy-1",2))
        s["shield"]=.13
        self.assertEqual(vital(s,"shield"),(.13,"当前读条"))
        for stamp,hp in [(15.,.8),(16.,.42)]:
            row.update(timestamp=stamp)
            seats[k]=dict(slot=k,unit="石长姬",registered=True,hp=hp)
            casts.track_effects(row,seats,[event])
        self.assertEqual(vital(seats[k],"shield"),(None,None))

    def test_live_banner_reconciliation_and_manual_diagnostics(self):
        turns=LiveTurns(4)
        turns.turn=3
        turns.side="enemy"
        turns.publish(24,"banner")
        text=active_banner(dict(kind="skill",name="通灵疾风",side="enemy",localized_to_bar=True,score=.97),
                           [("通灵·疾风","神乐","技能",None)],24)
        turns.confirm_titles([text])
        self.assertTrue(turns.events[-1]["confirmed"])
        self.assertEqual((turns.events[-1]["actor"],turns.events[-1]["skill"]),("神乐","通灵·疾风"))
        turns.actor="龙珏"
        turns.turn=4
        turns.publish(29,"banner")
        turns.confirm_titles([dict(text,frames=[29])])
        self.assertFalse(turns.events[-1]["confirmed"])
        diag=dict(gust=dict(side="enemy",unit="石长姬"),seal_ready=True)
        rec=shown_command(dict(stage="battle",side="ally",turn=6,result=dict(unit="御怨般若",
            diagnostics=diag,choices=[dict(skill="积重难返",effect_scope="field")])))
        corrected=compare_command(rec,dict(turn=6,actor="御怨般若",side="ally",skill="积重难返",
                                           command_target={"mode":"no_unit_choice"}))
        self.assertEqual(corrected["comparison"],"same")
        self.assertIn("石长姬",review_context(corrected))
