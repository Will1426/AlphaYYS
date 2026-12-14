"""Deterministic fixtures for opposing portraits, OCR and causal KO decisions."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from coach_enemy import EnemyCasts, matches, red_current, current_holder
from coach_field import FriendlyLife
from coach_impacts import Opening
from coach_queue import mirror_rim, QueueFaces, disk


def battlefield():
    return np.zeros((480,852,3), np.uint8)


def seat(key, unit, **kw):
    return dict(slot=key,unit=unit,identity=True,**kw)


class EnemyEvidenceTests(TestCase):
    def setUp(self):
        self.vision=EnemyCasts()
        self.frame=battlefield()
        self.vocab={"鬼面":[("鬼面","阎魔","普攻",None)],
                    "夺魂":[("夺魂","阎魔","被动",None)],
                    "亡者裁决":[("亡者裁决","大夜摩天阎魔","普攻",None)],
                    "怨魂重压":[("怨魂重压","阎魔","技能",None)]}
        self.holder=("enemy-6","阎魔",334)
        self.title=("鬼面",.98,(240,156,290,176))

    def tick(self, t, titles=(), hp=1., **kw):
        r=dict(timestamp=t,scene="battle",turn=3,slots=[
            seat("enemy-6","阎魔",position=(266,131)),
            seat("ally-1","天照",registered=True,hp=hp)],**kw)
        with patch("coach_enemy.current_holder",return_value=self.holder):
            self.vision.observe(self.frame,r,None,self.vocab,titles)
        return r.get("enemy_cast")

    def test_two_portrait_frames_and_a_strong_command_once(self):
        self.assertIsNone(self.tick(1,[self.title]))
        cast=self.tick(1.25,hp=.8,orbs={"ally":0})
        self.assertEqual((cast["timestamp"],cast["observed_at"],cast["skill"]),(1,1.25,"鬼面"))
        self.assertEqual(cast["coincident_drops"],["ally-1"])
        self.assertNotIn("command_target",cast)
        self.assertNotIn("spent",cast)
        self.assertIsNone(self.tick(1.5,[self.title]))

    def test_weak_ocr_requires_another_frame(self):
        title=("鬼面",.88,self.title[2])
        self.tick(1,orbs={"enemy":5})
        self.assertIsNone(self.tick(1.25,[title,title]))
        self.assertEqual(self.tick(1.5,[title],orbs={"enemy":2})["spent"],3)

    def test_no_banner_never_invents_an_attack(self):
        self.tick(1)
        self.assertIsNone(self.tick(1.25,hp=.5))
        self.assertIsNone(self.tick(1.5,hp=.1))

    def test_mirror_panel_and_time_gap_cancel_evidence(self):
        self.tick(1,[self.title])
        self.assertIsNone(self.tick(1.25,panel=True))
        self.assertIsNone(self.tick(1.5))
        self.tick(3,[self.title])
        self.assertIsNone(self.tick(4))

    def test_holder_change_discards_stale_title(self):
        self.tick(1,[self.title])
        self.holder=("enemy-6","阎魔",319)
        self.assertIsNone(self.tick(1.25))
        self.assertTrue(self.tick(1.5,[self.title])["raised"])

    def test_extra_turn_same_portrait_needs_fresh_double_title(self):
        def observe(i, shown, turn):
            row=dict(timestamp=i/4,turn=turn)
            self.vision.vote(row,self.holder,{"鬼面":.99} if shown else {})
            return row.get("enemy_cast")
        self.assertIsNone(observe(0,True,1))
        self.assertIsNotNone(observe(1,True,1))
        for i in range(2,21):
            self.assertIsNone(observe(i,True,2))  # no gap
        for i in range(21,30):
            self.assertIsNone(observe(i,False,2))
        self.assertIsNone(observe(30,True,2))
        cast=observe(31,True,2)
        self.assertEqual((cast["timestamp"],cast["observed_at"]),(7.5,7.75))
        for i in range(32,51):
            self.assertIsNone(observe(i,i>=48,2))  # same turn

    def test_competing_spells_abstain(self):
        self.tick(1)
        self.assertIsNone(self.tick(1.25,[self.title,("怨魂重压",.99,self.title[2])]))

    def test_ignore_ally_passive_wrong_owner_and_far_caption(self):
        self.tick(1)
        self.assertIsNone(self.tick(1.25,[("夺魂",.99,self.title[2]),
            ("亡者裁决",.99,self.title[2]),("鬼面",.99,(220,310,250,330))]))

    def test_split_name_needs_one_line(self):
        left=("怨魂",.99,(232,157,264,175))
        right=("重压",.99,(262,157,296,175))
        self.assertIn("怨魂重压",matches("阎魔",self.vocab,[left,right],(266,132)))
        self.assertFalse(matches("阎魔",self.vocab,[left,("重压",.99,(262,183,296,201))],(266,132)))

    def test_mirror_large_and_waiting_rims(self):
        f=self.frame
        f[276:306,805:835]=(42,104,151)
        self.assertEqual(mirror_rim(f,"ally"),"ally")
        f[276:306,805:820]=(43,55,153)
        self.assertIsNone(mirror_rim(f,"ally"))
        self.assertIsNone(mirror_rim(f,"enemy"))
        f[310:358,796:844]=(43,55,153)
        self.assertTrue(red_current(f,334))
        f[310:358,796:844]=(42,104,151)
        self.assertFalse(red_current(f,334))

    def test_mirror_current_requires_verified_identity(self):
        q=QueueFaces()
        f=self.frame
        f[310:358,796:844]=(38,53,144)
        f[318:350,804:836]=np.random.default_rng(48).integers(0,255,(32,32,3),dtype=np.uint8)
        art=disk(f,820,334,17)[None,:]
        q.cards={"ally-3":art,"enemy-6":art}
        row={"slots":[seat("ally-3","阎魔"),seat("enemy-6","阎魔")]}
        self.assertEqual(current_holder(f,row,q),self.holder)
        row["slots"][0]["unit"]="鬼王酒吞童子"
        self.assertIsNone(current_holder(f,row,q))

    def test_opening_consumes_at_confirmation_never_backfills(self):
        opening=Opening()
        event=dict(turn=1,actor="阎魔",side="enemy",confirmed=True,skill="鬼面",
                   timestamp=0,observed_at=.25)
        for i in range(3):
            r=dict(scene="battle",timestamp=i*.25,slots=[],turn=1,referee_laps=0)
            if i==1:
                r["enemy_cast"]=event
            if i==2:
                r["actions"]=[dict(event,turn=2)]
            opening.observe(self.frame,r)
        self.assertEqual([len(s["casts"]) for _,s in opening.samples],[0,1,0])
        self.assertFalse(opening.hits)


class JointLifeTests(TestCase):
    def setUp(self):
        self.f=FriendlyLife()
        self.f.formation.layout=0
        self.f.formation.points={"ally":[],"enemy":[]}
        self.f.formation.anchors={"ally":{3:(395,249)},
            "enemy":{1:(554,140),2:(477,127),3:(397,165),4:(397,130)}}
        self.groups={s:{i:(x,y,1.,170) for i,(x,y) in a.items()}
                     for s,a in self.f.formation.anchors.items()}
        self.frame=battlefield()
        self.key="ally-2"
        self.seat=seat(self.key,"禅心云外镜",life="unknown")
        self.row=dict(panel=True,panel_owner=True,actor_slot="ally-3",camera="ally_near",
                      picks={"ally":{1:"禅心云外镜"},"enemy":{1:"神无月"}},
                      slots=[self.seat],rail_witness=["enemy-1","enemy-3","ally-4","enemy-5"])
        self.f.state[self.key]=dict(hp=.14,verified_xy=(261,273),seen=True,last_ok=2.,
                                    last_portrait=1.,dead=False,hits=0)

    def tick(self,t):
        self.row.update(timestamp=t)
        self.f._joint_losses(self.frame,self.row,self.groups,t,"stable",())

    def test_four_views_and_distant_wounded_lane(self):
        for t in [16.,16.25,16.5]:
            self.tick(t)
            self.assertEqual(self.seat["life"],"unknown")
        self.tick(16.75)
        self.assertEqual(self.seat["life"],"dead")

    def test_downgraded_defeat_still_needs_independent_geometry(self):
        for j in range(4):
            self.f._joint_losses(self.frame,self.row,self.groups,15+j*.25,
                                 "stable",{self.key:"alive"})
        self.assertEqual(self.seat["life"],"unknown")
        for j in range(4):
            self.f._joint_losses(self.frame,self.row,self.groups,16+j*.25,
                                 "stable",{self.key:"defeated"})
            self.assertEqual(self.seat["life"],"dead" if j==3 else "unknown")

    def test_reappearance_or_cut_resets_confirmation(self):
        for t in [16.,16.25,16.5]:
            self.tick(t)
        self.row["rail_witness"].append(self.key)
        self.tick(16.75)
        self.row["rail_witness"].pop()
        self.tick(17.)
        self.row["camera"]="enemy_near"
        self.tick(17.25)
        self.row["camera"]="ally_near"
        self.tick(17.5)
        self.assertEqual(self.seat["life"],"unknown")

    def test_displaced_opponents_or_fresh_full_hp_veto(self):
        self.groups["enemy"][1]=(556,180,1.,160)
        for t in [16.,16.25,16.5,16.75]:
            self.tick(t)
        self.groups["enemy"][1]=(554,140,1.,160)
        self.f.state[self.key]["hp"]=1.
        for t in [17.,17.25,17.5,17.75]:
            self.tick(t)
        self.assertNotIn("joint_ko",self.row)

    def test_badge_does_not_override_a_returning_holder(self):
        self.f.badge_history[self.key]=(1.,"禅心云外镜")
        self.f.state[self.key]["rail_dispute"]=True
        for t in [16.,16.25,16.5,16.75]:
            self.tick(t)
        self.assertEqual(self.seat["life"],"unknown")

    def test_away_flank_needs_central_tail_and_repeated_waiting_order(self):
        self.key="enemy-6"
        self.seat.update(slot=self.key,unit="雪御前")
        self.f.state[self.key]=self.f.state.pop("ally-2")
        home={1:(110,330),2:(261,280),3:(395,252),5:(530,276)}
        self.groups={"ally":{i:(x,y,1.,170) for i,(x,y) in home.items()},"enemy":{}}
        self.f.survey={3:(7.,0,(396,131),.12,home),6:(7.,0,(236,126),.18,home)}
        self.row["rail_witness"]=["ally-1","ally-2","ally-4","ally-5","ally-1"]
        for j in range(16):
            self.tick(16+j*.25)
        self.assertNotIn("joint_ko",self.row)
        with patch("coach_field.critical_tail",side_effect=lambda f,p:p==(396,131)):
            for j in range(13):
                self.tick(20+j*.25)
        self.assertEqual(self.row["joint_ko"],[self.key])

    def test_central_commander_is_not_a_flank_but_any_other_enemy_vetoes(self):
        self.key="enemy-2"
        self.seat.update(slot=self.key,unit="神无月")
        self.f.state[self.key]=self.f.state.pop("ally-2")
        home={1:(110,330),2:(261,280),3:(395,252),5:(530,276)}
        self.groups={"ally":{i:(x,y,1.,170) for i,(x,y) in home.items()},"enemy":{}}
        self.f.survey={3:(7.,0,(396,131),.12,home),2:(7.,0,(484,139),.18,home)}
        order=["ally-1","ally-2","ally-4","ally-5","ally-1"]
        with patch("coach_field.critical_tail",side_effect=lambda f,p:p==(396,131)):
            for enemy in ("enemy-3","enemy-6","enemy-2","enemy-4"):
                self.row["rail_witness"]=order+[enemy]
                for j in range(12):
                    self.tick(16+j*.25)
                self.tick(19)
                self.assertEqual("joint_ko" in self.row,enemy=="enemy-4")
