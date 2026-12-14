"""Regression cases for rail-driven attribution, including abstention and causal boundaries."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sqlite3
import unittest

import numpy as np

from attention_clock import RailClock, pair_panels, side_of
from attention_evidence import affected_seats, ask_queue, basic_candidate, bursts, resolve_target, review
from attention_readouts import SoulArt
from catalog import DEFAULT_DB as INSTALLED_DB
from test_public_catalog import catalog_path

DEFAULT_DB = catalog_path()
from decision_tiers import candidate_action
from replay_titles import action_dictionary


def face(col,v,y=.68):
    return {"x":820,"y":int(y*479),"y_norm":y,"radius":24,"colour":col,"unit":None,
            "vector":np.asarray(v,dtype=np.float32)}


def slot(name="甲",side="enemy",k="E1",hp=60,shield=None,num=1):
    return {"side":side,"slot_id":k,"unit":name,"generation":1,"name_source":"draft_floor",
            "xy":[342,200],"view":"ally_near","registered":True,"hp_px":hp,"shield_px":shield,
            "shield_row":7,"status_cells":num}


def hit(name,k,sigs,side="enemy"):
    return {"side":side,"slot_id":k,"unit":name,"bound":True,"name_source":"draft_floor","xy":[10,10],
            "signals":[{"type":kind,"frame":f,"confirmed_frame":f+1,"magnitude":v,"registered":True}
                       for kind,f,v in sigs]}


class ClockTest(unittest.TestCase):
    def test_referee_is_the_enlarged_red_hexagon_in_the_current_rail_position(self):
        import cv2 as cv
        from battle_hud import current_referee
        ranks=[[826,140],[826,185],[826,223]]
        offsets=np.array([[0,-24],[21,-12],[21,12],[0,24],[-21,12],[-21,-12]])
        def draw(colour,center=(826,320),scale=1,circle=False):
            image=np.zeros((480,852,3),np.uint8)
            if circle:
                cv.circle(image,center,24,colour,3)
            else:
                cv.polylines(image,[np.rint(np.asarray(center)+scale*offsets).astype(np.int32)],True,colour,3)
            return image
        red=(8,10,146)
        current=current_referee(draw(red),ranks)
        self.assertIsNotNone(current)
        self.assertEqual(current[:2],(826,320))
        for other in (draw(red,circle=True),draw((10,190,230)),draw(red,(826,180),.51),draw(red,(580,320))):
            self.assertIsNone(current_referee(other,ranks))
        self.assertIsNone(current_referee(draw(red),ranks+[[826,366]]))

    def test_referee_separates_adjacent_enemy_turns_and_has_no_unit_cast(self):
        from battle_hud import REFEREE_NAME
        from attention_clock import reconcile_clock
        from attention_pipeline import integrate
        clock=RailClock(30,.38)
        for f in range(0,60,3):
            p=face("red",[1,0])
            if 15<=f<24:
                p.update(action_class="duel_referee",vector=None,colour=None)
            clock.track([p],f)
            clock.step(f,p,1)
        rows=clock.finish(descriptors=True)
        self.assertEqual([(r.get("action_class"),side_of(r)) for r in rows],
                         [(None,"enemy"),("duel_referee",None),(None,"enemy")])
        panel={"time_s":.6,"match":{"match_id":1},"state":{"before":{"time_s":.5}},
               "decision_evidence":{"button_geometry":[{"slot":1}]}}
        merged=reconcile_clock(rows,[panel],30,[(0,60)])
        judge=next(r for r in merged if r.get("action_class")=="duel_referee")
        self.assertEqual((judge["start_frame"],judge["end_frame"]),(15,24))
        self.assertNotIn("manual_frame",judge)
        raw=dict(fps=30,turns=[judge],samples=[],reads=[],hud_frames=[],sample_step=3,
                 matches_opening={},soul_names=0,soul_icons=0)
        report={"events":[panel],"duration_s":2}
        catalog=SimpleNamespace(skills={},soul_names=set())
        evidence=integrate(report,raw,catalog)
        turn=evidence["turns"][0]
        self.assertEqual((turn["executor"],turn["phase"],turn["control_mode"]),(REFEREE_NAME,"system_turn","system"))
        self.assertIsNone(turn["release_frame"])
        self.assertFalse(turn["counted_turn"])
        self.assertEqual(report["events"],[])
        self.assertEqual(report["rejected_panel_proposals"][0]["reason"],"duel_referee")
        self.assertFalse(evidence["ask_me"])
        self.assertEqual(candidate_action({"attention_proof":turn["proof"]},catalog,{}),(None,["non_manual_execution"]))

    def test_animation_reconnects_but_camp_and_second_input_split(self):
        from attention_clock import reconcile_clock
        def turn(a,b,col):
            return {"start_frame":a,"end_frame":b,"last_frame":b-1,"match_id":1,"names":{},
                    "colours":{col:4},"descriptor":np.array([1.,0.]),"unseen_intervals":[]}
        def panel(t):
            return {"time_s":t,"match":{"match_id":1},"decision_evidence":{"button_geometry":[{"slot":1}],"panel_closure":{}}}
        a,b=turn(0,30,"red"),turn(60,100,"red")
        one=reconcile_clock([a,b],[],30,[(0,150)])
        self.assertEqual(len(one),1)
        self.assertEqual(one[0]["unseen_intervals"],[[30,60]])
        self.assertEqual(len(reconcile_clock([turn(0,30,"red"),turn(60,100,"blue")],[],30,[(0,150)])),2)
        two=reconcile_clock([turn(0,50,"blue"),turn(65,120,"blue")],[panel(1),panel(3)],30,[(0,150)])
        self.assertEqual([r["manual_frame"] for r in two if "manual_frame" in r],[30,90])
        self.assertTrue(all(x["end_frame"]<=y["start_frame"] for x,y in zip(two,two[1:])))

    def test_short_interval_cannot_publish_a_release_in_the_next_turn(self):
        from attention_pipeline import clear_unobserved_release
        clock={"turn_id":"1/20","start_frame":20,"end_frame":26,"release_frame":30,"fps":30.}
        turn={**clock,"proof":{"clock":dict(clock)}}
        event={"input_origin":"rail","attention_proof":{"clock":dict(clock)},"time_s":1.}
        self.assertEqual(clear_unobserved_release({"events":[event]},{"turns":[turn]}),1)
        self.assertIsNone(turn["release_frame"])
        self.assertIsNone(event["attention_proof"]["clock"]["release_frame"])
        self.assertAlmostEqual(event["time_s"],20/30,places=5)

    def test_both_colours_and_same_side_portrait_changes_without_panel(self):
        c=RailClock(30)
        for f,(col,v) in enumerate([("gold",[1,0,0])]*3+[("red",[0,1,0])]*4+[("red",[0,0,1])]*3):
            a=face(col,v)
            c.track([a],f)
            c.step(f,a,1)
        rows=c.finish()
        self.assertEqual([(r["start_frame"],r["end_frame"],side_of(r,{})) for r in rows],
                         [(0,3,"ally"),(3,7,"enemy"),(7,10,"enemy")])
        self.assertFalse(pair_panels(rows,[],30))

    def test_flicker_gap_and_match_boundary(self):
        c=RailClock(30)
        for f,col,v,mid in [(0,"blue",[1,0],1),(4,"blue",[1,0],1),(8,"red",[0,1],1),
                            (12,"blue",[1,0],1),(50,"blue",[1,0],2),(54,"blue",[1,0],2)]:
            a=face(col,v)
            c.track([a],f)
            c.step(f,a,mid)
        rows=c.finish()
        self.assertEqual([(r["match_id"],r["start_frame"],r["end_frame"]) for r in rows],[(1,0,13),(2,50,55)])
        self.assertIsNone(side_of({"colours":Counter(blue=6)},{}))
        self.assertEqual(side_of({"colours":Counter(blue=6)},{"blue":"ally"}),"ally")

    def test_red_and_yellow_inner_rims_identify_turn_owner_even_for_mirrors(self):
        import cv2 as cv
        from attention_clock import frame_colour
        clock=RailClock(30)
        for n in range(6):
            enemy=n<3
            portrait=np.zeros((64,64,3),np.uint8)
            cv.circle(portrait,(32,32),24,(0,0,220) if enemy else (0,220,255),-1)
            cv.circle(portrait,(32,32),18,(0,220,255) if enemy else (0,0,220),-1)
            col=frame_colour(portrait,32,32,24)
            p=face(col,[1,0])
            clock.track([p],n)
            clock.step(n,p,1)
        self.assertEqual([side_of(t) for t in clock.finish()],["enemy","ally"])
        self.assertEqual(side_of({"colours":{"gold":6}},{"gold":"enemy"}),"ally")
        self.assertIsNone(side_of({"colours":{"red":3,"gold":3}}))
        self.assertIsNone(side_of({"colours":{"gold":1}}))

    def test_rail_motion_uses_the_same_camps_as_the_current_portrait(self):
        from replay_attention import rail_effects
        rows=[{"unit":col,"colour":col,"dy_norm":dy} for col,dy in (("red",-.2),("gold",.2),("blue",0))]
        observed=rail_effects([{"frame":12,"rail":rows}])
        self.assertEqual([(e["unit"],e["side"]) for e in observed],[("red","enemy"),("gold","ally")])

    def test_positions_do_not_swap_across_a_crossing(self):
        c=RailClock(30)
        a=c.track([face("red",[1,0],.2),face("red",[0,1],.3)],10)
        b=c.track([face("red",[0,1],.21),face("red",[1,0],.36)],14)
        self.assertEqual([r["track_id"] for r in a],[b[1]["track_id"],b[0]["track_id"]])
        self.assertAlmostEqual(b[1]["dy_norm"],.16)


class EffectsTest(unittest.TestCase):
    def test_normalized_seat_survives_cut_but_pixel_scale_and_replacement_do_not(self):
        def sample(f,hp,ratio,view,xy,gen):
            return {"frame":f,"seats":[{**slot(hp=hp),"hp_ratio":ratio,"track_px":round(hp/ratio),
                                      "generation":gen,"xy":xy,"view":view}]}
        pre=[sample(f,60,.9,"ally_near",[260,252],1) for f in (6,9)]
        post=[sample(f,34,.5,"enemy_near",[527,107],1) for f in (19,22)]
        hits=affected_seats(pre+post,11,[],sample_step=3)
        self.assertEqual(hits[0]["signals"][0]["type"],"hp")
        _,target,_=resolve_target(None,"ally",None,hits,[],None,[11])
        self.assertEqual(target["unit"],"甲")
        for s in post:s["seats"][0]["hp_ratio"]=.9
        self.assertEqual(affected_seats(pre+post,11,[],sample_step=3),[])
        for s in post:s["seats"][0].update(hp_ratio=.5,generation=2)
        self.assertEqual(affected_seats(pre+post,11,[],sample_step=3),[])

    def test_ally_damage_alone_is_not_a_support_target(self):
        self.assertIsNone(resolve_target("ally","ally","甲",[hit("乙","A2",[("hp",7,30)],"ally")],[],None,[6])[1])

    def test_impossible_timer_jump_after_a_close_is_an_impact_digit(self):
        from cast_lifecycle import manual_edges
        hud = [{"frame": n, "panel": True, "countdown": 19} for n in range(3)]
        hud += [{"frame": 3, "panel": False},{"frame": 4, "panel": False, "countdown": 6}]
        self.assertEqual(list(manual_edges(hud,30)),[(3,2,"countdown_and_panel_closed")])
        hud[-1]["countdown"] = 18
        self.assertEqual(list(manual_edges(hud,30)),[])
        for row in hud[:3]:row.pop("countdown")
        self.assertEqual(list(manual_edges(hud,30)),[])

    def test_uncertain_rail_side_preserves_observed_player_selection(self):
        from attention_evidence import fuse_manual
        p={"side":"enemy","unit":"乙","slot_id":"E1","xy":[80,70],"name_source":"draft",
           "position_evidence":"observed_track","input_support":"pointer_and_disappearing_ring"}
        event={"actor":"甲","skill":"击","target_scope":"enemy","decision_evidence":{"ring_side":"enemy"},
               "pointer_target":p,"match":{"slots":[p]},"control_mode":"manual_side_unverified"}
        recipient={"unit":"丙","side":"ally","slot_id":"A1","independent_channels":["bar","new_status"]}
        proof={"actor_side":"enemy","target":recipient}
        fuse_manual(event,proof,SimpleNamespace(skills={"甲":[{"name":"击","scope":"enemy"}]}))
        self.assertEqual(event["target"]["unit"],"乙")
        self.assertEqual(proof["alternative_affected_seat"],recipient)

    def test_a_locked_commander_can_take_incidental_damage_without_being_selected(self):
        from attention_evidence import fuse_manual
        recipient={"unit":"晴明","side":"enemy","slot_id":"enemy-4","name_source":"match_commander_lock",
                   "independent_channels":["bar"]}
        proof={"actor_side":"ally","target":recipient}
        event={"decision_evidence":{}}
        fuse_manual(event,proof,SimpleNamespace(skills={}))
        self.assertIsNone(event["target"])
        self.assertEqual(proof["alternative_affected_seat"],recipient)

    def test_fuse_keeps_named_manual_input_and_rejects_group_click(self):
        from attention_evidence import fuse_manual
        p={"side":"enemy","unit":"乙","slot_id":"E1","xy":[88,77],"name_source":"draft","position_evidence":"observed_track",
           "input_support":"pointer_and_disappearing_ring"}
        event={"actor":"甲","actor_before":{"unit":"甲","side":"ally"},"skill":"击","target_scope":"enemy",
               "decision_evidence":{"ring_side":"enemy"},"pointer_target":p,"match":{"slots":[p]}}
        cat=SimpleNamespace(skills={"甲":[{"name":"击","scope":"enemy"}]})
        proof={"clock":{},"actor_side":"ally","target":None}
        fuse_manual(event,proof,cat)
        self.assertEqual(event["target"],p)
        self.assertEqual((event["actor"],event["skill"]),("甲","击"))
        self.assertEqual(proof["response_frames"],[])
        event["target_scope"]="all_enemies"
        fuse_manual(event,{"actor_side":"ally"},cat)
        self.assertIsNone(event["target"])

    def test_reaction_damage_does_not_erase_corroborated_click(self):
        from attention_evidence import fuse_manual
        p={"side":"enemy","unit":"乙","slot_id":"E1","xy":[88,77],"name_source":"draft","position_evidence":"observed_track",
           "input_support":"local_ring_changed"}
        event={"actor":"甲","actor_before":{},"skill":None,"decision_evidence":{},"pointer_target":p,"match":{"slots":[p]}}
        second={**p,"unit":"丙","slot_id":"E3","independent_channels":["bar"]}
        proof={"actor_side":"ally","target":second}
        fuse_manual(event,proof,SimpleNamespace(skills={}))
        self.assertEqual(event["target"]["unit"],"乙")
        self.assertEqual(proof["alternative_affected_seat"]["unit"],"丙")
        self.assertIn("target",proof["evidence_conflicts"])
        second["independent_channels"]=["bar","resist"]
        fuse_manual(event,{"actor_side":"ally","target":second},SimpleNamespace(skills={}))
        self.assertEqual(event["target"]["unit"],"丙")

    def test_one_visible_camp_re_registers_from_two_separated_anchors(self):
        from attention_focus import register
        seats=[{**slot(k=None),"xy":[x,165],"view":None,"registered":False,"unit":None} for x in (301,425)]
        prior={"slots":[{"bar_xy":[x,162],"slot_id":k,"camera_view":"enemy_near","side":"enemy",
                         "hp_anchor_observed":True,"unit":n,"name_source":"draft_floor","generation":1}
                        for x,k,n in ((266,"E3","甲"),(390,"E2","乙"))]}
        register(seats,prior)
        self.assertEqual([(s["slot_id"],s["unit"],s["registered"]) for s in seats],[("E3","甲",True),("E2","乙",True)])

    def test_semantic_name_is_independent_of_pixel_error_and_extras_count(self):
        from attention_audit import score
        t={"side":"enemy","unit":"甲"}
        e={"input_origin":"manual_panel","target":t,"pointer_target":{"side":"enemy","xy_852x480_video":[5,5]},
           "time_s":1,"match":{"match_id":1}}
        truth={"video_sha256":"demo","actions":[{"time_s":1,"side":"enemy","target_name":"甲","xy":[249,100]}]}
        m=score({"sha256":"demo","events":[e,{**e,"time_s":3}]},{"turns":[],"soul_triggers":[]},truth,[],[])
        self.assertEqual((m["semantic_target"]["correct"],m["semantic_target"]["nonempty"]),(1,2))
        self.assertEqual(m["pointer_32px"]["correct"],0)

    def test_shield_resist_and_new_status_without_hp_loss(self):
        samples=[{"frame":i,"seats":[slot(shield=40 if i<2 else 20,num=1 if i<2 else 2)]} for i in range(4)]
        r={"kind":"resist","side":"enemy","slot_id":"E1","frames":[2,3],"unit":"甲","status":"high-confidence"}
        hits=affected_seats(samples,2,[r])
        self.assertEqual({s["type"] for s in hits[0]["signals"]},{"shield","new_status","resist"})
        _,target,_=resolve_target("enemy","ally","乙",hits,[r],None,[0])
        self.assertEqual(target["unit"],"甲")

    def test_missing_shield_and_camera_cut_do_not_create_damage(self):
        samples=[{"frame":i,"seats":[slot(hp=60 if i<2 else 37,shield=21 if i<2 else None)]} for i in range(4)]
        for s in samples[2:]:s["seats"][0]["view"]="enemy_near"
        self.assertEqual(affected_seats(samples,2,[]),[])

    def test_guard_is_not_the_selected_target(self):
        hits=[hit("守","E1",[("hp",4,20)]),hit("主","E2",[("hp",4,12)])]
        proc={"kind":"soul","name":"薙魂","side":"enemy","slot_id":"E1","status":"high-confidence"}
        _,t,q=resolve_target("enemy","ally","攻",hits,[proc],{"slot_id":"E1"},[0])
        self.assertEqual(t["unit"],"主")
        self.assertEqual(q["status"],"high-confidence")
        proc["status"]="uncertainty"
        self.assertIsNone(resolve_target("enemy","ally","攻",hits,[proc],None,[0])[1])

    def test_splash_scope_and_friendly_target(self):
        hits=[hit("主","E1",[("hp",4,18)]),hit("溅","E2",[("hp",7,6)])]
        self.assertEqual(resolve_target("enemy","ally","攻",hits,[],{"slot_id":"E2"},[0])[1]["unit"],"主")
        self.assertEqual(resolve_target("all_enemies","ally","攻",hits,[],None,[0])[:2],
                         ({"scope":"all_enemies","unit":None},None))
        self.assertEqual(resolve_target("ally","enemy","疗",[hit("友","E2",[("healing",4,8)])],[],None,[0])[1]["unit"],"友")
        self.assertIsNone(resolve_target(None,"enemy",None,hits,[],None,[0])[1])

    def test_censored_basic_cannot_use_unknown_or_net_enemy_orbs(self):
        cat=SimpleNamespace(skills={"攻":[{"name":"普","slot":1,"kind":"普攻","scope":"enemy","cost":0}]})
        args=(cat,"攻",{"unit":"被"},[])
        self.assertEqual(basic_candidate(*args,4,4,True,True),"普")
        self.assertIsNone(basic_candidate(*args,None,None,True,True))
        self.assertIsNone(basic_candidate(*args,4,4,False,True))
        cat.skills["攻"].append({"name":"免费技","slot":2,"scope":"enemy","cost":0})
        self.assertIsNone(basic_candidate(*args,4,4,True,True))

    def test_effect_gate_accepts_named_response_without_a_pointer(self):
        target={"unit":"受","slot_id":"E1","side":"enemy","name_source":"draft_floor"}
        p={"actor":"攻","skill":"技","actor_side":"ally","actor_confirmed":True,"skill_confirmed":True,
           "scope":"enemy","skill_method":"repeated_localized_title","skill_frames":[12,15],
           "response_frames":[15,18],"target":target,
           "clock":{"start_frame":3,"state_frame":9,"release_frame":12,"end_frame":22,"fps":30}}
        e={"actor":"攻","skill":"技","attention_proof":p,"decision_evidence":{},"target":target,
           "state":{"before":{"time_s":.3}},"match":{"identity_conflicts":[]}}
        cat=SimpleNamespace(skills={"攻":[{"name":"技","scope":"enemy","kind":"技能"}]})
        self.assertIsNotNone(candidate_action(e,cat,{})[0])
        p["response_frames"]=[15,22]
        self.assertIsNone(candidate_action(e,cat,{})[0])
        p["response_frames"]=[15,18]
        p["clock"]["start_frame"]=10
        self.assertIsNone(candidate_action(e,cat,{})[0])

    def test_automatic_followup_and_conflicting_selection_abstain(self):
        p={"clock":{"start_frame":0,"state_frame":1,"release_frame":2,"end_frame":6,"fps":10},
           "actor":"攻","actor_confirmed":True,"actor_side":"ally","skill":"技","skill_confirmed":True,"skill_frames":[2,3]}
        e={"actor":"攻","skill":"技","attention_proof":p,"state":{"before":{"time_s":.1}},
           "decision_evidence":{"manual_target_rule":{"same_title_can_trigger_automatically":True}}}
        cat=SimpleNamespace(skills={"攻":[{"name":"技","scope":"self"}]})
        self.assertIn("automatic_followup_lacks_independent_selection_cue",candidate_action(e,cat,{})[1])


class DictionaryAndReviewTest(unittest.TestCase):
    def test_single_exact_soul_needs_observed_spatial_support(self):
        r={"frame":4,"kind":"soul","name":"火灵","raw":"火灵","score":.92,"box":[105,118,145,140],
           "side":"enemy","slot_id":"E2","unit":None,"registered":False,"channel":"source_popup_text",
           "opening":True,"localized_to_bar":True,"seat_xy":[126,109]}
        self.assertEqual(bursts([r],30)[0]["support"],"single_exact_at_observed_seat")
        for change in ({"localized_to_bar":False},{"raw":"火您"},{"score":.91},{"channel":"icon"}):
            self.assertEqual(bursts([{**r,**change}],30)[0]["status"],"uncertainty")

    def test_soul_flash_persists_when_unknown_seat_becomes_registered(self):
        r={"frame":2,"kind":"soul","name":"钟灵","raw":"钟灵","score":.90,"box":[110,112,145,133],
           "side":"enemy","slot_id":None,"unit":None,"registered":False,"channel":"banner","opening":False}
        out=bursts([r,{**r,"frame":5,"slot_id":"E3","unit":"甲","registered":True}],30)
        self.assertEqual([(x["slot_id"],x["unit"],x["support"]) for x in out],[("E3","甲","repeated_exact")])

    def test_ask_bbox_maps_to_source_and_labels_context_only_settlement(self):
        from attention_questions import question_context
        q={**review("御魂",[("火灵",.95)],[12],.95,True),"evidence_box":[100,100,130,118],
           "peak_frame":12,"turn_id":None,"match_id":1}
        a={"fps":30,"turns":[],"review_items":[q]}
        report={"events":[],"duration_s":5,"source_size":[1704,960],"viewport":{"xywh":[0,0,852,480]}}
        item,=question_context(a,report)
        self.assertEqual(item["bbox"],[200,200,260,236])
        self.assertLess(item["keyframes"]["before"],item["keyframes"]["highlight"])
        self.assertLess(item["keyframes"]["highlight"],item["keyframes"]["settlement"])
        self.assertEqual(item["keyframe_evidence"]["settlement"],"context")

    def test_catalog_names_and_optional_icon_view(self):
        words=action_dictionary(DEFAULT_DB,read_only=DEFAULT_DB != INSTALLED_DB)
        names={k for k,v in words.items() if any(row[2]=="御魂" for row in v)}
        self.assertEqual(len(names),70)
        self.assertTrue({"蚌精","薙魂","共潜","火灵","针女","地藏像","返魂香"}<=names)
        self.assertEqual(set(SoulArt(DEFAULT_DB).names),names)
        with TemporaryDirectory() as temp:
            path=Path(temp)/"empty.sqlite"
            sqlite3.connect(path).close()
            self.assertIsNone(SoulArt(path).read(np.zeros((16,16,3),np.uint8)))

    def test_two_native_frames_at_same_location_or_independent_channels(self):
        base={"side":"enemy","slot_id":"E1","box":[40,40,65,54],"unit":"受","registered":True,
              "channel":"banner","kind":"soul","name":"木魅","score":.96,"opening":False,"raw":"木魅","frame":2}
        self.assertEqual(bursts([base,base],30)[0]["status"],"uncertainty")
        self.assertEqual(bursts([base,{**base,"frame":6}],30)[0]["status"],"high-confidence")
        self.assertEqual(len(bursts([base,{**base,"side":"ally","frame":6}],30)),2)
        self.assertEqual(bursts([{**base,"channel":"icon","raw":None}]*3,30)[0]["status"],"uncertainty")

    def test_all_low_fields_plus_twenty_percent_calibration_when_available(self):
        items=[review("目标",[],[i]) for i in range(8)]+[review("御魂",[("火灵",.96)],[i],.96,True) for i in range(7)]
        result=ask_queue(items)
        self.assertEqual(Counter(q["calibration_probe"] for q in result),{False:8,True:2})
        self.assertTrue(all(q["frame_numbers"] and q["candidates"] for q in result))
        self.assertEqual(result,ask_queue(items))


if __name__=="__main__":
    unittest.main()
