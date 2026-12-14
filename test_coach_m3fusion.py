"""Deterministic, synthetic M3 evidence and abstention checks (no video or live DB)."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np

from coach_queue import QueueFaces, PICK_SEAT
from coach_release import pulse_landing, selected_skill, staggered_flare, ManualRelease
from coach_reactive import ReactiveGear, diamond
from coach_impacts import classify, native_lane, native_view, native_numbers
from coach_field import FriendlyLife
from equipment_icons import inner_vector


def held(name="龙珏", cycles=5):
    seat=dict(slot="ally-6",life="alive",unit=name,identity=True,registered=False)
    return [dict(t=t,tip=(692,370),lights=[0,0,25],row=dict(
        slots=[seat.copy()],camera="ally_near",actor="神无月",
        rail_blink=dict(index=7,slot="ally-6",unit=name,cycles=cycles,returned=t-.12)))
        for t in (1.,1.25,1.5)]


class Fusion(unittest.TestCase):
    def test_covered_holder_needs_point_and_fresh_vote(self):
        samples=held()
        def go():
            return pulse_landing(samples,samples[-1],"ally",None,None,QueueFaces())
        self.assertEqual(go()["unit"],"龙珏")
        samples[-1]["tip"]=(142,370)
        self.assertIsNone(go())
        samples[-1]["tip"]=(692,370)
        for s in samples:
            s["row"]["rail_blink"]["returned"]=-1
        self.assertIsNone(go())

    def test_conflict_wrong_side_and_short_flash(self):
        s=held(cycles=2)
        def go(side="ally",ring=None,closing=None):
            return pulse_landing(s,s[-1],side,ring,closing,QueueFaces())
        self.assertIsNone(go())
        self.assertIsNone(go("enemy",(685,368)))
        self.assertEqual(go(ring=(685,368))["slot_id"],"ally-6")
        self.assertIsNone(go(ring=(685,368),closing={"index":6}))
        s[0]["row"]["rail_blink"]["slot"]="ally-1"
        self.assertIsNone(go(ring=(685,368)))

    def test_never_override_death_or_disputed_owner(self):
        for veto in (dict(life="dead"),dict(hp=0),dict(conflict=True),dict(unit="其他")):
            s=held()
            s[-1]["row"]["slots"][0].update(veto)
            self.assertIsNone(pulse_landing(s,s[-1],"ally",None,None,QueueFaces()))

    def test_pulse_does_not_generate_action_from_hover(self):
        reader=ManualRelease()
        turns=SimpleNamespace(events=[],hz=4)
        for s in held():
            r=dict(s["row"],scene="battle",panel=True,side="ally",release_owner=True,timestamp=s["t"])
            reader.observe(np.zeros((480,852,3),np.uint8),r,turns,object(),QueueFaces())
        self.assertFalse(turns.events)
        self.assertIsNone(reader.closed)

    def test_staggered_chevrons_and_vetoes(self):
        s=held()
        s[1]["lights"]=[0,0,0]
        self.assertEqual(staggered_flare(s,s[-1]),(3,True,False))
        s[-1]["row"]["disabled_buttons"]=[3]
        self.assertIsNone(staggered_flare(s,s[-1]))
        s[-1]["row"]["disabled_buttons"]=[]
        s[1]["lights"]=[26,0,0]
        self.assertIsNone(staggered_flare(s,s[-1]))

    def test_default_path_does_not_hide_transformation(self):
        name="鬼王酒吞童子"
        skills=[dict(name=n,scope="enemy",slot=1) for n in ("焚天","烈焰焚天")]
        catalog=SimpleNamespace(skills={name:skills})
        row=dict(actor=name,disabled_buttons=[3],skill_paths={"焚天":"1"})
        def name_for(history):
            h=[dict(frame=i,actor=name,side="ally",skill=x,confirmed=True) for i,x in enumerate(history)]
            return selected_skill(row,1,catalog,h,10)["name"]
        self.assertEqual(name_for([]),"焚天")
        self.assertEqual(name_for(["天火怒焱"]),"烈焰焚天")
        self.assertEqual(name_for(["天火怒焱","烈焰焚天"]),"烈焰焚天")
        self.assertEqual(name_for(["天火怒焱","烈焰焚天","烈焰焚天"]),"焚天")
        row["disabled_buttons"]=[]
        self.assertEqual(name_for(["天火怒焱"]),"焚天")


class Portraits(unittest.TestCase):
    def test_rail_does_not_need_full_menu_or_register_a_new_card(self):
        face=QueueFaces()
        f=np.zeros((480,852,3),np.uint8)
        r=dict(scene="battle",panel=True,side="ally",actor="人",actor_slot="ally-6",
               button_check=True,turn=4,phase="waiting",slots=[])
        with patch.object(face,"first",return_value=("enemy","敌人","enemy-5")),patch.object(face,"bind_owner") as bind:
            a=dict(r,timestamp=1.)
            face.observe(f,a)
            self.assertNotIn("rail_front",a)
            b=dict(r,timestamp=1.25)
            face.observe(f,b)
            self.assertEqual(b["rail_front"],("enemy","敌人"))
            bind.assert_not_called()
            for flag in ("auto","skill_conflict","nonstandard"):
                c=dict(r,timestamp=1.5,**{flag:True})
                face.observe(f,c)
                self.assertNotIn("rail_front",c)

    def test_mirror_uses_reliable_rim_and_same_owner_only(self):
        face=QueueFaces()
        keys=[f"{side}-{PICK_SEAT[1]}" for side in ("enemy","ally")]
        face.cards=dict.fromkeys(keys,np.array([[1.,0.]]))
        r=dict(picks=dict(enemy={1:"同名"},ally={1:"同名"}))
        with patch("coach_queue.disk",return_value=np.array([1.,0.])),patch("coach_queue.rim_camp") as rim, \
             patch("coach_queue.client_name",return_value=None),patch("coach_queue.local_faces",return_value={}):
            rim.return_value=None
            self.assertIsNone(face.first(None,r))
            rim.return_value="enemy"
            self.assertEqual(face.first(None,r),("enemy","同名",keys[0]))
            r["picks"]["ally"][1]="别名"
            self.assertIsNone(face.first(None,r))


class Gear(unittest.TestCase):
    def test_diamond_needs_cap_and_three_sides(self):
        im=np.zeros((100,100,3),np.uint8)
        im[23:37,45:55]=(211,158,40)
        self.assertFalse(diamond(im,50,50))
        pts=np.array([[50,32],[68,50],[50,68],[32,50]],np.int32)
        cv.polylines(im,[pts],True,(200,200,150),2)
        self.assertTrue(diamond(im,50,50))
        im[:34]=0
        self.assertFalse(diamond(im,50,50))

    def test_two_piece_winner_never_promotes_runner_up(self):
        im=np.zeros((180,210,3),np.uint8)
        im[56:75,87:113]=(221,175,42)
        im[66:102,82:118]=np.random.default_rng(7).integers(0,255,(36,36,3),np.uint8)
        v=inner_vector(im[66:102,82:118])
        art=SimpleNamespace(classes={"土蜘蛛","奉海图"},vectors=np.stack([v,.74*v]),
                            names=np.array(["土蜘蛛","奉海图"]))
        with patch("coach_reactive.diamond",return_value=True):
            self.assertIsNone(ReactiveGear.match(im,100,100,art))
            art.names=art.names[::-1]
            self.assertEqual(ReactiveGear.match(im,100,100,art)[0],"奉海图")

    def test_audit_carries_the_anchor_not_the_new_unregistered_position(self):
        geo=ReactiveGear()
        s=dict(slot="enemy-5",unit="孔雀明王",identity=True,position=[340,122],registered=True)
        r=dict(slots=[s],timestamp=1)
        with patch.object(geo,"match",return_value=("奉海图",.91)):
            geo.observe(None,r,None)
            r["timestamp"]=1.25
            s.update(registered=False,position=[386,222])
            geo.observe(None,r,None)
        self.assertEqual(r["gear_events"][0]["anchor"],(340,122))
        self.assertEqual(r["gear_events"][0]["previous"],(1,340,122))


class NativeEvidence(unittest.TestCase):
    def test_native_mapping_excludes_outer_canvas(self):
        image=np.zeros((960,1704,3),np.uint8)
        tile=native_view(image,(43,24,766,432))
        self.assertEqual(tile.shape,(864,1532,3))
        self.assertTrue(np.shares_memory(tile,image))
        self.assertIsNone(native_view(image,(-2,0,852,480)))
        self.assertIsNone(native_view(image[::2,::2],(0,0,852,480)))

    def test_thin_shield_unknown_and_clear_are_distinct(self):
        img=np.zeros((960,1704,3),np.uint8)
        self.assertEqual(native_lane(img,[300,100]),(None,None))
        img[196:205,536:664]=(32,46,192)
        guard,fill=native_lane(img,[300,100])
        self.assertFalse(guard)
        self.assertGreater(fill,.96)
        img[209,536:551]=(180,225,149)
        self.assertIs(native_lane(img,[300,100])[0],True)

    def test_middle_cover_needs_real_crit_with_four_clear_edges(self):
        key="enemy-1"
        w=[]
        for i,hp in enumerate((1,1,.9,.8,.8)):
            w.append((i*.25,dict(laps=0,roster=set(),extra=False,blocked=False,orbs={},
                seats={key:dict(hp=hp,native_fill=hp,shield=None if i==2 else 0,unit="目标"),
                       "ally-1":dict(hp=1,unit="百羽凤凰火")},
                numbers=[(key,True,"7821")] if i==2 else [],
                casts=[(1,"ally","百羽凤凰火","唤羽")] if i==1 else [])))
        go=lambda: classify(w,key,1,.8)[1]
        self.assertIsNone(go())
        w[2][1]["native_crit"]={key}
        self.assertIsNotNone(go())
        w[2][1]["seats"][key]["native_shield"]=True
        self.assertIsNone(go())
        w[2][1]["seats"][key]["native_shield"]=False
        w[0][1]["seats"][key]["shield"]=None
        self.assertIsNone(go())
        w[0][1]["seats"][key].update(shield=0,native_fill=.8)
        self.assertIsNone(go())

    def test_sparse_lanes_do_not_use_stale_hidden_or_healthy_bars(self):
        life=FriendlyLife()
        for k,hp in [(1,.21),(2,1.),(6,.1)]:
            life.state[f"ally-{k}"]=dict(seen=True,dead=False,xy=(103,262),last_ok=3.,hp=hp)
        life.formation.anchors["ally"]={3:(395,249)}
        groups=dict(ally={3:(395,249,.8,60)},enemy={1:(),2:()})
        r=dict(picks=dict(ally={2:"人"}),panel=True,actor_slot="ally-3",
               slots=[dict(slot=k,identity=True) for k in life.state])
        with patch.object(life,"_displaced",return_value=False),patch("coach_field.partial",return_value=False):
            for t in range(24,34):
                life._late_casualties(None,r,groups,t/4,.25,"stable")
        self.assertTrue(life.state["ally-1"]["dead"])
        self.assertFalse(life.state["ally-2"]["dead"])
        self.assertFalse(life.state["ally-6"]["dead"])


class CausalChecks(unittest.TestCase):
    def test_post_append_deque_can_evict_trigger_but_not_extend_it(self):
        owner="鬼王酒吞童子"
        catalog=SimpleNamespace(skills={owner:[dict(name=x,scope="enemy",slot=1)
                   for x in ("焚天","烈焰焚天")]})
        def cast(n,skill):
            return dict(actor=owner,skill=skill,confirmed=True,frame=n,side="ally")
        first=cast(10,"天火怒焱")
        second=cast(20,"烈焰焚天")
        panel=dict(actor=owner,skill_paths={"焚天":"1"},disabled_buttons=[3],actions=[first,second])
        current=cast(30,None)
        self.assertEqual(selected_skill(panel,1,catalog,[second,current],30)["name"],"烈焰焚天")
        self.assertEqual(selected_skill(panel,1,catalog,[dict(second,confirmed=False),current],30)["name"],"焚天")
        self.assertEqual(selected_skill(panel,1,catalog,[second,cast(30,"烈焰焚天")],40)["name"],"焚天")

    def test_sparse_evidence_only_after_actor_and_once_per_current_frame(self):
        life=FriendlyLife()
        r=dict(timestamp=2.,scene="battle",actor_slot=None)
        life.pending_lanes=({},2.,.25,"stable")
        with patch.object(life,"_late_casualties") as f:
            r.update(actor_slot="ally-3")
            life.settle_sparse(None,r,("ally-5",))
            life.settle_sparse(None,r,("ally-5",))
            f.assert_called_once_with(None,r,{},2.,.25,"stable",declared=("ally-5",))
            life.pending_lanes=({},2.,.25,"stable")
            r.update(timestamp=2.25)
            life.settle_sparse(None,r)
            self.assertEqual(f.call_count,1)

    def test_rail_witness_or_holder_change_restarts_absence(self):
        def missing(witness=False,switched=False,declared=()):
            f=FriendlyLife()
            f.state["ally-1"]=dict(seen=True,dead=False,xy=(103,262),last_ok=3.,hp=.13)
            f.formation.anchors["ally"]={3:(395,249)}
            bars=dict(ally={3:(395,249,.8,60)},enemy={1:(),2:()})
            r=dict(picks=dict(ally={1:"队友"}),panel=True,slots=[dict(slot="ally-1",identity=True)])
            with patch.object(f,"_displaced",return_value=False),patch("coach_field.partial",return_value=False):
                for t in range(24,34):
                    r.update(actor_slot="ally-4" if switched and t>=28 else "ally-3",
                             rail_witness=["ally-1"] if t==28 and witness else [])
                    f._late_casualties(None,r,bars,t/4,.25,"stable",declared)
            return f.state["ally-1"]["dead"]
        self.assertTrue(missing())
        self.assertFalse(missing(witness=True))
        self.assertFalse(missing(switched=True))
        self.assertFalse(missing(declared=("ally-1",)))

    def test_large_picker_needs_one_strong_identification(self):
        from coach_blink import identify
        row=dict(slots=[dict(slot="enemy-4",unit=None)])
        faces=SimpleNamespace(cards={})
        with patch("coach_blink.commander_faces",return_value={"神乐":np.array([[.764]])}):
            view=np.ones((1,1))
            self.assertIsNone(identify(view,faces,"enemy",row,large=True))
            self.assertIsNone(identify(view,faces,"enemy",row,large=True,corroborate="晴明"))
            self.assertIsNone(identify(view,faces,"enemy",row,large=False,corroborate="神乐"))
            self.assertEqual(identify(view,faces,"enemy",row,large=True,corroborate="神乐"),("enemy-4","神乐"))

    def test_native_digits_need_unambiguous_seat_and_real_ink(self):
        img=np.zeros((960,1704,3),np.uint8)
        img[188:236,530:662]=(20,27,200)
        for a in range(546,635,12):
            img[192:228,a:a+5]=(52,217,255)
        rec=lambda crops: ([("7821",.98) for _ in crops],0.)
        seats={"enemy-1":dict(position=(300,100))}
        def read():
            return native_numbers(img,seats,["enemy-1"],rec)
        self.assertTrue(read()[0]["crit"])
        # Simulate a well-read inner group with the first digit split off.
        img[193:226,531:536]=(52,217,255)
        self.assertFalse(read()[0]["whole_number"])
        self.assertFalse(read()[0]["crit"])
        img[193:226,531:536]=(20,27,200)
        seats["enemy-2"]=dict(position=(320,114))
        self.assertEqual(read(),[])
        seats.pop("enemy-2")
        img[img[:,:,0]==52]=255
        self.assertEqual(read(),[])

    def test_multi_hit_total_is_not_a_single_confirmed_hit(self):
        from coach_impacts import simple_multiplier
        self.assertIsNone(simple_multiplier("三尾狐","红颜怒发"))
        self.assertIsNone(simple_multiplier("因幡辉夜姬","寂光映月"))
