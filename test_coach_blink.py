"""Deterministic tests for temporal selection, ambiguous targets and negative evidence."""
from types import SimpleNamespace
import sys
from unittest.mock import Mock, patch
import unittest
import numpy as np

from coach_blink import RailWitness, _pulses, rail_crop, identify, release_gap
from coach_queue import QueueFaces
from coach_release import (blink_target, central_target, without_pointer, beam,
                           paired_flare, ManualRelease, point_target)
from coach_session import StableLife
from coach_field import FriendlyLife, critical_tail
from live_capture import WGC
from live_life import SeatLife
from coach_capsules import Formation, LAYOUTS, associate

def pulses(gaps, hz=30, *, neighbour=False, different=False):
    rng = np.random.default_rng(17)
    base = rng.integers(0, 255, (8,20,20,3)).astype(np.float32)
    frames = np.repeat(base[None], hz*2, axis=0)
    for j,(start,end) in enumerate(gaps):
        frames[start:end,3] = 106.
        if neighbour:
            frames[start:end,4] = 106.
        if different:
            frames[end:,3] = np.roll(base[3], 3*(j+1), axis=0)
    return _pulses(np.arange(len(frames))/hz, frames)


def seat(i, name=None, pos=None, **updates):
    return dict(dict(slot=f"enemy-{i}",unit=name,identity=bool(name),registered=bool(pos),
                     position=pos,life="alive",hp=.6 if pos else None),**updates)


def sample():
    return dict(t=2.,tip=(434,200),frame=np.zeros((480,852,3),np.uint8),
                row=dict(actor="出手者",camera="ally_near",
                         rail_blink=dict(slot="enemy-4",unit="神乐",cycles=3,returned=1.7),
                         slots=[seat(3,"前排",(432,149)),seat(4,"神乐",(432,125))]))


class Pulses(unittest.TestCase):
    def test_short_repeated_loss_at_native_and_capture_rates(self):
        self.assertEqual(pulses([(32,37),(41,46),(50,54)])[:2], (3,3))
        self.assertEqual(pulses([(17,19),(22,24)],15)[:2], (3,2))

    def test_sparse_fallback_needs_repetition(self):
        self.assertEqual(pulses([(3,4),(6,7)],4)[:2],(3,2))
        self.assertIsNone(pulses([(4,5)],4))

    def test_moving_queue_cut_and_overlay_are_not_a_selection(self):
        gaps = [(32,37),(41,46)]
        self.assertIsNone(pulses(gaps,neighbour=True))
        self.assertIsNone(pulses(gaps,different=True))
        self.assertIsNone(pulses([(14,18),(47,52)]))
        self.assertIsNone(pulses([(26,27),(34,35)]))
        self.assertIsNone(pulses([(29,35),(39,60)]))

    def test_witness_rejects_unregistered_frames_and_clears_on_owner_switch(self):
        witness = RailWitness()
        self.assertIsNone(rail_crop(np.zeros((100,100,3),np.uint8)))
        im = sample()["frame"]
        for t in (1.,1.,.9):
            witness.push(rail_crop(im),t)
        self.assertEqual(len(witness.samples),1)
        row = dict(timestamp=1.,scene="battle",side="ally",actor="甲",panel=True,panel_owner=True)
        for t in (1.,1.25):
            witness.observe(im,dict(row,timestamp=t),QueueFaces())
        self.assertEqual(len(witness.history),2)
        witness.observe(im,dict(row,actor="乙",timestamp=1.5),QueueFaces())
        self.assertEqual(len(witness.history),1)
        witness.observe(im,dict(row,auto=True),QueueFaces())
        self.assertFalse(witness.history)

    def test_capture_copies_only_rail_between_full_frames(self):
        factory = Mock()
        handlers = {}
        factory.return_value.event.side_effect=lambda f:handlers.update({f.__name__:f})
        frame = SimpleNamespace(frame_buffer=np.full((480,852,4),100,np.uint8))
        with patch.dict(sys.modules,windows_capture=SimpleNamespace(WindowsCapture=factory)):
            capture = WGC(1,4,coach=True)
        try:
            capture.rail_box=((480,852),(0,0,852,480))
            with patch("live_capture.time.monotonic",side_effect=[i/30 for i in range(30)]):
                for _ in range(30):
                    handlers["on_frame_arrived"](frame,None)
            self.assertEqual(len(capture.strips),15)
            self.assertEqual(capture.strips[-1][1].shape,(250,45,3))
            self.assertTrue(factory.call_args.kwargs["cursor_capture"])
            self.assertLess(capture.latest[0],.8)
        finally:
            capture.close()


class Identity(unittest.TestCase):
    def test_same_commander_on_both_sides_needs_rim(self):
        faces = QueueFaces()
        vector = np.array([[1.,0.]])
        with patch('coach_blink.commander_faces',return_value={"神乐":vector}):
            self.assertEqual(identify(vector,faces,"enemy",{}),("enemy-4","神乐"))
            self.assertEqual(identify(vector,faces,"ally",{}),("ally-4","神乐"))
            self.assertIsNone(identify(vector,faces,None,{}))
            self.assertIsNone(identify(vector,faces,"enemy",{"slots":[seat(4,"晴明")]}))

    def test_identical_cards_do_not_select_first(self):
        q = QueueFaces()
        v = np.array([[1.,0.]])
        q.cards = {"enemy-5":v,"enemy-1":v}
        with patch('coach_blink.commander_faces',return_value={}):
            self.assertIsNone(identify(v,q,"enemy",{}))
            q.cards.pop("enemy-1")
            self.assertEqual(identify(v,q,"enemy",{"picks":{"enemy":{3:"控制"}}}),("enemy-5","控制"))
            self.assertIsNone(identify(v,q,"ally",{}))

    def test_overlapping_central_positions_need_both_signals(self):
        s=sample()
        self.assertEqual(blink_target(s,"enemy",(423,199),QueueFaces())["slot_id"],"enemy-4")
        for side,ring in (("ally",(423,199)),("enemy",None),("enemy",(490,199))):
            self.assertIsNone(blink_target(s,side,ring,QueueFaces()))
        for tip in ((250,199),(650,180)):
            self.assertIsNone(blink_target(dict(s,tip=tip),"enemy",tip,QueueFaces()))
        s["t"]+=1.
        self.assertIsNone(blink_target(s,"enemy",(423,199),QueueFaces()))

    def test_actual_death_conflict_and_wrong_name_are_vetoes(self):
        for changes in (dict(life="dead"),dict(conflict=True),dict(hp=0.),dict(unit="晴明")):
            s=sample()
            s["row"]["slots"][1].update(changes)
            self.assertIsNone(blink_target(s,"enemy",(423,199),QueueFaces()))

    def test_disappearing_upper_picker_and_separate_front_ring(self):
        s=sample()
        q=QueueFaces()
        post=s["frame"].copy()
        def choose(disk, picker, ring,tip):
            s["tip"]=tip
            with patch("coach_release._large_faces",side_effect=lambda f:[] if f is post else disk), \
                 patch("coach_release._large_id",return_value=("enemy-4","神乐")):
                return central_target([dict(s,t=1.75),s],s,post,"enemy",ring,picker,q)
        self.assertEqual(choose([(476,46),(436,72)],True,None,(484,37))["slot_id"],"enemy-4")
        self.assertIsNone(choose([(476,46),(436,72)],True,None,(460,54)))
        self.assertEqual(choose([(424,76)],False,(421,206),(425,208))["unit"],"前排")
        self.assertIsNone(choose([(424,76)],False,(420,156),(425,162)))
        self.assertIsNone(choose([],False,(421,206),(425,208)))


class DisputedLife(unittest.TestCase):
    def test_lane_death_revoked_without_fabricating_revival_or_hp(self):
        reader=FriendlyLife()
        reader.state["enemy-4"]=dict(dead=True,gap=6.,hits=0,seen=True)
        life=StableLife()
        life.confirmed["enemy-4"]="dead"
        s=seat(4,"神乐",life="dead",life_proof="lane")
        row=dict(slots=[s],rail_witness=["enemy-4"],timestamp=3.)
        reader.verify_rail(row)
        self.assertEqual(life.update({"enemy-4":s},row),{"enemy-4"})
        self.assertEqual(s["life"],"unknown")
        self.assertFalse(s.get("revival_seen"))
        self.assertIsNone(s["hp"])
        self.assertFalse(reader.state["enemy-4"]["dead"])

    def test_explicit_or_zero_hp_death_and_other_slots_are_untouched(self):
        for seat_changes, declared, key in [({},{"enemy-4"},"enemy-4"),({"hp":0.},(),"enemy-4"),
                                            ({"conflict":True},(),"enemy-4"),({},(),"ally-4")]:
            s=seat(4,"神乐",life="dead",life_proof="lane",**seat_changes)
            reader=FriendlyLife()
            reader.state["enemy-4"]=dict(dead=True,gap=6.,hits=0)
            reader.verify_rail(dict(slots=[s],rail_witness=[key]),declared)
            self.assertEqual(s["life"],"dead")
            self.assertTrue(reader.state["enemy-4"]["dead"])


class ReleaseFallback(unittest.TestCase):
    def test_single_gap_needs_same_face_still_neighbours_and_dense_timing(self):
        rng = np.random.default_rng(21)
        base = rng.integers(0,255,(8,20,20,3),dtype=np.uint8)
        frames = np.repeat(base[None],31,axis=0)

        def gap(data, step=1):
            return release_gap([(i/30,data[i]) for i in range(0,31,step)],1.)

        frames[18:22,3] = 110
        self.assertEqual(gap(frames), (3,22/30))
        self.assertIsNone(gap(frames,5))
        for start,end,disk in [(18,22,4),(24,28,5)]:
            altered = frames.copy()
            altered[start:end,disk] = 110
            self.assertIsNone(gap(altered))
        frames[19:22] = base
        self.assertIsNone(gap(frames))
        frames[22:,3] = base[2]
        self.assertIsNone(gap(frames))

    def test_beam_rejects_competing_columns(self):
        frame = sample()["frame"]
        self.assertIsNone(beam(frame,"enemy"))
        frame[:155,396:455] = 207
        self.assertAlmostEqual(beam(frame,"enemy")[0],425,delta=3)
        frame[:155,490:549] = 207
        self.assertIsNone(beam(frame,"enemy"))

    def test_chevrons_need_two_adjacent_uncontested_enabled_observations(self):
        def votes(seq, disabled=()):
            return paired_flare([dict(row=dict(disabled_buttons=disabled),lights=s) for s in seq])
        mark = [9,33,7]
        self.assertEqual(votes([mark,mark]), (2,True,False))
        self.assertIsNone(votes([mark,mark],(2,)))
        self.assertIsNone(votes([mark,[3,5,1],mark]))
        self.assertIsNone(votes([mark,mark,[40,31,5]]))
        self.assertIsNone(votes([[26,25,7]]*2))

    def test_no_cursor_needs_independent_ring_and_anchored_overlap(self):
        a,b = sample(),sample()
        for x in (a,b):
            x["tip"] = None
            x["row"].pop("rail_blink")
        hint = dict(slot="enemy-3",unit="前排")
        def read(gap):
            return without_pointer([a,b],a["frame"],"enemy",gap,QueueFaces())
        with patch("coach_release.beam",return_value=(432.,0.)), \
             patch("coach_release.ring_fade",return_value=(432,198)) as ring:
            self.assertIsNone(read(None))
            self.assertEqual(read(hint)[0]["slot_id"],"enemy-3")
            self.assertIsNone(read(dict(hint,slot="ally-3")))
            b["row"]["rail_blink"] = dict(slot="enemy-4",unit="神乐")
            self.assertIsNone(read(hint))
            b["row"].pop("rail_blink")
            a["tip"] = (432,197)
            self.assertIsNone(read(hint))
            a["tip"] = None
            b["row"]["slots"][0]["hp"] = 0
            self.assertIsNone(read(hint))
            b["row"]["slots"][0]["hp"] = .53
            ring.return_value = None
            self.assertIsNone(read(hint))

    def test_no_draft_beam_needs_two_stable_noncentral_registered_seats(self):
        a,b = sample(),sample()
        for x in (a,b):
            x["tip"] = None
            x["row"].pop("rail_blink")
            x["row"]["slots"] = [seat(2,pos=(510,141))]
        def read():
            return without_pointer([a,b],a["frame"],"enemy",None,QueueFaces())
        with patch("coach_release.beam",return_value=(510.,0.)), \
             patch("coach_release.ring_fade",return_value=(510,190)):
            self.assertEqual(read()[0],dict(slot_id="enemy-2",side="enemy",mode="select_unit"))
            a["row"]["slots"][0]["position"] = (460,141)
            self.assertIsNone(read())

    def test_hover_and_cancel_without_closed_turn_do_not_assign_target(self):
        reader, q = ManualRelease(),QueueFaces()
        frame = sample()["frame"]
        turns = SimpleNamespace(events=[],hz=4)
        row = dict(scene="battle",actor="出手者",side="ally",panel=True,panel_owner=True,
                   rail_blink=dict(slot="enemy-4",unit="神乐",cycles=3,returned=1.7))
        with patch("coach_release.pointer",return_value=(434,200)) as cursor:
            for i in range(12):
                reader.observe(frame,dict(row,timestamp=i/4,panel=i<9),turns,object(),q)
            self.assertFalse(cursor.called)
        self.assertEqual(turns.events,[])


class ObstructedHealth(unittest.TestCase):
    def test_sliver_on_bright_field_is_only_a_veto(self):
        frame = np.full((480,852,3),177,np.uint8)
        frame[131:134,555:616] = [22,38,55]
        frame[131:134,558:563] = [50,65,145]
        self.assertFalse(critical_tail(frame,(554,131)))
        frame[131:134,564:569] = [171,201,233]
        self.assertTrue(critical_tail(frame,(554,131)))
        self.assertFalse(critical_tail(frame,(554,145)))
        frame[131:134,579:616] = 166
        self.assertFalse(critical_tail(frame,(554,131)))

    def test_cut_in_does_not_erase_a_verified_death(self):
        reader = FriendlyLife()
        for flags,declared,expected in [({},{},"unknown"),({},{"ally-6":"dead"},"dead"),
                 ({"life_proof":"lane"},{},"dead"),({"hp":0},{},"dead")]:
            one = dict(dict(slot="ally-6",life="dead"),**flags)
            reader.verify_rail(dict(panel=True,slots=[one]),declared)
            self.assertEqual(one["life"],expected)


class DepthAndRelease(unittest.TestCase):
    def test_close_pair_survives_return_to_camera_but_not_ambiguous_depth(self):
        points = [(394,138,1.,170),(396,156,.7,174)]
        bars = associate(points,LAYOUTS[0],"enemy")
        self.assertEqual({i:v[1] for i,v in bars.items()},{3:156,4:138})
        saved = {i:v[:2] for i,v in bars.items()}
        self.assertFalse(associate([(395,147,.5,173)],LAYOUTS[0],"enemy",saved))
        self.assertFalse(associate(points[:1],LAYOUTS[0],"enemy"))
        f = Formation()
        f.layout = 0
        flank = {1:(554,131,1.,155),2:(482,145,.5,150),6:(231,134,.6,150)}
        f.anchors["enemy"]={**saved,**{i:v[:2] for i,v in flank.items()}}
        f._recover_depth([],bars)
        f.anchors["enemy"]={}
        lone = list(flank.values())+points[:1]
        self.assertNotIn(4,f._recover_depth(lone,{1:flank[1],2:flank[2]}))
        after = f._recover_depth(lone,flank)
        self.assertIn(4,after)
        self.assertNotIn(3,after)

    def test_camera_move_cannot_revive_a_dead_centre_from_a_generic_projection(self):
        f = FriendlyLife()
        f.state["enemy-3"]=dict(seen=False,hits=0,dead=True)
        s = seat(3,"前排",(430,137),hp=.63)
        f._apply(dict(slots=[s]))
        self.assertEqual(s["life"],"dead")
        self.assertFalse(s["registered"])
        self.assertIsNone(s["hp"])

    def test_elapsed_panel_time_cannot_kill_the_covered_ally(self):
        tracker = Mock()
        tracker.snapshot.return_value = dict(camera_view="ally_near",
            slots=[dict(slot_id="ally-"+i,side="ally",unit=i) for i in ("1","2","6")])
        tracker.menu_refs = {}
        life = SeatLife(4)
        rng = np.random.default_rng(23)
        frame = rng.integers(0,230,(480,852,3),dtype=np.uint8)
        bars=[dict(slot_id="ally-"+i,registered=True,hp_px=35) for i in ("1","2","6")]
        queue = [dict(unit="1"),dict(unit="2")]
        for i in range(21):
            life.update(tracker,i*.25,frame,bars if not i else bars[:2],queue,queue[0],
                        dict(kind="stable"),dict(panel=i<14),[])
            if i<20:
                tracker.observe_occupant.assert_not_called()
        tracker.observe_occupant.assert_called_once_with("ally","ally-6","defeated")

    def test_zoom_between_two_disappearances_needs_a_real_final_return(self):
        rng = np.random.default_rng(87)
        base = rng.integers(0,255,(8,20,20,3),dtype=np.uint8)
        frames = np.repeat(base[None],31,axis=0)
        frames[7:20,2] = 111
        def read():
            return release_gap([(i/30,image) for i,image in enumerate(frames)],1.)
        self.assertIsNone(read())
        frames[11:16,2] = np.roll(base[2],3,axis=0)
        self.assertEqual(read(),(2,20/30))
        frames[20:,2] = np.roll(base[2],4,axis=1)
        self.assertIsNone(read())

    def test_point_target_vetoes_zero_even_before_ko_confirmation(self):
        row = dict(slots=[seat(2,"右侧",(512,143),hp=0)])
        self.assertIsNone(point_target(row,"enemy",(510,187),(514,192),QueueFaces()))

    def test_switched_skill_can_be_confirmed_by_payment_without_a_target(self):
        def check(cost_after):
            reader, faces = ManualRelease(), QueueFaces()
            action = dict(frame=4,turn=1,actor="甲",side="ally",basis="manual_panel_closed")
            turns = SimpleNamespace(events=[action],hz=4)
            catalog = SimpleNamespace(skills={"甲":[dict(name="技能",cost=3,slot=3,scope="enemy")]})
            # A previous selection and the last pair disagree. No pointer or lane.
            with patch("coach_release._flare",side_effect=[32,0,0,32,0,0,0,0,31,0,0,31]):
                for i in range(6):
                    row=dict(scene="battle",actor="甲",timestamp=i/4,side="ally",panel=i<4,
                             panel_owner=True,command_count=3,slots=[],orbs={"ally":6 if i<4 else cost_after})
                    frame = np.full((480,852,3),28 if i<4 else 135,np.uint8)
                    reader.observe(frame,row,turns,catalog,faces)
            return action
        self.assertNotIn("confirmed",check(6))
        action = check(3)
        self.assertEqual(action["skill"],"技能")
        self.assertNotIn("command_target",action)


class ReturningCamera(unittest.TestCase):
    def setUp(self):
        self.life = FriendlyLife()
        self.life.formation.layout = 0
        self.anchors = {i+1:p for i,p in enumerate(LAYOUTS[0]["ally"])}
        self.item = dict(seen=True, dead=False, hp=.32, last_ok=2., gap=0., hits=8, xy=self.anchors[6])
        self.life.state["ally-6"] = self.item
        self.life._remember_flanks(0,self.anchors,4.)
        self.item.update(seen=False,hits=0)
        self.item.pop("xy")
        self.neighbours = {k:(x,y,1.,180) for k,(x,y) in self.anchors.items() if k!=6}

    def test_missing_wounded_flank_needs_every_other_lane_same_view_and_recent_evidence(self):
        back = self.life._returned_flank
        self.assertEqual(back(self.item,self.neighbours,21.), self.anchors[6])
        self.assertIsNone(back(self.item,self.neighbours,35.))
        self.assertIsNone(back(self.item,{i:v for i,v in self.neighbours.items() if i!=1},21.))
        self.life.formation.layout = 1
        self.assertIsNone(back(self.item,self.neighbours,21.))
        self.life.formation.layout = 0
        x,y,h,q = self.neighbours[2]
        self.neighbours[2] = x,y-26,h,q
        self.assertIsNone(back(self.item,self.neighbours,21.))

    def test_no_ko_during_cut_in_then_confirm_and_allow_three_sightings(self):
        f=self.life
        frame=np.zeros((480,852,3),np.uint8)
        def step(i,menu=False):
            row=dict(slots=[dict(slot="ally-6")],timestamp=i/4,camera="ally_near",panel=menu)
            f.update(frame,row,[])
            return row["slots"][0]
        groups={"ally":self.neighbours,"enemy":{}}
        with patch.object(f.formation,"observe",return_value=(groups,True)):
            for i in range(40,54):
                self.assertNotEqual(step(i,True).get("life"),"dead")
            for i in range(54,67):
                self.assertNotEqual(step(i).get("life"),"dead")
            self.assertEqual(step(67)["life"],"dead")
            self.neighbours[6] = (*self.anchors[6],.6,170)
            self.assertEqual(step(68)["life"],"dead")
            self.assertEqual(step(69)["life"],"dead")
            self.assertTrue(step(70)["revival_seen"])
            self.assertNotIn("return_view",self.item)

    def test_unbound_skill_menu_does_not_imply_revival_after_camera_switch(self):
        self.item["dead"]=True
        s=dict(slot="ally-6",life="dead",life_proof="lane",registered=False)
        row=dict(panel_owner=True,actor="队友",actor_slot="ally-6",slots=[s],picks={"ally":{}})
        self.life.actor(row)
        self.assertEqual(row["actor"],"队友")
        self.assertIsNone(row["actor_slot"])
        self.assertEqual(s["life"],"unknown")
        self.assertIsNone(s["hp"])

    def test_single_generic_registration_does_not_clear_a_disputed_knockout(self):
        self.item.update(rail_dispute=True,hits=0)
        s=dict(slot="ally-6",life="alive",registered=True,hp=.27,shield=.1,position=[706,354])
        self.life.verify_rail(dict(slots=[s]))
        self.assertEqual((s["life"],s["hp"],s["shield"],s["registered"]),("unknown",None,None,False))
        self.item.update(hits=3)
        s.update(life="alive",life_proof="lane",hp=.34,registered=True)
        self.life.verify_rail(dict(slots=[s]))
        self.assertEqual((s["life"],s["hp"],s["registered"]),("alive",.34,True))
