import unittest
from types import SimpleNamespace
from turn_geometry import guard_intercept,lock_commanders
from attention_evidence import resolve_target


def sample(f,guard_x,guard_hp,rear_hp,side="enemy",pan=False):
    def seat(slot,x,y,hp,name):
        return {"slot_id":slot,"side":side,"xy":[x,y],"hp_ratio":hp,"registered":bool(slot),"unit":name,
                "name_source":"registered","track_px":65}
    rows=[seat(f"{side}-1" if guard_x==100 else None,guard_x,100,guard_hp,"甲"),
          seat(f"{side}-4",206,95,rear_hp,"神乐"),seat(f"{side}-3",340,140,.9,"丙")]
    return {"frame":f,"seats":rows,"scene_motion":{"kind":"camera_pan" if pan else "stable"}}


class GeometryTest(unittest.TestCase):
    def test_interceptor_and_stationary_rear(self):
        rows=[sample(3,100,.85,.92),sample(6,100,.85,.92),sample(9,191,.70,.78),sample(12,100,.69,.77)]
        g=guard_intercept(rows,8,"ally",3,30)
        self.assertEqual((g["protector"],g["primary"]),("甲","神乐"))
        read={"kind":"damage_share","name":"援护","geometry":g}
        self.assertEqual(resolve_target("enemy","ally","乙",[],[read],None,[8])[1]["unit"],"神乐")
        self.assertIsNone(resolve_target("all_enemies","ally","乙",[],[read],None,[8])[1])
        self.assertIsNone(guard_intercept(rows,8,"enemy",3,30))
        for bad in [rows[:2]+[sample(9,191,.85,.78),rows[3]],rows[:2]+[sample(9,191,.70,.78,pan=True),rows[3]],rows[:3]]:
            self.assertIsNone(guard_intercept(bad,8,"ally",3,30))

    def test_master_by_match_and_camp_and_no_future_input(self):
        cat=SimpleNamespace(units={n:{"role":"onmyoji"} for n in ("神乐","晴明")},skills={})
        raw={"fps":30,"turns":[],"reads":[],"samples":[{"frame":4,"match_id":mid,"seats":[
            {"side":s,"slot_id":f"{s}-4","unit":"错名"} for s in ("ally","enemy")]} for mid in (1,2)]}
        report={"matches":[{"match_id":1,"confirmed_masters":{"ally":"晴明","enemy":"神乐"}}]}
        locks=lock_commanders(raw,report,cat)
        self.assertEqual(len(locks),2)
        self.assertEqual([s["unit"] for s in raw["samples"][0]["seats"]],["晴明","神乐"])
        self.assertTrue(all(s["identity_retrospective"] for s in raw["samples"][0]["seats"]))
        self.assertTrue(all(s["unit"] is None for s in raw["samples"][1]["seats"]))
