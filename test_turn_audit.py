"""Synthetic review fixtures. No game database, OCR, memory or GUI."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import turn_audit as audit


def truth(**changes):
    data = {k: "" for k in audit.FIELDS}
    data.update(片段="A", 编号="A01", 出手秒="5", 行动者="甲", 可选键="13", 实际施法="技能",
                实际点选="敌/乙", 我方白盾="不可判", 敌方白盾="有", 行动条下一位="我/丙", 鬼火="0")
    return dict(data, **changes)


HEAD = {"片段":"A", "编号":"A", "核验":"待核", "我方阴阳师":"神乐", "敌方阴阳师":"源赖光"}
PRE = {"行动者":"甲", "可选键":"13", "我方阴阳师":"神乐", "鬼火":"0", "行动条下一位":"我/?"}
HIT = {"t":5, "事件行动者":"甲", "实际施法":"技能", "可归档":True, "效果候选":"敌/乙", "依据":"edge"}
CLIP = {"start":2, "stop":12, "hz":4, "states":{"18":PRE, "19":{"行动者":"乙"}},
        "events":[HIT], "video":"sample.mp4", "ocr":"test", "sha256":"0"*64}


class AuditTests(unittest.TestCase):
    def test_rail_coverage_does_not_read_future_or_stale_names(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"attention.json"
            rail = [{"frame":k,"positions":[{"unit":"丙"}]} for k in (45,59)]
            path.write_text(json.dumps(dict(fps=10,rail_observations=rail)), "utf-8")
            ds = [{"row":truth(t=t)} for t in (5,5.25,5.3,6.3)]
            audit.rail_coverage(path,ds)
            self.assertEqual([d["rail"]["该名在全条出现"] for d in ds], ["是","是","否","否"])

    def test_offline_ineligible_cast_can_be_correct_and_misses_have_no_live_state(self):
        event = dict(time_s=5.1, actor="甲", skill="技能", input_origin="manual_panel",
                     actor_before=dict(side="ally",unit="甲"), tier="C", gate_reasons=["version"],
                     command_target=dict(mode="select_unit",side="enemy",unit="乙"),
                     buttons=[dict(slot=1,status="candidate"), dict(slot=2,status="disabled"),
                              dict(slot=3,status="candidate")],
                     state={"before":{"time_s":4.9, "orbs":{"current":0}}})
        doc = dict(sha256=CLIP["sha256"], events=[event, dict(event,time_s=12),
                   dict(event,time_s=6,input_origin="rail",acting_side="enemy")])
        clip = audit.offline_clip(doc, CLIP)
        self.assertEqual(len(clip["events"]),1)
        ds, _ = audit.review(clip, HEAD, [truth(t=5)])
        self.assertEqual(ds[0]["state"],4.9)
        for field in ("鬼火","实际点选","可选键","整手识别"):
            self.assertEqual(ds[0]["result"][field], "正确")
        self.assertEqual(ds[0]["result"]["整手"],"缺失")
        ds, _ = audit.review(audit.offline_clip(dict(doc,events=[]),CLIP), HEAD, [truth(t=5)])
        self.assertEqual(ds[0]["result"]["鬼火"],"缺失")
        for bad in [dict(doc,sha256="wrong"),dict(doc,windows_s=[[2,11]])]:
            with self.assertRaises(ValueError):
                audit.offline_clip(bad,CLIP)

    def test_self_rule_and_side_only_are_not_named_clicks(self):
        self.assertEqual(audit.targets(dict(command_target=dict(mode="select_self",side="ally",
                                                            unit="甲")))["实际点选"],"")
        hit = dict(HIT,实际点选="敌/?")
        ds, _ = audit.review(dict(CLIP,events=[hit]), HEAD, [truth(t=5)])
        self.assertEqual(ds[0]["result"]["点选阵营"],"正确")
        self.assertEqual(ds[0]["result"]["实际点选"],"缺失")
        ds, _ = audit.review(dict(CLIP,events=[hit]),HEAD,[truth(t=5,实际点选="无需点人")])
        self.assertEqual(ds[0]["result"]["整手"],"错误")

    def test_control_and_offline_use_same_labels_and_check_crop(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            src = dict(CLIP, crop=[0,0,80,45])
            alt = dict(src, warm_from=2, states={})
            p = base/"control-B"/audit.SNAPSHOT
            p.parent.mkdir()
            p.write_text(json.dumps({"A":alt}),"utf-8")
            (base/audit.SNAPSHOT).write_text(json.dumps({"A":src}),"utf-8")
            audit.write_csv(base/audit.SHEET,audit.FIELDS,[dict(HEAD,核验="已核"),truth()])
            offline = base/"offline"/"A"/"decisions.json"
            offline.parent.mkdir(parents=True)
            raw = dict(sha256=CLIP["sha256"], events=[dict(time_s=8,acting_side="ally")],
                       matches=[dict(confirmed_masters={"ally":"神乐"})])
            offline.write_text(json.dumps(raw),"utf-8")
            self.assertEqual(audit.score(base),(1,1))
            doc = (base/"核对报告.md").read_text("utf-8")
            self.assertIn("从 2 秒读起",doc)
            self.assertIn("我方阴阳师按整场确认 1/1",doc)
            self.assertIn("多报",(base/"离线明细.csv").read_text("utf-8-sig"))
            p.write_text(json.dumps({"A":dict(alt,crop=[5,0,80,45])}),"utf-8")
            with self.assertRaises(ValueError):
                audit.score(base)

    def test_order_preserving_one_to_one(self):
        self.assertEqual(audit.align([1,1.5],[.5,1.1]), {0:0, 1:1})
        self.assertEqual(audit.align([1],[1.2,1.1]), {0:1})
        self.assertEqual(audit.align([1],[1.65]), {0:0})
        self.assertFalse(audit.align([1],[1.651]))

    def test_unknown_is_not_negative_and_zero_is_an_observation(self):
        state = audit.pre(dict(side="ally",actor="甲",button_check=True,disabled_buttons=[3],
                               orbs={"ally":0}, rail_front=("enemy",None),
                               slots=[dict(slot="enemy-4",unit="神乐",identity=False,registered=True,shield=None),
                                      dict(slot="ally-2",registered=True,shield=.3)]), {"甲":{1,3}})
        self.assertEqual(state["我方白盾"], "有")
        self.assertEqual(state["敌方白盾"], "")
        self.assertEqual(state["敌方阴阳师"], "")
        self.assertEqual(state["鬼火"], "0")
        self.assertEqual(state["可选键"], "1")
        self.assertEqual(state["行动条下一位"], "敌/?")

    def test_deque_and_window_guards(self):
        e = dict(frame=20,turn=1,side="ally",confirmed=False)
        rows = [dict(timestamp=5, actions=[e]),
                dict(timestamp=6, actions=[dict(e,confirmed=True,actor="甲",skill="技能"),dict(e,turn=2,side="enemy"),
                                           dict(e,turn=3,frame=48),dict(e,turn=4,frame=4)])]
        events = audit.events(dict(CLIP,rows=rows),lambda e:e if e.get("confirmed") else None)
        self.assertEqual(len(events), 1)
        self.assertTrue(events[0]["可归档"])
        self.assertEqual(events[0]["实际施法"], "技能")

    def test_target_and_button_timing(self):
        details, _ = audit.review(CLIP, HEAD, [truth(t=5)])
        d = details[0]["result"]
        self.assertEqual(d["行动者"], "正确")
        self.assertEqual(d["行动条阵营"], "正确")
        self.assertEqual(d["行动条下一位"], "缺失")
        self.assertEqual(d["效果候选"], "正确")
        self.assertEqual(d["实际点选"], "缺失")
        self.assertEqual(d["整手"], "缺失")
        self.assertEqual(d["我方白盾"], "不可计")
        for ref, grade in [("无需点人","错误"), ("敌/?","不可计"), ("敌/乙","错误"), ("我/乙","正确")]:
            items, _ = audit.review(dict(CLIP,events=[dict(HIT,实际点选="我/乙")]), HEAD, [truth(t=5,实际点选=ref)])
            self.assertEqual(items[0]["result"]["整手"], grade)
        items, _ = audit.review(CLIP,HEAD,[truth(t=5,实际点选="无需点人")])
        self.assertEqual(items[0]["result"]["整手"],"正确")

    def test_missed_event_does_not_hide_state_or_trigger_false_hit(self):
        data = dict(CLIP,events=[dict(HIT,t=8)])
        ds, extras = audit.review(data, HEAD, [truth(t=5)])
        self.assertEqual(len(extras),1)
        self.assertEqual(ds[0]["result"]["出手"],"缺失")
        self.assertEqual(ds[0]["result"]["鬼火"],"正确")
        self.assertEqual(ds[0]["result"]["实际施法"],"缺失")

    def test_review_gate_and_recompute(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base/audit.SNAPSHOT).write_text(json.dumps({"A":CLIP}),"utf-8")
            sheet = base/audit.SHEET
            audit.write_csv(sheet,audit.FIELDS,[HEAD,truth()])
            self.assertEqual(audit.score(base),(0,1))
            report = base/"核对报告.md"
            self.assertIn("暂时没有已核片段", report.read_text("utf-8"))
            ok = dict(HEAD,核验="已核")
            audit.write_csv(sheet,audit.FIELDS,[ok,truth(),truth(编号="A02",出手秒="9",实际点选="不可判")])
            old = sheet.read_bytes()
            self.assertEqual(audit.score(base),(1,1))
            self.assertIn("出手召回 1/2", report.read_text("utf-8"))
            self.assertEqual(sheet.read_bytes(),old)
            audit.write_csv(sheet,audit.FIELDS,[ok])
            audit.score(base)
            self.assertIn("多报 1 手", report.read_text("utf-8"))
            for invalid in ([ok,truth(鬼火="9")], [ok,truth(实际点选="")], [ok,truth(出手秒="12")],
                            [ok,truth(),truth(编号="A02")], [truth()]):
                audit.write_csv(sheet,audit.FIELDS,invalid)
                with self.assertRaises(ValueError):
                    audit.score(base)


if __name__ == "__main__":
    unittest.main()
