"""Derived rules follow the selected snapshot; no recordings or private data required."""
import json
import sqlite3
import unittest
from types import SimpleNamespace

from attention_evidence import basic_candidate
from catalog_time_rift import cost_floors, install


class RiftRules(unittest.TestCase):
    def setUp(self):
        self.db=sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
        CREATE TABLE active(sha TEXT);
        CREATE TABLE shikigami(id INTEGER,name TEXT,wiki_data_url TEXT);
        CREATE TABLE skill(character_id INTEGER,name TEXT,orbs INTEGER,levels_json TEXT);
        INSERT INTO active VALUES('example-rev');
        INSERT INTO shikigami VALUES(1,'荒骷髅','fixture-a'),(2,'平将门','fixture-b');
        """)
        def add(unit,name,fire,level,text):
            upgrades=[{"level":n,"effect":text if n==level else "其他升级"} for n in range(2,6)]
            self.db.execute("INSERT INTO skill VALUES(?,?,?,?)",(unit,name,fire,json.dumps(upgrades,ensure_ascii=False)))
        add(1,"黄泉战旗",2,3,"在时之隙施放，鬼火消耗减少2点")
        add(1,"花吻烈魂",2,5,"「血色之花」携带者回合结束时，荒骷髅立即进入时之隙（荒骷髅每个回合开始前至多触发1次）")
        add(2,"时隙轮转",1,3,"时之隙中，『骄阳长明』鬼火消耗减少2点")
        add(2,"骄阳长明",3,None,"")
        install(self.db)

    def test_base_and_rift_cost_and_distinct_unlock_skill(self):
        actual=self.db.execute("""SELECT skill,level_skill,skill_level,base_cost,rift_cost
            FROM time_rift_skill_cost WHERE skill_level IN (1,3,5) ORDER BY owner,skill_level""").fetchall()
        self.assertCountEqual(actual,
            [("骄阳长明","时隙轮转",n,3,(3 if n==1 else 1)) for n in (1,3,5)]+
            [("黄泉战旗","黄泉战旗",n,2,(2 if n==1 else 0)) for n in (1,3,5)])
        self.assertEqual(self.db.execute("SELECT counted_turns,natural_orb_steps FROM time_rift_action").fetchone(),(0,0))

    def test_flower_requires_holder_and_unused_window(self):
        def entry(level,holder,used):
            return self.db.execute("""SELECT enters_rift FROM time_rift_flower_entry WHERE skill_level=?
                AND flower_holder_ended_turn IS ? AND already_triggered_in_owner_window IS ?""",(level,holder,used)).fetchone()[0]
        for level,holder,used,result in [(5,1,0,1),(5,1,1,0),(5,0,0,0),(4,1,0,0),(5,None,0,None),(5,1,None,None)]:
            with self.subTest(case=(level,holder,used)):
                self.assertEqual(entry(level,holder,used),result)

    def test_changed_snapshot_yields_unknown_and_reinstall_is_idempotent(self):
        self.db.execute("UPDATE skill SET levels_json='[]' WHERE name='黄泉战旗'")
        install(self.db)
        self.assertIsNone(cost_floors(self.db)["荒骷髅","黄泉战旗"])
        self.assertEqual(self.db.execute("SELECT catalog_sha,source FROM time_rift_skill_cost WHERE owner='荒骷髅'").fetchone(),
                         ("example-rev","fixture-a"))

    def test_unchanged_orbs_not_sufficient_when_rift_can_waive_fire(self):
        attack={"slot":1,"kind":"普攻","name":"普攻甲","scope":"enemy"}
        other={"slot":3,"name":"其他招式","scope":"enemy","cost":2}
        catalog=SimpleNamespace(skills={"角色":[attack,other]})
        def infer(selected=None):
            return basic_candidate(catalog,"角色",{"slot_id":"enemy-1"},[],3,3,True,True,selected)
        self.assertEqual(infer(),"普攻甲")
        for floor in (0,None):
            other["time_rift_min_cost"]=floor
            self.assertIsNone(infer())
            self.assertEqual(infer(1),"普攻甲")
