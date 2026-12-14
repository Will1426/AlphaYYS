"""Loss-of-function checks: remove exactly one declared passive in each fixture."""
import unittest
from dataclasses import replace

from combat_effects import Status
from test_duel_rules_passives import Scripted, ally, basic, caster, character, duel, fighter, grant, kit, shield


PASSIVES = {
    '源赖光·无畏': ("源赖光", "无畏"),
    '源赖光·剑之垒': ("源赖光", "剑之垒"),
    '小鹿男·生生不息': ("小鹿男", "生生不息"),
    '镰鼬·人多势众': ("镰鼬", "人多势众"),
    '白藏主·守护誓约': ("白藏主", "守护誓约"),
    '浮世青行灯·茕灯焕夜': ("浮世青行灯", "茕灯焕夜"),
    '初翎山风·令': ("初翎山风", "令"),
    '蝉冰雪女·春告': ("蝉冰雪女", "春告"),
    '绘世花鸟卷·墨气常萦': ("绘世花鸟卷", "墨气常萦"),
    '食灵·热浪': ("食灵", "热浪"),
    '不见岳·古山之神': ("不见岳", "古山之神"),
    '大夜摩天阎魔·轮回之簿': ("大夜摩天阎魔", "轮回之簿"),
    '心狩鬼女红叶·经霜': ("心狩鬼女红叶", "经霜"),
    '须佐之男·神之领域': ("须佐之男", "神之领域"),
    '流光追月神·绮罗舞': ("流光追月神", "绮罗舞"),
    '言灵·语罪': ("言灵", "语罪"),
    '渺念萤草·渺渺一旅': ("渺念萤草", "渺渺一旅"),
    '天照·无灭': ("天照", "无灭"),
    '本真三尾狐·灵合': ("本真三尾狐", "灵合"),
    '福悦座敷童子·福运积存': ("福悦座敷童子", "福运积存"),
    '晨晖惠比寿·洪福降临': ("晨晖惠比寿", "洪福降临"),
    '龙吟铃鹿御前·麓魂·共赴': ("龙吟铃鹿御前", "麓魂·共赴"),
    '猫川·泉涌': ("猫川", "泉涌"),
    '心友犬神·残心·雀守': ("心友犬神", "残心·雀守"),
    '瑶音紧那罗·与世同奏': ("瑶音紧那罗", "与世同奏"),
    '晴思日和坊·澄空彩虹': ("晴思日和坊", "澄空彩虹"),
    '歌留多·猪鹿蝶': ("歌留多", "猪鹿蝶"),
    '思金神·警醒': ("思金神", "警醒"),
    '晴明·雷帝召来': ("晴明", "雷帝召来"),
    '神乐·天狐神火': ("神乐", "天狐神火"),
}


def response(code, enabled):
    owner, passive = PASSIVES[code]
    actor = character(owner, key="C")
    reduced = tuple(s for s in actor.skills if s.name != passive)
    if len(reduced) != len(actor.skills) - 1:
        raise ValueError(f"Expected one {passive} on {owner}")
    if not enabled:
        actor = replace(actor, skills=reduced)
    enemy = fighter("X","B",hp=20000,attack={'源赖光·剑之垒':20,'蝉冰雪女·春告':2000,'神乐·天狐神火':150}.get(code,100))
    friend = replace(caster("A","A"), crit_damage=2, attack=170, speed=150)
    rng = Scripted(*([.01]*20 if code in ('镰鼬·人多势众','晴明·雷帝召来') else []))
    b = duel(actor, friend, enemy, rng=rng)
    f = b._field
    if code == '源赖光·无畏':
        b.apply_status("C","X",Status("减益","debuff",2))
        return b._speed("C") > 100
    if code == '源赖光·剑之垒':
        grant(b,"X","普攻","C")
        return b.hp_of("X") < 20000
    if code == '小鹿男·生生不息':
        basic(b)
        return b._rail.deer["C"] > 0
    if code == '镰鼬·人多势众':
        grant(b,"C","兄弟之绊")
        return "C" in b._granted
    if code == '白藏主·守护誓约':
        basic(b)
        return bool(kit(b).shadows.get("A"))
    if code == '浮世青行灯·茕灯焕夜':
        grant(b,"A","耗火","X")
        return kit(b).fire > 0
    if code == '初翎山风·令':
        return b.gauge_of("C") > 0
    if code == '蝉冰雪女·春告':
        grant(b,"X","普攻","A")
        grant(b,"C","息吹","A")
        return b._speed("A") > 150
    if code == '绘世花鸟卷·墨气常萦':
        return b.max_hp_of("A") > 1000
    if code == '食灵·热浪':
        grant(b,"A","普攻","X")
        return any(t[2]=="热浪助战" for t in b.trigger_log)
    if code == '不见岳·古山之神':
        return kit(b).cloud > 0 and kit(b).rock > 0
    if code == '大夜摩天阎魔·轮回之簿':
        basic(b)
        return kit(b).book is not None
    if code == '心狩鬼女红叶·经霜':
        b.advance_gauge("X",.3)
        return "叶烬" in f.states["X"]
    if code == '须佐之男·神之领域':
        b.begin_turn()
        return b._forms.heavenly_owner("A") == "C"
    if code == '流光追月神·绮罗舞':
        b._orbs["A"].progress = 0
        basic(b)
        return b._orbs["A"].progress == 3
    if code == '言灵·语罪':
        return b.apply_status("X","C",Status("沉默","control",1,silences=True)) == "immune"
    if code == '渺念萤草·渺渺一旅':
        f.heal("A",70)
        return kit(b).power > 0
    if code == '天照·无灭':
        grant(b,"C","神圣裁决","X")
        grant(b,"A","普攻","X")
        return any(t[2]=="无灭" for t in b.trigger_log)
    if code == '本真三尾狐·灵合':
        return shield(b,"C","灵狐守护") > 0
    if code == '福悦座敷童子·福运积存':
        grant(b,"A","耗火","X")
        return kit(b).luck > 0
    if code == '晨晖惠比寿·洪福降临':
        b._orbs["A"].balance = 1
        basic(b)
        return b.orbs_for("A") == 3
    if code == '龙吟铃鹿御前·麓魂·共赴':
        return "麓魂" in f.states["A"]
    if code == '猫川·泉涌':
        f.shift_life("A",-300)
        b.advance_gauge("A",.71)
        return b.hp_of("A") > 700
    if code == '心友犬神·残心·雀守':
        basic(b)
        return "雀之印" in f.states["X"]
    if code == '瑶音紧那罗·与世同奏':
        grant(b,"A","普攻","X")
        return any(t[2]=="玄象" for t in b.trigger_log)
    if code == '晴思日和坊·澄空彩虹':
        prior = kit(b).energy
        grant(b,"A","普攻","X")
        return kit(b).energy > prior
    if code == '歌留多·猪鹿蝶':
        grant(b,"C","五光斩","X")
        return "猪鹿蝶" in f.states["X"]
    if code == '思金神·警醒':
        kit(b).faith = 11
        grant(b,"X","普攻","A")
        return shield(b,"A","信仰") > 0
    if code in ('晴明·雷帝召来','神乐·天狐神火'):
        grant(b,"X","普攻","C")
        return any(t[2]==passive for t in b.trigger_log)
    raise KeyError(code)


class Controls(unittest.TestCase):
    def test_remove_one_passive(self):
        self.assertEqual(len(PASSIVES), 30)
        for code, identity in PASSIVES.items():
            with self.subTest(code=code, identity=identity):
                self.assertEqual((response(code, True), response(code, False)), (True, False))

    def test_fox_residual_returns_at_turn_start(self):
        b = duel(character("本真三尾狐", key="C"), fighter("X","B",attack=40))
        b._field.shift_life("C",-300)
        grant(b,"X","普攻","C")
        self.assertEqual(shield(b,"C","灵狐守护"), 100)
        b.grant_turn("C")
        b.begin_turn()
        self.assertEqual(b.hp_of("C"),780)
        self.assertEqual(shield(b,"C","灵狐守护"), 0)

    def test_lute_first_performance_then_bonus(self):
        b = duel(character("瑶音紧那罗", key="C"), ally(attack=180), fighter("X","B",hp=10000))
        grant(b,"A","普攻","X")
        self.assertEqual([h.damage for h in b.trigger_log[-1][4]], [62] * 3)
        turn = grant(b,"C","世间之曲","X")
        self.assertEqual(len(turn.hits), 6)
        for h in turn.hits:
            self.assertAlmostEqual(h.multiplier,1.12)

    def test_karuta_threshold_defense_and_orb_lock(self):
        b = duel(character("歌留多", key="C"), ally(), fighter("X","B",hp=10000,defense=300))
        kit(b).memory["X"] = 4
        hit = grant(b,"C","五光斩","X").hits[0]
        self.assertAlmostEqual(hit.damage, 350*300/420*1.5)
        self.assertTrue(any(t[2]=="雨四光" for t in b.trigger_log))
        basic(b)
        basic(b)
        self.assertIn("封札",b._field.states["X"])
        self.assertEqual(b.orbs_for("B"), 5)

    def test_sparrow_death_moves_to_lowest_ratio(self):
        b = duel(character("心友犬神", key="C"), ally(attack=900), fighter("X","B"),
                 fighter("Y","B"), fighter("Z","B",hp=5000))
        basic(b)
        b._field.shift_life("Z",-1000)
        grant(b,"A","普攻","X")
        self.assertEqual((kit(b).carrier, kit(b).stacks), ("Z", 1))
        self.assertNotIn("雀之印", b._field.states["X"])


class SoulInteractionTests(unittest.TestCase):
    def test_hidden_thought_counts_hp_loss_and_resets_per_bout(self):
        from combat_sim import MultiHit
        a = replace(ally(soul="隐念"), skills=(MultiHit("连击", (1., 1., 1.), 0),))
        b = duel(a, fighter("X", "B", shield=100, hp=10000))
        for expected in ((0, 120, 140), (120, 140, 160)):
            turn = grant(b, "A", "连击", "X")
            self.assertEqual(len(turn.hits), len(expected))
            for hit, loss in zip(turn.hits, expected):
                self.assertAlmostEqual(hit.hp_loss, loss)

    def test_assist_once_per_entity_and_cast(self):
        for roll, label in ((.01, "应声虫"), (.99, "热浪助战")):
            b = duel(character("食灵", key="C", soul="应声虫"), ally(crit_damage=2),
                     fighter("X", "B", hp=10000), rng=Scripted(*[roll] * 20))
            grant(b, "A", "普攻", "X")
            self.assertEqual([t[2] for t in b._kit.log if t[:2] == ("reaction", "C")], [label])
