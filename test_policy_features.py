import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from action_evaluator import SKIP, _TurnPolicy, _policy, extract_features, legal_actions
from combat_effects import Status
from policy_checks import execution_position, control_position, ice_duel, gale_position
from policy_weights import DEFAULT_WEIGHTS, FEATURES, PolicyWeights, dot, load_weights, serialize

# Keep the relative order of the legacy options. The functional 胖金 summon
# now participates with the existing field_open coefficient (1.35).
GOLD = (
    (("红颜怒发","阎魔"),("尾袭","阎魔"),("尾袭","铁鼠"),("红颜怒发","铁鼠")),
    (("怨魂重压","三尾狐"),("鬼面","三尾狐"),("鬼面","铁鼠"),("怨魂重压","铁鼠")),
    (("尾袭","敌三尾狐"),("红颜怒发","敌三尾狐"),("尾袭","铁鼠"),("红颜怒发","铁鼠")),
    (("通灵·疾风","三尾狐"),("召唤·鱼","神乐"),("通灵·疾风","禅心云外镜"),("通灵·冥蝶",None),
     ("召唤·续命","三尾狐"),("召唤·续命","禅心云外镜"),("召唤·炼狱",None),("伞击","阎魔")),
)

class PolicyFeatureTests(unittest.TestCase):
    def test_four_complete_legacy_rankings_and_immutable_coefficients(self):
        self.assertEqual(DEFAULT_WEIGHTS.values,(1.65,1.8,1.65,.25,3.,2.5,1.,.32,.04,.55,1.,1.,2.1,.35,1.35,
                          .42,.30,.30,.035,1.,1.,.25,.45,.38,1.,1.,1.,.6))
        for b,expected in zip((execution_position(),control_position(),ice_duel()[0],gale_position()),GOLD):
            choices=legal_actions(b)
            for action in choices:
                if action.skill_name == "召唤·鱼":
                    features = extract_features(b,b.next_actor,action)
                    self.assertEqual(features["field_open"], 1.)
                    self.assertEqual(dot(features,DEFAULT_WEIGHTS), 1.35)
            result=sorted(choices,key=lambda a:dot(extract_features(b,b.next_actor,a),DEFAULT_WEIGHTS),reverse=True)
            self.assertEqual(tuple((a.skill_name,a.target_key) for a in result),expected)

    def test_each_feature_matches_hand_calculation_and_its_linear_coefficient(self):
        b=execution_position()
        choices=legal_actions(b)
        target="阎魔";actor=b._units[b.next_actor]
        p=_TurnPolicy(b,actor)
        t=p.threat[target];hp=p.health[target];g=p.ready[target]
        self.assertAlmostEqual(hp,1100/4000)
        def check(feature,expected,values):
            features=dict(values)
            self.assertAlmostEqual(features[feature],expected)
            seen.add(feature)
            for coefficient in (0.,.25,2.):
                weights=PolicyWeights(tuple(coefficient if k==feature else 0. for k in FEATURES))
                self.assertAlmostEqual(dot(features,weights),coefficient*expected)
        seen=set()
        def effect(name,value,row):
            check(name,value,p.effect_features(row,target,actor.key))
        effect("damage_pressure",t*750/1100,dict(type="damage",multipliers=[1]))
        effect("lethal_kill",t,dict(type="damage",multipliers=[100]))
        effect("splash_pressure",t*750*.1/1100,dict(type="damage",multipliers=[8],splash=True,splash_multiplier=.1))
        effect("damage_share",.6*t,dict(type="damage_share",fraction=.6))
        effect("heal_effective",1-hp,dict(type="heal",amount=10000))
        p.shield[target]=1000
        effect("shield_effective",.65/1.25,dict(type="shield",amount=10000))
        effect("hard_control_ev",(1.1+g)*t*.5,dict(type="status",base_chance=.5,status=dict(name="冰",kind="control",blocks_action=True)))
        effect("soft_status_ev",1.,dict(type="status",status=dict(name="软",kind="debuff")))
        effect("soul_seal_ev",t,dict(type="seal"))
        # A full-lap push lets the fox take one more turn before this target.
        effect("gauge_push",2*t,dict(type="push",fraction=1))
        effect("gauge_pull",(1-g)*t,dict(type="pull",fraction=1))
        effect("turn_grant_or_swap",(1-g)*t*(.45+.55*hp),dict(type="swap_gauge"))
        # The scalar shield cache cannot tell whether a layer may actually be dispelled.
        b._field.add_shield(target, 1000., dispellable=True)
        effect("dispel_value",1.,dict(type="dispel_buff", count=1))
        effect("self_hp_cost",-.2,dict(type="lose_hp",fraction=.2))
        effect("fox_fusion",1+hp,dict(type="merge_fox"))
        effect("fox_guard",1-hp,dict(type="fox_guard"))
        effect("armor_bond",t,dict(type="armor_bond"))
        effect("sword_mark",t,dict(type="sword_mark"))
        effect("transform",1-hp,dict(type="transform"))
        effect("time_rift",.65*t,dict(type="time_rift"))
        b.apply_status(actor.key,target,Status("冻","control",2,blocks_action=True))
        effect("repeat_status_ev",.5,dict(type="status",status=dict(name="冻",kind="control")))
        effect("existing_effect",.02,dict(type="grant_turn"))
        effect("shorten_debuff",1,dict(type="shorten_debuff"))
        opt=next(o for o in choices if o.skill_name=="红颜怒发")
        p.effects[opt.skill_name]=(dict(type="field",name="界"),dict(type="stance",name="变"),
                                   dict(type="reserve",name="愿",maximum=2,amount=9),dict(type="orbs",amount=20))
        p.balance=2
        vals=p.features(opt)
        for name,expected in (("orb_cost",-3.),("orb_gain",6.),("reserve_gain",2.8),("field_open",1.),("stance_change",1.)):
            check(name,expected,vals.items())
        self.assertEqual(seen,set(FEATURES))

    def test_conditional_gates_cannot_be_overridden_by_weights(self):
        b=control_position();options=legal_actions(b);actor=b._units[b.next_actor];p=_TurnPolicy(b,actor)
        target="三尾狐";opt=next(o for o in options if o.target_key==target and o.skill_name=="怨魂重压")
        original=p.effects[opt.skill_name]
        status=dict(type="status",status=dict(name="控",kind="control",blocks_action=True))
        for row in (dict(status,spend_counter="空印"),dict(status,below_hp=.9)):
            p.effects[opt.skill_name]=(row,)
            self.assertNotIn("hard_control_ev",p.features(opt))
        b.apply_status(target,actor.key,Status("封被动","debuff",1,seals_passive=True))
        p.effects[opt.skill_name]=(dict(status,passive_link=True),)
        self.assertNotIn("hard_control_ev",p.features(opt))
        p.effects[opt.skill_name]=(status,)
        with patch.object(type(b._field),"aura_factor",return_value=0.):
            self.assertNotIn("hard_control_ev",p.features(opt))
        b.apply_status(target,target,Status("免负面","buff",2,immune_negative=True))
        self.assertNotIn("hard_control_ev",p.features(opt))
        self.assertEqual(dict(p.effect_features({"type":"status","status":{"name":"毒","kind":"debuff"}},target,target)),{})
        self.assertEqual(p.features(SKIP),{})
        p.effects[opt.skill_name]=original
        b._teams.lotus[actor.key]=target
        b.apply_status(target,actor.key,Status("金莲","debuff",1))
        weights=PolicyWeights(tuple(1. for _ in FEATURES))
        self.assertEqual(_policy(b,options,weights),min(options,key=_TurnPolicy(b,actor,weights).score))

    def test_local_weights_validate_whole_vector_and_fall_back(self):
        with TemporaryDirectory() as td:
            path=Path(td)/"learned_policy.json"
            self.assertEqual(load_weights(path),DEFAULT_WEIGHTS)
            for payload in ({}, {"version":1,"weights":{"orb_cost":False}}, {"version":2,"weights":DEFAULT_WEIGHTS.mapping()}):
                path.write_text(json.dumps(payload))
                self.assertEqual(load_weights(path),DEFAULT_WEIGHTS)
            weights=PolicyWeights(tuple(2. for _ in FEATURES))
            path.write_text(json.dumps(serialize(weights)))
            self.assertEqual(load_weights(path),weights)
