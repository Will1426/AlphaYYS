"""Fixed public tactical positions for evaluating a prospective policy before publication."""
from dataclasses import asdict
from random import Random
from action_evaluator import _policy, evaluate_actions, legal_actions
from combat_sim import Battle, OrbRules
from combat_effects import Status
from shikigami_registry import build_unit
from soul_inference import Panel, Build, SCATTER, SoulInference, equip, generate_particles, inventory_rolls

def unit(name, side="我", *, key=None, **changes):
    panel = dict(hp=6000, attack=850, defense=200, speed=120, crit=0., crit_damage=1.5)
    return build_unit(name, side=side, key=key or name, **(panel | changes))


def execution_position():
    fox = unit("三尾狐", hp=1600, attack=750, defense=0, speed=230)
    core = unit("阎魔", "敌", hp=4000, attack=2200, defense=0, speed=215)
    tank = unit("铁鼠", "敌", hp=4200, attack=45, defense=450, speed=100)
    battle = Battle([fox, core, tank], rng=Random(3))
    battle._field.hp[core.key] = 1100  # Basic cannot kill. All three segments can.
    return battle


def control_position():
    enma = unit("阎魔", hp=3800, attack=180, defense=0, speed=240, effect_hit=1.)
    ally = unit("源赖光", hp=1700, attack=1700, defense=50, speed=190)
    fox = unit("三尾狐", "敌", hp=3500, attack=3300, defense=0, speed=228)  # Remains lethal through 鬼胄.
    frozen = unit("铁鼠", "敌", hp=5500, attack=200, speed=170)
    battle = Battle([enma, ally, fox, frozen], rng=Random(4))
    battle.apply_status(enma.key, frozen.key, Status("已有冰冻", "control", 2, blocks_action=True))
    return battle


def ice_duel():
    """Same panel and six substat allocations in both worlds. Only the four-piece proc differs."""
    base = Panel(8800, 2400, 220, 130, .01, 1.55)
    pieces = generate_particles(base, draws=1, souls=(SCATTER,),
                                builds=(Build(("speed","attack_rate","crit_rate")),),
                                profile=inventory_rolls(None), seed=13)[0].pieces
    labels = (("青女房","青女房","地藏像","薙魂","招财猫","共潜"), ("青女房",)*4 + ("招财猫","共潜"))
    bank = tuple(equip(base, pieces, sets) for sets in labels)
    root = unit("三尾狐", hp=13700, attack=6000, speed=260, defense=230, crit=.4, crit_damage=1.75)
    core = unit("三尾狐", "敌", key="敌三尾狐", **asdict(bank[0].panel))
    second = unit("铁鼠", "敌", hp=9000, attack=3900, defense=240, speed=155, crit=.5, crit_damage=2.)
    b = Battle([root, core, second], OrbRules(initial=6), rng=Random(2))
    b._field.hp[core.key] *= .27
    b._field.hp[second.key] = 4000
    f = SoulInference({core.key:bank}, base, soul_priors={core.key:{SCATTER:.97, "青女房":.03}})
    return b, f


def gale_position():
    b=Battle([unit("神乐",speed=270,attack=200),unit("三尾狐",attack=4200,speed=110),
              unit("禅心云外镜",attack=300,speed=108),unit("阎魔","敌",hp=28000,defense=680)])
    b._field.hp["禅心云外镜"]=200
    return b

def tactical_checks(weights):
    def ranked(b,seed,belief=None,n=64):
        return evaluate_actions(b,belief,total_rollouts=n,max_turns=40,seed=seed,weights=weights).options
    execution=ranked(execution_position(),20)
    controls={a.target_key:a.win_rate for a in ranked(control_position(),30) if a.skill_name=="怨魂重压"}
    ice,belief=ice_duel()
    ordinary=ranked(ice,61,belief,256)[0]
    belief.observe_equipped_soul("敌三尾狐","青女房",confidence=.9999)
    revealed=ranked(ice,61,belief,256)[0]
    gale=gale_position()
    option=_policy(gale,legal_actions(gale),weights)
    return {"斩杀残血核心":(execution[0].skill_name,execution[0].target_key)==("红颜怒发","阎魔"),
            "控制未受控威胁":controls["三尾狐"]>controls["铁鼠"],
            "青女房亮牌后换靶":(ordinary.target_key,revealed.target_key)==("敌三尾狐","铁鼠"),
            "疾风拉健康输出":(option.skill_name,option.target_key)==("通灵·疾风","三尾狐")}
