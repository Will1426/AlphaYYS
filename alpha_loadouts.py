"""Offline snapshot → certified sequential cards. No training or cache build."""
from contextlib import closing
from dataclasses import replace
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import sqlite3

from alpha_catalog import ROOT, ensure_offline
from strategy_local import exclusive, publication_view, save_json

DEFAULT_COUNT = 20
REPORT = Path('results/soul-optimizer/御魂顺序填空卡.html')
PLAN = REPORT.with_name('TEAM-LOADOUTS.json')
INVENTORY = Path('private/inventory.sqlite')


def allocate_cards(inventory, catalog, account, count, progress):
    from calculator_order import ranked_cards
    from calculator_search import main_stat
    from inventory_plans import audit_instances
    from optimizer_inventory import STAT_NAMES, load_inventory
    from stripped_optimizer import allocate, priority
    from optimizer_crit import crit_rule

    inv = load_inventory(inventory, catalog, account, registered_only=True)
    audit, _ = audit_instances(inventory, catalog, account)
    choices = {w.key:w for w in inv.pool if w.key in audit}
    ordered = sorted(choices, key=lambda k: (priority(choices[k].species, True), choices[k].species,
                     tuple(-(v or 0) for v in audit[k]['levels']), k))
    used, seen, cards, skipped = set(), set(), [], list(inv.warnings)
    for key in ordered:
        if len(cards) == count:
            break
        name = choices[key].species
        if name in seen:
            continue
        seen.add(name)
        remaining = tuple(i for i in inv.items if i.level == 15 and i.stars == 6
                          and i.key not in used and not i.garbage)
        if len({g.slot for g in remaining}) < 6:
            skipped.append('剩余满级六星御魂不足六个位置')
            break
        progress(f'正在核对第 {len(cards)+1} 套  ·  {name}')
        current = replace(inv, items=remaining)
        try:
            kits, pool = allocate(current, audit, [], 2, only={key}, unique_first=True)
            card, = ranked_cards(current, kits, pool, [], set())
        except ValueError as exc:
            if not any(reason in str(exc) for reason in ('未通过预筛','在当前未装备池无法满足','找不到评分唯一')):
                raise
            skipped.append(f'{name} · 无法证明唯一首位或缺少所需主属性')
            continue
        six, _ = kits[key]
        if (not card['verified'] or not card['cutoff_independent'] or len(set(card['pieces'])) != 6
                or not used.isdisjoint(card['pieces'])):
            raise ValueError('填空卡未通过互斥与首位校验（L01）')
        card.update(number=len(cards)+1,
                    mains=[STAT_NAMES[main_stat(six[i])] for i in (1,3,5)],
                    soul=pool[key].soul,
                    low_crit=not crit_rule(name).meets(pool[key].panel.crit))
        cards.append(card)
        used.update(card['pieces'])
    if not cards:
        raise ValueError('没有可核验的方案。需要已适配的六星满级觉醒式神和 1～6 号位的满级六星御魂。'
                         + ' '.join(skipped[:2]) + '（L02）')
    return cards, skipped


def report(cards, requested, skipped):
    chunks = ['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>Alpha阴阳师 · 御魂顺序填空卡</title>
<style>
body{font:16px/1.65 "Microsoft YaHei UI",sans-serif;background:#f5f3ed;color:#21373b;max-width:880px;margin:32px auto;padding:0 18px}
h1,h2,p{margin:0 0 10px}h1{font-size:28px}h2{font-size:21px}small{letter-spacing:2px}
article,header{padding:20px 24px;background:white;margin:14px 0;border-radius:14px;break-inside:avoid}
header{background:#143e42;color:#fff}strong{color:#086b62}em{font-style:normal;color:#ac4a20}
b{display:inline-block;background:#e6f3ee;padding:2px 9px;border-radius:5px;margin-right:5px}
footer{color:#586663;margin:20px 0} @media print{body{font-size:12px}header{color:#000}article{border:1px solid #ccc}}
</style><header><small>ALPHA 阴阳师　 /　 LOCAL　 ·　 0.1.4</small>''',
              f'<h1>御魂顺序填空卡　{len(cards)} / {requested} 套</h1>',
              '<p>先保存游戏内原配装。计算按全部卸下后的库存，使用六星 +15、排除弃置。'
              '在游戏内计算器仅选未装备，清空数值限制，按序填写套装、二四六号位主属性和效果指标。'
              '每张先核对第 1 名的面板，再穿好这六件，继续下一张。</p>'
              '<p>如果不一致，先停下核对库存、锁定与筛选范围。不要跳卡或直接覆盖原预设。</p></header>']
    if skipped:
        chunks.append('<p><strong>有跳过项，请先核对。</strong> 排序只覆盖参与计算的库存。'
                      '如有排除的御魂，游戏内结果可能不同。详情见页末。</p>')
    for c in cards:
        four = escape(c['four_filter'] or '不限')
        pair = escape(c['pair_filter'] or '不限')
        stats = '　'.join(f'{name} {n:.2f}'+('%' if i >= 4 else '')
                          for i,(name,n) in enumerate(c['result_panel'].items()))
        mains = ''.join(f'<b>{j} 号　{escape(v)}</b>' for j,v in zip((2,4,6), c['mains']))
        chunks.append(f'''<article><h2>{c["number"]:02}　{escape(c["species"])}　·　{escape(c["soul"])}</h2>
<p>四件套　<strong>{four}</strong>　　 两件套　<strong>{pair}</strong>　　 效果指标　<strong>{escape(c["metric"])} ↓</strong></p>
<p>{mains}</p><p>限制全空　 /　 按指标从高到低　 /　 核对第 1 名</p><div>{stats}</div>''')
        if c.get('display_tie'):
            chunks.append('<em>界面四舍五入后可能同分，请逐项核对面板。</em>')
        if c.get('low_crit'):
            chunks.append('<em>这套未达到建议暴击，属于库存受限方案。</em>')
        chunks.append('</article>')
    if len(cards) < requested:
        chunks.append('<footer>可用式神或合格御魂有限。只列通过校验的方案，不重复使用同一件御魂。</footer>')
    if skipped:
        chunks.append('<footer>跳过　' + '、'.join(map(escape, skipped)) + '</footer>')
    return '\n'.join(chunks) + '</html>'


def prepare(path, count=DEFAULT_COUNT, *, root=ROOT, progress=lambda text: None, notices=None):
    from import_inventory import ExportError, import_file
    if type(count) is not int or not 1 <= count <= 88:
        raise ValueError('套数请填写 1 到 88 之间的整数（I09）')
    root = Path(root)
    source = Path(path)
    if source.suffix.lower() != '.json' or not source.is_file():
        raise ValueError('请选择一个完整的平安志 JSON 导出文件（I01）')
    with exclusive(root/'private/strategy-coach.lock') as acquired:
        if not acquired:
            raise ValueError('请先关闭实时参谋或另一个配装任务，再导入（I02）')
        progress('正在本机检查导出文件和库存完整性')
        catalog = ensure_offline(root)
        with TemporaryDirectory(dir=root/'private') as temp:
            stage = Path(temp)
            snapshot = stage/'inventory.sqlite'
            try:
                receipt = import_file(source, snapshot, catalog, include_account=True)
            except ExportError:
                raise
            except json.JSONDecodeError as e:
                raise ValueError(f'JSON 第 {e.lineno} 行第 {e.colno} 列无法解析。请确认文件已完整导出（I03）') from e
            except UnicodeDecodeError as e:
                raise ValueError('文件编码不是 UTF-8。请选择平安志直接导出的 JSON（I04）') from e
            except KeyError as e:
                key = e.args[0]
                allowed = {'heroId', 'level', 'star', 'awake', 'attrs', 'skinfo', 'equips',
                           'id', 'setId', 'slot', 'quality', 'equippedState', 'mainAttrType',
                           'mainAttrValue', 'subAttributes', 'type', 'value'}
                field = f' {key}' if key in allowed else ''
                raise ValueError(f'缺少式神或御魂字段{field}，请用平安志重新全量导出（I05）') from e
            except sqlite3.IntegrityError as e:
                raise ValueError('库存记录有重复项或非法槽位，请刷新穿戴数据后重新导出（I06）') from e
            except (ValueError, IndexError, TypeError, AttributeError, OverflowError) as e:
                raise ValueError('式神、技能或御魂条目的结构异常，请更新平安志并重新全量导出（I07）') from e
            account = receipt['account_key']
            cards, skipped = allocate_cards(snapshot, catalog, account, count, progress)
            with closing(sqlite3.connect(snapshot)) as db:
                stamp, = db.execute('SELECT selected_data_sha256 FROM inventory_snapshot').fetchone()
            plan = dict(version=3, account=account, snapshot=stamp, main=[c['hero'] for c in cards[:5]],
                        outfits=cards, requested=count)
            (stage/'cards.html').write_text(report(cards, count, skipped), encoding='utf-8')
            save_json(stage/'plan.json', plan)
            with publication_view(root):
                (root/REPORT).parent.mkdir(parents=True, exist_ok=True)
                changes = []
                try:
                    for local, relative in [('inventory.sqlite',INVENTORY), ('plan.json',PLAN), ('cards.html',REPORT)]:
                        target = root/relative
                        old = stage/('previous-'+local) if target.is_file() else None
                        if old:
                            os.replace(target, old)
                        changes.append((target, old))
                        os.replace(stage/local, target)
                except Exception:
                    for target, old in reversed(changes):
                        if old:
                            os.replace(old, target)
                        else:
                            target.unlink(missing_ok=True)
                    raise
    if notices is not None:
        notices.extend(skipped)
    return cards

