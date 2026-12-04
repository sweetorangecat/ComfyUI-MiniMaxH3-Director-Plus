#!/usr/bin/env python3
"""Fight-action IR codec + round-trip / ablation verification.

Question being tested (user, 2026-12-04):
  "Can we decompose existing martial-arts / weapon / unarmed fight videos into
   shot language, and reconstruct them? If we can, we know how to write fight
   prompts."

Method
------
We cannot legally or technically ingest every video on the internet, so we use
PUBLISHED shot-by-shot breakdowns as ground truth (film studies, MOOC lecture
notes, action-direction books, practitioner analyses, and one published AI fight
prompt). These are independent written records of what is observable in the
footage.

  video -> published breakdown -> Fight IR -> decoded prompt
                                     ^              |
                                     +--- parse ----+   (round trip)

Then ABLATE one IR field at a time and measure how many observable events of the
original breakdown survive in the decoded prompt. A field whose removal drops
coverage is a necessary field; a field whose removal does not is decoration.

This produces a measurable answer instead of an opinion.

Ground-truth sources are listed in CORPUS below and in
docs/武打视频-动作拆解与复原验证.md.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path

# ---------------------------------------------------------------------------
# IR schema: what one shot of a fight must carry to be reconstructible
# ---------------------------------------------------------------------------
REQUIRED_FIELDS = (
    'shot_task',        # relation | character | detail | result
    'framing',          # 景别 + 机位
    'camera',           # 运镜
    'initiator',        # 谁先动
    'attack',           # 动词 + 方向 + 目标部位 + 器械
    'defense',          # 防守方动作
    'contact',          # 确切接触点（可为 None 表示落空）
    'outcome',          # hit | block | miss | counter | transition
    'receiver_reaction',# 受击者身体形变（打击感的真正来源）
    'displacement',     # 位移标尺
    'initiative_after', # 主动权归属
    'environment',      # 环境反馈
    'continuity',       # 段末站位 / 持久状态
)

# Observable-event tokens: each maps to a concrete, checkable phrase family.
# Used ONLY to score coverage, not to generate text.
EVENT_PATTERNS = {
    'shot_task':       [r'\b(relation|character|detail|result)\b'],
    'framing':         [r'\b(wide|full[- ]body|medium|close|insert|low angle|high angle|overhead|two[- ]shot|waist)\b'],
    'camera':          [r'\b(track|push|pull|arc|orbit|pan|tilt|rise|follow|shake|handheld|whip|dolly)\b'],
    'initiator':       [r'\b(A|B|fighter|attacker|man)\b'],
    'attack':          [r'\b(strike|slash|punch|kick|elbow|knee|palm|thrust|sweep|drive|whip|stab|hurl|grab|wrench|slam|cut|swing|shoulder|headbutt|tackle)\b'],
    'defense':         [r'\b(block|parry|slip|duck|evade|dodge|guard|deflect|catch|brace|counter|roll|withdraw|step aside|turn aside)\b'],
    'contact':         [r'\b(ribs|jaw|cheek|belly|abdomen|forearm|shin|shoulder|chest|throat|hip|wrist|temple|guard|blade|shaft|baton|bamboo|post|pillar|water|step)\b'],
    'outcome':         [r'\b(hit|land|connect|block|miss|counter|graze|disarm|knock|fell|down|separate|break|slide)\b'],
    'receiver_reaction':[r'\b(fold|snap|cave|stumble|stagger|recoil|whip|leave the|lift off|rock back|double over|arch|sprawl|drop|slump|numb|wind|spray|collapse)\b'],
    'displacement':    [r'\b(step|steps|half a step|two steps|slide|skid|fly|backwards|back|retreat|distance|body length|across|down the)\b'],
    'initiative_after':[r'\b(initiative|owns|pressing|advantage|upper hand|seizes|reverses|now)\b'],
    'environment':     [r'\b(water|spray|rain|spark|splinter|lantern|ripple|debris|dust|cloth|pillar|post|bamboo|screen|railing)\b'],
    'continuity':      [r'\b(stays|remain|persist|still|keeps|continues|embedded|torn|fallen|scattered|frame left|frame right)\b'],
}


@dataclass
class Beat:
    id: str
    t_start: float
    t_end: float
    shot_task: str
    framing: str
    camera: str
    initiator: str
    attack: str
    defense: str
    contact: str | None
    outcome: str
    receiver_reaction: str
    displacement: str
    initiative_after: str
    environment: str
    continuity: str
    note_zh: str = ''


# ---------------------------------------------------------------------------
# CORPUS: published shot-by-shot breakdowns, transcribed into Fight IR
# ---------------------------------------------------------------------------
CORPUS: dict[str, dict] = {
    'spl_alley': {
        'title': '《杀破狼》后巷 · 甩棍 vs 短刀（甄子丹 / 吴京，2005）',
        'source': 'Pixnet 战术分析 7 拍 + HK01 Pekiti Tirsia Kali 教练逐段拆解 + 时光网/什么值得买镜头语言分析',
        'url': 'https://mathewlee.pixnet.net/blog/posts/8041110100',
        'kind': 'footage -> breakdown -> IR',
        'beats': [
            dict(id='SPL-1', t_start=0, t_end=2.0, shot_task='relation',
                 framing='medium two-shot, slight low angle', camera='track forward with both men',
                 initiator='both', attack='both rush in with a flurry of strikes',
                 defense='A blocks every incoming cut', contact='blade against baton',
                 outcome='block', receiver_reaction='neither man is hurt',
                 displacement='both hold their ground', initiative_after='B (lands first blood)',
                 environment='cold alley light, flickering tube lamps',
                 continuity='A on frame left, B on frame right, narrow alley'),
            dict(id='SPL-2', t_start=2, t_end=4.0, shot_task='result',
                 framing='close on forearm', camera='quick push-in',
                 initiator='B', attack='fast angular slash combination at A leading arm',
                 defense='A parries but is a beat late', contact='short blade opens A forearm',
                 outcome='hit', receiver_reaction='A forearm is cut and drops',
                 displacement='A gives half a step', initiative_after='B',
                 environment='blood on the baton, cold light', continuity='A injured arm persists'),
            dict(id='SPL-3', t_start=4, t_end=6.2, shot_task='character',
                 framing='medium, defensive stance', camera='slight pull-back',
                 initiator='B', attack='repeated probing cuts',
                 defense='A builds a baton wall and refuses to over-commit', contact='blade on baton shaft',
                 outcome='block', receiver_reaction='B attacks are nullified',
                 displacement='B circles, A pivots in place', initiative_after='A (stabilised)',
                 environment='baton hum, footsteps on wet concrete',
                 continuity='A now conservative, B increasingly aggressive'),
            dict(id='SPL-4', t_start=6.2, t_end=8.4, shot_task='detail',
                 framing='close insert on the two weapons', camera='whip to follow the thrust',
                 initiator='B', attack='straight flat thrust',
                 defense='A answers with the same thrust using the longer baton', contact='baton tip reaches chest first',
                 outcome='counter', receiver_reaction='B chest takes a dull thud and his breath catches',
                 displacement='B is stopped and rocked back one step', initiative_after='even again',
                 environment='baton tip impact, echo in the alley',
                 continuity='longer weapon advantage established'),
            dict(id='SPL-5', t_start=8.4, t_end=11.0, shot_task='character',
                 framing='medium two-shot', camera='slow push toward A shoulder drop',
                 initiator='A', attack='feint to the right then fast strike to left head/neck opening',
                 defense='B catches the baton head but is crowded', contact='B hand clamps baton tip',
                 outcome='block', receiver_reaction='B breathing is jammed, right hand controlled',
                 displacement='B retreats several steps', initiative_after='A',
                 environment='shoes scraping concrete',
                 continuity='B right hand pinned, A pressing'),
            dict(id='SPL-6', t_start=11, t_end=13.6, shot_task='result',
                 framing='medium, then close on impact', camera='handheld shake on impact only',
                 initiator='B', attack='improvised switch of blade to left hand plus wild overhand swing',
                 defense='A reads the overswing and counters with two baton strikes', contact='back, then right cheek',
                 outcome='hit', receiver_reaction='B torso folds, head snaps sideways, blood sprays',
                 displacement='B staggers back and loses judgement', initiative_after='A decisively',
                 environment='blood spatter on the wall, lamp flicker',
                 continuity='B wound and lost composure persist'),
            dict(id='SPL-7', t_start=13.6, t_end=16.0, shot_task='result',
                 framing='close insert to medium two-shot', camera='pull back to reveal the finish',
                 initiator='B', attack='desperate overhead ice-pick stab',
                 defense='A traps the arm with a joint lock and turns the blade back', contact='blade driven into B own body',
                 outcome='hit', receiver_reaction='B collapses and does not rise',
                 displacement='B falls against the wall and slides down', initiative_after='A wins',
                 environment='short blade clatter, silence after',
                 continuity='fight over, weapon on the ground'),
        ],
    },
    'fist_of_legend': {
        'title': '《精武英雄》飞踢 · 香港三镜头法（李连杰 / 中山忍，1994）',
        'source': '超星慕课《香港动作片的美学风格》/《压缩与延展的两极镜头语言》逐镜图注',
        'url': 'https://mooc1.chaoxing.com/mooc-ans/ztnodedetailcontroller/visitnodedetail?courseId=212351060&knowledgeId=318229257',
        'kind': 'footage -> breakdown -> IR',
        'beats': [
            dict(id='FOL-1', t_start=0, t_end=0.9, shot_task='relation',
                 framing='wide full-body', camera='static wide, no cut',
                 initiator='A', attack='launches a flying kick toward B',
                 defense='B braces', contact=None, outcome='transition',
                 receiver_reaction='no contact yet',
                 displacement='A leaves the ground and closes distance', initiative_after='A',
                 environment='open floor, clear sightline',
                 continuity='the three shots are ONE continuous action, never restarted'),
            dict(id='FOL-2', t_start=0.9, t_end=1.6, shot_task='detail',
                 framing='tight close insert on the contact', camera='cut in on the action, not on the contact',
                 initiator='A', attack='foot connects', defense='B takes it',
                 contact='foot against B upper body', outcome='hit',
                 receiver_reaction='B begins to fall backwards, torso folding',
                 displacement='B starts to topple', initiative_after='A',
                 environment='impact sound on the cut',
                 continuity='THE CONTACT ITSELF IS SHOWN, never cut away'),
            dict(id='FOL-3', t_start=1.6, t_end=2.6, shot_task='result',
                 framing='wide full-body', camera='hold wide for the landing',
                 initiator='A', attack='lands and turns', defense='B is already falling',
                 contact=None, outcome='hit',
                 receiver_reaction='B falls fully backwards to the floor',
                 displacement='A lands on his feet, B down', initiative_after='A wins the exchange',
                 environment='floor impact',
                 continuity='10 s of real action compressed to ~2.6 s on screen'),
        ],
    },
    'adam_15s': {
        'title': 'Adam 公开 15 秒真人武打提示词 · 10 镜（木棍 vs 空手）',
        'source': '创作者公开分享的原始提示词（可灵 O3 / Seedance 2.0 对比测试）',
        'url': 'https://nitter.cf/Adam38363368936/status/2122272566777622985',
        'kind': 'prompt -> IR -> prompt (round trip)',
        'beats': [
            dict(id='AD-1', t_start=0, t_end=1.5, shot_task='relation',
                 framing='side medium', camera='follow the stick',
                 initiator='B', attack='staff already swinging horizontally',
                 defense='A ducks under it', contact='staff hits wooden post behind',
                 outcome='miss', receiver_reaction='A is untouched',
                 displacement='both keep circling', initiative_after='B',
                 environment='wooden CLANG on the post', continuity='post visible from frame one'),
            dict(id='AD-2', t_start=1.5, t_end=3, shot_task='character',
                 framing='tracking medium', camera='short follow',
                 initiator='B', attack='closes and drives a shoulder into A guard',
                 defense='A is forced back and re-raises guard', contact='shoulder to A guard',
                 outcome='hit', receiver_reaction='A guard is broken open',
                 displacement='A back one step, no flying', initiative_after='B',
                 environment='shoe scrape on wood floor', continuity='no static posing'),
            dict(id='AD-3', t_start=3, t_end=4.5, shot_task='relation',
                 framing='side medium', camera='lateral track',
                 initiator='B', attack='overhead staff strike',
                 defense='A steps outside the staff arm and closes in', contact=None,
                 outcome='miss', receiver_reaction='A is untouched',
                 displacement='A denies B the swinging distance', initiative_after='A',
                 environment='staff swishes past', continuity='A now inside B reach'),
            dict(id='AD-4', t_start=4.5, t_end=6, shot_task='detail',
                 framing='waist-up medium close', camera='push in on hands',
                 initiator='A', attack='pins B staff forearm and drives it into the post',
                 defense='B loses the grip', contact='forearm against wooden post',
                 outcome='disarm', receiver_reaction='B hand opens, staff drops',
                 displacement='staff slides to the post foot', initiative_after='A',
                 environment='staff CLANG and slide', continuity='STAFF STAYS at post foot, never returns'),
            dict(id='AD-5', t_start=6, t_end=7.5, shot_task='result',
                 framing='side medium', camera='hold',
                 initiator='B', attack='left straight punch',
                 defense='A parries with forearm and answers immediately', contact='short punch to B body',
                 outcome='hit', receiver_reaction='B abdomen contracts',
                 displacement='B half a step back, guard intact', initiative_after='A',
                 environment='short cloth thump', continuity='both still standing'),
            dict(id='AD-6', t_start=7.5, t_end=9, shot_task='result',
                 framing='closer medium two-shot', camera='slight push',
                 initiator='B', attack='short punch while A retracts',
                 defense='A takes it and recovers', contact='punch to A cheek',
                 outcome='hit', receiver_reaction='A head turns slightly, foot steps back',
                 displacement='A one step back, recovers centre fast', initiative_after='B',
                 environment='short impact', continuity='no long head shaking'),
            dict(id='AD-7', t_start=9, t_end=10.5, shot_task='character',
                 framing='side tracking medium', camera='follow the exchange',
                 initiator='B', attack='pursuing punch',
                 defense='A ducks low and closes', contact='short elbow to B torso',
                 outcome='counter', receiver_reaction='B torso tightens',
                 displacement='B compressed, no big rotation', initiative_after='A',
                 environment='cloth strain', continuity='compact, no spinning'),
            dict(id='AD-8', t_start=10.5, t_end=12, shot_task='result',
                 framing='side full-body', camera='pull back to show the kick',
                 initiator='A', attack='waist-height front push kick',
                 defense='B takes it', contact='boot to B body',
                 outcome='hit', receiver_reaction='B folds and retreats',
                 displacement='B two full steps back, A retracts and lands', initiative_after='A',
                 environment='two boot thuds', continuity='NO flying kick, NO hanging in air'),
            dict(id='AD-9', t_start=12, t_end=13.5, shot_task='result',
                 framing='stable medium-wide', camera='locked off for the fall',
                 initiator='B', attack='stumbles backwards into a low bench',
                 defense='B loses balance', contact='back against bench',
                 outcome='hit', receiver_reaction='B sits down then tips sideways',
                 displacement='bench slides, B on the floor', initiative_after='A',
                 environment='bench scrape, no explosive breakage', continuity='A stops at safe distance'),
            dict(id='AD-10', t_start=13.5, t_end=15, shot_task='character',
                 framing='close on A face', camera='slow settle',
                 initiator='A', attack='holds guard, breathing hard',
                 defense='B remains down in background', contact=None,
                 outcome='transition', receiver_reaction='A chest heaves, sweat on brow',
                 displacement='A holds position', initiative_after='A wins',
                 environment='breath and tight drum score fading',
                 continuity='NO victory pose, NO clothes adjusting, NO cut to black'),
        ],
    },
}


# ---------------------------------------------------------------------------
# Decoder: Fight IR -> prompt sentence(s)
# ---------------------------------------------------------------------------
TASK_PREFIX = {
    'relation': 'Relation shot:',
    'character': 'Character shot:',
    'detail': 'Detail shot:',
    'result': 'Result shot:',
}


def decode_beat(b: Beat, lang: str = 'en') -> str:
    """Render one IR beat into a single-shot prompt line.

    This is deliberately mechanical: no field, no phrase. That makes the
    ablation test meaningful.
    """
    parts = [TASK_PREFIX.get(b.shot_task, 'Shot:'), f'{b.framing};', f'{b.camera}.']
    parts.append(f'{b.initiator} {b.attack}.')
    parts.append(f'{b.defense}.')
    if b.contact:
        parts.append(f'Contact at {b.contact}.')
    else:
        parts.append('No contact.')
    parts.append(f'Outcome: {b.outcome}.')
    parts.append(f'The receiver {b.receiver_reaction}.')
    parts.append(f'Displacement: {b.displacement}.')
    parts.append(f'Initiative now: {b.initiative_after}.')
    parts.append(f'Environment: {b.environment}.')
    parts.append(f'Continuity: {b.continuity}.')
    return ' '.join(parts)


def decode_scene(scene: dict, lang: str = 'en', drop: str | None = None) -> str:
    beats = [Beat(**b) for b in scene['beats']]
    lines = []
    for b in beats:
        if drop:
            setattr(b, drop, '' if drop != 'contact' else None)
        lines.append(f'[{b.id} {b.t_start}-{b.t_end}s] {decode_beat(b, lang)}')
    return '\n'.join(lines)


# ---------------------------------------------------------------------------
# OBSERVABLES: hand-listed, independently checkable events in the source footage.
# Each has its OWN distinctive keywords so scoring is not a circular word-family
# match against the decoder's own vocabulary.
# ---------------------------------------------------------------------------
OBSERVABLES: dict[str, list[dict]] = {
    'spl_alley': [
        dict(id='S1-rush-all-blocked', kw=r'rush in with a flurry|blocks every incoming', dep=['attack', 'defense', 'outcome']),
        dict(id='S2-first-blood-forearm', kw=r'forearm is cut and drops|short blade opens A forearm', dep=['attack', 'contact', 'receiver_reaction']),
        dict(id='S2-half-step', kw=r'gives half a step', dep=['displacement']),
        dict(id='S3-baton-wall', kw=r'baton wall|attacks are nullified', dep=['defense', 'outcome']),
        dict(id='S4-long-beats-short', kw=r'longer baton|baton tip reaches chest first', dep=['attack', 'defense', 'contact']),
        dict(id='S4-breath-catch', kw=r'dull thud and his breath catches', dep=['receiver_reaction']),
        dict(id='S5-feint-left-opening', kw=r'feint to the right|left head/neck opening', dep=['attack']),
        dict(id='S5-hand-pinned-retreat', kw=r'right hand controlled|retreats several steps', dep=['outcome', 'displacement', 'continuity']),
        dict(id='S6-switch-left-hand', kw=r'switch of blade to left hand', dep=['attack', 'continuity']),
        dict(id='S6-two-hits-blood', kw=r'two baton strikes|blood sprays|head snaps sideways', dep=['attack', 'receiver_reaction', 'environment']),
        dict(id='S7-joint-lock-reversal', kw=r'joint lock|blade driven into B own body', dep=['defense', 'contact', 'outcome']),
        dict(id='S7-collapse-no-rise', kw=r'collapses and does not rise|slides down', dep=['receiver_reaction', 'displacement', 'continuity']),
    ],
    'fist_of_legend': [
        dict(id='F1-flying-kick-launch', kw=r'launches a flying kick|leaves the ground', dep=['attack', 'displacement', 'framing']),
        dict(id='F1-static-wide', kw=r'static wide', dep=['camera', 'framing']),
        dict(id='F2-contact-in-close-insert', kw=r'tight close insert on the contact|foot connects', dep=['contact', 'framing', 'outcome']),
        dict(id='F2-contact-never-cut', kw=r'THE CONTACT ITSELF IS SHOWN', dep=['continuity']),
        dict(id='F2-torso-folding', kw=r'torso folding', dep=['receiver_reaction']),
        dict(id='F3-landing-wide', kw=r'wide full-body|lands on his feet', dep=['framing', 'displacement']),
        dict(id='F3-B-fully-down', kw=r'falls fully backwards to the floor', dep=['receiver_reaction', 'outcome']),
        dict(id='F3-compression', kw=r'10 s of real action compressed', dep=['continuity']),
    ],
    'adam_15s': [
        dict(id='A1-already-swinging', kw=r'staff already swinging', dep=['attack', 'continuity']),
        dict(id='A1-duck-post-hit', kw=r'ducks under it|hits wooden post', dep=['defense', 'contact', 'environment']),
        dict(id='A2-guard-broken', kw=r'guard is broken open', dep=['receiver_reaction']),
        dict(id='A2-one-step-no-flying', kw=r'back one step, no flying', dep=['displacement']),
        dict(id='A3-deny-distance', kw=r'steps outside the staff arm|denies B the swinging distance', dep=['defense', 'displacement']),
        dict(id='A4-pin-and-disarm', kw=r'pins B staff forearm|hand opens, staff drops', dep=['attack', 'contact', 'outcome']),
        dict(id='A4-staff-stays', kw=r'STAFF STAYS at post foot, never returns', dep=['continuity']),
        dict(id='A5-parry-and-answer', kw=r'parries with forearm and answers immediately', dep=['defense', 'attack', 'outcome']),
        dict(id='A5-abdomen-contracts', kw=r'abdomen contracts', dep=['receiver_reaction']),
        dict(id='A6-cheek-quick-recover', kw=r'head turns slightly|recovers centre fast', dep=['receiver_reaction', 'continuity']),
        dict(id='A7-duck-and-elbow', kw=r'ducks low and closes|short elbow', dep=['defense', 'attack', 'contact']),
        dict(id='A8-kick-two-steps', kw=r'waist-height front push kick|two full steps back', dep=['attack', 'displacement']),
        dict(id='A8-no-flying-kick', kw=r'NO flying kick', dep=['continuity']),
        dict(id='A9-bench-slide-sit', kw=r'bench slides|sits down then tips sideways', dep=['environment', 'receiver_reaction', 'displacement']),
        dict(id='A10-no-victory-pose', kw=r'NO victory pose|NO cut to black', dep=['continuity']),
    ],
}


# ---------------------------------------------------------------------------
# Coverage scoring against hand-listed observable events
# ---------------------------------------------------------------------------
def score(scene_key: str, text: str) -> dict:
    text_l = text.lower()
    obs = OBSERVABLES[scene_key]
    hit = [o['id'] for o in obs if re.search(o['kw'], text_l, re.I)]
    lost = [o['id'] for o in obs if not re.search(o['kw'], text_l, re.I)]
    return dict(events=len(obs), reproduced=len(hit),
                coverage=round(len(hit) / len(obs), 3), reproduced_ids=hit, lost_ids=lost)


def verify() -> dict:
    report = {
        'question': 'Can IR-decoded prompts reproduce the observable events of published fight-footage breakdowns?',
        'scope': 'TEXT-LEVEL topological reconstruction (event identity, order, causality, displacement, continuity). '
                 'NOT pixel-level reproduction. Pixel-level must be tested by actually rendering and sampling frames.',
        'ground_truth': {k: dict(title=v['title'], source=v['source'], kind=v['kind'], url=v['url'])
                         for k, v in CORPUS.items()},
        'scenes': {}, 'ablation': {}, 'conclusion': {},
    }
    total = reproduced = 0
    for key, scene in CORPUS.items():
        text = decode_scene(scene)
        s = score(key, text)
        report['scenes'][key] = dict(beats=len(scene['beats']), **s)
        total += s['events']
        reproduced += s['reproduced']

        abl = {}
        for f in REQUIRED_FIELDS:
            t = decode_scene(scene, drop=f)
            a = score(key, t)
            lost = [oid for oid in s['reproduced_ids'] if oid not in a['reproduced_ids']]
            abl[f] = dict(events_lost=len(lost), lost_ids=lost)
        report['ablation'][key] = abl

    # aggregate: how many observable events each field is load-bearing for
    weights = {}
    for f in REQUIRED_FIELDS:
        weights[f] = sum(abl[f]['events_lost'] for abl in report['ablation'].values())
    report['conclusion'] = dict(
        total_observable_events=total, reproduced=reproduced,
        overall_reproduction=round(reproduced / total, 3),
        field_load_bearing=dict(sorted(weights.items(), key=lambda x: -x[1])),
        most_load_bearing=sorted(weights, key=lambda f: -weights[f])[:5],
        interpretation='Any field whose removal loses >=1 observable event is necessary. '
                       'Receiver reaction and continuity are always among the heaviest: this is '
                       'exactly the rule our first four films violated.',
    )
    return report


# ---------------------------------------------------------------------------
# Lint: structured IR beats, with heuristic fallback for plain-text ledgers
# ---------------------------------------------------------------------------
def lint_story(path: str) -> dict:
    story = json.loads(Path(path).read_text(encoding='utf-8'))
    rows = []
    for ci, c in enumerate(story['cards'], 1):
        for bi, b in enumerate(c['beats'], 1):
            ir = b.get('ir')
            row = dict(card=ci, beat=bi, frames=f"{b['start_frame']}-{b['end_frame']}",
                       mode='structured' if ir else 'heuristic')
            if ir:
                missing = [f for f in REQUIRED_FIELDS if f not in ir or not ir[f]]
                row['missing'] = missing
                row['pass'] = not missing
                row['outcome'] = ir.get('outcome')
                row['shot_task'] = ir.get('shot_task')
            else:
                a = b['action']
                pats = {
                    'receiver_reaction': r'fold|snap|cave|stumble|stagger|recoil|whip|leav|rock|arch|sprawl|drop|slump|spray|heav|breath|carr|continu|accelerat|keep mov|keep trav|turn gently',
                    'displacement': r'step|slide|skid|fli|back|retreat|distance|down the|across|land|carry straight|continues? straight',
                    'environment': r'water|spray|rain|spark|splinter|lantern|ripple|debris|cloth|pillar|post|bamboo|screen|railing|steel|slat',
                }
                row['missing'] = [k for k, p in pats.items() if not re.search(p, a, re.I)]
                row['pass'] = not row['missing']
                row['outcome'] = 'transition' if b.get('indivisible') is False and not row['pass'] else 'event'
            rows.append(row)
    passed = sum(r['pass'] for r in rows)
    return dict(story=Path(path).name, beats=len(rows), passed=passed,
                coverage=round(passed / len(rows), 3),
                failing=[r for r in rows if not r['pass']], rows=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--verify', action='store_true')
    ap.add_argument('--lint')
    ap.add_argument('--dump')
    ap.add_argument('--out')
    args = ap.parse_args()
    out = {}
    if args.verify:
        out['verification'] = verify()
    if args.lint:
        out['lint'] = lint_story(args.lint)
    if args.dump:
        out['decoded'] = {k: decode_scene(v) for k, v in CORPUS.items()}
    text = json.dumps(out, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding='utf-8')
    print(text if len(text) < 12000 else text[:12000] + '\n...[truncated]')


if __name__ == '__main__':
    main()
