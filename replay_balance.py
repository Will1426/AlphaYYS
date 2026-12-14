"""Evaluate CN battle labels against reviewed public maintenance notices."""
import hashlib
import json
from datetime import date
from functools import lru_cache
from pathlib import Path

from replay_version import CN, as_time

HISTORY = Path(__file__).with_name("data") / "balance-history.json"


@lru_cache(maxsize=1)
def history():
    payload = HISTORY.read_bytes()
    return json.loads(payload), hashlib.sha256(payload).hexdigest()


@lru_cache(maxsize=1)
def reviewed_mentions():
    payload = HISTORY.with_name("notice-reviews.json").read_bytes()
    rows = json.loads(payload)["reviews"]
    return {(r["kind"],r["subject"],r["day"]): r for r in rows}, hashlib.sha256(payload).hexdigest()


@lru_cache(maxsize=1)
def dated_skill_kits():
    return json.loads(HISTORY.with_name("dated-skill-kits.json").read_text("utf8"))


def _names(value):
    if isinstance(value, str):
        return {value} if value else set()
    if isinstance(value, dict):
        value = value.values()
    return {n for group in (value or ()) for n in _names(group)}


def assess_balance(version, *, actors=(), targets=(), roster=(), souls=(), scope="action",
                   roster_complete=True, skill=None):
    """Check mechanism *redesigns* for observed units. This supplies no numeric simulator state."""
    if scope not in {"action","roster"}:
        raise ValueError("scope must be action or roster")
    doc, digest = history()
    actors = _names(actors)
    sets = _names(souls)
    subjects = {"unit": _names(roster) | actors | _names(targets), "soul": sets}
    out = {"scope":scope,"subjects":{"units":sorted(subjects["unit"]),"souls":sorted(sets)},
           "roster_complete":bool(roster_complete),"souls_observed":bool(sets),
           "soul_coverage":"confirmed_sets_only" if sets else "unobserved",
           "date_basis":version.get("date_basis"),"patch_id":None,"patch_transition":None,
           "evidence":[],"possible_interactions":[],"historical_override":None,
           "reference_day":doc["reference_day"],"ledger_sha256":digest,"coverage":None,
           "rules_scope":"observed_action_or_lineup_labels_only"}

    def done(status, reason, eligible=False):
        return dict(out, status=status,reason=reason,eligible=eligible)

    if not version.get("effective_utc"):
        return done("missing_date","video_date_unavailable")
    day = as_time(version["effective_utc"]).astimezone(CN).date()
    stamp = day.isoformat()
    out["video_day"] = stamp
    unreleased = sorted(n for n in subjects["unit"] if doc["known_unit_releases"].get(n,"")>stamp)
    if unreleased:
        out["unreleased"] = unreleased
        return done("pre_release","unit_not_available_at_video_date")
    if not subjects["unit"] or (scope == "action" and not actors):
        return done("unknown_subjects","no_confirmed_actor_or_roster")
    if scope=="roster" and not roster_complete:
        return done("unknown_subjects","incomplete_roster")
    # A future catalogue cannot attest pre-update mechanics. Bind the exact reviewed
    # baseline, or a later real revision if that revision is itself earlier than the film.
    ref = doc["reference_day"]
    sha = version.get("visual_catalog_sha") or version.get("catalog_sha")
    if sha not in doc["equivalent_data_revisions"]:
        if not version.get("catalog_sha") or not version.get("catalog_upstream_time"):
            return done("uncovered","baseline_revision_unknown_or_changed")
        anchor = as_time(version["catalog_upstream_time"])
        if anchor>as_time(version["effective_utc"]):
            return done("uncovered","future_snapshot_not_reviewed")
        ref = anchor.astimezone(CN).date().isoformat()
    out["comparison_day"] = ref
    lo,hi = sorted([ref,stamp])
    if lo<doc["coverage_start"] or hi>doc["review_through"]:
        return done("uncovered","date_outside_reviewed_public_notice_range")
    unchecked = {k: sorted(names-set(doc["reviewed_subjects"][k])) for k,names in subjects.items()}
    out["unreviewed_subjects"] = unchecked
    if any(unchecked.values()):
        return done("uncovered","subject_not_indexed_in_notice_corpus")
    notices = {n["day"]:n for n in doc["notices"]}
    anchor_day = max((d for d in notices if d<=lo),default=None)
    if not anchor_day:
        return done("uncovered","no_starting_notice")
    active_day = max(d for d in notices if d<=stamp)
    out["coverage"] = {"from":lo,"to":hi,"first_notice":notices[anchor_day],
                       "maintenance_notice":notices[active_day],"reviewed_notice_count":sum(anchor_day<=d<=hi for d in notices),
                       "source_set":"data/balance-history.json#notices",
                       "coverage_kind":"reviewed_published_cn_live_notices_for_named_subjects"}
    matching, dependent, near, possible_near = [], [], [], []
    for r in doc["changes"]:
        if r["subject"] not in subjects[r["kind"]]:
            continue
        missing = {k for k,names in r.get("requires",{}).items() if not set(names)<=subjects[k]}
        # A complete side-by-side roster excludes an absent partner. An unseen set or
        # missing character on a partial roster is reported as a possible interaction.
        if "unit" in missing and roster_complete:
            continue
        close = abs((date.fromisoformat(r["day"])-day).days)<=r["margin_days"]
        if missing:
            if close or lo<r["day"]<=hi:
                item = dict(r,unconfirmed_kinds=sorted(missing))
                dependent.append(item)
                if close:
                    possible_near.append(item)
            continue
        matching.append(r)
        if close:
            near.append(r)
    out["possible_interactions"] = dependent
    milestones = [r for r in matching if r["day"]<=stamp]
    if not milestones:
        milestones = [r for r in doc["changes"] if r["day"]<=stamp and r["class"] in {"release","mechanism"}]
    if milestones:
        mark = max(milestones,key=lambda r:r["day"])
        out["patch_id"] = "CN-"+mark["day"]
        out["balance_milestone"] = {k:mark[k] for k in ("day","subject","class","source")}
    else:
        out["patch_id"]="CN-baseline-"+doc["coverage_start"]
    if near:
        out["patch_transition"] = True
        out["evidence"]=[dict(r,relation="transition") for r in near]
        return done("transition","confirmed_subject_near_live_change")
    if possible_near:
        return done("unknown_transition","unconfirmed_partner_or_equipment_near_documented_change")
    docs_by_kind = doc["unresolved_mentions"]
    pending = {k:{n:[d for d in docs_by_kind[k].get(n,()) if lo<d<=hi or abs((date.fromisoformat(d)-day).days)<=2]
                  for n in sorted(names)} for k,names in subjects.items()}
    reviews, review_digest = reviewed_mentions()
    out["notice_review_sha256"] = review_digest
    unresolved = {}
    modelling = []
    excluded = []
    for kind, names in pending.items():
        for subject, days in names.items():
            for changed in days:
                review = reviews.get((kind, subject, changed))
                if not review or review.get("body_sha256") != notices[changed]["body_sha256"]:
                    unresolved.setdefault(kind, {}).setdefault(subject, []).append(changed)
                    continue
                decision = review["classification"]
                partner = review.get("requires_unit")
                absent = partner and ((roster_complete and partner not in subjects["unit"]) or
                                      doc["known_unit_releases"].get(partner, "") > stamp)
                detail = {"subject":subject, "day":changed, "source":review["source"], "classification":decision}
                if partner:
                    detail["requires_unit"] = partner
                rule_ref = review.get("historical_change_ref")
                linked = rule_ref and any([rec["kind"],rec["subject"],rec["day"]]==rule_ref
                                          and rec.get("historical_rule") for rec in matching)
                certificate = review.get("reviewed_scopes", {}).get(scope, {})
                recorded_roster = (scope=="roster" and roster_complete and certificate.get("source")
                                   and set(certificate.get("fields",()))=={"picks","onmyoji","result"}
                                   and certificate["from"]<=stamp<certificate["until"])
                if recorded_roster:
                    detail["verified_fields"] = certificate["fields"]
                if decision == "明确无关" or (decision == "已建模" and (absent or linked)) or recorded_roster:
                    excluded.append(detail)
                else:
                    modelling.append(detail)
    out["excluded_reviewed_mentions"] = excluded
    if unresolved:
        out["unresolved_notices"] = unresolved
        return done("uncovered","unclassified_subject_or_skill_mentions_in_public_notices")
    if modelling:
        out["pending_mechanism_reviews"] = modelling
        return done("unmodelled_change","reviewed_notice_requires_historical_mechanism")
    if (date.fromisoformat(doc["review_through"])-day).days<2:
        return done("unknown_transition","two_day_transition_window_extends_beyond_review")
    out["patch_transition"]=False
    changes = [r for r in matching if lo<r["day"]<=hi]
    out["evidence"]=[dict(r,relation="between_video_and_reference") for r in changes]
    for row in [*changes,*dependent]:
        if row["class"]!="mechanism":
            continue
        # A model is admissible only within its explicitly dated coverage and for
        # the same catalogue against which its rules were documented.
        profile = row.get("historical_rule") or {}
        if not (profile.get("from","~")<=stamp<=profile.get("until","") and profile.get("source")
                and profile.get("rules") and sha==profile.get("catalog_sha")):
            return done("unmodelled_change","confirmed_or_possible_unmodelled_mechanism_change")
    if skill and len(actors)==1:
        actor = next(iter(actors))
        out["historical_override"]=next((r for r in doc["skill_scopes"] if r["actor"]==actor and
            r["skill"]==skill and r["from"]<=stamp<=r["until"]),None)
        kit=dated_skill_kits()
        observation=kit["capture_day_cn"]
        item=kit["units"].get(actor,{})
        choice=item.get("explicit_click_scopes",{}).get(skill)
        if sha==kit["reference_sha"] and observation<stamp and skill in item.get("skills",()):
            out["historical_kit_anchor"]={"subject":actor,"kit_sha256":item["kit_sha256"],
                "source":kit["source"],"commit":kit["upstream_commit"],"observation_day":observation,
                "verified_fields":kit["verified_fields"]}
            changed=any(r["subject"]==actor and observation<r["day"]<=stamp
                        for r in doc["changes"] if r["kind"]=="unit")
            mentioned=any(observation<date_key<=stamp and
                          reviews.get(("unit",actor,date_key),{}).get("classification")!="明确无关"
                          for date_key in docs_by_kind["unit"].get(actor,()))
            if not out["historical_override"] and choice and not changed and not mentioned:
                out["historical_override"]={"actor":actor,"skill":skill,"scope":choice,
                    "from":observation,"until":stamp,"source":kit["source"],"kit_sha256":item["kit_sha256"]}
    return done("reviewed_history","no_unmodelled_redesign_in_reviewed_scopes",True)
