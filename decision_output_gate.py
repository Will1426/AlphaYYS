"""Keep ambiguous attributions in diagnostics without publishing a caster or action label."""
def withheld_reason(event):
    evidence=event["decision_evidence"]
    if not event.get("actor") or event.get("training_action") or event["actor_before"].get("unit"):
        return None
    cluster=evidence.get("actor_cluster") or {}
    supporting_times=set(cluster.get("supporting_title_turns_s",()))
    anchors=set(cluster.get("anchored_turns_s",()))
    stamp=event["time_s"]
    # A panel can appear and disappear without the player casting. With just one
    # earlier anchor, similar art establishes whose menu it was but not a cast.
    if (cluster and stamp not in anchors|supporting_times and len(anchors|supporting_times)<2
            and not event.get("target") and not evidence.get("matched_title")):
        return "same_panel_without_independent_cast_evidence"
    effect=event.get("effect_target") or {}
    camp={"all_allies":"ally","self":"ally","all_enemies":"enemy"}.get(effect.get("scope"))
    if (camp and evidence.get("ring_side") in {"ally","enemy"} and evidence["ring_side"]!=camp
            and not ((anchors|supporting_times)-{stamp})):
        # In particular a follow-up banner may belong to another unit. An
        # incidental activation is allowed when the caster is independently known.
        return "banner_owner_unconfirmed_across_opposing_ring_and_effect"
    return None


def apply_to_report(report):
    for event in report["events"]:
        reason=withheld_reason(event)
        if reason:
            evidence=event["decision_evidence"]
            evidence["unconfirmed_attribution"]={"actor":event["actor"],"skill":event.get("skill"),
                "method":event.get("skill_method"),"effect_target":event.get("effect_target"),"reason":reason}
            event.update(actor=None,skill=None,skill_method=None,effect_target=None,target_scope=None)
    return report
