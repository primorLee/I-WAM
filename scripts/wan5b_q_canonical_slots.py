"""Translate audited episode-wide object identities into fixed Q slots.

Detector track IDs are local to a video. They must never be treated as shared
human/robot identities merely because their integers or image positions match.
"""
FIXED_SLOT_POLICY = 'subject_first_human_interaction_order_v1'


def canonical_slots_for_tracks(row, side, seeds, max_slots=6):
    if side not in ('human', 'robot'):
        raise ValueError('Unknown video side')
    if row.get('slot_policy') != FIXED_SLOT_POLICY:
        raise ValueError('Canonical object identities must be annotated before fixed-slot training')
    entries = row.get('canonical_object_slots')
    if not isinstance(entries, list) or not entries or len(entries) > max_slots:
        raise ValueError('Missing or oversized canonical slot list; retain source data for inspection')
    mappings = {'human': {}, 'robot': {}}
    last_frame = -1
    for slot, entry in enumerate(entries):
        role = 'effector' if slot == 0 else 'object'
        if entry.get('slot') != slot or entry.get('role') != role:
            raise ValueError('Slot zero is the acting subject; remaining slots are ordered objects')
        if slot:
            frame = entry.get('first_interaction_human_frame')
            if type(frame) is not int or frame < 0 or frame < last_frame:
                raise ValueError('Object slots need ordered human first-interaction frame labels')
            last_frame = frame
        for source, prefix in (('human', 'h'), ('robot', 'r')):
            track = entry.get(source + '_id')
            if track is None:
                continue  # Missing tracked counterpart is not a fabricated identity.
            if (not isinstance(track, str) or not track.startswith(prefix)
                    or not track[1:].isdigit() or track in mappings[source]):
                raise ValueError('Invalid or duplicated per-video track ID')
            mappings[source][track] = (slot, role)
        if entry.get('human_id') is None and entry.get('robot_id') is None:
            raise ValueError('Canonical object has no observed track on either side')
    prefix = 'h' if side == 'human' else 'r'
    ids = [prefix + str(int(seed['id'])) for seed in seeds]
    if len(set(ids)) != len(ids) or set(ids) != set(mappings[side]):
        raise ValueError('Canonical labels must cover all retained tracks without inventing tracks')
    slots, roles = [], []
    for seed, track in zip(seeds, ids):
        slot, role = mappings[side][track]
        if seed.get('role') != role:
            raise ValueError('Canonical acting-subject role conflicts with geometry annotation')
        slots.append(slot); roles.append(role)
    return slots, roles
