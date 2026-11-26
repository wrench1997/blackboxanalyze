"""Explicit, untrained vocabulary/window bootstrap; never a promoted model."""
from .pg331_web_tokenizer import validate_vocabulary

def fit_train_vocabulary(rows,base_vocabulary):
    """Fit coordinates, not weights: only train inputs and declared ontology.

    An input-coordinate row need not yet have policy targets; it never becomes
    weight-training eligible merely because its vocabulary is representable.
    """
    from .pg331_web_tokenizer import build_vocabulary,_ontology
    from .audit_runtime_contract import digest
    if not rows:raise ValueError('empty_train_coordinate_rows')
    records=[];seen=set()
    for row in rows:
        if row.get('split')!='train' or row.get('vocabulary_fit_eligible') is not True:
            raise ValueError('non_train_vocabulary_row')
        tokens=row.get('context_tokens')
        if not isinstance(tokens,list) or not tokens or any(not isinstance(t,str) for t in tokens):
            raise ValueError('invalid_train_coordinate_tokens')
        if digest(tokens)!=row.get('input_sha256'):raise ValueError('train_coordinate_hash_mismatch')
        if row['input_sha256'] in seen:raise ValueError('duplicate_coordinate_row')
        seen.add(row['input_sha256'])
        if any(fragment in t.lower() for t in tokens for fragment in ['http://','https://','raw_payload=','oracle_answer=','family_label=']):
            raise ValueError('raw_or_answer_coordinate_rejected')
        records.append({'context_tokens':tokens})
    # This inventory is generated from field declarations, not old sampled
    # vocabulary artifacts, heldout sequences, outputs or evaluator labels.
    ontology=_ontology();inventory=[]
    for axis,definition in ontology['axes'].items():
        for field in definition['fields']:
            for state in ('abstract','not_observed','unknown'):
                inventory.append(f'{axis}_field_{field}={state}')
    vocabulary=build_vocabulary([{'context_tokens':inventory}]+records,base_vocabulary=base_vocabulary)
    return vocabulary,{'fit_split':'train_only','coordinate_rows':len(rows),'heldout_rows_used':0,
        'declared_inventory_tokens':len(inventory),'old_ids_preserved':all(vocabulary[t]==i for t,i in base_vocabulary.items()),
        'weight_training_eligibility_granted':False,'policy_targets_fit':False}

def expand_state(state,old_vocabulary,new_vocabulary,*,max_length,seed,initializer_range):
    import torch
    validate_vocabulary(old_vocabulary);validate_vocabulary(new_vocabulary)
    if any(new_vocabulary.get(t)!=i for t,i in old_vocabulary.items()):
        raise ValueError('legacy_token_id_changed')
    token_key='backbone.token_embedding.weight';lm_key='backbone.lm_head.weight'
    position_key='backbone.position_embedding.weight'
    old=state[token_key];positions=state[position_key]
    if (old.ndim!=2 or old.shape[0]!=len(old_vocabulary) or
        not torch.equal(old,state[lm_key]) or positions.ndim!=2 or
        positions.shape[1]!=old.shape[1] or type(max_length) is not int or max_length<positions.shape[0]):
        raise ValueError('checkpoint_embedding_contract')
    generator=torch.Generator(device='cpu').manual_seed(seed)
    embedding=torch.empty(len(new_vocabulary),old.shape[1],dtype=old.dtype)
    embedding.normal_(0,initializer_range,generator=generator);embedding[:len(old_vocabulary)].copy_(old)
    expanded_positions=torch.empty(max_length,old.shape[1],dtype=positions.dtype)
    expanded_positions.normal_(0,initializer_range,generator=generator)
    expanded_positions[:positions.shape[0]].copy_(positions)
    result=dict(state);result[token_key]=embedding;result[lm_key]=embedding;result[position_key]=expanded_positions
    return result


def expand_slot_state(state, old_classes, additions, *, seed, initializer_range):
    """Append declared output coordinates; preserve every existing ID/weight.

    New rows are untrained. Free-running predictions may change; only a
    teacher-forced legacy path has an exact old-logit preservation contract.
    This operation grants neither training eligibility nor send authority.
    """
    import math
    import torch
    if not old_classes or set(additions) - set(old_classes):
        raise ValueError('unknown_slot')
    if type(seed) is not int or not math.isfinite(initializer_range) or initializer_range <= 0:
        raise ValueError('invalid_slot_initialization')
    classes = {}
    for slot, values in old_classes.items():
        if not values or any(type(i) is not int for i in values.values()) or sorted(values.values()) != list(range(len(values))):
            raise ValueError('non_contiguous_slot_ids')
        new = dict(values)
        extra = additions.get(slot, [])
        if not isinstance(extra, list) or any(not isinstance(v, str) or not v for v in extra):
            raise ValueError('invalid_slot_additions')
        if len(set(extra)) != len(extra) or any(v in values for v in extra):
            raise ValueError('duplicate_slot_addition')
        for value in extra:
            new[value] = len(new)
        classes[slot] = new
    previous_key = 'previous_value_embedding.weight'
    previous = state[previous_key]
    old_max = max(map(len, old_classes.values())) + 1
    new_max = max(map(len, classes.values())) + 1
    if previous.ndim != 2 or previous.shape[0] != old_max or previous.device.type != 'cpu':
        raise ValueError('previous_value_embedding_contract')
    generator = torch.Generator(device='cpu').manual_seed(seed)
    result = dict(state)
    for slot, values in old_classes.items():
        for head in ('slot_heads', 'slot_aux_heads'):
            wk, bk = f'{head}.{slot}.weight', f'{head}.{slot}.bias'
            weight, bias = state[wk], state[bk]
            if weight.shape != (len(values), previous.shape[1]) or bias.shape != (len(values),):
                raise ValueError('slot_head_shape_contract')
            if weight.device.type != 'cpu' or bias.device.type != 'cpu':
                raise ValueError('slot_cpu_migration_required')
            if len(classes[slot]) == len(values):
                continue
            expanded = torch.empty(len(classes[slot]), weight.shape[1], dtype=weight.dtype)
            expanded.normal_(0, initializer_range, generator=generator)
            expanded[:len(values)].copy_(weight)
            expanded_bias = torch.zeros(len(classes[slot]), dtype=bias.dtype)
            expanded_bias[:len(values)].copy_(bias)
            result[wk], result[bk] = expanded, expanded_bias
    if new_max != old_max:
        expanded = torch.empty(new_max, previous.shape[1], dtype=previous.dtype)
        expanded.normal_(0, initializer_range, generator=generator)
        expanded[:old_max].copy_(previous)
        result[previous_key] = expanded
    return result, classes
