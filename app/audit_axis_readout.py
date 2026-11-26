"""Neural readout coordinates, no rule decisions, labels, or network access."""
import torch
from torch import nn

class AxisReadout(nn.Module):
    def __init__(self,d_model,slot_classes):
        super().__init__()
        self.heads=nn.ModuleDict({s:nn.Linear(d_model*26,len(values)) for s,values in slot_classes.items()})
    def forward(self,features):return {s:head(features) for s,head in self.heads.items()}

def axis_positions(ids,mask,vocabulary,axes):
    if ids.ndim!=2 or ids.shape!=mask.shape or len(axes)!=13 or len(set(axes))!=13:
        raise ValueError('axis_position_shape')
    coordinates=[]
    for axis in axes:
        for suffix in ('state','value'):
            prefix=f'runtime_{axis}_{suffix}='
            candidates=[i for t,i in vocabulary.items() if t.startswith(prefix)]
            if not candidates:raise ValueError('axis_coordinates_missing')
            match=torch.zeros_like(mask,dtype=torch.bool)
            for token_id in candidates:match|=(ids==token_id)
            match &= mask.bool()
            if not torch.all(match.sum(dim=1)==1):raise ValueError('axis_token_count_not_one')
            coordinates.append(match.long().argmax(dim=1))
    return torch.stack(coordinates,dim=1)

def readout_features(hidden,mask,positions,*,mode):
    if hidden.ndim!=3 or hidden.shape[:2]!=mask.shape or positions.shape!=(hidden.shape[0],26):
        raise ValueError('axis_hidden_shape')
    if not torch.all(mask.any(dim=1)):raise ValueError('empty_context')
    if mode=='axis':
        if torch.any(positions<0) or torch.any(positions>=hidden.shape[1]):raise ValueError('axis_position_range')
        if not torch.all(mask.gather(1,positions).bool()):raise ValueError('axis_points_to_padding')
        selected=hidden.gather(1,positions.unsqueeze(-1).expand(-1,-1,hidden.shape[-1]))
    elif mode=='boundary':
        # Last valid position, not count-1: arbitrary padding cannot shift readout.
        indexes=torch.arange(hidden.shape[1],device=hidden.device).unsqueeze(0).expand_as(mask)
        last=indexes.masked_fill(~mask.bool(),-1).max(dim=1).values
        selected=hidden[torch.arange(hidden.shape[0],device=hidden.device),last].unsqueeze(1).expand(-1,26,-1)
    else:raise ValueError('unknown_readout_mode')
    return selected.reshape(hidden.shape[0],-1)/(26**.5)
