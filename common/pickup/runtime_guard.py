"""Hard failures in the running PhysX configuration. Retain each attempt in the denominator."""
import json,os
from pathlib import Path
OUT=Path(os.environ['OUT'])
EXCLUSIONS={
    'sandglass_block': dict(issue='rigid_point_instancer_capacity',observed='additional_01_000_r0',
         description='3585 instances in a rigid-body PointInstancer, GPU simulation buffer overflow.'),
    'rotary_shutter_pocket_ashtray': dict(issue='aggregate_pairs_capacity',observed='coverage_12_000_r0',
         description='PhysX reported that the GPU totalAggregatePairsCapacity was insufficient.'),
}
def reason(name):
    return EXCLUSIONS.get(name,{}).get('issue')
def allowed(stem):
    if not stem.startswith(('sweep_', 'additional_', 'coverage_')):return True
    import numpy as np
    with np.load(OUT/'plan'/(stem+'.npz')) as f:
        return not reason(json.loads(str(f['info']))['name'])
if __name__=='__main__':
    (OUT/'runtime_exclusions.json').write_text(json.dumps(dict(excluded=EXCLUSIONS,
        rule='Keep entries in attempted layouts. Do not use simulation results or retry assets with runtime errors in these batches.'),indent=2))
