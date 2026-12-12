"""Save only the arrays needed for Figure 4, without pickle dependencies."""
from pathlib import Path
import pickle
import numpy as np
from cells import label
root = Path(__file__).resolve().parent / 'results'
def export():
    data = {}
    for condition in ('moving', 'fixed'):
        for seed in range(3):
            name = f'{condition}_seed{seed}'
            with (root / (name + '.pkl')).open('rb') as f:
                run = pickle.load(f)
            net, world, cells = run['net'], run['world'], run['cells']
            w = net.W
            np.testing.assert_allclose(np.linalg.norm(w,axis=1), 1)
            np.testing.assert_array_equal(label(cells['mean_firing'], (w[:,36:]**2).sum(1)), cells['labels'])
            data[name+'_W'] = w
            data[name+'_mean'] = cells['mean_firing']
            data[name+'_objects'] = world.object_code
            data['locations'] = world.location_code
    np.savez_compressed(root/'figure4_weights.npz', **data)

if __name__ == '__main__':
    export()
