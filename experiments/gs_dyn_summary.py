import json, glob, sys
for f in sorted(glob.glob('experiments/results/gs_latentdim_nz*_it*_seed0_*.json')):
    j = json.load(open(f)); d = j['dynamics']
    pick = [x for x in d if x['it'] in (500, 1000, 2000, 3000, 3999, 4999, 2999)]
    print(f.split('seed0')[1][:-5], 'nz', j['nz'], 'sigma', j['sigma'], 'lr', j['lr'], 'w_grad', j['w_grad'], 'softclip', j['softclip'])
    print('   it   :', [x['it'] for x in pick])
    print('   v_std:', [round(x['v_std'], 3) for x in pick])
    print('   resid:', ['%.0e' % x['residual'] for x in pick])
    print('   divers:', [round(x['diversity'], 3) for x in pick])
