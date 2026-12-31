# galton_ablation.py —— 高尔顿板群智网络：机制对照实验
#
# 运行：Colab 挂载 Drive 后 %run galton_ablation.py
# 冒烟：EXP['gens']=5，EXP['seeds']=(42,)；正式实验恢复 600 与 (42, 43, 44)。

import csv, json
from pathlib import Path
import torch, numpy as np, matplotlib.pyplot as plt

from galton_swarm import CFG, GaltonSwarm, device, evaluate, prepare_data, train_model

EXP = dict(
    gens=600,
    seeds=(42, 43, 44),
    particle_counts=(1, 32, 256),
)
VARIANTS = dict(
    full=dict(mode='sde', crowd_beta=1.0, noise_scale=1.0),
    no_crowd=dict(mode='sde', crowd_beta=0.0, noise_scale=1.0),
    no_noise=dict(mode='sde', crowd_beta=1.0, noise_scale=0.0),
    bean=dict(mode='bean', crowd_beta=1.0, noise_scale=1.0),
)


def output_dir():
    drive = Path('/content/drive/MyDrive/Checkpoints')
    return drive / 'galton_ablation_v1' if drive.is_dir() else Path('galton_ablation_v1')


@torch.no_grad()
def nearest_centroid(data, K):
    centers = torch.stack([data['Xtr'][data['ytr'] == k].mean(0) for k in range(K)])

    def accuracy(X, y):
        pred = torch.cdist(X, centers).argmin(1)
        return (pred == y).float().mean().item()

    return dict(
        val_acc=accuracy(data['Xval'], data['yval']),
        test_acc=accuracy(data['Xte'], data['yte']),
    )


def make_model(cfg):
    return GaltonSwarm(
        cfg['F'], cfg['K'], cfg['P'], cfg['T'], cfg['G'], cfg['M'],
        cfg['dt'], cfg['Delta'], cfg['mode'], cfg['crowd_beta'], cfg['noise_scale'],
    ).to(device)


def save_probe(model, data, cfg, path, title):
    Xval, yval = data['Xval'], data['yval']
    pred = model(Xval).argmax(1)
    idxs = []
    for c in (0, 1):
        hit = ((yval == c) & (pred == c)).nonzero(as_tuple=True)[0]
        fallback = (yval == c).nonzero(as_tuple=True)[0]
        idxs.append(hit[0].item() if len(hit) else fallback[0].item())

    _, pb = model(Xval[idxs], probe=True)
    traj = pb['traj'].cpu().numpy()
    hist = pb['hist'].cpu().numpy()
    evo = pb['evo'].cpu().numpy()
    rho = pb['rho'].cpu().numpy()

    fig = plt.figure(figsize=(15, 8))
    gs = fig.add_gridspec(2, 3)
    traj_axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    ax_rho = fig.add_subplot(gs[0, 2])
    ax_hist = fig.add_subplot(gs[1, 0])
    ax_evo = fig.add_subplot(gs[1, 1:])
    for r, ax in enumerate(traj_axes):
        ax.plot(traj[r, :200].T, lw=0.6, alpha=0.08)
        ax.axhline(0, color='k', lw=0.3)
        ax.set_title(f'Sample {r}: true class {yval[idxs[r]].item()}')
        ax.set_xlabel('Peg row t')
        ax.set_ylabel('Horizontal position s')

    x = np.arange(cfg['K'])
    ax_hist.bar(x - 0.2, hist[0], width=0.4, label='Sample 0')
    ax_hist.bar(x + 0.2, hist[1], width=0.4, label='Sample 1')
    ax_hist.set_title('Terminal class-bin counts')
    ax_hist.legend()

    for r in range(2):
        top = hist[r].argsort()[::-1][:3]
        for i, k in enumerate(top):
            ax_evo.plot(
                evo[r, :, k], linestyle='-' if r == 0 else '--',
                label=f'Sample {r} -> class {k}', lw=2 - 0.3 * i,
            )
    ax_evo.set_title('Class evidence over time')
    ax_evo.set_xlabel('Peg row t')
    ax_evo.legend(fontsize=7)

    im = ax_rho.imshow(rho[0], aspect='auto', origin='lower', cmap='magma')
    ax_rho.set_title(r'Crowd density $\rho$ (sample 0)')
    ax_rho.set_xlabel('Peg row t')
    ax_rho.set_ylabel('Peg column')
    fig.colorbar(im, ax=ax_rho)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.show()
    plt.close(fig)


def save_rows(rows, out):
    with (out / 'results.json').open('w', encoding='utf-8') as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    fields = [
        'variant', 'seed', 'gens', 'mode', 'crowd_beta', 'noise_scale',
        'best_val', 'val_acc', 'test_acc', 'test_nll', 'single_forward_std',
        'seconds', 'checkpoint', 'probe',
    ]
    with (out / 'results.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def particle_sweep(model, data, counts):
    original = model.P
    result = {}
    for p in counts:
        model.P = p
        acc, nll, std = evaluate(model, data['Xte'], data['yte'], repeats=8)
        result[str(p)] = dict(test_acc=acc, test_nll=nll, single_forward_std=std)
    model.P = original
    return result


def summarize(rows, baseline, out):
    current = [r for r in rows if r['gens'] == EXP['gens']]
    summary = dict(nearest_centroid=baseline, variants={})
    for name in VARIANTS:
        group = [r for r in current if r['variant'] == name]
        if not group:
            continue
        acc = np.array([r['test_acc'] for r in group])
        nll = np.array([r['test_nll'] for r in group])
        summary['variants'][name] = dict(
            runs=len(group),
            test_acc_mean=float(acc.mean()),
            test_acc_seed_std=float(acc.std(ddof=1)) if len(acc) > 1 else 0.0,
            test_nll_mean=float(nll.mean()),
            test_nll_seed_std=float(nll.std(ddof=1)) if len(nll) > 1 else 0.0,
        )

    with (out / 'summary.json').open('w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    names = [name for name in VARIANTS if name in summary['variants']]
    means = [summary['variants'][name]['test_acc_mean'] for name in names]
    stds = [summary['variants'][name]['test_acc_seed_std'] for name in names]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.errorbar(np.arange(len(names)), means, yerr=stds, fmt='o', capsize=5)
    ax.axhline(baseline['test_acc'], color='gray', ls='--', label='Nearest centroid')
    ax.axhline(1 / CFG['K'], color='black', ls=':', label='Chance')
    ax.set_xticks(np.arange(len(names)), names)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel('Test accuracy (mean +/- seed std)')
    ax.set_title(f'Mechanism ablation ({EXP["gens"]} NES generations)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'ablation_accuracy.png', dpi=150, bbox_inches='tight')
    plt.show()
    plt.close(fig)

    full = [r for r in current if r['variant'] == 'full' and 'inference_p' in r]
    if full:
        fig, ax = plt.subplots(figsize=(6, 4))
        means, stds = [], []
        for p in EXP['particle_counts']:
            values = np.array([r['inference_p'][str(p)]['test_acc'] for r in full])
            means.append(float(values.mean()))
            stds.append(float(values.std(ddof=1)) if len(values) > 1 else 0.0)
        ax.errorbar(EXP['particle_counts'], means, yerr=stds, marker='o', capsize=5)
        ax.set_xscale('log', base=2)
        ax.set_xticks(EXP['particle_counts'], [str(p) for p in EXP['particle_counts']])
        ax.set_ylim(0, 1.02)
        ax.set_xlabel('Particles P (trained with P=256)')
        ax.set_ylabel('Test accuracy')
        ax.set_title('Inference particle-count sweep')
        fig.tight_layout()
        fig.savefig(out / 'particle_sweep.png', dpi=150, bbox_inches='tight')
        plt.show()
        plt.close(fig)

    print('\nSummary (seed std is not a generalization confidence interval):')
    print(f'Nearest centroid: test acc {baseline["test_acc"]:.4f}')
    for name, values in summary['variants'].items():
        print(f'{name:10s}  test acc {values["test_acc_mean"]:.4f} '
              f'+/- {values["test_acc_seed_std"]:.4f}  '
              f'NLL {values["test_nll_mean"]:.4f}  runs {values["runs"]}')
    return summary


def main():
    out = output_dir()
    out.mkdir(parents=True, exist_ok=True)
    data = prepare_data(CFG)
    baseline = nearest_centroid(data, CFG['K'])
    print(f'Nearest centroid: val {baseline["val_acc"]:.4f}, test {baseline["test_acc"]:.4f}')
    print(f'Device: {device}; output: {out}')

    result_path = out / 'results.json'
    rows = json.loads(result_path.read_text(encoding='utf-8')) if result_path.exists() else []
    done = {(r['variant'], r['seed']) for r in rows if r.get('gens') == EXP['gens']}

    for name, changes in VARIANTS.items():
        for seed in EXP['seeds']:
            if (name, seed) in done:
                print(f'Skip completed run: {name}, seed {seed}', flush=True)
                continue
            print(f'\n=== {name}, seed {seed}, gens {EXP["gens"]} ===', flush=True)
            torch.manual_seed(seed)
            np.random.seed(seed)
            cfg = dict(CFG)
            cfg.update(changes)
            cfg['es'] = dict(CFG['es'], gens=EXP['gens'], seed=seed)
            model = make_model(cfg)
            best_val, history, elapsed = train_model(
                model, data, cfg['es'], batch_seed=seed, verbose=True)
            val_acc, _, _ = evaluate(model, data['Xval'], data['yval'], repeats=8)
            test_acc, test_nll, test_std = evaluate(
                model, data['Xte'], data['yte'], repeats=8)
            run_name = f'{name}_seed{seed}'
            checkpoint = out / f'{run_name}.pt'
            probe = out / f'{run_name}_probe.png'
            row = dict(
                variant=name, seed=seed, gens=EXP['gens'], **changes,
                best_val=best_val, val_acc=val_acc, test_acc=test_acc,
                test_nll=test_nll, single_forward_std=test_std,
                seconds=elapsed, checkpoint=str(checkpoint), probe=str(probe),
            )
            if name == 'full':
                row['inference_p'] = particle_sweep(model, data, EXP['particle_counts'])
            torch.save(dict(
                model_class='GaltonSwarm',
                model_args=(cfg['F'], cfg['K'], cfg['P'], cfg['T'], cfg['G'], cfg['M'],
                            cfg['dt'], cfg['Delta'], cfg['mode'], cfg['crowd_beta'],
                            cfg['noise_scale']),
                theta=model.theta.cpu(), mu=data['mu'], sd=data['sd'],
                config=cfg, history=history, metrics=row,
            ), checkpoint)
            save_probe(model, data, cfg, probe, f'{name}, seed {seed}')
            rows.append(row)
            save_rows(rows, out)
            print(f'Saved: {checkpoint}', flush=True)

    summarize(rows, baseline, out)
    print(f'>>> Results saved in {out}')


if __name__ == '__main__':
    main()
