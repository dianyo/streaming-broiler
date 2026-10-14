"""Strict real-train-feature baseline/MPS outputs, states and AMP gradient gate.

This diagnostic does not train a research checkpoint or evaluate test data.
Numerical and decision acceptance are independent mandatory fixed gates.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
from poultry.common import IGNORE, digest, load_config, merge, read_json, seed_all, tree_map, write_json
from poultry.data.store import load_manifest, load_sequence, verify_feature_contract
from poultry.deployment.checks import _clone_state, _state_tensors
from poultry.feature_extraction.encoders import encoder_precision
from poultry.models.temporal import build_model
from poultry.training.train import loss_sum


def save_tensor(target, name, value):
    value = value.detach().cpu().contiguous()
    if value.is_floating_point() and not torch.isfinite(value).all():
        raise FloatingPointError(f'Nonfinite probe tensor {name}')
    target[name] = value


def state_layout(state):
    if torch.is_tensor(state):
        return {'shape': list(state.shape), 'dtype': str(state.dtype)}
    if isinstance(state, dict):
        return {key: state_layout(value) for key, value in state.items()}
    if isinstance(state, (list, tuple)):
        return [state_layout(value) for value in state]
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', default='data/remote/features_research_dinov2_fp32')
    parser.add_argument('--spec', default='configs/experiments/research_core.json')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output', required=True)
    parser.add_argument('--compare')
    parser.add_argument('--report')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Probe requires native CUDA BF16 support')
    features = Path(args.features)
    manifest = load_manifest(features)
    contract_hash = verify_feature_contract(features, manifest)
    schema = read_json(features / 'label_schema.json')
    selected = None
    for row in sorted((r for r in manifest['sequences'] if r['split'] == 'train'
                       and r['num_frames'] >= 544), key=lambda r: r['sequence_id']):
        arrays = load_sequence(features, row, features=True)
        if (np.count_nonzero(arrays['labels'][256:512] != IGNORE)
                and np.count_nonzero(arrays['crop_valid'][:544]) >= 256):
            selected = row
            break
    if selected is None:
        raise ValueError('No complete real training prefix with supervised gradient chunk')
    for filename, checksum in (('feature_file', 'feature_sha256'),
                               ('sequence_file', 'sequence_sha256')):
        if digest(features / selected[filename]) != selected[checksum]:
            raise ValueError('Selected real training source checksum differs')
    source = {str(p): digest(p) for p in sorted(Path('src/poultry').rglob('*.py'))}
    spec = load_config(args.spec)
    input_dim = manifest['feature_contract']['encoder']['feature_dim']
    real = np.array(arrays['features'][:544], copy=True)
    tensors, checks = {}, []
    with encoder_precision(False):
        for index, (family, config_path) in enumerate(spec['models'].items()):
            config = merge(load_config(config_path), {'training': spec.get('training', {})})
            seed_all(400 + index)
            posture_weight = config['training'].get('posture_weight', 0)
            model = build_model(config['model'], input_dim, len(schema['actions']),
                                len(schema['postures']) if posture_weight else 0).to(args.device)
            model.train()
            # Real 256-frame causal prefix generates carried AMP training state.
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                prefix, initial = model(torch.tensor(real[:256], device=args.device)[None],
                                        return_state=True)
            initial = _clone_state(initial)
            x = torch.tensor(real[256:512], device=args.device)[None].requires_grad_()
            target = torch.tensor(arrays['labels'][256:512], device=args.device)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                outputs, final = model(x, initial, return_state=True)
                loss = loss_sum(outputs['actions'][0], target) / int((target != IGNORE).sum())
                if model.posture_head is not None:
                    posture = torch.tensor(arrays['posture_labels'][256:512], device=args.device)
                    count = int((posture != IGNORE).sum())
                    if count:
                        loss = loss + posture_weight * loss_sum(outputs['postures'][0], posture) / count
                # Probe d(final_state)/d(initial_state), independently of production's CE recipe.
                state_objective = sum(value.float().square().mean()
                                      for _, value in _state_tensors(final))
                loss = loss + .001 * state_objective
            loss.backward()
            prefix_key = family + '/amp/'
            save_tensor(tensors, prefix_key + 'loss', loss)
            save_tensor(tensors, prefix_key + 'input_gradient', x.grad)
            for name, value in outputs.items():
                save_tensor(tensors, prefix_key + 'logits/' + name, value)
                probabilities = value.float().softmax(-1)
                save_tensor(tensors, prefix_key + 'probabilities/' + name, probabilities)
                save_tensor(tensors, prefix_key + 'decisions/' + name, probabilities.argmax(-1))
            gradient_count = 1
            for name, parameter in model.named_parameters():
                if parameter.grad is None:
                    raise AssertionError(f'Missing parameter gradient {family}/{name}')
                save_tensor(tensors, prefix_key + 'parameter_gradient/' + name, parameter.grad)
                gradient_count += 1
            for name, value in _state_tensors(initial):
                if value.grad is None:
                    raise AssertionError(f'Missing carried-state gradient {family}/{name}')
                save_tensor(tensors, prefix_key + 'initial_state_gradient/' + name, value.grad)
                gradient_count += 1
            for name, value in _state_tensors(final):
                save_tensor(tensors, prefix_key + 'final_state/' + name, value)
            # Preserve the unmodified AMP final state for actual one-frame FP32 streaming.
            model.eval()
            with torch.no_grad():
                step, step_state = model.step(torch.tensor(real[512:513], device=args.device), final)
                float_initial = tree_map(lambda value: value.detach().float(), final)
                scan, scan_state = model(torch.tensor(real[512:544], device=args.device)[None],
                                         float_initial, return_state=True)
            for mode, result, state in (('fp32_step_from_amp', step, step_state),
                                        ('fp32_native_scan_from_carried_state', scan, scan_state)):
                for name, value in result.items():
                    save_tensor(tensors, family + '/' + mode + '/logits/' + name, value)
                    probabilities = value.float().softmax(-1)
                    save_tensor(tensors, family + '/' + mode + '/probabilities/' + name, probabilities)
                    save_tensor(tensors, family + '/' + mode + '/decisions/' + name,
                                probabilities.argmax(-1))
                for name, value in _state_tensors(state):
                    save_tensor(tensors, family + '/' + mode + '/final_state/' + name, value)
            checks.append(dict(family=family, model=model.description(), seed=400 + index,
                               input_frames=544, amp_gradient_frames=256,
                               gradients_checked=gradient_count,
                               amp_to_fp32_stream=True, fp32_native_scan=True,
                               amp_initial_state_layout=state_layout(initial),
                               amp_final_state_layout=state_layout(final),
                               fp32_step_state_layout=state_layout(step_state),
                               fp32_scan_state_layout=state_layout(scan_state)))
            print('Probe recorded', family, 'gradients', gradient_count, flush=True)
            del model, x, outputs, final, initial, step, step_state, scan, scan_state
            torch.cuda.empty_cache()
    payload = dict(metadata=dict(purpose='Fixed real train-feature scheduling parity probe; no research checkpoint updates',
                   feature_contract_hash=contract_hash, features_manifest_sha256=digest(features / 'manifest.json'),
                   selected_sequence=selected, source_sha256=source, probe_sha256=digest(__file__),
                   precision=dict(training_autocast='bfloat16', inference_dtype='float32',
                                  matmul_allow_tf32=False, cudnn_allow_tf32=False),
                   objective='supervised CE plus .001 final-state squared means solely for state-gradient probe',
                   checks=checks), tensors=tensors)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    if args.compare:
        baseline = torch.load(args.compare, map_location='cpu', weights_only=True)
        if baseline['metadata'] != payload['metadata']:
            raise AssertionError('Probe source, precision, model or real-feature identity differs')
        if baseline['tensors'].keys() != tensors.keys():
            raise AssertionError('Probe tensor identity differs')
        comparisons = []
        for name, expected in baseline['tensors'].items():
            actual = tensors[name]
            bitwise = torch.equal(actual, expected)
            probability = '/probabilities/' in name
            decision = '/decisions/' in name
            # Fixed strict same-backend tolerances, much tighter than backend/reference AMP gates.
            passed = (bitwise if not expected.is_floating_point() else
                      torch.allclose(actual, expected, atol=1e-5, rtol=1e-5))
            error = float((actual.float() - expected.float()).abs().max())
            comparisons.append(dict(tensor=name, shape=list(actual.shape), dtype=str(actual.dtype),
                                    max_abs_error=error, bitwise_equal=bitwise,
                                    probability=probability, decision=decision, passed=bool(passed)))
        report = dict(purpose='Exact baseline versus MPS probe of identical frozen source and actual train features',
                      metadata=payload['metadata'], atol=1e-5, rtol=1e-5,
                      fixed_golden_decisions_require_exact_equality=True,
                      comparisons=comparisons, passed=all(r['passed'] for r in comparisons),
                      all_bitwise_equal=all(r['bitwise_equal'] for r in comparisons),
                      decision_equivalent=all(r['passed'] for r in comparisons if r['decision']),
                      max_probability_error=max(r['max_abs_error'] for r in comparisons if r['probability']),
                      baseline_file=str(args.compare), baseline_sha256=digest(args.compare),
                      candidate_file=str(output), candidate_sha256=digest(output))
        write_json(args.report or output.with_suffix('.json'), report)
        print('MPS parity passed', report['passed'], 'max probability error',
              report['max_probability_error'], 'bitwise all', report['all_bitwise_equal'], flush=True)
        if not report['passed']:
            raise AssertionError('MPS fixed-source numerical or strict decision gate failed')


if __name__ == '__main__':
    main()
