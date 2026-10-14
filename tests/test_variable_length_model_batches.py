"""Padded causal model batches preserve per-track outputs, states and gradients."""
import copy
import unittest

import torch
from torch.nn import functional as F

from poultry.common import IGNORE, load_config, tree_map
from poultry.models.temporal import build_model

FAMILIES = ('frame', 'tcn', 'transformer', 'mamba2', 'gated_delta')


def state_row(state, index):
    return tree_map(lambda tensor: tensor[index:index + 1], state)


def assert_state(test, actual, expected):
    if isinstance(actual, dict):
        test.assertEqual(actual.keys(), expected.keys())
        for key in actual:
            assert_state(test, actual[key], expected[key])
    elif isinstance(actual, (list, tuple)):
        test.assertEqual(len(actual), len(expected))
        for left, right in zip(actual, expected):
            assert_state(test, left, right)
    elif torch.is_tensor(actual):
        torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-5)
    else:
        test.assertEqual(actual, expected)


def normalized_sequence_objective(outputs, actions, postures, action_counts, posture_counts):
    # Mathematical oracle: average each original track objective, preserving track weights.
    result = 0
    for index in range(len(action_counts)):
        valid = actions[index] != IGNORE
        action = (F.cross_entropy(outputs['actions'][index][valid].float(), actions[index][valid],
                                  reduction='sum') if valid.any() else outputs['actions'][index].sum() * 0)
        result = result + action / max(1, action_counts[index])
        valid = postures[index] != IGNORE
        posture = (F.cross_entropy(outputs['postures'][index][valid].float(), postures[index][valid],
                                   reduction='sum') if valid.any() else outputs['postures'][index].sum() * 0)
        result = result + .2 * posture / max(1, posture_counts[index])
    return result / len(action_counts)


class VariableLengthModelBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def fixture(self, family):
        torch.manual_seed(801)
        config = load_config(f'configs/models/{family}.json')['model']
        config = {**config, 'dropout': 0, 'backend': 'reference'}
        # Actual default widths/depths; reduced context forces an internal attention boundary.
        if family == 'transformer':
            config['max_context'] = 32
        model = build_model(config, 16, 4, 2).train()
        lengths = (17, 33, 65)
        features = torch.randn(3, max(lengths), 16)
        actions = torch.full((3, max(lengths)), IGNORE, dtype=torch.long)
        postures = torch.full_like(actions, IGNORE)
        for index, length in enumerate(lengths):
            actions[index, :length] = torch.arange(length) % 4
            actions[index, 1:length:5] = IGNORE
            if index != 1:  # One track has no auxiliary supervision at all.
                postures[index, :length] = torch.arange(length) % 2
                postures[index, 2:length:7] = IGNORE
            # Poison trailing padding to prove causal masking, rather than special zero values.
            features[index, length:] = torch.randn_like(features[index, length:]) * 100
        counts = [(actions[i] != IGNORE).sum().item() for i in range(3)]
        posture_counts = [(postures[i] != IGNORE).sum().item() for i in range(3)]
        return model, lengths, features, actions, postures, counts, posture_counts

    def assert_gradients(self, batched, separate, batched_x, separate_x, lengths):
        self.assertEqual(dict(batched.named_parameters()).keys(),
                         dict(separate.named_parameters()).keys())
        for (name, actual), (_, expected) in zip(batched.named_parameters(),
                                               separate.named_parameters()):
            self.assertIsNotNone(actual.grad, name)
            self.assertIsNotNone(expected.grad, name)
            torch.testing.assert_close(actual.grad, expected.grad, atol=3e-6, rtol=3e-4,
                                       msg=lambda message, name=name: name + ': ' + message)
        for index, length in enumerate(lengths):
            torch.testing.assert_close(batched_x.grad[index, :length], separate_x[index].grad[0],
                                       atol=3e-6, rtol=3e-4)
            self.assertEqual(torch.count_nonzero(batched_x.grad[index, length:]).item(), 0)

    def test_default_widths_padded_full_sequences_match_separate_objective_and_gradients(self):
        for family in FAMILIES:
            with self.subTest(family=family):
                model, lengths, features, actions, postures, counts, pc = self.fixture(family)
                reference = copy.deepcopy(model)
                x = features.clone().requires_grad_()
                output, final = model(x, return_state=True)
                loss = normalized_sequence_objective(output, actions, postures, counts, pc)
                expected_loss = 0
                separate_x = []
                for index, length in enumerate(lengths):
                    track_x = features[index:index + 1, :length].clone().requires_grad_()
                    separate_x.append(track_x)
                    result = reference(track_x)
                    for head in result:
                        torch.testing.assert_close(output[head][index:index + 1, :length],
                                                   result[head], atol=3e-6, rtol=3e-5)
                        torch.testing.assert_close(output[head][index, :length].softmax(-1),
                                                   result[head][0].softmax(-1), atol=3e-6, rtol=3e-5)
                    expected_loss = expected_loss + normalized_sequence_objective(
                        result, actions[index:index + 1, :length],
                        postures[index:index + 1, :length], [counts[index]], [pc[index]]) / 3
                torch.testing.assert_close(loss, expected_loss, atol=3e-6, rtol=3e-5)
                loss.backward()
                expected_loss.backward()
                self.assert_gradients(model, reference, x, separate_x, lengths)
                # Independent padded single-lane state equals that lane of the padded batch.
                with torch.no_grad():
                    for index in range(3):
                        _, own_final = model(features[index:index + 1], return_state=True)
                        assert_state(self, state_row(final, index), own_final)

    def test_multichunk_true_end_states_and_detached_gradients_remain_independent(self):
        for family in FAMILIES:
            with self.subTest(family=family):
                model, lengths, features, actions, postures, counts, pc = self.fixture(family)
                reference = copy.deepcopy(model)
                x = features.clone().requires_grad_()
                separate_x = [features[i:i + 1, :length].clone().requires_grad_()
                              for i, length in enumerate(lengths)]
                state, own_states = None, [None] * 3
                boundaries = sorted({0, *range(16, max(lengths), 16), *lengths})
                loss, expected_loss = 0, 0
                for start, end in zip(boundaries[:-1], boundaries[1:]):
                    output, state = model(x[:, start:end], state, return_state=True)
                    loss = loss + normalized_sequence_objective(
                        output, actions[:, start:end], postures[:, start:end], counts, pc)
                    for index, length in enumerate(lengths):
                        if start >= length:
                            continue
                        result, own_states[index] = reference(
                            separate_x[index][:, start:end], own_states[index], return_state=True)
                        for head in result:
                            torch.testing.assert_close(output[head][index:index + 1], result[head],
                                                       atol=3e-6, rtol=3e-5)
                        expected_loss = expected_loss + normalized_sequence_objective(
                            result, actions[index:index + 1, start:end],
                            postures[index:index + 1, start:end], [counts[index]], [pc[index]]) / 3
                        # Includes each shorter track's exact true end before any padded updates.
                        assert_state(self, state_row(state, index), own_states[index])
                        own_states[index] = tree_map(lambda value: value.detach(), own_states[index])
                    state = tree_map(lambda value: value.detach(), state)
                torch.testing.assert_close(loss, expected_loss, atol=3e-6, rtol=3e-5)
                loss.backward()
                expected_loss.backward()
                self.assert_gradients(model, reference, x, separate_x, lengths)


if __name__ == '__main__':
    unittest.main()
