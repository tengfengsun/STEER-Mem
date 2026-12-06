import unittest
import torch
from steer_mem.layerwise import LayerwisePolicy,layerwise_delta_step,orthogonal_span
from steer_mem.policy import Policy

class Tests(unittest.TestCase):

    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(17)

    def test_actual_both_layer_constraints_and_probe_logits(self):
        p = LayerwisePolicy(7, hidden=5)
        opt = torch.optim.AdamW(p.parameters(), lr=0.02, weight_decay=0.01)
        U = torch.linalg.qr(torch.randn(7, 2, dtype=torch.float64)).Q
        for _ in range(4):
            row = p.learn(torch.randn(27, dtype=torch.float64), 1, U, opt)
            self.assertLess(row['constraint_residual'], 1e-12)
            self.assertLess(row['protected_probe_logit_change'], 1e-12)
            self.assertEqual([r['augmented_shape'] for r in row['layers']], [[5, 28], [8, 6]])
            self.assertGreater(sum((r['candidate_update_norm'] for r in row['layers'])), 0)

    def test_no_stable_space_exactly_ordinary_adamw(self):
        p = LayerwisePolicy(7, hidden=5)
        q = Policy(7, hidden=5)
        q.load_state_dict(p.state_dict())
        x = torch.randn(27, dtype=torch.float64)
        a = torch.optim.AdamW(p.parameters(), lr=0.02, weight_decay=0.01)
        b = torch.optim.AdamW(q.parameters(), lr=0.02, weight_decay=0.01)
        p.learn(x, 1, torch.zeros(7, 0, dtype=torch.float64), a)
        b.zero_grad()
        torch.nn.functional.cross_entropy(q(x).unsqueeze(0), torch.tensor([1])).backward()
        b.step()
        for u, v in zip(p.parameters(), q.parameters()):
            self.assertTrue(torch.equal(u, v))

    def test_bias_and_auxiliary_scope(self):
        p = LayerwisePolicy(7, hidden=5)
        old = p.first.bias.detach().clone()
        aux = p.first.weight[:, -6:].detach().clone()
        opt = torch.optim.AdamW(p.parameters(), lr=0.02, weight_decay=0.01)
        p.learn(torch.randn(27, dtype=torch.float64), 1, torch.eye(7, dtype=torch.float64)[:, :1], opt)
        self.assertTrue(torch.equal(old, p.first.bias))
        self.assertGreater(float((aux - p.first.weight[:, -6:]).norm()), 0)

    def test_saturated_layer_has_zero_actual_update(self):
        layer = torch.nn.Linear(3, 2, dtype=torch.float64)
        opt = torch.optim.AdamW(layer.parameters(), lr=0.02, weight_decay=0.1)
        layer(torch.ones(3, dtype=torch.float64)).sum().backward()
        rows = layerwise_delta_step(opt, [layer], [torch.eye(4, dtype=torch.float64)])
        self.assertGreater(rows[0]['candidate_update_norm'], 0)
        self.assertLess(rows[0]['actual_update_norm'], 1e-14)

    def test_reject_wrong_basis_and_optimizer_coverage(self):
        p = LayerwisePolicy(7, hidden=5)
        opt = torch.optim.AdamW(p.parameters())
        x = torch.ones(27, dtype=torch.float64)
        with self.assertRaises(ValueError):
            p.learn(x, 1, torch.ones(7, 2, dtype=torch.float64), opt)
        with self.assertRaises(ValueError):
            layerwise_delta_step(torch.optim.AdamW([p.first.weight]), [p.first, p.last], [torch.zeros(28, 0, dtype=torch.float64), torch.zeros(6, 0, dtype=torch.float64)])

    def test_orthogonal_span_rank(self):
        x = torch.tensor([[1.0, 2.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]], dtype=torch.float64)
        b = orthogonal_span(x)
        self.assertEqual(b.shape, (3, 2))
        self.assertLess(float((x - b @ (b.T @ x)).norm()), 1e-12)

    def test_finite_probe_invariance_is_not_whole_subspace_invariance(self):
        p = LayerwisePolicy(7, hidden=9)
        U = torch.eye(7, dtype=torch.float64)[:, :1]
        x = torch.cat((2 * U[:, 0], 2 * U[:, 0], torch.zeros(7, dtype=torch.float64), torch.zeros(6, dtype=torch.float64)))
        before = p(x).detach().clone()
        opt = torch.optim.AdamW(p.parameters(), lr=0.02, weight_decay=0.01)
        row = p.learn(torch.randn(27, dtype=torch.float64), 1, U, opt)
        self.assertLess(row['protected_probe_logit_change'], 1e-12)
        self.assertGreater(float((p(x).detach() - before).norm()), 1e-10)
