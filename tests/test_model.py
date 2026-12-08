from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from cmi_fuse.losses import FusionLoss
from cmi_fuse.model import CMIFuse
from cmi_fuse.policy_training import counterfactual_policy_loss, policy_parameters


class CMIFuseModelTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.model = CMIFuse(
            channels=(8, 16, 24, 32),
            reduce_scale=8,
            dilations=(1, 2),
            route_dim=4,
        )
        self.visible = torch.rand(2, 1, 32, 40)
        self.infrared = torch.rand_like(self.visible)

    def test_simplex_conservation_and_surgical_edge_deletion(self) -> None:
        self.model.train()
        regular, diagnostics = self.model(self.visible, self.infrared, return_diagnostics=True)
        total = diagnostics["source_mass"].sum(dim=-1) + diagnostics["null_mass"]
        self.assertTrue(torch.allclose(total, torch.ones_like(total), atol=1e-5))

        full, deleted, _, sources = self.model.forward_edge_counterfactual(
            self.visible,
            self.infrared,
            stage_index=1,
            target_index=2,
        )
        self.assertEqual(len(deleted), len(sources))
        self.assertTrue(torch.allclose(regular, full, atol=1e-6))
        self.assertTrue(all(float((full - item).abs().mean().detach()) > 0.0 for item in deleted))

    def test_backbone_parameters_receive_gradients(self) -> None:
        fused = self.model(self.visible, self.infrared)
        loss = FusionLoss(window_size=3).per_sample(fused, self.infrared, self.visible)["total"].mean()
        loss.backward()
        router = self.model.decoder.stages[0].router
        checked = (
            router.route_prior_logits,
            router.null_route_logits,
            router.source_key[0].weight,
            router.target_query[0].weight,
            router.value_projection.weight,
            self.model.ir_encoder.conv1.weight,
        )
        self.assertTrue(all(parameter.grad is not None for parameter in checked))
        self.assertTrue(all(float(parameter.grad.norm()) > 0.0 for parameter in checked))

    def test_null_route_intervention_preserves_simplex_and_peers(self) -> None:
        model = CMIFuse(
            channels=(8, 16, 24, 32),
            reduce_scale=8,
            dilations=(1, 2),
            router_mode="cmi",
            route_dim=4,
        )
        model.set_intervention_strength(0.5)
        for stage in model.decoder.stages:
            router = stage.router
            for module in (
                router.effect_source,
                router.effect_target,
                router.effect_context,
                router.harm_context,
                router.condition_head,
            ):
                for parameter in module.parameters():
                    parameter.data.zero_()
            router.effect_bias.data.fill_(-1.0)
            router.effect_bias.data.fill_diagonal_(0.0)

        _, diagnostics = model(self.visible, self.infrared, return_diagnostics=True)
        total = diagnostics["source_mass"].sum(dim=-1) + diagnostics["null_mass"]
        self.assertTrue(torch.allclose(total, torch.ones_like(total), atol=1e-5))
        for trace in diagnostics["traces"]:
            self.assertGreater(float(trace["suppressed_mass"].mean().detach()), 0.0)
            self.assertTrue(
                torch.all(trace["route_weights"] <= trace["factual_route_weights"] + 1e-7)
            )

        model.set_intervention_enabled(False)
        _, disabled = model(self.visible, self.infrared, return_diagnostics=True)
        for trace in disabled["traces"]:
            self.assertTrue(torch.allclose(trace["route_weights"], trace["factual_route_weights"]))

    def test_paper_parameter_counts_and_policy_gradients(self) -> None:
        paper_model = CMIFuse(router_mode="cmi")
        trainable = policy_parameters(paper_model)
        self.assertEqual(paper_model.parameter_count(), 7_888_387)
        self.assertEqual(sum(p.numel() for p in trainable), 17_023)

        small = CMIFuse(
            channels=(8, 16, 24, 32),
            reduce_scale=8,
            dilations=(1, 2),
            router_mode="cmi",
            route_dim=4,
        )
        params = policy_parameters(small)
        full, deleted, diagnostics, sources = small.forward_edge_counterfactual(
            self.visible, self.infrared, stage_index=0, target_index=0
        )
        effects = torch.stack([(out - full).abs().mean(dim=(1, 2, 3)) for out in deleted], dim=-1)
        trace = diagnostics["traces"][0]
        src_list = list(sources)
        loss, _ = counterfactual_policy_loss(
            trace["predicted_effect"][: full.shape[0], 0, src_list],
            trace["harm_logit"][: full.shape[0], 0, src_list],
            effects,
            condition_logits=trace["condition_logits"][: full.shape[0]],
            condition_target=torch.tensor([0, 2]),
        )
        intervened = small(self.visible, self.infrared)
        (loss + intervened.square().mean()).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in params))

    def test_checkpoint_round_trip(self) -> None:
        self.model.eval()
        with torch.no_grad():
            expected = self.model(self.visible, self.infrared)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pt"
            torch.save(
                {"model": self.model.state_dict(), "model_config": self.model.model_config()},
                path,
            )
            state = torch.load(path, map_location="cpu", weights_only=False)
            restored = CMIFuse(**state["model_config"])
            restored.load_state_dict(state["model"], strict=True)
            restored.eval()
            with torch.no_grad():
                actual = restored(self.visible, self.infrared)
        self.assertTrue(torch.equal(expected, actual))


if __name__ == "__main__":
    unittest.main()
