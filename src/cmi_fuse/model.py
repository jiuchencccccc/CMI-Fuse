from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def parse_int_tuple(value: str | Sequence[int]) -> tuple[int, ...]:
    if isinstance(value, str):
        result = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    else:
        result = tuple(int(item) for item in value)
    if not result:
        raise ValueError("Expected at least one integer")
    return result


def channel_norm(channels: int) -> nn.GroupNorm:
    """Per-sample normalization keeps vectorized surgical interventions independent."""
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return nn.GroupNorm(groups, channels)
    raise AssertionError("unreachable")


class ModalityEncoder(nn.Module):
    def __init__(self, channels: tuple[int, int, int, int], infrared: bool) -> None:
        super().__init__()
        c1, c2, c3, c4 = channels
        self.infrared = infrared
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.conv3 = nn.Conv2d(c2, c3, 3, padding=1)
        self.conv4 = nn.Conv2d(c3, c4, 3, padding=1)
        self.maxpool = nn.MaxPool2d(2, stride=2, ceil_mode=True)
        self.avgpool = nn.AvgPool2d(2, stride=2, ceil_mode=True)

        hidden = max(c4 // 16, 8)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(c4, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, c4, bias=False)

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x1 = self.maxpool(F.leaky_relu(self.conv1(image), negative_slope=0.2))
        x2 = self.maxpool(F.leaky_relu(self.conv2(x1), negative_slope=0.2))
        x3 = F.leaky_relu(self.conv3(x2), negative_slope=0.2)
        x4 = F.leaky_relu(self.conv4(x3), negative_slope=0.2)
        max_feature = self.maxpool(x4)
        avg_feature = self.avgpool(x4)
        deep = max_feature * avg_feature if self.infrared else max_feature + avg_feature

        weights = self.gap(deep).flatten(1)
        weights = torch.sigmoid(self.fc2(F.relu(self.fc1(weights), inplace=True)))
        deep = deep * weights[:, :, None, None]
        return deep, x2, x1


class PyramidEvidenceNodes(nn.Module):
    def __init__(self, channels_in: int, reduce_scale: int, dilations: tuple[int, ...]) -> None:
        super().__init__()
        if channels_in % reduce_scale != 0:
            raise ValueError(
                f"channels_in={channels_in} must be divisible by reduce_scale={reduce_scale}"
            )
        channels_out = channels_in // reduce_scale
        self.branches = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(
                    channels_in, channels_out, 3, padding=dilation, dilation=dilation, bias=False
                ),
                channel_norm(channels_out),
                nn.ReLU(inplace=True),
            )
            for dilation in dilations
        )

    def forward(self, feature: torch.Tensor) -> list[torch.Tensor]:
        return [branch(feature) for branch in self.branches]


class DirectedMessageRouter(nn.Module):
    """Simplex-augmented directed message router with counterfactual null-route intervention."""

    def __init__(
        self,
        node_count: int,
        channels: int,
        mode: str = "attention",
        route_dim: int = 16,
        route_temperature: float = 0.7,
    ) -> None:
        super().__init__()
        if mode not in {"attention", "cmi"}:
            raise ValueError(f"Unsupported router mode: {mode}")
        self.node_count = int(node_count)
        self.mode = mode
        self.route_temperature = float(route_temperature)
        self.intervention_enabled = True

        descriptor_dim = channels * 2
        route_dim = max(4, int(route_dim))
        self.source_key = nn.Sequential(
            nn.Linear(descriptor_dim, route_dim),
            nn.SiLU(),
            nn.Linear(route_dim, route_dim),
        )
        self.target_query = nn.Sequential(
            nn.Linear(descriptor_dim, route_dim),
            nn.SiLU(),
            nn.Linear(route_dim, route_dim),
        )
        self.value_projection = nn.Conv2d(channels, channels, 1, bias=False)
        self.spatial_gate = nn.Conv2d(channels, 1, 1, bias=True)
        self.update = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            channel_norm(channels),
            nn.SiLU(),
        )
        self.gamma = nn.Parameter(torch.tensor(0.1))

        self.route_prior_logits = nn.Parameter(torch.zeros(node_count, node_count))
        self.null_route_logits = nn.Parameter(torch.full((node_count,), -2.0))
        identity = torch.eye(node_count, dtype=torch.bool)
        self.register_buffer("candidate_mask", ~identity)

        if mode == "cmi":
            self.effect_source = nn.Sequential(
                nn.Linear(descriptor_dim, route_dim),
                nn.SiLU(),
                nn.Linear(route_dim, route_dim),
            )
            self.effect_target = nn.Sequential(
                nn.Linear(descriptor_dim, route_dim),
                nn.SiLU(),
                nn.Linear(route_dim, route_dim),
            )
            context_dim = 3 * descriptor_dim + 8
            self.effect_context = nn.Sequential(
                nn.Linear(context_dim, route_dim),
                nn.SiLU(),
                nn.Linear(route_dim, node_count * node_count),
            )
            self.harm_context = nn.Sequential(
                nn.Linear(context_dim, route_dim),
                nn.SiLU(),
                nn.Linear(route_dim, node_count * node_count),
            )
            self.condition_head = nn.Sequential(
                nn.Linear(context_dim, route_dim),
                nn.SiLU(),
                nn.Linear(route_dim, 5),
            )
            self.effect_bias = nn.Parameter(torch.zeros(node_count, node_count))
            self.harm_threshold = nn.Parameter(torch.zeros(node_count, node_count))
            self.intervention_logit = nn.Parameter(torch.tensor(-2.944439), requires_grad=False)

    @staticmethod
    def _descriptors(nodes: torch.Tensor) -> torch.Tensor:
        mean = nodes.mean(dim=(-2, -1))
        std = nodes.var(dim=(-2, -1), unbiased=False).add(1e-6).sqrt()
        return torch.cat((mean, std), dim=-1)

    def route_prior_distribution(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return directed-message priors and the explicit target null-sink prior."""
        mask = self.candidate_mask.to(device=self.route_prior_logits.device)
        logits = self.route_prior_logits.masked_fill(~mask, -1e4)
        extended = torch.cat((logits, self.null_route_logits[:, None]), dim=-1)
        distribution = torch.softmax(extended, dim=-1)
        return distribution[:, : self.node_count], distribution[:, self.node_count]

    def forward(
        self,
        nodes: torch.Tensor,
        edge_keep_mask: torch.Tensor | None = None,
        input_context: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch, node_count, channels, height, width = nodes.shape
        if node_count != self.node_count:
            raise ValueError(f"Expected {self.node_count} nodes, received {node_count}")

        if edge_keep_mask is None:
            edge_keep_mask = nodes.new_ones((batch, node_count, node_count))
        if edge_keep_mask.shape != (batch, node_count, node_count):
            raise ValueError(f"Bad edge_keep_mask shape: {tuple(edge_keep_mask.shape)}")

        descriptors = self._descriptors(nodes)
        keys = self.source_key(descriptors)
        queries = self.target_query(descriptors)
        compatibility_scores = torch.einsum("bsd,btd->bts", keys, queries) / math.sqrt(
            keys.shape[-1]
        )
        candidate_mask = self.candidate_mask.to(device=nodes.device)
        compatibility_scores = compatibility_scores.masked_fill(~candidate_mask[None], -1e4)

        route_prior_probability, null_prior_probability = self.route_prior_distribution()
        message_scores = (
            torch.log(route_prior_probability.clamp_min(1e-8))[None] + compatibility_scores
        )
        null_scores = torch.log(null_prior_probability.clamp_min(1e-8))[None, :, None]
        route_scores = torch.cat((message_scores, null_scores.expand(batch, -1, -1)), dim=-1)
        route_distribution = torch.softmax(
            route_scores / max(self.route_temperature, 1e-4),
            dim=-1,
        )
        route_weights = route_distribution[:, :, :node_count]
        null_route_weight = route_distribution[:, :, node_count]

        factual_route_weights = route_weights
        predicted_effect = nodes.new_zeros((batch, node_count, node_count))
        harm_logit = nodes.new_zeros((batch, node_count, node_count))
        harm_score = nodes.new_zeros((batch, node_count, node_count))
        condition_logits = nodes.new_zeros((batch, 5))
        condition_probability = nodes.new_zeros((batch, 5))
        source_condition_probability = nodes.new_zeros((batch, node_count))
        suppressed_mass = nodes.new_zeros((batch, node_count))
        intervention_strength = nodes.new_zeros(())

        if self.mode == "cmi":
            effect_keys = self.effect_source(descriptors)
            effect_queries = self.effect_target(descriptors)
            modality_count = node_count // 2
            ir_context = descriptors[:, :modality_count].mean(dim=1)
            vis_context = descriptors[:, modality_count:].mean(dim=1)
            if input_context is None:
                input_context = descriptors.new_zeros((batch, 8))
            if input_context.shape != (batch, 8):
                raise ValueError(
                    f"Expected input_context [B, 8], received {tuple(input_context.shape)}"
                )
            context = torch.cat(
                (ir_context, vis_context, (ir_context - vis_context).abs(), input_context),
                dim=-1,
            )
            context_effect = self.effect_context(context).reshape(batch, node_count, node_count)
            predicted_effect = (
                torch.einsum("bsd,btd->bts", effect_keys, effect_queries)
                / math.sqrt(effect_keys.shape[-1])
                + self.effect_bias[None]
                + context_effect
            )
            predicted_effect = predicted_effect.masked_fill(~candidate_mask[None], 0.0)

            context_harm = self.harm_context(context).reshape(batch, node_count, node_count)
            condition_logits = self.condition_head(context)
            harm_logit = (self.harm_threshold[None] + context_harm - predicted_effect).masked_fill(
                ~candidate_mask[None], -20.0
            )
            condition_probability = torch.softmax(condition_logits, dim=-1)
            source_condition_probability = nodes.new_empty((batch, node_count))
            source_condition_probability[:, :modality_count] = (
                condition_probability[:, 3] + condition_probability[:, 4]
            )[:, None]
            source_condition_probability[:, modality_count:] = (
                condition_probability[:, 1] + condition_probability[:, 2]
            )[:, None]
            harm_score = source_condition_probability[:, None, :] * torch.relu(
                torch.tanh(harm_logit)
            )

            intervention_strength = torch.sigmoid(self.intervention_logit)
            if self.intervention_enabled:
                retention_mask = 1.0 - intervention_strength * harm_score
                route_weights = route_weights * retention_mask
                suppressed_mass = (factual_route_weights - route_weights).sum(dim=-1)
                null_route_weight = null_route_weight + suppressed_mass

        # Surgical single-edge mask for training-time counterfactual deletion rollouts.
        route_weights = route_weights * edge_keep_mask.to(dtype=route_weights.dtype)
        route_weights = route_weights * candidate_mask[None].to(dtype=route_weights.dtype)

        flat_sources = nodes.reshape(batch * node_count, channels, height, width)
        values = self.value_projection(flat_sources).reshape(
            batch, node_count, channels, height, width
        )
        updated_targets = []
        for target_index in range(node_count):
            target = nodes[:, target_index]
            repeated_target = target[:, None].expand(-1, node_count, -1, -1, -1)
            difference = (nodes - repeated_target).reshape(
                batch * node_count, channels, height, width
            )
            spatial = torch.sigmoid(self.spatial_gate(difference)).reshape(
                batch, node_count, 1, height, width
            )
            message = (values * spatial * route_weights[:, target_index, :, None, None, None]).sum(
                dim=1
            )
            updated_targets.append(target + self.gamma * self.update(message))

        updated = torch.stack(updated_targets, dim=1)
        return updated, {
            "route_weights": route_weights,
            "null_route_weight": null_route_weight,
            "factual_route_weights": factual_route_weights,
            "predicted_effect": predicted_effect,
            "harm_logit": harm_logit,
            "harm_score": harm_score,
            "condition_logits": condition_logits,
            "condition_probability": condition_probability,
            "source_condition_probability": source_condition_probability,
            "intervention_strength": intervention_strength,
            "suppressed_mass": suppressed_mass,
            "route_prior_probability": route_prior_probability,
            "null_prior_probability": null_prior_probability,
        }


class FusionStage(nn.Module):
    def __init__(
        self,
        channels_in: int,
        reduce_scale: int,
        dilations: tuple[int, ...],
        router_mode: str,
        route_dim: int,
        route_temperature: float,
    ) -> None:
        super().__init__()
        self.node_count_per_modality = len(dilations)
        reduced_channels = channels_in // reduce_scale
        self.ir_nodes = PyramidEvidenceNodes(channels_in, reduce_scale, dilations)
        self.vis_nodes = PyramidEvidenceNodes(channels_in, reduce_scale, dilations)
        self.router = DirectedMessageRouter(
            node_count=2 * self.node_count_per_modality,
            channels=reduced_channels,
            mode=router_mode,
            route_dim=route_dim,
            route_temperature=route_temperature,
        )

        previous_channels = 2 * reduced_channels
        self.previous_ir_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(previous_channels, max(previous_channels // 4, 1), 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(previous_channels // 4, 1), reduced_channels, 1, bias=False),
        )
        self.previous_vis_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(previous_channels, max(previous_channels // 4, 1), 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(previous_channels // 4, 1), reduced_channels, 1, bias=False),
        )

    @staticmethod
    def _enhance(gate: nn.Module, previous: torch.Tensor, node: torch.Tensor) -> torch.Tensor:
        return node * (1.0 + torch.sigmoid(gate(previous)))

    def forward(
        self,
        ir_feature: torch.Tensor,
        vis_feature: torch.Tensor,
        previous_ir: torch.Tensor | None,
        previous_vis: torch.Tensor | None,
        edge_keep_mask: torch.Tensor | None,
        input_context: torch.Tensor | None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], dict[str, torch.Tensor]]:
        ir_nodes = self.ir_nodes(ir_feature)
        vis_nodes = self.vis_nodes(vis_feature)
        if previous_ir is not None and previous_vis is not None:
            ir_nodes = [
                self._enhance(self.previous_ir_gate, previous_ir, node) for node in ir_nodes
            ]
            vis_nodes = [
                self._enhance(self.previous_vis_gate, previous_vis, node) for node in vis_nodes
            ]

        joint = torch.stack(ir_nodes + vis_nodes, dim=1)
        updated, trace = self.router(
            joint,
            edge_keep_mask=edge_keep_mask,
            input_context=input_context,
        )
        split = [item.squeeze(1) for item in torch.split(updated, 1, dim=1)]
        count = self.node_count_per_modality
        return split[:count], split[count:], trace


class FusionDecoder(nn.Module):
    def __init__(
        self,
        side_channels: tuple[int, int, int],
        reduce_scale: int,
        dilations: tuple[int, ...],
        router_mode: str,
        route_dim: int,
        route_temperature: float,
    ) -> None:
        super().__init__()
        c4, c2, c1 = side_channels
        target_channels = (c4, c1, max(c1 // 4, 4), 4)
        self.node_count_per_modality = len(dilations)
        self.stages = nn.ModuleList(
            FusionStage(
                channels_in=channels,
                reduce_scale=reduce_scale,
                dilations=dilations,
                router_mode=router_mode,
                route_dim=route_dim,
                route_temperature=route_temperature,
            )
            for channels in side_channels
        )
        self.node_fusers = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(
                    channels // reduce_scale * len(dilations),
                    channels // reduce_scale,
                    3,
                    padding=1,
                    bias=False,
                ),
                channel_norm(channels // reduce_scale),
                nn.ReLU(inplace=True),
            )
            for channels in side_channels + side_channels
        )
        indices = range(len(side_channels))
        self.upsamplers = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(
                    target_channels[index] + side_channels[index] // reduce_scale,
                    target_channels[index + 1],
                    3,
                    padding=1,
                    bias=False,
                ),
                channel_norm(target_channels[index + 1]),
                nn.ReLU(inplace=True),
            )
            for index in list(indices) + list(indices)
        )
        self.output = nn.Conv2d(target_channels[-1] * 2, 1, 1)

    def forward(
        self,
        ir_features: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        vis_features: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        edge_keep_masks: Sequence[torch.Tensor | None] | None = None,
        input_context: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
        cascade_ir = ir_features[0]
        cascade_vis = vis_features[0]
        previous_ir = None
        previous_vis = None
        traces = []
        stage_count = len(self.stages)
        if edge_keep_masks is None:
            edge_keep_masks = [None] * stage_count
        if len(edge_keep_masks) != stage_count:
            raise ValueError(f"Expected {stage_count} stage masks, received {len(edge_keep_masks)}")

        for index, stage in enumerate(self.stages):
            ir_nodes, vis_nodes, trace = stage(
                ir_features[index],
                vis_features[index],
                previous_ir,
                previous_vis,
                edge_keep_masks[index],
                input_context,
            )
            traces.append(trace)
            fused_ir = self.node_fusers[index](torch.cat(ir_nodes, dim=1))
            fused_vis = self.node_fusers[stage_count + index](torch.cat(vis_nodes, dim=1))
            previous_ir, previous_vis = fused_ir, fused_vis

            if cascade_ir.shape[-2:] != fused_ir.shape[-2:]:
                cascade_ir = F.interpolate(
                    cascade_ir, size=fused_ir.shape[-2:], mode="bilinear", align_corners=False
                )
            if cascade_vis.shape[-2:] != fused_vis.shape[-2:]:
                cascade_vis = F.interpolate(
                    cascade_vis, size=fused_vis.shape[-2:], mode="bilinear", align_corners=False
                )

            cascade_ir = torch.cat((fused_ir, cascade_ir), dim=1)
            cascade_vis = torch.cat((fused_vis, cascade_vis), dim=1)
            if index < stage_count - 1:
                next_size = ir_features[index + 1].shape[-2:]
                cascade_ir = F.interpolate(
                    cascade_ir, size=next_size, mode="bilinear", align_corners=False
                )
                cascade_vis = F.interpolate(
                    cascade_vis, size=next_size, mode="bilinear", align_corners=False
                )
            else:
                cascade_ir = F.interpolate(
                    cascade_ir, scale_factor=2, mode="bilinear", align_corners=False
                )
                cascade_vis = F.interpolate(
                    cascade_vis, scale_factor=2, mode="bilinear", align_corners=False
                )
            cascade_ir = self.upsamplers[index](cascade_ir)
            cascade_vis = self.upsamplers[stage_count + index](cascade_vis)

        fused = torch.sigmoid(self.output(torch.cat((cascade_ir, cascade_vis), dim=1)))
        return fused, traces


class CMIFuse(nn.Module):
    """Counterfactual Message Intervention for Infrared and Visible Image Fusion (CMI-Fuse)."""

    def __init__(
        self,
        channels: tuple[int, int, int, int] = (128, 256, 384, 512),
        reduce_scale: int = 32,
        dilations: tuple[int, ...] = (4, 8, 16),
        router_mode: str = "attention",
        route_dim: int = 16,
        route_temperature: float = 0.7,
    ) -> None:
        super().__init__()
        self.channels = tuple(int(value) for value in channels)
        self.reduce_scale = int(reduce_scale)
        self.dilations = parse_int_tuple(dilations)
        self.node_count_per_modality = len(self.dilations)
        self.router_mode = router_mode
        self.route_dim = int(route_dim)
        self.route_temperature = float(route_temperature)

        self.ir_encoder = ModalityEncoder(self.channels, infrared=True)
        self.vis_encoder = ModalityEncoder(self.channels, infrared=False)
        self.decoder = FusionDecoder(
            side_channels=(self.channels[3], self.channels[1], self.channels[0]),
            reduce_scale=self.reduce_scale,
            dilations=self.dilations,
            router_mode=router_mode,
            route_dim=self.route_dim,
            route_temperature=self.route_temperature,
        )

    def model_config(self) -> dict[str, object]:
        return {
            "channels": list(self.channels),
            "reduce_scale": self.reduce_scale,
            "dilations": list(self.dilations),
            "router_mode": self.router_mode,
            "route_dim": self.route_dim,
            "route_temperature": self.route_temperature,
        }

    def encode(
        self,
        visible_y: torch.Tensor,
        infrared: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        return self.ir_encoder(infrared), self.vis_encoder(visible_y[:, :1])

    @staticmethod
    def _repeat_features(
        features: tuple[torch.Tensor, ...], count: int
    ) -> tuple[torch.Tensor, ...]:
        return tuple(torch.cat([feature] * count, dim=0) for feature in features)

    @staticmethod
    def _input_statistics(visible_y: torch.Tensor, infrared: torch.Tensor) -> torch.Tensor:
        def summarize(image: torch.Tensor) -> torch.Tensor:
            mean = image.mean(dim=(1, 2, 3))
            std = image.var(dim=(1, 2, 3), unbiased=False).add(1e-6).sqrt()
            horizontal = (image[:, :, :, 1:] - image[:, :, :, :-1]).abs().mean(dim=(1, 2, 3))
            residual = image - F.avg_pool2d(image, 3, stride=1, padding=1)
            high_frequency = residual.abs().mean(dim=(1, 2, 3))
            return torch.stack((mean, std, horizontal, high_frequency), dim=-1)

        return torch.cat((summarize(infrared), summarize(visible_y[:, :1])), dim=-1)

    @staticmethod
    def _diagnostics(
        traces: list[dict[str, torch.Tensor]],
        batch_size: int,
    ) -> dict[str, torch.Tensor | list[dict[str, torch.Tensor]]]:
        source_mass = torch.stack(
            [trace["route_weights"][:batch_size].mean(dim=1) for trace in traces],
            dim=0,
        ).mean(dim=0)
        null_mass = torch.stack(
            [trace["null_route_weight"][:batch_size].mean(dim=1) for trace in traces],
            dim=0,
        ).mean(dim=0)
        return {
            "source_mass": source_mass,
            "null_mass": null_mass,
            "traces": traces,
        }

    def forward(
        self,
        visible_y: torch.Tensor,
        infrared: torch.Tensor,
        return_diagnostics: bool = False,
    ):
        input_size = infrared.shape[-2:]
        input_context = self._input_statistics(visible_y, infrared)
        ir_features, vis_features = self.encode(visible_y, infrared)
        fused, traces = self.decoder(ir_features, vis_features, input_context=input_context)
        if fused.shape[-2:] != input_size:
            fused = F.interpolate(fused, size=input_size, mode="bilinear", align_corners=False)
        if not return_diagnostics:
            return fused
        return fused, self._diagnostics(traces, infrared.shape[0])

    def forward_edge_counterfactual(
        self,
        visible_y: torch.Tensor,
        infrared: torch.Tensor,
        stage_index: int,
        target_index: int,
        source_indices: Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], dict, tuple[int, ...]]:
        """Vectorize factual and surgical single-edge do(message[source -> target] = 0) decodes."""
        stage_count = len(self.decoder.stages)
        total_nodes = 2 * self.node_count_per_modality
        if not 0 <= stage_index < stage_count:
            raise ValueError(f"stage_index must be in [0, {stage_count})")
        if not 0 <= target_index < total_nodes:
            raise ValueError(f"target_index must be in [0, {total_nodes})")
        if source_indices is None:
            source_indices = tuple(index for index in range(total_nodes) if index != target_index)
        else:
            source_indices = tuple(int(index) for index in source_indices)
        if not source_indices or any(index < 0 or index >= total_nodes for index in source_indices):
            raise ValueError("source_indices must contain valid node indices")
        if target_index in source_indices:
            raise ValueError("self edges are not candidate message routes")

        batch_size = infrared.shape[0]
        input_size = infrared.shape[-2:]
        variant_count = 1 + len(source_indices)
        input_context = self._input_statistics(visible_y, infrared)
        ir_features, vis_features = self.encode(visible_y, infrared)
        ir_features = self._repeat_features(ir_features, variant_count)
        vis_features = self._repeat_features(vis_features, variant_count)
        input_context = torch.cat([input_context] * variant_count, dim=0)

        edge_keep_masks = [
            infrared.new_ones((variant_count * batch_size, total_nodes, total_nodes))
            for _ in range(stage_count)
        ]
        selected_stage_mask = edge_keep_masks[stage_index]
        for variant_index, source_index in enumerate(source_indices, start=1):
            start = variant_index * batch_size
            stop = start + batch_size
            selected_stage_mask[start:stop, target_index, source_index] = 0.0

        fused, traces = self.decoder(
            ir_features,
            vis_features,
            edge_keep_masks=edge_keep_masks,
            input_context=input_context,
        )
        if fused.shape[-2:] != input_size:
            fused = F.interpolate(fused, size=input_size, mode="bilinear", align_corners=False)
        variants = list(torch.split(fused, batch_size, dim=0))
        return variants[0], variants[1:], self._diagnostics(traces, batch_size), source_indices

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def set_intervention_enabled(self, enabled: bool) -> None:
        for stage in self.decoder.stages:
            stage.router.intervention_enabled = bool(enabled)

    def set_intervention_strength(self, strength: float) -> None:
        if not 0.0 < strength < 1.0:
            raise ValueError("strength must be strictly between 0 and 1")
        value = math.log(float(strength) / (1.0 - float(strength)))
        with torch.no_grad():
            for stage in self.decoder.stages:
                router = stage.router
                if hasattr(router, "intervention_logit"):
                    router.intervention_logit.fill_(value)
