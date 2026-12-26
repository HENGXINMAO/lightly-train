#
# Copyright (c) Lightly AG and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
from __future__ import annotations

import torch
from torch import nn

from lightly_train._task_models.object_detection_components.rtdetrv2_decoder import (
    TransformerDecoder,
    TransformerDecoderLayer,
)


class TestTransformerDecoder:
    def test_forward__refines_boxes_once_per_layer(self) -> None:
        layer = TransformerDecoderLayer(  # type: ignore[no-untyped-call]
            d_model=8, n_head=2, dim_feedforward=16, n_levels=1
        )
        decoder = TransformerDecoder(hidden_dim=8, decoder_layer=layer, num_layers=3)  # type: ignore[no-untyped-call]
        # Constant nonzero deltas make each refinement observable without
        # depending on the attention weights.
        deltas = torch.tensor([0.2, -0.3, 0.5])
        heads = [nn.Linear(8, 4) for _ in deltas]
        for head, delta in zip(heads, deltas):
            nn.init.zeros_(head.weight)
            nn.init.constant_(head.bias, delta.item())

        refs = torch.tensor([[[-0.4, 0.3, -1.5, -0.5]]])
        inputs = dict(
            target=torch.zeros(1, 1, 8),
            ref_points_unact=refs,
            memory=torch.zeros(1, 4, 8),
            memory_spatial_shapes=[[2, 2]],
            bbox_head=nn.ModuleList(heads),
            score_head=nn.ModuleList(nn.Linear(8, 1) for _ in deltas),
            query_pos_head=nn.Linear(4, 8),
        )
        boxes, _ = decoder(**inputs)
        expected = (refs + deltas.cumsum(0)[:, None, None, None]).sigmoid()
        torch.testing.assert_close(boxes, expected)

        decoder.eval()
        with torch.no_grad():
            eval_boxes, _ = decoder(**inputs)
        torch.testing.assert_close(boxes[-1], eval_boxes[0])

        # A loss on the last layer also supervises the preceding refinement,
        # but should not backpropagate through the entire chain of boxes.
        boxes[-1].sum().backward()
        grad = (expected[-1] * (1 - expected[-1])).flatten()
        torch.testing.assert_close(heads[2].bias.grad, grad)
        torch.testing.assert_close(heads[1].bias.grad, grad)
        torch.testing.assert_close(heads[0].bias.grad, torch.zeros_like(grad))
