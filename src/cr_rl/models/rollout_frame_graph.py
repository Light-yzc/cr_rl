"""Bounded CUDA graph cache for the no-grad, single-frame rollout encoder."""

import torch


class RolloutFrameGraphs:
    def __init__(self):
        self.graphs = {}
        self.visits = {}
        self.signature = None

    def encode(self, model, header, entities, mask):
        batch = len(header)
        if not 0 < batch <= 160:
            return model.encode_frames(header, entities, mask)
        parameter = model.frame.entity_in.weight
        signature = (parameter.device, parameter.dtype, parameter.data_ptr(), model.memory_generation)
        if self.signature != signature:
            self.graphs.clear()
            self.visits.clear()
            self.signature = signature
        amp = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else None
        key = (batch, entities.shape[1], header.dtype, entities.dtype, mask.dtype, amp)
        entry = self.graphs.get(key)
        inputs = (header, entities, mask)
        if entry is None:
            self.visits[key] = self.visits.get(key, 0) + 1
            if self.visits[key] < 5 or len(self.graphs) >= 12:
                return model.encode_frames(*inputs)
            # Fix M11: capture & allocate static buffers outside InferenceMode so replay
            # under torch.no_grad() or torch.inference_mode() never throws inplace errors.
            with torch.inference_mode(False), torch.no_grad():
                static = tuple(x.contiguous().clone() for x in inputs)
                stream = torch.cuda.Stream(device=header.device)
                stream.wait_stream(torch.cuda.current_stream(header.device))
                with torch.cuda.stream(stream), torch.autocast("cuda", dtype=amp, enabled=amp is not None, cache_enabled=False):
                    for _ in range(3):
                        model.encode_frames(*static)
                torch.cuda.current_stream(header.device).wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream), torch.autocast("cuda", dtype=amp, enabled=amp is not None, cache_enabled=False):
                    outputs = model.encode_frames(*static)
            entry = self.graphs[key] = graph, static, outputs
        graph, static, outputs = entry
        with torch.inference_mode(False), torch.no_grad():
            for dst, src in zip(static, inputs):
                dst.copy_(src)
            graph.replay()
            return tuple(out.clone() for out in outputs)
