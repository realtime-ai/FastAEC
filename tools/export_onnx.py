"""Export FastAEC to ONNX.

    pip install torch onnx onnxscript
    python tools/export_onnx.py            # writes fastaec/models/*.onnx

Produces:
  fastaec_16k.onnx   full stateful per-frame frontend (used by the fastaec package)
  tde_net.onnx       time-delay estimation network only
  lp_net.onnx        linear-filter step-size network only
"""
import os
import sys

import onnx
import torch

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
from fastaec_torch import (INPUT_NAMES, NB, ND, OUTPUT_NAMES, STATE_NAMES, FastAECStep, LPNet,  # noqa: E402
                           TDENet, initial_state, load_assets, post_params)

OUT = os.path.join(here, '..', 'fastaec', 'models')
META = {
    'name': 'FastAEC',
    'homepage': 'https://github.com/realtime-ai/FastAEC',
    'license': 'Apache-2.0 (see LICENSE and NOTICE)',
    'sample_rate': '16000',
    'frame': '160',
    'algorithmic_delay_samples': '352',
}


def _clean(m):
    """Drop exporter debug info (source paths / stack traces) from the graph."""
    def strip_graph(g):
        g.doc_string = ''
        for n in g.node:
            n.doc_string = ''
            del n.metadata_props[:]
            for a in n.attribute:
                if a.type == onnx.AttributeProto.GRAPH:
                    strip_graph(a.g)
                for sg in a.graphs:
                    strip_graph(sg)
        for v in list(g.input) + list(g.output) + list(g.value_info):
            del v.metadata_props[:]
        for t in g.initializer:
            del t.metadata_props[:]
        del g.metadata_props[:]
    strip_graph(m.graph)
    for f in m.functions:
        for n in f.node:
            n.doc_string = ''
            del n.metadata_props[:]
    m.doc_string = ''
    m.producer_name, m.producer_version = 'FastAEC', '0.1.0'
    m.graph.name = 'fastaec'
    del m.metadata_props[:]


def export(model, args, names_in, names_out, path, extra_meta):
    model.eval()
    try:
        prog = torch.onnx.export(model, args, dynamo=True, opset_version=18,
                                 input_names=names_in, output_names=names_out)
        prog.optimize()
        prog.save(path)
    except Exception as e:  # fall back to the TorchScript exporter
        print('dynamo export failed, falling back:', type(e).__name__, str(e)[:200])
        torch.onnx.export(model, args, path, dynamo=False, opset_version=18,
                          input_names=names_in, output_names=names_out)
    m = onnx.load(path)
    _clean(m)
    for k, v in {**META, **extra_meta}.items():
        p = m.metadata_props.add()
        p.key, p.value = k, v
    onnx.checker.check_model(m)
    m = onnx.shape_inference.infer_shapes(m)
    onnx.save(m, path)
    print(f'{os.path.basename(path)}: {os.path.getsize(path) / 1e6:.2f} MB, opset {m.opset_import[0].version}')


def main():
    os.makedirs(OUT, exist_ok=True)
    W, win, norm = load_assets()

    step = FastAECStep(W, win, norm)
    st = initial_state()
    args = (torch.zeros(160), torch.zeros(160), torch.tensor(1, dtype=torch.int32),
            torch.tensor(1, dtype=torch.int32), torch.from_numpy(post_params('medium'))) + \
        tuple(st[k] for k in STATE_NAMES)
    export(step, args, INPUT_NAMES, OUTPUT_NAMES, os.path.join(OUT, 'fastaec_16k.onnx'), {
        'description': 'FastAEC TDE+LP frontend, one 10 ms frame per call. mic/ref: 160 float samples '
                       '(int16/32768); far_active: host hang-over flag; tde_on: 1/0; post: 10 post-processing '
                       'params; remaining inputs are states fed back from the *_out outputs '
                       '(initial: zeros, flags[4] = -1, post_s[8] = 1). out: 160 float samples.',
        'post_param_order': 'tail_mu,res_on,kappa,floor,decay,dt_pow,coh_th,leak_smooth,leak0,release',
    })

    export(TDENet(W), (torch.zeros(16, ND), torch.zeros(2), torch.zeros(16), torch.zeros(ND), torch.tensor(True)),
           ['features', 'levels', 'h', 'prev', 'first'], ['probs', 'h_out'], os.path.join(OUT, 'tde_net.onnx'),
           {'description': 'FastAEC TDE network: 2x Conv1d+PReLU, softmax over 100 delay candidates, '
                           'GRU(16) gated temporal smoothing.'})

    export(LPNet(W), (torch.zeros(6, NB), torch.zeros(64, 32)), ['features', 'h'], ['mu', 'lam', 'h_out'],
           os.path.join(OUT, 'lp_net.onnx'),
           {'description': 'FastAEC LP step-size network: Conv1d 257->64 groups, Dense+PReLU, GRU(32), '
                           '2x sub-pixel upsampling to 257 bins, per-bin NLMS step mu and leak lambda.'})


if __name__ == '__main__':
    main()
