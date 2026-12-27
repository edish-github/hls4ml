from pathlib import Path

import keras
import numpy as np
import pytest

import hls4ml

if keras.__version__ < '3.0.0':
    pytest.skip('Only keras v3 is supported for now', allow_module_level=True)

from hgq.layers import QEinsum
from keras.layers import EinsumDense, Input

test_root_path = Path(__file__).parent

# Types of the accumulator and the result. The products have 10 fractional bits, so only the first is exact.
precisions = {
    'exact': ('fixed<32,16>', 'fixed<32,16>'),
    'narrow_wrap': ('fixed<10,5>', 'fixed<9,5>'),
    'narrow_sat': ('fixed<10,5,RND_CONV,SAT>', 'fixed<8,5,RND,SAT_SYM>'),
}


def random_values(shape, seed):
    """Multiples of 1/32 in [-4, 4), which fixed<10,5> holds exactly."""
    return np.random.default_rng(seed).integers(-128, 128, shape).astype('float32') / 32


def einsum_model(equation, *shapes):
    inputs = [Input(shape) for shape in shapes]
    # Without its quantizers QEinsum is a plain einsum
    return keras.Model(inputs, QEinsum(equation, enable_iq=False, enable_oq=False, name='einsum')(inputs))


def einsum_dense_model(equation, inp_shape, out_shape, bias_axes=None):
    inp = Input(inp_shape)
    layer = EinsumDense(equation, output_shape=out_shape, bias_axes=bias_axes, name='einsum')
    model = keras.Model(inp, layer(inp))
    layer.set_weights([random_values(w.shape, seed) for seed, w in enumerate(layer.get_weights(), 10)])
    return model


def convert(model, backend, output_dir, accum='fixed<32,16>', result='fixed<32,16>', io_type='io_parallel'):
    config = hls4ml.utils.config_from_keras_model(
        model, granularity='name', backend=backend, default_precision='fixed<10,5>'
    )
    config['LayerName']['einsum']['Precision'].update(accum=accum, result=result)
    return hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, backend=backend, io_type=io_type, output_dir=output_dir
    )


def check_against_vitis_and_keras(model, precision, output_dir):
    x = [random_values((100, *inp.shape[1:]), seed) for seed, inp in enumerate(model.inputs)]
    x = x if len(x) > 1 else x[0]
    accum, result = precisions[precision]
    prediction = {}
    for backend in ('XLS', 'Vitis'):
        hls_model = convert(model, backend, f'{output_dir}_{backend}', accum, result)
        hls_model.compile()
        prediction[backend] = hls_model.predict(x)

    np.testing.assert_array_equal(prediction['XLS'], prediction['Vitis'])
    if precision == 'exact':
        keras_prediction = model.predict(x, verbose=0)
        np.testing.assert_array_equal(prediction['XLS'].reshape(keras_prediction.shape), keras_prediction)


@pytest.mark.parametrize('precision', precisions)
@pytest.mark.parametrize(
    'equation, shapes',
    [
        ('bij,bjk->bik', [(4, 3), (3, 5)]),
        ('becd,bqcd->bcqe', [(4, 2, 3), (5, 2, 3)]),  # attention scores: a batched product with a transpose
        ('bij,bj->bi', [(5, 4), (4,)]),
        ('bi,bi->b', [(4,), (4,)]),
    ],
)
def test_einsum(test_case_id, equation, shapes, precision):
    check_against_vitis_and_keras(einsum_model(equation, *shapes), precision, str(test_root_path / test_case_id))


@pytest.mark.parametrize('precision', precisions)
@pytest.mark.parametrize(
    'equation, inp_shape, out_shape, bias_axes',
    [
        ('bij,jk->bki', (4, 3), (5, 4), 'ki'),
        ('bij,ijk->bik', (3, 4), (3, 5), None),
        ('bij,ijk->bk', (4, 3), (5,), 'k'),
        ('bijk,kjl->bilj', (2, 3, 4), (2, 5, 3), 'l'),
    ],
)
def test_einsum_dense(test_case_id, equation, inp_shape, out_shape, bias_axes, precision):
    model = einsum_dense_model(equation, inp_shape, out_shape, bias_axes)
    check_against_vitis_and_keras(model, precision, str(test_root_path / test_case_id))


def same_input_model():
    inp = Input((3, 4))
    return keras.Model(inp, QEinsum('bij,bkj->bik', enable_iq=False, enable_oq=False, name='einsum')([inp, inp]))


unsupported_cases = {
    'einsum_5d': (
        lambda: einsum_model('bacdef,bf->bacde', (2, 2, 2, 2, 3), (3,)),
        'io_parallel',
        'Einsum layer einsum: tensors with more than 4 dimensions',
    ),
    'einsum_dense_5d': (
        lambda: einsum_dense_model('bac,cdefg->badefg', (2, 3), (2, 2, 2, 2, 2)),
        'io_parallel',
        'EinsumDense layer einsum: tensors with more than 4 dimensions',
    ),
    'einsum_sum': (
        lambda: einsum_model('bac,bd->ba', (4, 3), (5,)),
        'io_parallel',
        'Einsum layer einsum: summing over an axis of only one input',
    ),
    'einsum_dense_sum': (
        lambda: einsum_dense_model('bac,cd->bd', (4, 3), (5,)),
        'io_parallel',
        'EinsumDense layer einsum: summing over an axis of only one input',
    ),
    'einsum_same_input': (same_input_model, 'io_parallel', 'using the same tensor for both inputs'),
    'einsum_io_stream': (lambda: einsum_model('bij,bjk->bik', (4, 3), (3, 5)), 'io_stream', 'XLS.model.io_type'),
    'einsum_dense_io_stream': (lambda: einsum_dense_model('bij,jk->bik', (4, 3), (4, 5)), 'io_stream', 'XLS.model.io_type'),
}


@pytest.mark.parametrize('make_model, io_type, message', unsupported_cases.values(), ids=unsupported_cases)
def test_unsupported(test_case_id, make_model, io_type, message):
    with pytest.raises(NotImplementedError, match=message):
        convert(make_model(), 'XLS', str(test_root_path / test_case_id), io_type=io_type)
