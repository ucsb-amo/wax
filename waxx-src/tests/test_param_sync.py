"""write_host_params_to_kernel: every int / float param is handed to its own
writer, in order, every shot -- with one RPC per type, not one per param
(2026-12-24). Host only: the kernel's function runs on scan_loop_harness's
fake core; that it compiles is k-exp tests/test_abort_state_compiles.py."""
import numpy as np
import pytest

from scan_loop_harness import _prepared, sim_time  # noqa: F401 (fixture)

GROUPS = (("_param_keylist_int32s", "_xvar_writer_int32s"),
          ("_param_keylist_int64s", "_xvar_writer_int64s"),
          ("_param_keylist_floats", "_xvar_writer_floats"))


def _record(e):
    """The writers replaced by recorders, the scalar RPCs counted."""
    got, rpcs = {}, []
    for keys, writers in GROUPS:
        setattr(e, writers, [(lambda self, v, _k=key: got.__setitem__(_k, v))
                             for key in getattr(e, keys)])
    for name in ("fetch_int32s", "fetch_int64s", "fetch_floats"):
        real = getattr(e, name)
        setattr(e, name, lambda _r=real, _n=name: (rpcs.append(_n), _r())[1])
    return got, rpcs


def test_every_scalar_param_gets_its_own_current_value_every_time():
    e = _prepared()
    e.params.n_big = np.int64(2**40 + 1)
    e._param_keylist_int64s.append("n_big")
    e._xvar_writer_int64s.append(None)
    got, rpcs = _record(e)
    keys = [k for group, _ in GROUPS for k in getattr(e, group)]
    assert len(keys) > 5 and len(set(keys)) == len(keys)
    for shot in range(2):
        got.clear()
        e.params.t_fixed = 1.5 + shot
        e.write_host_params_to_kernel()
        assert set(got) == set(keys)                    # unchanged ones too
        for k in keys:
            assert got[k] == vars(e.params)[k], k
        assert got["t_fixed"] == 1.5 + shot and got["n_big"] == 2**40 + 1
    assert rpcs == ["fetch_int32s", "fetch_int64s", "fetch_floats"] * 2


def test_a_float_param_that_became_something_else_is_named():
    e = _prepared()
    for bad in (None, 3, "1.0"):
        e.params.t_fixed = bad
        with pytest.raises(ValueError, match="t_fixed"):
            e.fetch_floats()
