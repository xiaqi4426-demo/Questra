import json
from pathlib import Path
import pytest
from questra_data.golden_fixtures import build_golden_dataset, _read_rows
from questra_data.plain_tokenizer import PlainTokenizer
from questra_core.protocol import (
    AutonomousInsertion, ExternalLoad, Event, EventKind, OutputMode, LossDomain,
    compile_cold_start_window, compile_autonomous_trajectory, compile_events,
    validate_compiled_sequence, unit_world_target_count,
)

ROOT = Path(__file__).resolve().parents[1]
PLAIN = ROOT / 'data_local/artifacts/tokenizers/60017021b1b2309396fc223613422d4a03f9c92ee479535e2e20c71fdd453e3a/tokenizer_plain.json'


def test_real_tokenizer_golden_contract_and_t21(tmp_path):
    dataset = tmp_path / 'golden'
    build_golden_dataset(dataset, PLAIN)
    docs = {r['window_id']: r for r in _read_rows(dataset, 'documents')}
    demos = {r['window_id']: r for r in _read_rows(dataset, 'demonstrations')}
    expected = json.loads((ROOT / 'fixtures/golden_v1/expected_compilation.json').read_text())
    assert len(expected['windows']) == 5
    for fixture in expected['windows'].values():
        wid = fixture['window_id']
        seq = compile_cold_start_window(docs[wid], demos.get(wid))
        assert seq.to_contract_summary() == fixture['compilation']
        validate_compiled_sequence(seq)
    tokenizer = PlainTokenizer(PLAIN)
    lock = json.loads((ROOT / 'locks/c01_lock.json').read_text())
    for literal, ids in lock['t21_literal_token_ids'].items():
        assert tokenizer.encode_plain(literal) == ids
        row = {'window_id': 't21', 'units': [{'token_ids': ids, 'utf8_bytes': len(literal.encode())}],
               'is_doc_end': False}
        seq = compile_cold_start_window(row)
        assert seq.token_ids == ids and not seq.self_token_ids
        assert 151669 not in seq.token_ids and 151670 not in seq.token_ids


def assert_columns(seq, *, targets, prev, mode, cut, wb, sb, we, se, sw):
    assert seq.target_ids == targets
    assert seq.g_prev_id == prev
    assert seq.mode == mode
    assert seq.cut_clock == seq.target_birth == cut
    assert seq.gdn_delta_tau == ([0] + [b-a for a,b in zip(cut,cut[1:])] if cut else [])
    assert seq.world_birth == wb and seq.self_birth == sb
    assert seq.g_world_end == we and seq.g_self_end == se and seq.self_world_end == sw
    assert seq.world_pos == list(range(len(wb)))
    assert seq.self_pos == list(range(len(sb)))
    assert seq.sw_rope_pos == [e-1 for e in sw]
    assert seq.gw_rope_pos == [e-1 for e in we]
    assert seq.gs_rope_pos == seq.mod_self_index == [e-1 for e in se]
    validate_compiled_sequence(seq)


@pytest.mark.parametrize('doc_end', [False, True])
def test_single_token_first_unit_and_immediate_exit(doc_end):
    seq = compile_autonomous_trajectory([[11], [22]], is_doc_end=doc_end,
                                       insertions=[AutonomousInsertion(0, [])])
    targets = [151669,151670,22] + ([151643] if doc_end else [])
    assert_columns(seq, targets=targets, prev=[11,151669,11]+([22] if doc_end else []),
                   mode=[0,1,0]+([0] if doc_end else []), cut=list(range(1,len(targets)+1)),
                   wb=[0,3], sb=[], we=[1,1,1]+([2] if doc_end else []),
                   se=[0]*len(targets), sw=[])
    assert seq.n_world_tokens == 2
    assert seq.train_world_target_tokens == 1 + doc_end
    assert unit_world_target_count(0,2,1,doc_end) == 0
    assert unit_world_target_count(1,2,1,doc_end) == 1 + doc_end


@pytest.mark.parametrize('exit_kind', ['switch_to_world', 'force_return_world'])
def test_active_and_forced_exit_exact_phase(exit_kind):
    seq = compile_autonomous_trajectory([[11], [22]], is_doc_end=True,
                                       insertions=[AutonomousInsertion(0,[33],exit_kind)])
    if exit_kind == 'force_return_world':
        assert_columns(seq, targets=[151669,33,22,151643], prev=[11,151669,11,22],
                       mode=[0,1,0,0], cut=[1,2,3,4], wb=[0,3],sb=[2],
                       we=[1,1,1,2],se=[0,0,1,1],sw=[1])
        assert 151670 not in seq.token_ids
    else:
        assert_columns(seq, targets=[151669,33,151670,22,151643], prev=[11,151669,33,11,22],
                       mode=[0,1,1,0,0],cut=[1,2,3,4,5], wb=[0,4],sb=[2],
                       we=[1,1,1,1,2],se=[0,0,1,1,1],sw=[1])
    assert seq.n_world_tokens == 2 and seq.train_world_target_tokens == 2
    assert seq.target_loss_domain[0] == LossDomain.NONE


def test_external_load_clock_gap_and_no_prediction():
    seq = compile_autonomous_trajectory([[10,11],[14]], is_doc_end=False,insertions=[],
                                       external_loads=[ExternalLoad(0,[12,13])])
    assert_columns(seq, targets=[11,14],prev=[10,13],mode=[0,0],cut=[1,4],
                   wb=[0,1,2,3,4],sb=[],we=[1,4],se=[0,0],sw=[])
    assert seq.gdn_delta_tau == [0,3]
    assert seq.n_world_tokens == 5 and seq.train_world_target_tokens == 2


def test_no_g_and_contract_rejections():
    seq = compile_events([Event(EventKind.WORLD_WRITE,[42])])
    assert seq.g_prev_id == seq.target_ids == []
    for insertion in (AutonomousInsertion(1,[33]), AutonomousInsertion(0,[], 'force_return_world')):
        with pytest.raises(ValueError):
            compile_autonomous_trajectory([[11],[22]], is_doc_end=True,insertions=[insertion])
    with pytest.raises(ValueError):
        compile_events([Event(EventKind.SWITCH_TO_SELF)])
    with pytest.raises(ValueError):
        compile_events([Event(EventKind.WORLD_WRITE,[151669])])
    seq = compile_autonomous_trajectory([[11],[22]], is_doc_end=True,insertions=[])
    seq.gs_rope_pos[0] = 0
    with pytest.raises(AssertionError):
        validate_compiled_sequence(seq)


def test_window_limits_bytes_and_final_segment_without_new_cut():
    units = [{'token_ids':[1], 'utf8_bytes':2},{'token_ids':[2], 'utf8_bytes':3}]
    seq = compile_autonomous_trajectory(units,is_doc_end=True,insertions=[])
    assert seq.raw_world_utf8_bytes == 5 and seq.bpb_w_utf8_bytes == 3
    assert seq.token_ids == [1,2,151643] and seq.cut_clock == [1,2]
    assert seq.world_birth == [0,1] and seq.n_world_tokens == 2
    assert unit_world_target_count(0,1,1,True) == 1
    assert unit_world_target_count(0,1,1,False) == 0
    seq = compile_events([Event(EventKind.WORLD_WRITE,[7]*8192)])
    assert seq.n_world_tokens == 8192 and seq.train_world_target_tokens == 8191
    seq = compile_events([Event(EventKind.WORLD_WRITE,[7]*8191)],is_doc_end=True)
    assert seq.n_world_tokens == 8191 and seq.train_world_target_tokens == 8191
    with pytest.raises(AssertionError):
        compile_events([Event(EventKind.WORLD_WRITE,[7]*8192)],is_doc_end=True)


def test_truncated_demonstration_cannot_create_an_exit_target():
    row = dict(window_id="w", units=[[1], [2]], is_doc_end=True)
    demo = dict(window_id="w", insertions=[dict(after_unit_id=0, self_token_ids=[3],
                unsupervised_prefix_tokens=0, finish_reason="length")])
    with pytest.raises(ValueError, match="finish naturally"):
        compile_cold_start_window(row, demo)
