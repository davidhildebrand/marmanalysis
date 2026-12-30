#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Session-level loaders for the marmoset 2p pipeline (shared library, task #2).

Step 2a: stimlog loading with a layered source merge. Different recording eras saved the stimulus
log differently (text .log only -> structured pickle/csv -> multimodal pickle), and the sources
overlap with the text sometimes carrying fields omitted from the structured export. So rather than
pick one source, prefer the richest STRUCTURED source (pickle > h5 > csv) as the base and then
backfill missing values from the text .log (which is also the only source for the oldest sessions).
Everything is normalized to the parsers.create_stimulus_record schema.
"""

import glob
import os
import pickle
import re
from warnings import warn

import numpy as np
import pandas as pd

import eyetracking
import filters
import metadata
import parsers
import paths
import response_table


# Text-log parser per stimulus paradigm (the text format is paradigm-specific).
_PARADIGM_TEXT_PARSER = {
    'image': parsers.parse_log_stim_image,
    'dots': parsers.parse_log_stim_dots,
    'gratings': parsers.parse_log_stim_gratings,
}

# stimlog columns whose disagreement between sources actually matters for trial windowing.
_CRITICAL_COLS = ('cond', 'acqfr_stim_i', 'acqfr_stim_f', 'acqfr_isi_i', 'acqfr_isi_f')


def _paradigm_from_name(name):
    """Map a single directory/file name to a paradigm token (or 'unknown')."""
    n = name.lower()
    if 'multimodal' in n:
        return 'multimodal'
    if 'image' in n:
        return 'image'
    if 'grating' in n:
        return 'gratings'
    if 'dot' in n:
        return 'dots'
    if 'auditory' in n or 'tone' in n or 'vocal' in n:
        return 'auditory'
    if 'flash' in n:
        return 'flash'
    if 'dummy' in n:
        return 'dummy'
    return 'unknown'


def infer_paradigm(session_path, log_path=None):
    """Guess the stimulus paradigm. The stimulus LOG filename (``..._Stimulus_<Type>.log``) is a
    more reliable signal than the session directory's ``stim<...>`` token, which is occasionally
    mislabeled (e.g. a DriftingGratings session foldered as 'MovingDots'), so prefer it when a text
    log is available and fall back to the directory name otherwise."""
    candidates = ([os.path.basename(log_path)] if log_path else [])
    candidates.append(os.path.basename(os.path.normpath(session_path)))
    for name in candidates:
        paradigm = _paradigm_from_name(name)
        if paradigm != 'unknown':
            return paradigm
    return 'unknown'


def find_stimlog_sources(session_path):
    """Locate available stimlog sources in a session directory.

    Returns a dict with keys 'pickle', 'h5', 'csv', 'text' (value = path or None).
    """
    def first(patterns):
        for p in patterns:
            hits = sorted(glob.glob(os.path.join(session_path, p)))
            if hits:
                return hits[0]
        return None

    text = [f for f in sorted(glob.glob(os.path.join(session_path, '*Stimulus*.log')))
            if 'disptimes' not in os.path.basename(f)]
    return {
        'pickle': first(['*_stimlog.p', '*_stimlog.pickle', '*_stimlog.pkl']),
        'h5': first(['*_stimlog.h5', '*_stimlog.hdf5']),
        'csv': first(['*_stimlog.csv']),
        'text': text[0] if text else None,
    }


def _load_structured(sources):
    """Load + normalize the best available structured source (pickle > h5 > csv)."""
    if sources['pickle']:
        return parsers.convert_stimulus_record(pd.read_pickle(sources['pickle'])), 'pickle', sources['pickle']
    if sources['h5']:
        return parsers.convert_stimulus_record(pd.read_hdf(sources['h5'])), 'h5', sources['h5']
    if sources['csv']:
        return parsers.convert_stimulus_record(pd.read_csv(sources['csv'])), 'csv', sources['csv']
    return None, None, None


def _parse_text(path, paradigm, required):
    """Parse a text .log with the paradigm's parser; warn and return None on failure.

    Parser failures are non-fatal when a structured base already exists (text is only backfill),
    but fatal when the text is the only source.
    """
    parser = _PARADIGM_TEXT_PARSER.get(paradigm)
    if parser is None:
        if required:
            raise RuntimeError('No text-log parser for paradigm {!r}.'.format(paradigm))
        warn('No text-log parser for paradigm {!r}; skipping text backfill.'.format(paradigm))
        return None
    try:
        with open(path) as f:
            return parsers.normalize_stimlog_dtypes(parser(f.read()))
    except Exception as e:
        if required:
            raise
        warn('Text-log parse failed ({}); skipping text backfill.'.format(e))
        return None


def session_slug(session_path):
    """Short session id 'AnimalDateTime', e.g. 'Curly20240130d172813tUTC' -- the same string as the ``save_pfix`` of
    the main-branch analysis scripts (``animal_str + date_str + session_abbrev_str``, where ``session_abbrev_str`` is
    the session folder name up to its first '_'; empty if it has none). Use it in output filenames and figure titles
    so every result names its session."""
    p = os.path.normpath(session_path)
    folder = os.path.basename(p)
    date = os.path.basename(os.path.dirname(p))
    animal = os.path.basename(os.path.dirname(os.path.dirname(p)))
    abbrev = folder[:folder.find('_')] if '_' in folder else ''
    return animal + date + abbrev


def find_acquisition_gaps(stimlog, framerate, min_gap_sec=5.0, tol_frames=2.0, min_rows=5):
    """Acquisition restarts inside one stimulus log, and any stimulus shown while no frames were acquired.

    The frame counter only advances while frames are acquired, but the stimulus PC clock keeps running, so
    t_stim_i - acqfr_stim_i / framerate is constant within a recording (up to frame jitter) and steps up by the
    gap's length at a restart. Rows are taken in stimulus-clock order and split into runs of constant offset
    (within ``tol_frames``); runs of >= ``min_rows`` are recordings. Each step of more than ``min_gap_sec`` between
    consecutive recordings is a gap, and every row in between -- on neither recording's clock -- was shown during
    that gap (``trials_in_gap``). Returns a list of dicts; empty when the log has no stimulus-PC times or no restart.
    (DH 2026-10-18: continuations must be tested for stimuli shown in the gap, since handling may have changed.)"""
    if 't_stim_i' not in stimlog.columns or 'acqfr_stim_i' not in stimlog.columns:
        return []
    t = pd.to_numeric(stimlog['t_stim_i'], errors='coerce').astype(float).to_numpy()
    f = pd.to_numeric(stimlog['acqfr_stim_i'], errors='coerce').astype(float).to_numpy()
    idx = np.flatnonzero(np.isfinite(t) & np.isfinite(f))
    if idx.size < 2 * min_rows:
        return []
    order = idx[np.argsort(t[idx], kind='stable')]
    r = t[order] - f[order] / framerate
    tol = tol_frames / framerate
    runs, start = [], 0
    for k in range(1, len(r) + 1):
        if k == len(r) or abs(r[k] - np.median(r[start:k])) > tol:
            runs.append((start, k))
            start = k
    rec = [(a, b) for a, b in runs if b - a >= min_rows]
    gaps = []
    for (a0, b0), (a1, b1) in zip(rec[:-1], rec[1:]):
        step = float(np.median(r[a1:b1]) - np.median(r[a0:b0]))
        if step > min_gap_sec:
            gaps.append({'row_before': int(order[b0 - 1]), 'row_after': int(order[a1]), 'gap_sec': step,
                         'acqfr_after': float(f[order[a1]]), 'trials_in_gap': [int(order[k]) for k in range(b0, a1)]})
    return gaps


def is_continuation_session(session_path):
    """A ``..._Continuation`` imaging folder: the acquisition was restarted while the stimulus program kept
    running, so the folder has imaging files but NO stimulus log of its own -- its trials live at the end of the
    preceding same-date session's log (e.g. Dali 20230910d 180205tUTC ... FOBmany_Continuation, whose 60 trials
    are the last rows of 170833tUTC's log). Folders named ``..._withContinuation`` are a different convention
    (own log; second recording concatenated by suite2p) and load through the normal path."""
    return 'continuation' in os.path.basename(os.path.normpath(session_path)).lower()


def _utc_time_prefix(path):
    m = re.match(r'(\d{6})tUTC', os.path.basename(os.path.normpath(path)))
    return int(m.group(1)) if m else None


def find_continuation_parent(session_path):
    """The latest EARLIER session folder on the same date (by the ``HHMMSStUTC`` prefix) that has a stimulus log
    of its own -- the recording whose log carries the continuation's trials. None if there is none."""
    session_path = os.path.normpath(session_path)
    t0 = _utc_time_prefix(session_path)
    if t0 is None:
        return None
    best = None
    for d in glob.glob(os.path.join(os.path.dirname(session_path), '*tUTC*')):
        if not os.path.isdir(d) or os.path.normpath(d) == session_path:
            continue
        t = _utc_time_prefix(d)
        if t is None or t >= t0:
            continue
        if any(find_stimlog_sources(d).values()) and (best is None or t > best[0]):
            best = (t, os.path.normpath(d))
    return best[1] if best else None


def shift_continuation_rows(stimlog, n_frames_prev):
    """Keep the trials whose stimulus onset lies beyond the first ``n_frames_prev`` acquisition frames (the
    preceding recording) and re-base every ``acqfr_*`` column onto the continuation recording: local frame =
    acqfr - n_frames_prev. The acquisition-frame counter did NOT reset across the restart (Dali 20230910d: the
    first recording has 14,200 frames, trial 1,187 ends at acqfr 14,200 and trial 1,188 starts at 14,201 after
    a 44 s pause). A first trial whose pre-stimulus ISI began before the restart gets the response table's usual
    first-trial padding."""
    keep = (stimlog['acqfr_stim_i'] > n_frames_prev).fillna(False).astype(bool)
    out = stimlog[keep].copy()
    for c in [c for c in out.columns if 'acqfr' in c]:
        out[c] = out[c] - n_frames_prev
    return out.reset_index(drop=True)


def check_continuation_rows(rows, framerate, max_resid_frames=2.0):
    """Guard against continuation trials that were NOT shown while the continuation was being imaged (DH 2026-10-18).

    The stimulus program keeps running across the acquisition restart while the frame counter stands still, so a
    trial shown during the gap would carry a stale, shared or bunched frame index. ``rows`` are the continuation's
    rows already re-based to local frames (shift_continuation_rows). Drops, with a warning, every row that
      (a) has a degenerate stimulus window (acqfr_stim_f <= acqfr_stim_i);
      (b) shares its onset frame with another row;
      (c) is off the continuation's clock: its stimulus-PC onset time t_stim_i deviates by more than
          ``max_resid_frames`` frames from the line through all rows (onset time vs onset frame / framerate) -- a
          stimulus shown during the gap but logged at the resumed counter lands far off that line;
      (d) began its pre-stimulus ISI before the first imaged frame (local acqfr_isi_i < 1): the stimulus itself was
          imaged, but its baseline was not (Dali 20230910d: the first continuation trial ran its ISI during the 44 s
          gap and showed its image on the first imaged frame).
    Returns (kept_rows, checks)."""
    r = rows.reset_index(drop=True)
    n = len(r)
    zeros = np.zeros(n, bool)
    si = r['acqfr_stim_i'].astype(float).to_numpy()
    sf = r['acqfr_stim_f'].astype(float).to_numpy() if 'acqfr_stim_f' in r else si + 1
    bad_window = np.isfinite(si) & np.isfinite(sf) & (sf <= si)
    dup = r['acqfr_stim_i'].duplicated(keep=False).to_numpy()
    isi_not_imaged = (r['acqfr_isi_i'].astype(float).to_numpy() < 1) if 'acqfr_isi_i' in r else zeros
    off_clock, resid_max = zeros, np.nan
    if 't_stim_i' in r and r['t_stim_i'].notnull().sum() >= 3 and framerate:
        t = r['t_stim_i'].astype(float).to_numpy()
        ok = np.isfinite(t) & np.isfinite(si) & ~bad_window & ~dup
        if ok.sum() >= 3:
            offset = np.median(t[ok] - si[ok] / framerate)
            resid = (t - (offset + si / framerate)) * framerate          # in frames
            off_clock = np.isfinite(resid) & (np.abs(resid) > max_resid_frames)
            resid_max = float(np.nanmax(np.abs(resid[ok])))
    drop = bad_window | dup | off_clock | isi_not_imaged
    checks = {'n_degenerate_stim_window': int(bad_window.sum()), 'n_duplicate_onsets': int(dup.sum()),
              'n_off_clock': int(off_clock.sum()), 'max_clock_residual_frames': resid_max,
              'n_isi_not_imaged': int(isi_not_imaged.sum()), 'n_dropped': int(drop.sum())}
    if drop.any():
        warn('Continuation: dropping {} of {} trials not fully imaged ({}).'.format(int(drop.sum()), n, checks))
    return r[~drop].reset_index(drop=True), checks


def load_stimlog(session_path, paradigm='auto', backfill_from_text=True):
    """Load a normalized stimlog by merging the best structured source with the text log.

    The structured source (pickle > h5 > csv) is the base; the text .log fills missing/NaN values
    (overwrite=False) and becomes the base when no structured source exists. All sources are
    normalized to the parsers.create_stimulus_record schema.

    Continuation sessions. A ``..._Continuation`` folder with no log of its own (``is_continuation_session``)
    is served from the latest earlier same-date session that has a log (``find_continuation_parent``): the rows
    whose stimulus onset lies beyond that recording's frame count are kept and re-based onto the continuation
    (``shift_continuation_rows``); ``provenance`` then also carries ``continuation_of`` (the source session),
    ``frame_offset`` (the frames subtracted), ``n_rows_source`` and ``n_rows_kept``.

    Parameters
    ----------
    session_path : str
        Path to a single session directory.
    paradigm : str
        Stimulus paradigm selecting the text-log parser; 'auto' infers it from the text-log
        filename (preferred) or the session directory name.
    backfill_from_text : bool
        Whether to backfill missing values from the text log when a structured base exists.

    Returns
    -------
    (stimlog, provenance) : (pandas.DataFrame, dict)
        ``provenance`` records base_source, the source files, whether/how much the text backfilled,
        and any base/text disagreements on windowing-critical columns.
    """
    sources = find_stimlog_sources(session_path)
    if not any(sources.values()) and is_continuation_session(session_path):
        parent = find_continuation_parent(session_path)
        if parent is None:
            raise RuntimeError('Continuation session {} has no stimlog and no earlier same-date session with '
                               'one was found.'.format(session_path))
        stimlog, provenance = load_stimlog(parent, paradigm=paradigm, backfill_from_text=backfill_from_text)
        n_prev = int(load_metadata(parent)['n_frames'])
        n_source = len(stimlog)
        stimlog = shift_continuation_rows(stimlog, n_prev)
        stimlog, checks = check_continuation_rows(stimlog, float(load_metadata(session_path)['framerate']))
        provenance.update({'continuation_of': parent, 'frame_offset': n_prev, 'continuation_checks': checks,
                           'n_rows_source': n_source, 'n_rows_kept': int(len(stimlog))})
        if len(stimlog) == 0:
            warn('Continuation session {}: no trials beyond frame {} of {}.'.format(session_path, n_prev, parent))
        return stimlog, provenance
    if paradigm == 'auto':
        paradigm = infer_paradigm(session_path, sources['text'])

    base, base_source, base_file = _load_structured(sources)

    text_df = None
    if sources['text'] is not None and (base is None or backfill_from_text):
        text_df = _parse_text(sources['text'], paradigm, required=(base is None))

    if base is None:
        if text_df is None:
            raise RuntimeError('No loadable stimlog source found in {}.'.format(session_path))
        stimlog = text_df
        base_source, base_file = 'text', sources['text']
        n_backfilled, conflicts = 0, {}
    else:
        stimlog = base.copy()
        conflicts = _critical_conflicts(base, text_df) if text_df is not None else {}
        before = int(stimlog.isnull().sum().sum())
        if text_df is not None:
            stimlog.update(text_df, overwrite=False)          # backfill NaNs only
        n_backfilled = before - int(stimlog.isnull().sum().sum())

    provenance = {
        'paradigm': paradigm,
        'base_source': base_source,
        'base_file': base_file,
        'text_file': sources['text'],
        'text_backfilled': bool(text_df is not None and base is not None),
        'n_cells_backfilled': int(n_backfilled),
        'conflicts': conflicts,
    }
    stimlog = parsers.normalize_stimlog_dtypes(stimlog)
    return stimlog.reset_index(drop=True), provenance


def _critical_conflicts(base, text_df):
    """Count base/text disagreements on windowing-critical columns (warns; base wins)."""
    conflicts = {}
    for c in _CRITICAL_COLS:
        if c in base.columns and c in text_df.columns:
            both = base[c].notnull() & text_df[c].notnull()
            n_diff = int((both & (base[c] != text_df[c])).sum())
            if n_diff:
                conflicts[c] = n_diff
    if conflicts:
        warn('stimlog base/text disagree on {}; keeping base values.'.format(conflicts))
    return conflicts


# --- session loaders (2b) ------------------------------------------------------------------

# Default suite2p variant when a session has more than one suite2p_* folder
# (matches dirstr_suite2p_pref in the analysis_for_*.py scripts).
SUITE2P_VARIANT_DEFAULT = r'suite2p_cellpose3_d[0-9]+px_pt-3p5_ft1p5'


def resolve_paths(hostname=None):
    """Map the host to (base_path, stim_path), as in the analysis_for_*.py host block. The table lives in
    paths.HOSTS. Prefer paths.suite2p() / paths.stimuli(), which also honor project links and overrides."""
    return paths.host_paths(hostname)


def load_metadata(session_path):
    """Load session metadata: the *_metadata.pickle if present, else parsed from the *_00001.tif,
    merged onto metadata.default_metadata() with derived fov width/height in um.
    Replicates analysis_for_images.py:790-813.
    """
    md_files = [f for f in glob.glob(os.path.join(session_path, '*_metadata.pickle')) if os.path.isfile(f)]
    img_files = [f for f in glob.glob(os.path.join(session_path, '*_00001.tif')) if os.path.isfile(f)]
    if md_files:
        with open(md_files[0], 'rb') as f:
            md = pickle.load(f)
    elif img_files:
        warn('Could not find metadata file, loading from image data file.')
        md = metadata.extract_useful_metadata(metadata.get_metadata(img_files[0]))
    else:
        raise RuntimeError('Could not find metadata or image data file in {}.'.format(session_path))
    md = {**metadata.default_metadata(), **md}
    fov = md.get('fov')
    if fov and 'resolution_umpx' in fov:
        if 'w_um' not in fov and 'w_px' in fov:
            fov['w_um'] = fov['resolution_umpx'][0] * fov['w_px']
        if 'h_um' not in fov and 'h_px' in fov:
            fov['h_um'] = fov['resolution_umpx'][1] * fov['h_px']
    return md


def find_suite2p_dir(session_path, variant=None):
    """Pick a session's suite2p_* output directory. With variant=None and several present, prefer
    the SUITE2P_VARIANT_DEFAULT pattern; pass a regex/substring to select a specific extraction
    (e.g. cellpose-anatomical vs functional). Matches analysis_for_images.py:938-947.
    """
    # A variant given as an existing directory (absolute, or relative to the session) is used as is. This is how
    # detection-only sweep variants under <session>/sweep_suite2p/<name>/ are addressed (roadmap item 1); they do
    # not match the 'suite2p*' glob on purpose, so they can never become a session's default extraction.
    if variant is not None:
        for cand in (variant, os.path.join(session_path, variant)):
            if os.path.isdir(os.path.join(cand, 'plane0')):
                return os.path.normpath(cand)
    dirs = [d for d in sorted(glob.glob(os.path.join(session_path, 'suite2p*'))) if os.path.isdir(d)]
    if not dirs:
        raise RuntimeError('Could not find a suite2p folder in {}.'.format(session_path))
    if variant is not None:
        matches = [d for d in dirs if re.search(variant, os.path.basename(d))]
        if not matches:
            raise RuntimeError('No suite2p variant matching {!r} in {} (have {}).'.format(
                variant, session_path, [os.path.basename(d) for d in dirs]))
        if len(matches) > 1:
            warn('Multiple suite2p variants match {!r}, using {}.'.format(
                variant, os.path.basename(matches[0])))
        return matches[0]
    idx = 0
    if len(dirs) > 1:
        preferred = [i for i, d in enumerate(dirs)
                     if re.search(SUITE2P_VARIANT_DEFAULT, os.path.basename(d))]
        idx = preferred[0] if preferred else 0
        warn('Found multiple suite2p folders, using {}.'.format(os.path.basename(dirs[idx])))
    return dirs[idx]


def load_suite2p(session_path, variant=None, threshold_cellprob=0.0):
    """Load a session's suite2p plane0 outputs and select accepted, active ROIs.
    Replicates analysis_for_images.py:954-975. Returns a dict with Frois, Fneu (the per-ROI neuropil
    trace, aligned to Frois, or None if the extraction has no Fneu.npy), ROIs (stat), ops, badframes,
    cellinds, iscell, fov_image, fov_size, path.
    """
    s2p_dir = find_suite2p_dir(session_path, variant=variant)
    plane = os.path.join(s2p_dir, 'plane0')
    if not os.path.isdir(plane):
        raise RuntimeError('Could not find suite2p plane0 in {}.'.format(s2p_dir))
    iscell = np.load(os.path.join(plane, 'iscell.npy'))
    F = np.load(os.path.join(plane, 'F.npy'))
    fneu_path = os.path.join(plane, 'Fneu.npy')                # suite2p neuropil trace (for correction)
    Fneu = np.load(fneu_path) if os.path.isfile(fneu_path) else None
    stat = np.load(os.path.join(plane, 'stat.npy'), allow_pickle=True)
    ops = np.load(os.path.join(plane, 'ops.npy'), allow_pickle=True).item()

    cellinds = np.where(iscell[:, 1] >= threshold_cellprob)[0]
    inactives = np.where(np.std(F, axis=1) == 0)[0]
    if len(inactives) > 0:
        warn('Excluded {} inactive ROIs.'.format(len(inactives)))
    cellinds = np.setdiff1d(cellinds, inactives)
    return {
        'path': s2p_dir,
        'Frois': F[cellinds],
        'Fneu': (Fneu[cellinds] if Fneu is not None else None),
        'ROIs': stat[cellinds],
        'ops': ops,
        'badframes': np.where(ops['badframes'])[0],
        'cellinds': cellinds,
        'iscell': iscell,
        'fov_image': ops['meanImg'],
        'fov_size': (ops['Ly'], ops['Lx']),
    }


# The additive level of a recording: what a pixel reads with NO fluorescence, per raw frame. It has two parts: the
# baseline of the detector and digitizer (about -30 counts, wandering by a few counts) and light that does not come
# from the beam, which in these recordings is the stimulus display (20 to 30 counts while the display is on). Both are
# measured from the beam-blanked flyback rows between the mROI strips (mroi_geometry.measure_flyback_level) and kept
# in a small file: written next to the data by reshape_mrois_to_planes.py, or into <output>/flyback_level by
# ``mroi_geometry.py --session <slug> --flyback-level`` for sessions that were preprocessed before.
FLYBACK_LEVEL_TAG = '_flyback_level'
# What is subtracted from every trace: nothing, the display light only, the detector baseline only (with the shift a
# preprocessing step may have added, which is an offset of the same kind), or both ('full' = 'light' + 'baseline').
ADDITIVE_LEVEL_MODES = ('none', 'light', 'baseline', 'full')


class Traces(dict):
    """The traces of one session (compute_fluorescence_metrics) as build_session_response_table hands them out in
    ``context['traces']``: a plain dict that also knows which additive level was subtracted, and raises the dF/F
    warning (response_table.warn_if_dff_without_additive_level) when 'FdFF' is read from it without the full level
    taken off. Looping over the items does not warn; only asking for 'FdFF' by name does."""
    additive_level = None
    f0_floor = None                    # the floor on F0 the dF/F was computed with (counts of the traces), or None

    def __getitem__(self, key):
        response_table.warn_if_dff_without_additive_level(key, self.additive_level)
        return dict.__getitem__(self, key)


def flyback_level_file(session_path):
    """The session's flyback-level file, or None: the one in the session folder (written by the reshape step), else
    the newest one for this session in <output>/flyback_level."""
    hits = sorted(glob.glob(os.path.join(session_path, '*' + FLYBACK_LEVEL_TAG + '.npz')))
    if not hits:
        hits = sorted(glob.glob(paths.output('flyback_level', session_slug(session_path) + FLYBACK_LEVEL_TAG + '_*.npz')))
    return hits[-1] if hits else None


def extraction_source(ops):
    """File name of the preprocessed movie a suite2p extraction read (from its ops), or None."""
    for key in ('h5py', 'tiff_list', 'filelist'):
        value = ops.get(key)
        if isinstance(value, (list, tuple, np.ndarray)):
            value = value[0] if len(value) else None
        if value:
            return os.path.basename(str(value))
    return None


def extraction_identity(s2p):
    """What load_additive_level needs to know about a loaded extraction (load_suite2p): its folder name, the movie
    it read and when it ran."""
    return {'variant': os.path.basename(str(s2p['path'])), 'source': extraction_source(s2p['ops']),
            'extraction_time': s2p['ops'].get('date_proc')}


def load_additive_level(session_path, n_frames=None, mode='full', smooth_sec=0.0, framerate=None, plane=0,
                        variant=None, source=None, extraction_time=None, scale=None, shift=None):
    """The level to subtract from every fluorescence trace of a session, one value per frame, IN THE UNITS OF THE
    EXTRACTION, and what it is made of.

    ``mode``:
      'full'   the whole additive level: the mean of the flyback rows of each frame. After subtraction zero means no
               fluorescence. Removes the display light AND the detector baseline with its slow wander.
      'light'  only what the stimulus display adds: the level minus the detector baseline of the same frame (the
               histogram peak of the flyback samples, which photons do not move). Traces keep the baseline they have
               always had, wander included, so a with-and-without comparison isolates the effect of the light.
      'baseline'  only the detector baseline of each frame (and the preprocessing shift, see Units): the display
               light stays in. The counterpart of 'light', so that each of the two parts can be taken off on its own
               and their effects told apart; 'light' and 'baseline' together are 'full'.

    Units. The level is measured on the RAW recording, but F is not always in raw counts: from 2024-08 to 2026-12
    reshape_mrois_to_planes.py saved unsigned values, adding the absolute value of the recording's minimum to every
    pixel (``shift``, about 100 counts), and suite2p HALVES unsigned input (``scale`` 0.5). So
    ``F = scale * (raw + shift)`` and what is subtracted is ``scale * (level + shift)`` for 'full',
    ``scale * light`` for 'light' and ``scale * (baseline + shift)`` for 'baseline'. Movies written since 2026-12-20
    are signed and unshifted (scale 1, shift 0), so for them the subtraction is in raw counts and nothing has to be
    converted. The two numbers are resolved, first hit wins, from
      1. ``scale`` and ``shift`` given here
      2. the level file's record for the extraction ``variant`` (its suite2p folder name), measured from the
         extraction's own mean image (mroi_geometry.extraction_calibrations)
      3. the level file's record for the movie ``source`` (extraction_source), provided that movie was not written
         AFTER the extraction ran (``extraction_time``): a movie can be replaced under the same name
    and when none applies this REFUSES rather than subtract in the wrong units.

    ``smooth_sec`` > 0 replaces the per-frame level by its running median over that many seconds (needs
    ``framerate``): less measurement noise added to the traces, steps such as the display switching off are kept,
    changes faster than the window are not followed.

    Returns (level, info): ``level`` float (n_frames,), ``info`` a dict with the file, the mode, the scale and shift
    used and where they came from, and the mean level, baseline and light over the recording IN RAW COUNTS. Raises
    FileNotFoundError when the session has no flyback-level file and ValueError when its length is not ``n_frames``:
    the level is never guessed or cropped."""
    if mode not in ADDITIVE_LEVEL_MODES or mode == 'none':
        raise ValueError("mode must be 'light', 'baseline' or 'full', got %r" % (mode,))
    path = flyback_level_file(session_path)
    if path is None:
        raise FileNotFoundError(
            'No flyback-level file for %s. Measure it from the raw recording with '
            '`python mroi_geometry.py --session <session> --flyback-level`.' % session_path)
    with np.load(path, allow_pickle=False) as z:
        if 'baseline' not in z.files:
            raise ValueError('%s has no per-frame baseline: measure the flyback level again.' % os.path.basename(path))
        mean, baseline = np.asarray(z['mean'], float), np.asarray(z['baseline'], float)
        movies = ({str(name): (float(z['movie_shift'][i]), str(z['movie_dtype'][i]), float(z['movie_written'][i]))
                   for i, name in enumerate(z['movie_files'])} if 'movie_files' in z.files else {})
        extractions = ({str(name): (float(z['extraction_scale'][i]), float(z['extraction_shift'][i]))
                        for i, name in enumerate(z['extraction_names'])} if 'extraction_names' in z.files else {})
    if mean.ndim == 2:
        mean, baseline = mean[:, plane], baseline[:, plane]
    if n_frames is not None and mean.size != n_frames:
        raise ValueError('%s holds %d frames but the traces have %d: the level cannot be matched frame by frame.'
                         % (os.path.basename(path), mean.size, n_frames))

    origin = 'given'
    if scale is None or shift is None:
        found = None
        if variant is not None and os.path.basename(str(variant)) in extractions:
            found, origin = extractions[os.path.basename(str(variant))], 'measured from the extraction'
        elif source is not None and os.path.basename(str(source)) in movies:
            m_shift, m_dtype, m_written = movies[os.path.basename(str(source))]
            when = extraction_time.timestamp() if hasattr(extraction_time, 'timestamp') else extraction_time
            if np.isfinite(m_shift) and not (when is not None and np.isfinite(m_written) and m_written > when):
                found, origin = (0.5 if m_dtype == 'uint16' else 1.0, m_shift), 'record of the movie it read'
        if found is not None:
            scale = found[0] if scale is None else scale
            shift = found[1] if shift is None else shift
    if scale is None or shift is None or not (np.isfinite(scale) and np.isfinite(shift)):
        raise ValueError(
            'Cannot put the additive level into the units of this extraction (%s, read %s): its scale and shift against '
            'the raw recording are not known. %s knows extractions [%s] and movies [%s]. Run `python mroi_geometry.py '
            '--session <session> --flyback-level` with the raw recording in the session folder, or pass scale= and shift=.'
            % (variant, source, os.path.basename(path), ', '.join(extractions) or 'none', ', '.join(movies) or 'none'))
    level = {'full': scale * (mean + shift), 'light': scale * (mean - baseline),
             'baseline': scale * (baseline + shift)}[mode]
    if smooth_sec and smooth_sec > 0:
        if not framerate:
            raise ValueError('smooth_sec needs the framerate')
        from scipy.ndimage import median_filter
        size = max(3, int(round(smooth_sec * framerate)) | 1)                # odd, at least 3 frames
        level = median_filter(level, size=size, mode='nearest')
    info = {'file': path, 'mode': mode, 'smooth_sec': float(smooth_sec or 0.0),
            'mean_level': float(mean.mean()), 'mean_baseline': float(baseline.mean()),
            'mean_light': float((mean - baseline).mean()), 'mean_subtracted': float(level.mean()),
            'scale': float(scale), 'shift': float(shift), 'calibration': origin,
            'variant': None if variant is None else os.path.basename(str(variant)),
            'source': None if source is None else os.path.basename(str(source))}
    return level, info


# The floor on F0 for dF/F (opt-in, OFF by default; DH 2026-12-30). dF/F = (F - F0) / F0 has no guard of its own:
# where the baseline F0 of an ROI is near zero or negative it explodes or flips sign. On Curly20231103d162355tUTC with
# nothing subtracted 67 of 3,000 ROIs reach F0 <= 0 and dF/F reaches 2e7. With additive_level='full' none does, but 50
# ROIs fall below 10 counts and 3 still exceed |dF/F| of 10.
# WHY NOT A FLOOR OF 1 COUNT (DH's question): it stops the division by zero and nothing else. What makes dF/F wrong is
# F0 being small against its own error, and F0 is only known to within the error of the additive level under it,
# which fluctuates by a few counts (SD 2 to 8 over a recording). An F0 of 10 counts that is off by 5 gives a dF/F
# anywhere from 0.67 to 2 times the true one. So the floor is a number of counts chosen against that error: a value
# given by the caller, or 'auto' = F0_FLOOR_AUTO_SD x the SD over frames of the session's additive level
# (resolve_f0_floor). A rule of thumb, not a derivation.
# ONLY dF/F IS TOUCHED. The z-score does not divide by F0, so 'Fzsc', 'F0' and 'Fraw' come out exactly as without the
# floor, and the z-score stays the default metric.
# Two actions on the frames whose F0 is below the floor:
#   'blank'  dF/F is NaN there. In a response table every trial of that ROI that holds such a frame is then emptied
#            whole and recorded (response_table.blank_trials_below_f0_floor), so analyses skip it for that ROI only.
#   'clip'   dF/F is divided by the floor instead of F0. Finite everywhere, but no longer a fraction of that ROI's own
#            baseline where it applies. Kept as the other choice (a floor of 1 count with 'clip' is the minimal guard).
F0_FLOOR_ACTIONS = response_table.F0_FLOOR_ACTIONS
F0_FLOOR_AUTO_SD = 3.0


def dff_with_f0_floor(fd, f0, floor, action='blank'):
    """dF/F = ``fd`` / ``f0`` with a floor (counts, in the units of the traces, > 0) on the denominator. See the note
    above. Returns (dF/F, below): ``below`` is True where ``f0 < floor``. 'blank' leaves NaN there, 'clip' divides by
    the floor there. Frames at or above the floor are divided by ``f0`` in both, as without a floor."""
    if action not in F0_FLOOR_ACTIONS:
        raise ValueError('f0_floor_action must be one of %s, got %r' % (F0_FLOOR_ACTIONS, action))
    floor = float(floor)
    if not (np.isfinite(floor) and floor > 0):
        raise ValueError('f0_floor must be a positive number of counts, got %r' % (floor,))
    below = f0 < floor
    if action == 'clip':
        return fd / np.maximum(f0, floor), below
    fdff = np.full(np.shape(fd), np.nan, dtype=np.result_type(fd, f0))
    np.divide(fd, f0, out=fdff, where=~below)
    return fdff, below


def resolve_f0_floor(f0_floor, session_path=None, s2p=None, n_frames=None, scale=None):
    """The floor on F0 IN THE UNITS OF THE TRACES, and what it is: (floor, info). ``f0_floor``:
      None     no floor (the default): returns (None, {'floor': None}).
      a number counts of the traces as extracted. For extractions of signed movies (written since 2026-12-20) those are
               raw counts. For extractions of the unsigned movies of 2024-08 to 2026-12 a trace count is TWO raw
               counts (suite2p halves unsigned input). ``scale`` (counts of the traces per raw count, when the
               caller knows it from load_additive_level) only serves to report the floor in raw counts too.
      'auto'   F0_FLOOR_AUTO_SD (3) x the SD over frames of the session's whole additive level, in the units of the
               extraction ``s2p`` (load_additive_level, mode 'full'). Needs the session's flyback-level file and the
               extraction's calibration, and raises as load_additive_level does when either is missing.
    ``info``: 'floor', 'source', 'scale' and 'floor_raw_counts' (None when the scale is not known), and for 'auto'
    'level_sd' (counts of the traces)."""
    if f0_floor is None:
        return None, {'floor': None}
    if isinstance(f0_floor, str):
        if f0_floor != 'auto':
            raise ValueError("f0_floor must be None, a positive number of counts or 'auto', got %r" % (f0_floor,))
        level, level_info = load_additive_level(session_path, n_frames=n_frames, mode='full', **extraction_identity(s2p))
        sd = float(np.std(level))
        floor, scale = F0_FLOOR_AUTO_SD * sd, float(level_info['scale'])
        if not floor > 0:
            raise ValueError('the additive level of %s does not vary: no automatic floor, give a number' % session_path)
        return floor, {'floor': floor, 'source': "auto: %g x the SD over frames of the session's additive level"
                       % F0_FLOOR_AUTO_SD, 'level_sd': sd, 'scale': scale, 'floor_raw_counts': floor / scale}
    floor = float(f0_floor)
    if not (np.isfinite(floor) and floor > 0):
        raise ValueError('f0_floor must be a positive number of counts, got %r' % (f0_floor,))
    return floor, {'floor': floor, 'source': 'given', 'scale': None if scale is None else float(scale),
                   'floor_raw_counts': None if not scale else floor / float(scale)}


def apply_f0_floor_to_table(ds, f0, floor, action, info=None):
    """Put the floor on F0 into a response table built from traces that were computed with it: the trials in which
    an ROI's F0 is below the floor are recorded (and emptied in 'blank' mode) by
    response_table.blank_trials_below_f0_floor, and every ROI gets ``f0_below_floor_fraction``, the share of the
    recording's frames in which its F0 (``f0``, (n_roi, n_frames)) is below the floor, so that an ROI can be left
    out as a whole. Returns (dataset, info) with the counts of what was affected added to ``info``."""
    below = np.asarray(f0) < floor
    ds = response_table.blank_trials_below_f0_floor(ds, floor, action=action)
    ds = ds.assign_coords(f0_below_floor_fraction=('roi', below.mean(axis=1)))
    mask = ds[response_table.F0_FLOOR_MASK].values
    out = dict(info or {'floor': float(floor)})
    out.update({'action': action, 'n_rois': int(below.shape[0]), 'n_rois_below': int(below.any(axis=1).sum()),
                'n_rois_always_below': int(below.all(axis=1).sum()), 'frames_below_share': float(below.mean()),
                'n_roi_trials_below': int(mask.sum()), 'roi_trials_below_share': float(mask.mean()),
                'n_rois_with_a_trial_below': int(mask.any(axis=(1, 2)).sum())})
    return ds, out


def compute_fluorescence_metrics(frois, framerate, window=60, method='medianbw',
                                 fneu=None, neucoeff=0.7, neuropil_subtract=True, additive_level=None,
                                 f0_floor=None, f0_floor_action='blank'):
    """Baseline F0 and the dF/F + z-scored traces from raw ROI fluorescence.
    Replicates analysis_for_images.py:985-994 (images use method='medianbw', dots use 'meanbw').
    Returns {'FdFF', 'Fzsc', 'F0', 'Fraw'}.

    Floor on F0 (opt-in, OFF by default). ``f0_floor`` is a number of counts in the units of ``frois``; with ``None``
    nothing changes. Where F0 is below it, 'FdFF' is NaN (``f0_floor_action='blank'``) or divided by the floor instead
    of F0 ('clip'). ONLY 'FdFF' is touched: 'Fzsc', 'F0' and 'Fraw' are the same with and without the floor. See the
    note above dff_with_f0_floor.

    Additive level (opt-in, OFF by default). ``additive_level`` is one value per frame (load_additive_level): the
    stimulus-display light, with or without the detector baseline, which sit in every pixel and therefore in every
    ROI and neuropil trace alike. When given it is subtracted from ``frois`` and ``fneu`` first, before the neuropil
    correction and the baseline. It is a uniform offset per frame, never a gain: no value is rescaled. With ``None``
    nothing changes.

    Neuropil correction (opt-out). When ``neuropil_subtract`` is True AND a neuropil trace ``fneu`` is
    provided, the ROI trace is corrected as ``Fc = F - neucoeff * (Fneu - median(Fneu))`` BEFORE the
    baseline/dF-F, matching v9 (def_load_data.py:1717) and suite2p's convention (``neucoeff`` default 0.7).
    Subtracting the neuropil FLUCTUATIONS (with the per-ROI median added back) is baseline-preserving:
    the DC level of Fc stays ~F, so F0 stays positive and dF/F is unaffected by the additive shift -- unlike
    naive ``F - r*Fneu``, which pulls the baseline down and can go negative. All downstream metrics (dF/F,
    z-score, and thus every responsiveness/RSA/topography result) then run on the corrected trace, since it
    is the single trace the baseline is computed from. ``Fraw`` in the returned dict is this corrected trace
    (== the input ``frois`` object when correction is off), so ``Fraw == F0 * (1 + FdFF)`` always holds.

    With ``fneu is None`` (e.g. a direct call, or a suite2p extraction lacking Fneu.npy) NO correction is
    applied regardless of ``neuropil_subtract``, and ``Fraw is frois``. Set ``neuropil_subtract=False`` to
    force the uncorrected traces even when a neuropil trace is available (the side-by-side comparison).
    """
    if additive_level is not None:
        level = np.asarray(additive_level, float)
        if level.shape != (np.shape(frois)[-1],):
            raise ValueError('additive_level must hold one value per frame (%d), got shape %s'
                             % (np.shape(frois)[-1], level.shape))
        frois = frois - level
        fneu = None if fneu is None else fneu - level
    if neuropil_subtract and fneu is not None:
        fc = frois - neucoeff * (fneu - np.median(fneu, axis=1, keepdims=True))
    else:
        fc = frois                                            # identity: Fraw stays the input object
    f0 = filters.calculate_baselines(fc, framerate=framerate, window=window, method=method)
    fd = fc - f0
    fdff = fd / f0 if f0_floor is None else dff_with_f0_floor(fd, f0, f0_floor, f0_floor_action)[0]
    fzsc = (fd - np.mean(fd, axis=1)[:, np.newaxis]) / np.std(fd, axis=1)[:, np.newaxis]
    return {'FdFF': fdff, 'Fzsc': fzsc, 'F0': f0, 'Fraw': fc}


def correct_acqfr_index(stimlog):
    """Subtract 1 from all acqfr_* columns (the frame counter starts at 1, not 0).
    Matches analysis_for_images.py:1267-1271.
    """
    stimlog = stimlog.copy()
    for c in [c for c in stimlog.columns if 'acqfr' in c]:
        stimlog[c] = stimlog[c] - 1
    return stimlog


def derive_trial_timing(stimlog, stim_locked_to_acqfr=True):
    """Derive (n_samp_isi, n_samp_stim) from the acqfr spans (analysis_for_images.py:1314-1325)."""
    stim_span = (stimlog['acqfr_stim_f'] - stimlog['acqfr_stim_i']).dropna().astype(int).to_numpy()
    isi_span = (stimlog['acqfr_isi_f'] - stimlog['acqfr_isi_i']).dropna().astype(int).to_numpy()
    if stim_locked_to_acqfr:
        n_samp_stim = int(np.bincount(stim_span).argmax())
    else:
        nz = np.bincount(stim_span).nonzero()[0]
        n_samp_stim = int(nz[0] if nz[0] != 0 else nz[1])
    nz = np.bincount(isi_span).nonzero()[0]
    n_samp_isi = int(nz[0] if nz[0] != 0 else nz[1])
    return n_samp_isi, n_samp_stim


def trim_to_imaged_trials(stimlog, n_frames, n_samp_isi, n_samp_stim):
    """Drop trials whose [pre-ISI | stim | post-ISI] window falls outside the recorded frames
    (null or out-of-range onsets). A dtype-safe stand-in for the abort handling in
    analysis_for_images.py:1274-1303.
    """
    onset = stimlog['acqfr_stim_i']
    fr_end = onset + n_samp_stim + n_samp_isi
    keep = (onset.notnull() & (fr_end <= n_frames) & (onset >= 0)).fillna(False)
    return stimlog[keep].reset_index(drop=True)


def _apply_eyepos_gate(ds, session_path, stimlog, framerate, mode, gate_kw):
    """Apply the eye-position gate as response-table exclusions (used when ``eye_gate_mode != 'none'``).

    Runs eyetracking.gate_trials_by_eyepos in the requested ``mode``, joins the gated eye trials to stimlog
    rows by stimulus-onset frame (eyetracking.calculate_eyepos_stimlog_keep), and marks the failed
    (condition, repeat) cells excluded via response_table.exclude_trials_by_stimlog. NO-OPS with a warning
    when the session has no usable eye recording, so requesting a gate never blocks a session that simply
    lacks eye data (modality heterogeneity is expected). Returns (dataset, summary)."""
    try:
        oc = eyetracking.load_eye_ai(session_path)
    except (FileNotFoundError, ValueError) as e:
        warn('eye_gate_mode={!r} requested but no usable eye data ({}); no eye exclusions applied.'
             .format(mode, e))
        return ds, {'mode': mode, 'applied': False, 'reason': str(e)}
    gate = eyetracking.gate_trials_by_eyepos(oc, mode=mode, framerate=framerate, **gate_kw)
    keep_rows, info = eyetracking.calculate_eyepos_stimlog_keep(oc, gate, stimlog)
    ds, dropped = response_table.exclude_trials_by_stimlog(ds, stimlog, keep_rows)
    info.update({'applied': True, 'n_excluded_cells': len(dropped)})
    return ds, info


def attach_blank_flags(ds, stimlog, cond_col='cond'):
    """Add a per-condition ``is_blank`` coordinate (images.blank_trial_mask: blank images and code-generated blanks),
    so the response gates exclude blank conditions -- a cell that responds only to a blank is not responsive
    (DH 2026-10-18). Without it the gates saw no category labels and counted blanks as stimuli."""
    import images                                            # local import: images imports sessionio
    trial_blank = images.blank_trial_mask(stimlog, cond_col=cond_col).to_numpy()
    conds = stimlog[cond_col].to_numpy()
    flags = np.array([bool(trial_blank[conds == c].any()) for c in ds['condition'].values])
    return ds.assign_coords(is_blank=('condition', flags))


def build_session_response_table(session_path, variant=None, baseline_method='medianbw',
                                 paradigm='auto', threshold_cellprob=0.0,
                                 eye_gate_mode='none', eye_gate_kw=None,
                                 neuropil_subtract=True, neucoeff=0.7,
                                 roi_subsample=None, roi_subsample_seed=0, equalize_repeats=False,
                                 roi_select=None, additive_level='none', additive_level_smooth_sec=0.0,
                                 f0_floor=None, f0_floor_action='blank'):
    """Load a session end-to-end into a response_table xarray Dataset.

    Floor on F0 for dF/F (opt-in). ``f0_floor=None`` (the DEFAULT) changes nothing. A number (counts of the traces)
    or ``'auto'`` (3 x the SD of the session's additive level, resolve_f0_floor) puts a floor under the baseline that
    dF/F divides by. ``f0_floor_action='blank'``: for each ROI, every trial in which its F0 is below the floor at any
    frame has its dF/F emptied and is recorded in the coordinate ``f0_below_floor`` (roi, condition, repeat), so the
    analyses of response_table skip that trial for that ROI only. ``'clip'``: dF/F is divided by the floor there and
    nothing is emptied (the coordinate still marks the trials). Either way ``f0_below_floor_fraction`` (roi) gives the
    share of the recording in which an ROI is below the floor, and ``context['f0_floor']`` what was applied and how
    many ROIs and trials it met. ONLY dF/F is concerned: z-scores, F0 and Fraw are unchanged. The floor guards the
    division. It does not replace ``additive_level='full'``, without which F0 is wrong in the first place.

    Additive level / display-light subtraction (opt-in). ``additive_level='none'`` (the DEFAULT) changes nothing
    and loads nothing. ``'light'`` subtracts the stimulus-display light of every frame from F and Fneu before
    anything else; ``'baseline'`` subtracts the detector baseline of every frame instead (with the preprocessing
    shift of older movies); ``'full'`` subtracts both, so that zero means no fluorescence
    (load_additive_level; ``additive_level_smooth_sec`` smooths the level first). Needs the session's flyback-level
    file and raises when there is none. ``context['additive_level']`` records what was applied.
    dF/F needs 'full': F0 otherwise holds the level and dF/F is off. The table (``ds.attrs['additive_level']``) and
    ``context['traces']`` remember the mode, and READING dF/F from either without 'full' raises
    ``response_table.AdditiveLevelWarning`` (z-scores are not affected and raise nothing).

    ROI selection (large sessions). ``roi_subsample=N`` takes a seeded random subset of N ROIs; ``roi_select``
    takes an EXPLICIT index array into the loaded (cellinds-ordered) ROI arrays instead -- e.g. every ROI whose
    centroid lies in one spatial tile, so a 3 mm field can be analysed at full density tile by tile. The two are
    exclusive (``roi_select`` wins).

    Orchestrates load_metadata -> load_suite2p -> compute_fluorescence_metrics -> load_stimlog ->
    acqfr correction / timing / trim -> response_table.build_response_table. Returns
    (dataset, context), where context holds the intermediates (md, s2p, traces, stimlog,
    n_samp_isi, n_samp_stim, stim_provenance). Paradigm-specific condition metadata (category,
    image name, etc.) is layered on by the paradigm driver; this orchestrator stays general.

    Eye-position gating (opt-in). With ``eye_gate_mode != 'none'`` the eye-position gate
    (eyetracking.gate_trials_by_eyepos) is run and its rejected trials are recorded in the table's
    ``excluded`` mask -- values are never NaN-ed, so exclusions stay reversible and visible. ``eye_gate_kw``
    passes mode parameters through to the gate (e.g. ``near_radius_v``, ``min_fraction``,
    ``min_eye_near_stim_sec``); a per-session summary lands in ``context['eye_gate']``. The DEFAULT ``'none'``
    changes nothing (no eye data is even loaded), keeping eye exclusion a deliberate choice; and a session
    with no eye recording is a warned no-op rather than an error. See eyetracking.GATE_MODES for the modes.

    Neuropil correction (on by default). ``neuropil_subtract=True`` applies ``Fc = F - neucoeff*(Fneu -
    median(Fneu))`` in compute_fluorescence_metrics before the baseline (v9 form; ``neucoeff`` default 0.7),
    so every downstream metric runs on the corrected trace. It no-ops when the extraction has no Fneu.npy.
    Pass ``neuropil_subtract=False`` for the uncorrected traces (the with/without side-by-side).
    ``context['neuropil']`` records what was applied.
    """
    md = load_metadata(session_path)
    s2p = load_suite2p(session_path, variant=variant, threshold_cellprob=threshold_cellprob)
    sel = None
    if roi_select is not None:
        sel = np.unique(np.asarray(roi_select, int))
    elif roi_subsample is not None and s2p['Frois'].shape[0] > roi_subsample:
        # Random ROI subsample BEFORE building the trial tensor -- large-FOV sessions carry 5-16k ROIs whose full
        # (roi, cond, repeat, time) table is multi-GB, and the pairwise topography controls are O(n^2)-O(n^3).
        # Subsampling here (seeded, sorted to keep order) keeps the spatial point pattern representative.
        rng = np.random.default_rng(roi_subsample_seed)
        sel = np.sort(rng.choice(s2p['Frois'].shape[0], int(roi_subsample), replace=False))
    if sel is not None:
        s2p = dict(s2p)
        s2p['Frois'] = s2p['Frois'][sel]
        s2p['Fneu'] = None if s2p['Fneu'] is None else s2p['Fneu'][sel]
        s2p['ROIs'] = s2p['ROIs'][sel]
        s2p['cellinds'] = s2p['cellinds'][sel]
    if additive_level not in ADDITIVE_LEVEL_MODES:
        raise ValueError('additive_level must be one of %s, got %r' % (ADDITIVE_LEVEL_MODES, additive_level))
    level, level_info = None, {'mode': 'none'}
    if additive_level != 'none':
        level, level_info = load_additive_level(session_path, n_frames=s2p['Frois'].shape[1], mode=additive_level,
                                                smooth_sec=additive_level_smooth_sec, framerate=md['framerate'],
                                                **extraction_identity(s2p))
    if f0_floor_action not in F0_FLOOR_ACTIONS:
        raise ValueError('f0_floor_action must be one of %s, got %r' % (F0_FLOOR_ACTIONS, f0_floor_action))
    floor, floor_info = resolve_f0_floor(f0_floor, session_path, s2p, n_frames=s2p['Frois'].shape[1],
                                         scale=level_info.get('scale'))
    traces = Traces(compute_fluorescence_metrics(s2p['Frois'], md['framerate'], method=baseline_method,
                                                 fneu=s2p['Fneu'], neucoeff=neucoeff,
                                                 neuropil_subtract=neuropil_subtract, additive_level=level,
                                                 f0_floor=floor, f0_floor_action=f0_floor_action))
    # Which additive level these traces had subtracted travels with them (and with the table, below): dF/F read from
    # them without the full level taken off raises response_table.AdditiveLevelWarning. z-scores are not affected.
    traces.additive_level = additive_level
    traces.f0_floor = floor
    n_frames = s2p['Frois'].shape[1]

    stimlog, stim_prov = load_stimlog(session_path, paradigm=paradigm)
    stimlog = correct_acqfr_index(stimlog)
    n_samp_isi, n_samp_stim = derive_trial_timing(stimlog, md.get('stim_locked_to_acqfr', True))
    stimlog = trim_to_imaged_trials(stimlog, n_frames, n_samp_isi, n_samp_stim)

    # A plain dict of the same arrays: sorting every metric into the table is not "using dF/F" and must not warn.
    blanked = response_table.DFF_METRICS if (floor is not None and f0_floor_action == 'blank') else ()
    ds = response_table.build_response_table(
        dict(traces.items()), stimlog, n_samp_isi, n_samp_stim, framerate=md['framerate'],
        equalize_repeats=equalize_repeats, incomplete=blanked)
    ds = attach_blank_flags(ds, stimlog)
    ds.attrs['additive_level'] = additive_level
    if floor is not None:
        # dict.__getitem__: reading F0 is not "using dF/F" (and F0 is the same with and without the floor)
        ds, floor_info = apply_f0_floor_to_table(ds, dict.__getitem__(traces, 'F0'), floor, f0_floor_action, floor_info)
    context = {'md': md, 's2p': s2p, 'traces': traces, 'stimlog': stimlog,
               'n_samp_isi': n_samp_isi, 'n_samp_stim': n_samp_stim, 'stim_provenance': stim_prov,
               'neuropil': {'subtracted': bool(neuropil_subtract and s2p['Fneu'] is not None),
                            'neucoeff': neucoeff},
               'additive_level': level_info, 'f0_floor': floor_info}
    if eye_gate_mode != 'none':
        ds, context['eye_gate'] = _apply_eyepos_gate(
            ds, session_path, stimlog, md['framerate'], eye_gate_mode, eye_gate_kw or {})
    return ds, context
